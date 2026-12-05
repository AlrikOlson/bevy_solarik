import bevy_pbr::render::utils::rand_f;
import bevy_render::maths::orthonormalize;
import bevy_render::utils::{octahedral_encode, octahedral_decode};
import bevy_solarik::realtime::caustics::{
    PHOTON_SIDE, PATHS_PER_PHOTON, RECORDS, BUCKETS, LEVELS, BASE_SUPPORT, CUTOFF_SQUARED, CUTOFF_MASS,
    Photon, bucket, level_cell
};
import bevy_solarik::scene::dielectric::{AIR, medium_transmission};
import bevy_solarik::scene::fog::fog_transmission;
import bevy_solarik::scene::scene_hit::{SceneHit, scene_hit_is_triangle};
import bevy_solarik::scene::sampling::{trace_shadow_transmission};
import bevy_solarik::scene::solid_boundary::{solid_boundary, boundary_offset, outward_normal};
import bevy_solarik::scene::thin_glass::thin_glass_weights;
import bevy_solarik::scene::raytracing_scene_bindings::{
    sky_light, directional_lights, directional_light_transmittance, trace_triangle_ray_impl, scene_hit_from_triangle,
    scene_hit_material, scene_hit_alpha, resolve_ray_hit_full, trace_shadow_ray, ray_max_distance,
    MATERIAL_FLAG_SOLID_DIELECTRIC, MATERIAL_FLAG_ALPHA_BLEND, MATERIAL_FLAG_DIFFUSE_BLEND
};

enable wgpu_ray_query;
struct WritableMap {
    support_mask: atomic<u32>,
    counts: array<atomic<u32>, BUCKETS>,
    ends: array<atomic<u32>, BUCKETS>,
    // Stored records sorted by bucket.
    photons: array<Photon, RECORDS>,
    // Records in launch order: three slots per launched path.
    paths: array<Photon, RECORDS>,
    // Per record: the grid covariance (xx, xy, yy) of its footprint in the
    // tangent basis of its surface, and the merge level its block uses.
    footprints: array<vec4f, RECORDS>,
    // Per record: the low 16 bits identify the sequence of surfaces and
    // branches the path followed (zero: no record); the high 16 bits hold the
    // sun-disk blur radius in metres as a half float.
    tags: array<u32>,
}
@group(1) @binding(0) var<storage, read_write> output: WritableMap;

// Standard deviation of a footprint, in launch-grid steps along each axis.
// At 0.6 steps the Gaussians of a regular grid sum to a constant within 0.2%.
const GRID_SIGMA: f32 = 0.6;
// Smallest footprint standard deviation, in metres, for a point sun at an exact focus.
const SMALLEST_SIGMA: f32 = 0.00005;
// A path splits into two branches instead of choosing one when the reflected
// share of its power is at least this fraction of the launched power and the
// transmitted share is at least 1% of the path's power. The launch reflection,
// the first internal reflection and the transmitted path then fill the three records.
const SPLIT_SHARE: f32 = 0.02;
const SPLIT_HIGH: f32 = 0.99;
// Surfaces that one branch may meet. A branch that has not reached an opaque
// surface after that, for example light trapped by total internal reflection,
// is dropped. Each branch has its own count, so a long branch does not drop
// the branches still waiting on the stack.
const BRANCH_STEPS: u32 = 48u;

struct Branch {
    origin: vec3f,
    direction: vec3f,
    power: vec3f,
    medium: vec4f,
    last_boundary: vec3f,
    signature: u32,
}

fn mix_signature(signature: u32, value: u32) -> u32 {
    var h = (signature ^ value) * 0x9e3779b1u;
    h ^= h >> 15u;
    return h * 0x85ebca77u;
}

fn first_boundary(origin: vec3f, direction: vec3f, limit: f32) -> SceneHit {
    return scene_hit_from_triangle(trace_triangle_ray_impl(origin, direction, 0.0, limit, RAY_FLAG_FORCE_OPAQUE, 0x7eu, vec2f(0.0)));
}

fn next_surface(branch: Branch) -> SceneHit {
    var hit = trace_shadow_ray(branch.origin, branch.direction, 0.0, ray_max_distance(), RAY_FLAG_NONE, true);
    if scene_hit_is_triangle(hit) && any(branch.medium != AIR) && (scene_hit_material(hit).flags & MATERIAL_FLAG_SOLID_DIELECTRIC) == 0u {
        // TLAS traversal may return either triangle at a shared boundary.
        // Apply the refractive interface first if the opaque surface is coincident.
        let point = branch.origin + branch.direction * hit.t;
        let tolerance = 0.000004 * max(1.0, max(abs(point.x), max(abs(point.y), abs(point.z))));
        let boundary = first_boundary(branch.origin, branch.direction, hit.t + tolerance);
        if scene_hit_is_triangle(boundary) && !boundary.triangle.front_face && abs(boundary.t - hit.t) <= tolerance {
            hit = boundary;
        }
    }
    return hit;
}

fn deposit(record: u32, position: vec3f, face: vec3f, outgoing: vec3f, power: vec3f, signature: u32, blur: f32) {
    let directions = pack4x8unorm(vec4f(octahedral_encode(face), octahedral_encode(outgoing)));
    output.paths[record] = Photon(position, 0u, power, directions, vec3f(0.0), 0.0);
    let tag = max(1u, signature >> 16u);
    output.tags[record] = (pack2x16float(vec2f(0.0, blur)) & 0xffff0000u) | tag;
}

struct Launch {
    origin: vec3f,
    to_sun: vec3f,
    // Launch-grid steps in metres along the grid's x and y axes.
    step: vec2f,
}

// Rows alternate between directional lights, so the rows of one light form a
// regular grid over the projected bounds of all solid glass.
fn launch(id: vec2u, count: u32) -> Launch {
    let to_sun = directional_lights[id.y % count].direction_to_light;
    let frame = orthonormalize(to_sun);
    let half_size = (sky_light.solid_max.xyz - sky_light.solid_min.xyz) * 0.5;
    let extent = vec3f(dot(abs(frame[0]), half_size), dot(abs(frame[1]), half_size), dot(abs(to_sun), half_size));
    let uv = (vec2f(id) + 0.5) / f32(PHOTON_SIDE);
    let center = sky_light.solid_min.xyz + half_size;
    let lift = extent.z + 0.01 * length(half_size) + 0.0001;
    let origin = center + frame * vec3f((2.0 * uv - 1.0) * extent.xy, lift);
    let step = 2.0 * extent.xy / f32(PHOTON_SIDE) * vec2f(1.0, f32(count));
    return Launch(origin, to_sun, step);
}

@compute @workgroup_size(8, 8)
fn emit_photons(@builtin(global_invocation_id) id: vec3u) {
    let index = id.x + PHOTON_SIDE * id.y;
    for (var k = 0u; k < PATHS_PER_PHOTON; k++) { output.tags[index * PATHS_PER_PHOTON + k] = 0u; }
    var rng = index * 747796405u + 2891336453u;
    let count = sky_light.directional_light_count;
    if count == 0u { return; }
    let light = id.y % count;
    let sun = directional_lights[light];
    let start = launch(id.xy, count);
    let to_sun = start.to_sun;
    let lift = dot(start.origin - sky_light.solid_min.xyz, to_sun) + length(sky_light.solid_max.xyz - sky_light.solid_min.xyz);
    var hit = first_boundary(start.origin, -to_sun, 2.0 * lift);
    if !scene_hit_is_triangle(hit) { return; }
    let entry = start.origin - to_sun * hit.t;
    let entry_normal = outward_normal(hit.triangle.slot, hit.triangle.primitive);
    let upstream = boundary_offset(entry, entry_normal, to_sun);
    let visibility = trace_shadow_transmission(upstream, to_sun, ray_max_distance());
    let area_per_packet = start.step.x * start.step.y;
    let power = sun.luminance * (sun.inverse_pdf * area_per_packet)
        * visibility.rgb * directional_light_transmittance(entry, to_sun);
    if !any(power > vec3f(0.0)) { return; }
    // The sun disk spreads the light that leaves the last boundary by this
    // radius per metre travelled.
    let disk_slope = sqrt(max(0.0, 1.0 - sun.cos_theta_max * sun.cos_theta_max)) / max(sun.cos_theta_max, 1e-4);
    var branch = Branch(start.origin, -to_sun, power, AIR, entry, mix_signature(0x6a09e667u, light));
    var stack: array<Branch, 2>;
    var pending = 0u;
    var stored = 0u;
    var first = true;
    var traced = true;
    var branch_steps = 0u;
    for (var step = 0u; step < PATHS_PER_PHOTON * BRANCH_STEPS; step++) {
        if !traced {
            hit = next_surface(branch);
            if !scene_hit_is_triangle(hit) {
                if pending == 0u { return; }
                pending -= 1u;
                branch = stack[pending];
                branch_steps = 0u;
                continue;
            }
        }
        traced = false;
        branch_steps += 1u;
        let position = branch.origin + branch.direction * hit.t;
        if !first {
            branch.power *= medium_transmission(branch.medium, hit.t) * fog_transmission(branch.origin, branch.direction, hit.t);
        }
        first = false;
        var ended = false;
        let material = scene_hit_material(hit);
        if (material.flags & MATERIAL_FLAG_SOLID_DIELECTRIC) != 0u {
            branch.last_boundary = position;
            let boundary = solid_boundary(hit, position, branch.direction, branch.medium);
            let fresnel = boundary.optics.fresnel;
            let reflected = reflect(branch.direction, boundary.normal);
            var reflect_branch = fresnel >= 1.0;
            if !reflect_branch && fresnel > 0.0 {
                let share = fresnel * dot(branch.power, vec3f(1.0)) / dot(power, vec3f(1.0));
                if pending < 2u && share >= SPLIT_SHARE && fresnel <= SPLIT_HIGH {
                    // Both branches carry their Fresnel share of the power, so
                    // neighbouring paths stay on the same sequence of surfaces.
                    var split = branch;
                    split.direction = reflected;
                    split.power = branch.power * fresnel;
                    split.signature = mix_signature(branch.signature, 2u * hit.triangle.slot + 1u);
                    split.origin = boundary_offset(position, boundary.face, reflected);
                    stack[pending] = split;
                    pending += 1u;
                    branch.power *= 1.0 - fresnel;
                } else {
                    reflect_branch = rand_f(&rng) < fresnel;
                }
            }
            if reflect_branch {
                branch.direction = reflected;
                branch.signature = mix_signature(branch.signature, 2u * hit.triangle.slot + 1u);
            } else {
                branch.direction = boundary.optics.transmitted;
                branch.medium = boundary.destination;
                branch.signature = mix_signature(branch.signature, 2u * hit.triangle.slot);
                if !hit.triangle.front_face {
                    // Test the far side over the same numerical interval skipped by
                    // the boundary offset. A solid resting directly on a receiver
                    // must deliver power to its top face on this crossing.
                    let span = 4.0 * length(boundary_offset(position, boundary.face, branch.direction) - position);
                    let probe = position - branch.direction * span;
                    let contact = trace_shadow_ray(probe, branch.direction, 0.0, 2.0 * span, RAY_FLAG_NONE, false);
                    if scene_hit_is_triangle(contact) && contact.triangle.front_face
                        && (scene_hit_material(contact).flags & (MATERIAL_FLAG_ALPHA_BLEND | MATERIAL_FLAG_DIFFUSE_BLEND)) == 0u {
                        let face = outward_normal(contact.triangle.slot, contact.triangle.primitive);
                        if stored < PATHS_PER_PHOTON {
                            let signature = mix_signature(branch.signature, 0x10000u + contact.triangle.slot);
                            deposit(index * PATHS_PER_PHOTON + stored, probe + branch.direction * contact.t, face,
                                -branch.direction, branch.power, signature, 0.0);
                            stored += 1u;
                        }
                        ended = true;
                    }
                }
            }
            branch.origin = boundary_offset(position, boundary.face, branch.direction);
        } else {
            let outward = outward_normal(hit.triangle.slot, hit.triangle.primitive);
            let face = faceForward(outward, branch.direction, outward);
            if (material.flags & (MATERIAL_FLAG_ALPHA_BLEND | MATERIAL_FLAG_DIFFUSE_BLEND)) == 0u {
                // Every path starts at a solid boundary, so this light was
                // reflected or refracted by glass before it reached the surface.
                if stored < PATHS_PER_PHOTON {
                    let signature = mix_signature(branch.signature, 0x10000u + hit.triangle.slot);
                    let blur = distance(position, branch.last_boundary) * disk_slope;
                    deposit(index * PATHS_PER_PHOTON + stored, position, face, -branch.direction, branch.power, signature, blur);
                    stored += 1u;
                }
                ended = true;
            } else {
                let surface = resolve_ray_hit_full(hit);
                let alpha = clamp(scene_hit_alpha(hit, surface), 0.0, 1.0);
                if (material.flags & MATERIAL_FLAG_ALPHA_BLEND) != 0u {
                    branch.power *= thin_glass_weights(-branch.direction, face, surface.material.base_color, alpha, surface.material.reflectance).rgb;
                } else { branch.power *= 1.0 - alpha; }
                branch.origin = boundary_offset(position, face, branch.direction);
            }
        }
        if ended || !any(branch.power > vec3f(0.0)) || branch_steps == BRANCH_STEPS {
            if pending == 0u { return; }
            pending -= 1u;
            branch = stack[pending];
            branch_steps = 0u;
        }
    }
}

const NO_RECORD: u32 = 0xffffffffu;
// A block of 2^l x 2^l launched paths with the same surfaces and branches can
// become one record, as if the sun had launched paths 2^l times farther apart
// there. Its footprint widens to GRID_SIGMA of the coarser spacing, so the
// merged footprints still sum to a constant within 0.2%. A record allows level
// l when the sun-disk blur already covers that spacing (MERGE_RATIO), or when
// its irradiance is at most DIM_IRRADIANCE / 4^l of the sunlight that meets a
// surface at normal incidence.
const MERGE_LEVELS: u32 = 4u;
const MERGE_RATIO: f32 = 0.6;
const DIM_IRRADIANCE: f32 = 0.0625;

// The record of the launched path at grid point `cell` that followed the
// surfaces and branches `tag` and landed on a surface facing `face`.
fn matching_record(cell: vec2i, tag: u32, face: vec3f) -> u32 {
    if any(cell < vec2i(0)) || any(cell >= vec2i(i32(PHOTON_SIDE))) { return NO_RECORD; }
    let base = (u32(cell.x) + PHOTON_SIDE * u32(cell.y)) * PATHS_PER_PHOTON;
    for (var k = 0u; k < PATHS_PER_PHOTON; k++) {
        let other = output.tags[base + k];
        if other == 0u || (other & 0xffffu) != (tag & 0xffffu) { continue; }
        let directions = unpack4x8unorm(output.paths[base + k].directions);
        if dot(octahedral_decode(directions.xy), face) < 0.9 { continue; }
        return base + k;
    }
    return NO_RECORD;
}

fn record_face(record: u32) -> vec3f {
    return octahedral_decode(unpack4x8unorm(output.paths[record].directions).xy);
}

// Variance of the sun-disk blur of a record, in square metres.
fn sun_variance(tag: u32) -> f32 {
    let sigma = 0.5 * unpack2x16float(tag).y;
    return sigma * sigma + SMALLEST_SIGMA * SMALLEST_SIGMA;
}

// The covariance (xx, xy, yy) with the eigenvectors of `grid` and, along each,
// the larger of the grid variance and `variance`.
fn at_least(grid: vec3f, variance: f32) -> vec3f {
    let half_trace = 0.5 * (grid.x + grid.z);
    let gap = sqrt(max(0.0, 0.25 * (grid.x - grid.z) * (grid.x - grid.z) + grid.y * grid.y));
    let large = half_trace + gap;
    let small = half_trace - gap;
    if gap <= 1e-6 * half_trace { return vec3f(1.0, 0.0, 1.0) * max(large, variance); }
    // Projector onto the eigenvector of the larger eigenvalue.
    let major = (grid - vec3f(small, 0.0, small)) / (large - small);
    let minor = vec3f(1.0, 0.0, 1.0) - major;
    return major * max(large, variance) + minor * max(small, variance);
}

struct Neighbour {
    offset: vec3f,
    found: bool,
}

fn neighbour(cell: vec2i, tag: u32, position: vec3f, face: vec3f) -> Neighbour {
    let record = matching_record(cell, tag, face);
    if record == NO_RECORD { return Neighbour(vec3f(0.0), false); }
    return Neighbour(output.paths[record].position - position, true);
}

// The shorter of the two one-sided differences along one grid axis. A path
// beside a silhouette or a crease keeps the difference to its other side.
fn axis_difference(a: Neighbour, b: Neighbour) -> Neighbour {
    if a.found && (!b.found || dot(a.offset, a.offset) <= dot(b.offset, b.offset)) { return a; }
    return b;
}

// Stores in `footprints` the grid covariance (xx, xy, yy) of every record in
// the tangent basis of its surface: its axes follow the offsets to the
// neighbouring launched paths that took the same surfaces and branches. Stores
// in `density` the largest merge level the record allows.
@compute @workgroup_size(8, 8)
fn shape_footprints(@builtin(global_invocation_id) id: vec3u) {
    let count = sky_light.directional_light_count;
    if count == 0u { return; }
    let sun = directional_lights[id.y % count];
    let index = id.x + PHOTON_SIDE * id.y;
    let step = launch(id.xy, count).step;
    let cell = vec2i(id.xy);
    let rows = i32(count);
    for (var k = 0u; k < PATHS_PER_PHOTON; k++) {
        let record = index * PATHS_PER_PHOTON + k;
        let tag = output.tags[record];
        if tag == 0u { continue; }
        let position = output.paths[record].position;
        let face = record_face(record);
        let along_x = axis_difference(
            neighbour(cell + vec2i(1, 0), tag, position, face), neighbour(cell - vec2i(1, 0), tag, position, face));
        let along_y = axis_difference(
            neighbour(cell + vec2i(0, rows), tag, position, face), neighbour(cell - vec2i(0, rows), tag, position, face));
        let basis = orthonormalize(face);
        var a = vec2f(dot(along_x.offset, basis[0]), dot(along_x.offset, basis[1]));
        var b = vec2f(dot(along_y.offset, basis[0]), dot(along_y.offset, basis[1]));
        var merge = 0.0;
        if !along_x.found && !along_y.found {
            // An isolated path: twice the launch spacing in both directions.
            let spacing = 2.0 * max(step.x, step.y);
            a = vec2f(spacing, 0.0);
            b = vec2f(0.0, spacing);
        } else {
            if !along_x.found {
                a = vec2f(-b.y, b.x);
            } else if !along_y.found {
                b = vec2f(-a.y, a.x);
            }
            let sun_sigma = sqrt(sun_variance(tag));
            let spacing = sqrt(max(dot(a, a), dot(b, b)));
            if sun_sigma > MERGE_RATIO * spacing {
                merge = floor(log2(sun_sigma / (MERGE_RATIO * spacing)));
            }
            let cell_area = abs(a.x * b.y - a.y * b.x);
            let incident = dot(sun.luminance, vec3f(1.0)) * sun.inverse_pdf * cell_area;
            let relative = dot(output.paths[record].power, vec3f(1.0)) / incident;
            if incident > 0.0 && relative < 0.25 * DIM_IRRADIANCE {
                merge = max(merge, floor(0.5 * log2(DIM_IRRADIANCE / relative)));
            }
        }
        let g = GRID_SIGMA * GRID_SIGMA;
        output.footprints[record] = vec4f(g * (a.x * a.x + b.x * b.x), g * (a.x * a.y + b.x * b.y), g * (a.y * a.y + b.y * b.y), 0.0);
        output.paths[record].density = min(merge, f32(MERGE_LEVELS));
    }
}

// The first path of a 2^l x 2^l block merges the block's records into its own
// when every record there with the same surfaces and branches allows level l
// and such records fill at least half of the block. Stores the largest such l
// in the w component of the first path's footprint.
@compute @workgroup_size(8, 8)
fn plan_merges(@builtin(global_invocation_id) id: vec3u) {
    let count = sky_light.directional_light_count;
    if count == 0u { return; }
    let index = id.x + PHOTON_SIDE * id.y;
    let light = id.y % count;
    let row = id.y / count;
    for (var k = 0u; k < PATHS_PER_PHOTON; k++) {
        let record = index * PATHS_PER_PHOTON + k;
        let tag = output.tags[record];
        if tag == 0u { continue; }
        let face = record_face(record);
        var decided = 0u;
        for (var l = u32(output.paths[record].density); l >= 1u; l--) {
            let side = 1u << l;
            if (id.x & (side - 1u)) != 0u || (row & (side - 1u)) != 0u { continue; }
            var members = 0u;
            var allowed = true;
            for (var y = 0u; y < side && allowed; y++) {
                for (var x = 0u; x < side; x++) {
                    let member = matching_record(vec2i(vec2u(id.x + x, (row + y) * count + light)), tag, face);
                    if member == NO_RECORD { continue; }
                    if output.paths[member].density < f32(l) { allowed = false; break; }
                    members += 1u;
                }
            }
            if allowed && 2u * members >= side * side {
                decided = l;
                break;
            }
        }
        output.footprints[record].w = f32(decided);
    }
}

// Each record belongs to the largest merged block whose first path holds a
// record with the same surfaces and branches. That first record carries the
// block: its power is the block's power at the block's power-weighted mean
// position. Its footprint is the coarser grid's, or the spread of the
// block's own footprints if that is larger. Every stored record is counted in
// the bucket of its hash level and cell.
@compute @workgroup_size(8, 8)
fn store_photons(@builtin(global_invocation_id) id: vec3u) {
    let count = sky_light.directional_light_count;
    if count == 0u { return; }
    let index = id.x + PHOTON_SIDE * id.y;
    let light = id.y % count;
    let row = id.y / count;
    for (var k = 0u; k < PATHS_PER_PHOTON; k++) {
        let record = index * PATHS_PER_PHOTON + k;
        let tag = output.tags[record];
        if tag == 0u { continue; }
        let face = record_face(record);
        var level = 0u;
        for (var l = MERGE_LEVELS; l >= 1u; l--) {
            let mask = ~((1u << l) - 1u);
            let corner = vec2u(id.x & mask, (row & mask) * count + light);
            let anchor = matching_record(vec2i(corner), tag, face);
            if anchor != NO_RECORD && output.footprints[anchor].w >= f32(l) {
                level = select(0xffffffffu, l, anchor == record);
                break;
            }
        }
        // Another record carries this one.
        if level == 0xffffffffu {
            output.paths[record].level_and_bucket = NO_RECORD;
            continue;
        }
        var position = output.paths[record].position;
        var covariance = at_least(output.footprints[record].xyz, sun_variance(tag));
        if level != 0u {
            let basis = orthonormalize(face);
            var power = vec3f(0.0);
            var weight = 0.0;
            var centre = vec3f(0.0);
            var mean = vec2f(0.0);
            var second = vec3f(0.0);
            var grid = vec3f(0.0);
            var sun = 0.0;
            let side = 1u << level;
            for (var y = 0u; y < side; y++) {
                for (var x = 0u; x < side; x++) {
                    let member = matching_record(vec2i(vec2u(id.x + x, (row + y) * count + light)), tag, face);
                    if member == NO_RECORD { continue; }
                    let p = output.paths[member].power;
                    let w = p.x + p.y + p.z;
                    let delta = output.paths[member].position - position;
                    let o = vec2f(dot(delta, basis[0]), dot(delta, basis[1]));
                    let member_grid = output.footprints[member].xyz;
                    let member_sun = sun_variance(output.tags[member]);
                    power += p;
                    weight += w;
                    centre += w * delta;
                    mean += w * o;
                    second += w * (vec3f(o.x * o.x, o.x * o.y, o.y * o.y) + at_least(member_grid, member_sun));
                    grid += w * member_grid;
                    sun += w * member_sun;
                }
            }
            if !(weight > 0.0) {
                output.paths[record].level_and_bucket = NO_RECORD;
                continue;
            }
            mean /= weight;
            let spread = second / weight - vec3f(mean.x * mean.x, mean.x * mean.y, mean.y * mean.y);
            let coarse = at_least(f32(side * side) * grid / weight, sun / weight);
            covariance = coarse;
            if spread.x * spread.z - spread.y * spread.y > coarse.x * coarse.z - coarse.y * coarse.y { covariance = spread; }
            // The mean of the member positions: on a flat surface it stays on the
            // surface. A step along the tangent axes of the 8-bit face normal can
            // leave it by up to 1% of the step.
            position += centre / weight;
            output.paths[record].position = position;
            output.paths[record].power = power;
        }
        let xx = covariance.x;
        let xy = covariance.y;
        let yy = covariance.z;
        let determinant = xx * yy - xy * xy;
        let half_trace = 0.5 * (xx + yy);
        let largest = half_trace + sqrt(max(0.0, half_trace * half_trace - determinant));
        let support = sqrt(CUTOFF_SQUARED * largest);
        let hash_level = u32(clamp(ceil(log2(support / BASE_SUPPORT)), 0.0, f32(LEVELS - 1u)));
        let cell_index = vec3i(floor(level_cell(position, hash_level)));
        let slot = bucket(cell_index, hash_level);
        atomicAdd(&output.counts[slot], 1u);
        output.paths[record].level_and_bucket = slot | (hash_level << 24u);
        output.paths[record].inverse_covariance = vec3f(yy, -xy, xx) / determinant;
        output.paths[record].density = 1.0 / (6.2831853 * sqrt(determinant) * CUTOFF_MASS);
        atomicOr(&output.support_mask, 1u << hash_level);
    }
}

var<workgroup> partial_sums: array<u32, 256>;

// Sets each bucket's end to the number of records in the buckets before it.
// `sort_photons` then advances it past the bucket's own records.
@compute @workgroup_size(256)
fn place_buckets(@builtin(local_invocation_index) thread: u32) {
    let per_thread = BUCKETS / 256u;
    let first = thread * per_thread;
    var total = 0u;
    for (var i = 0u; i < per_thread; i++) { total += atomicLoad(&output.counts[first + i]); }
    partial_sums[thread] = total;
    workgroupBarrier();
    for (var offset = 1u; offset < 256u; offset *= 2u) {
        var sum = partial_sums[thread];
        if thread >= offset { sum += partial_sums[thread - offset]; }
        workgroupBarrier();
        partial_sums[thread] = sum;
        workgroupBarrier();
    }
    var start = partial_sums[thread] - total;
    for (var i = 0u; i < per_thread; i++) {
        atomicStore(&output.ends[first + i], start);
        start += atomicLoad(&output.counts[first + i]);
    }
}

// Copies every stored record into its bucket's range.
@compute @workgroup_size(8, 8)
fn sort_photons(@builtin(global_invocation_id) id: vec3u) {
    let index = id.x + PHOTON_SIDE * id.y;
    for (var k = 0u; k < PATHS_PER_PHOTON; k++) {
        let record = index * PATHS_PER_PHOTON + k;
        if output.tags[record] == 0u { continue; }
        let placement = output.paths[record].level_and_bucket;
        if placement == NO_RECORD { continue; }
        let slot = atomicAdd(&output.ends[placement & 0xffffu], 1u);
        output.photons[slot] = output.paths[record];
    }
}
