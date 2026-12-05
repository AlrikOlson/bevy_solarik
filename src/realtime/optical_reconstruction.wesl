import bevy_solarik::realtime::camera_visibility::{camera_ray, camera_hits, camera_medium, hides_raster, face_signature};
import bevy_solarik::scene::dielectric::medium_transmission;
import bevy_solarik::scene::solid_boundary::medium_at;
import bevy_solarik::realtime::gbuffer_utils::{pixel_angle, lighting_sample_count};
import bevy_solarik::realtime::optical_denoise::{CameraTerminals, OpticalTerminal, OpticalReceiver, share_terminals, filtered_receiver, receiver_weight};
import bevy_solarik::realtime::optical_lighting::{shade_optical_endpoint, shade_shared_endpoint, select_proposal_tile};
import bevy_solarik::realtime::surface_path::focused_receiver_light;
import bevy_solarik::realtime::primary_glass::{measure_camera_ray, publish_camera_pixel};
import bevy_solarik::realtime::realtime_bindings::{view, view_output, attachment_pixel, constants};
import bevy_solarik::scene::scene_hit::scene_triangle;
import bevy_solarik::scene::raytracing_scene_bindings::resolve_ray_hit_filtered;

// Each camera reuses this band after composition. Paths contain two triangle
// endpoints, each with its own direction, throughput and reconstruction guide.
@group(2) @binding(0) var path_output: texture_storage_2d_array<rgba32uint, write>;
@group(2) @binding(1) var paths: texture_2d_array<u32>;
@group(2) @binding(2) var radiance_output: texture_storage_2d_array<rgba32float, write>;
@group(2) @binding(3) var radiance: texture_2d_array<f32>;
@group(2) @binding(4) var topology_output: texture_storage_2d_array<rgba32uint, write>;
@group(2) @binding(5) var topology: texture_2d_array<u32>;
@group(2) @binding(6) var raw_output: texture_storage_2d_array<rgba32float, write>;
@group(2) @binding(7) var raw_samples: texture_2d_array<f32>;
@group(2) @binding(8) var fine_output: texture_storage_2d<r32uint, write>;
@group(2) @binding(9) var fine_faces: texture_2d<u32>;
const LAYERS_PER_PATH: u32 = 7u;
const INTERPOLATED_PATH: u32 = 0xffffffffu;

// Only untextured, full-coverage triangles admit interpolation between
// measured transport paths. Native first-hit coverage remains authoritative.
fn geometry_width() -> u32 {
    return constants.geometry_width;
}

fn phase_for(width: u32) -> vec2u {
    let lighting = stride();
    return (vec2u(constants.render_frame, constants.render_frame / lighting) % lighting) % width;
}

fn origin() -> vec2u { return vec2u(0u, constants.band_y); }
fn size() -> vec2u { return vec2u(view.main_pass_viewport.zw); }
fn stride() -> u32 { return constants.shading_width; }

fn tagged_vector(value: vec3f, tag: u32) -> vec4u {
    var packed = bitcast<vec4u>(vec4f(value, 0.0));
    packed.w = tag;
    return packed;
}

fn write_path(local: vec2u, branch: u32, endpoint: OpticalTerminal) {
    let i = branch * LAYERS_PER_PATH;
    let r = endpoint.receiver;
    textureStore(path_output, local, i + 2u, tagged_vector(endpoint.throughput, endpoint.triangle.x));
    if endpoint.triangle.x == 0u { return; }
    textureStore(path_output, local, i, tagged_vector(r.position, r.chain));
    textureStore(path_output, local, i + 1u, tagged_vector(r.normal, r.material));
    textureStore(path_output, local, i + 3u, vec4u(endpoint.triangle.yzw, endpoint.seed));
    textureStore(path_output, local, i + 4u, bitcast<vec4u>(endpoint.medium));
    textureStore(path_output, local, i + 5u, bitcast<vec4u>(vec4f(r.outgoing, r.slope)));
    textureStore(path_output, local, i + 6u, vec4u(bitcast<u32>(r.pixel_span), bitcast<vec2u>(endpoint.cone), u32(endpoint.front_face)));
}

struct TransportGuide {
    surfaces: vec4u,
    beam: vec4f,
    normal: vec3f,
    position: vec3f,
    pixel_span: f32,
}

fn trace_native(pixel: vec2u, local: vec2u) -> TransportGuide {
    var endpoints: CameraTerminals;
    let base = measure_camera_ray(pixel, true, &endpoints);
    write_path(local, 0u, endpoints.transmitted);
    write_path(local, 1u, endpoints.reflected);
    publish_camera_pixel(pixel, base.rgb, base.a);
    let first = textureLoad(camera_hits, pixel, 0);
    let t = endpoints.transmitted;
    let r = t.receiver;
    let key = vec4u(face_signature(first), first.z, t.topology, u32(base.a > 0.0 && t.continuous));
    return TransportGuide(key, vec4f(r.outgoing, r.slope), r.normal, r.position, r.pixel_span);
}

@compute @workgroup_size(8, 8)
fn record_paths(@builtin(global_invocation_id) id: vec3u) {
    let width = geometry_width();
    let local = id.xy * width + phase_for(width);
    let pixel = origin() + local;
    if any(pixel >= size()) { return; }
    let guide = trace_native(pixel, local);
    if width > 1u {
        textureStore(topology_output, id.xy, 0, guide.surfaces);
        textureStore(topology_output, id.xy, 1, bitcast<vec4u>(guide.beam));
        textureStore(topology_output, id.xy, 2, bitcast<vec4u>(vec4f(guide.normal, guide.pixel_span)));
        if guide.pixel_span > 0.0 {
            textureStore(topology_output, id.xy, 3, bitcast<vec4u>(vec4f(guide.position, 0.0)));
        }
    }
}

fn enclosing_samples(local: vec2u, width: u32) -> vec2u {
    let phase = phase_for(width);
    return (local - phase) / width * width + phase;
}

fn compatible_beams(a: vec2u, b: vec2u) -> bool {
    let beam = bitcast<vec4f>(textureLoad(topology, a, 1, 0));
    let other = bitcast<vec4f>(textureLoad(topology, b, 1, 0));
    let plane = bitcast<vec4f>(textureLoad(topology, a, 2, 0));
    let end_plane = bitcast<vec4f>(textureLoad(topology, b, 2, 0));
    let spread = length(beam.xyz - other.xyz) + 2.0 * length(plane.xyz - end_plane.xyz);
    if spread > 0.35 * min(beam.w, other.w) { return false; }
    if plane.w == 0.0 || end_plane.w == 0.0 { return plane.w == end_plane.w; }
    let delta = bitcast<vec3f>(textureLoad(topology, a, 3, 0).xyz)
        - bitcast<vec3f>(textureLoad(topology, b, 3, 0).xyz);
    let span = min(plane.w, end_plane.w);
    let incidence = max(0.1, abs(dot(plane.xyz, beam.xyz)));
    return abs(dot(delta, plane.xyz)) <= span
        && length(delta) * incidence <= (2.0 + 4.0 * f32(geometry_width())) * span;
}

fn corner_weight(index: u32, f: vec2f) -> f32 {
    let d = select(1.0 - f, f, vec2u(index & 1u,index >> 1u) != vec2u(0u));
    return d.x * d.y;
}

// A native first hit selects its own optical face even at a silhouette.
// Corners on that face must agree on all later transport and the terminal lobe.
fn interpolation_mask(pixel: vec2u, local: vec2u, first: vec4u) -> u32 {
    let w = geometry_width();
    if any(local < phase_for(w)) { return 0u; }
    let start = enclosing_samples(local, w);
    if any(start + w >= textureDimensions(path_output)) || any(origin() + start + w >= size()) { return 0u; }
    let cell = start / w;
    let xy = vec2f(local - start) / f32(w);
    var first_corner = cell;
    var path = vec2u(0u);
    var mask = 0u;
    var weight = 0.0;
    for (var i = 0u; i < 4u; i++) {
        let coefficient = corner_weight(i, xy);
        if coefficient == 0.0 { continue; }
        let q = cell + vec2u(i & 1u, i >> 1u);
        let sample = textureLoad(topology, q, 0, 0);
        if sample.x != face_signature(first) { continue; }
        if (sample.w & 1u) == 0u { return 0u; }
        if mask == 0u {
            first_corner = q;
            path = sample.zw;
        } else {
            // The finest two-pixel lattice resolves secondary visibility with a
            // tent footprint. Its native primary coverage and sharp paths remain exact.
            if sample.z == path.x {
                if !compatible_beams(first_corner, q) { return 0u; }
            } else if w > 2u { return 0u; }
        }
        mask |= 1u << i;
        weight += coefficient;
    }
    // The native first interface includes its plane offset. At a silhouette
    // keep only contributions from that same plane, including a near lone corner.
    if weight < 0.5 { return 0u; }
    return mask;
}

// Compact irregular rays within a tile. The ray-query lanes then work on
// different real intersections together, without a device-wide queue or readback.
var<workgroup> job_count: atomic<u32>;
var<workgroup> jobs: array<u32, 512>;

fn tile_pixel(group: vec2u, lane: u32) -> vec2u {
    return group * 16u + vec2u(lane & 15u, lane >> 4u);
}

fn clear_endpoints(local: vec2u, tag: u32) {
    textureStore(path_output, local, 2u, vec4u(0u, 0u, 0u, tag));
    textureStore(path_output, local, LAYERS_PER_PATH + 2u, vec4u(0u));
}

// Native visibility has already proved that raster owns this segment.
fn transmit_raster(pixel: vec2u, hit: vec4u) {
    var medium = bitcast<vec4f>(textureLoad(camera_medium, vec2u(0u), 0));
    if view.clip_from_view[3][3] == 0.0 && all(medium.xyz == vec3f(0.0)) { return; }
    let ray = camera_ray(pixel);
    if view.clip_from_view[3][3] != 0.0 { medium = medium_at(ray.origin); }
    if all(medium.xyz == vec3f(0.0)) { return; }
    let metres = select(ray.limit, bitcast<f32>(hit.z), hit.x != 0u);
    let q = attachment_pixel(pixel);
    let color = textureLoad(view_output, q);
    textureStore(view_output, q, vec4f(medium_transmission(medium, metres) * color.rgb, color.a));
}

fn write_interpolation(local: vec2u, mask: u32, width: u32) {
    textureStore(path_output, local, 2u, vec4u(mask, width, 0u, INTERPOLATED_PATH));
    textureStore(path_output, local, LAYERS_PER_PATH + 2u, vec4u(0u));
}

// On a four-pixel lattice, trace a two-pixel intermediate sample only where
// the measured four-pixel paths disagree. Every intermediate sample retains
// the native first interface and whether its secondary response can be filtered.
@compute @workgroup_size(16, 16)
fn subdivide_paths(@builtin(global_invocation_id) id: vec3u,
    @builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    if lane == 0u { atomicStore(&job_count, 0u); }
    workgroupBarrier();
    let w = geometry_width();
    let local = id.xy * 2u + phase_for(2u);
    let pixel = origin() + local;
    if all(pixel < size()) {
        let first = textureLoad(camera_hits, pixel, 0);
        var valid = false;
        var queued = false;
        if all(local % w == phase_for(w)) {
            valid = (textureLoad(topology, local / w, 0, 0).w & 1u) != 0u;
        } else if !hides_raster(first) {
            clear_endpoints(local, 0u);
            transmit_raster(pixel, first);
        } else {
            var mask = 0u;
            if any(cell_anchor(pixel / stride() * stride()) != pixel) {
                mask = interpolation_mask(pixel, local, first);
            }
            if mask != 0u {
                write_interpolation(local, mask, w);
                valid = true;
            } else {
                jobs[atomicAdd(&job_count, 1u)] = lane;
                queued = true;
            }
        }
        if !queued { textureStore(fine_output, id.xy, vec4u((face_signature(first) << 2u) | u32(valid))); }
    }
    workgroupBarrier();
    if lane < atomicLoad(&job_count) {
        let cell = tile_pixel(group.xy, jobs[lane]);
        let sample = cell * 2u + phase_for(2u);
        let guide = trace_native(origin() + sample, sample);
        textureStore(fine_output, cell, vec4u((guide.surfaces.x << 2u) | (guide.surfaces.w & 1u)));
    }
}

fn fine_mask(local: vec2u, first: vec4u) -> u32 {
    if any(local < phase_for(2u)) { return 0u; }
    let start = enclosing_samples(local, 2u);
    if any(start + 2u >= textureDimensions(path_output)) || any(origin() + start + 2u >= size()) { return 0u; }
    let xy = vec2f(local - start) * 0.5;
    var mask = 0u;
    var total = 0.0;
    for (var i = 0u; i < 4u; i++) {
        let weight = corner_weight(i, xy);
        if weight == 0.0 { continue; }
        let tag = textureLoad(fine_faces, start / 2u + vec2u(i & 1u, i >> 1u), 0).x;
        if (tag >> 2u) != face_signature(first) { continue; }
        if (tag & 1u) == 0u { return 0u; }
        mask |= 1u << i;
        total += weight;
    }
    if total < 0.5 { return 0u; }
    return mask;
}

@compute @workgroup_size(16, 16)
fn refine_paths(@builtin(global_invocation_id) id: vec3u,
    @builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    if lane == 0u { atomicStore(&job_count, 0u); }
    workgroupBarrier();
    let pixel = origin() + id.xy;
    if all(pixel < size()) && any(id.xy % 2u != phase_for(2u)) {
        let first = textureLoad(camera_hits, pixel, 0);
        if !hides_raster(first) {
            clear_endpoints(id.xy, 0u);
            transmit_raster(pixel, first);
        } else {
            var mask = 0u;
            if any(cell_anchor(pixel / stride() * stride()) != pixel) {
                if geometry_width() > 2u { mask = fine_mask(id.xy, first); }
                else { mask = interpolation_mask(pixel, id.xy, first); }
            }
            if mask != 0u { write_interpolation(id.xy, mask, 2u); }
            else { jobs[atomicAdd(&job_count, 1u)] = lane; }
        }
    }
    workgroupBarrier();
    if lane < atomicLoad(&job_count) {
        let local = tile_pixel(group.xy, jobs[lane]);
        _ = trace_native(origin() + local, local);
    }
}

fn load_guide(local: vec2u, layer: u32) -> OpticalReceiver {
    let point = textureLoad(paths, local, layer, 0);
    let normal = textureLoad(paths, local, layer + 1u, 0);
    let direction = bitcast<vec4f>(textureLoad(paths, local, layer + 5u, 0));
    let span = bitcast<f32>(textureLoad(paths, local, layer + 6u, 0).x);
    return OpticalReceiver(bitcast<vec3f>(point.xyz), point.w, bitcast<vec3f>(normal.xyz), normal.w,
        direction.xyz, direction.w, vec3f(0.0), span);
}

fn measure(local: vec2u, layer: u32, slot: u32, guide: OpticalReceiver, count: u32) -> vec3f {
    let triangle = textureLoad(paths, local, layer + 3u, 0);
    let medium = bitcast<vec4f>(textureLoad(paths, local, layer + 4u, 0));
    let footprint = textureLoad(paths, local, layer + 6u, 0);
    let ray = scene_triangle(0.0, slot - 1u, triangle.x, bitcast<vec2f>(triangle.yz), footprint.w != 0u);
    let surface = resolve_ray_hit_filtered(ray, -guide.outgoing, bitcast<vec2f>(footprint.yz));
    var rng = triangle.w;
    let focused = focused_receiver_light(surface, guide.outgoing);
    if count > 1u && stride() > 1u {
        return focused + shade_shared_endpoint(surface, guide.outgoing, medium, count, &rng);
    }
    var sum = vec3f(0.0);
    for (var i = 0u; i < count; i++) {
        sum += shade_optical_endpoint(surface, guide.outgoing, medium, &rng);
    }
    return focused + sum / f32(count);
}

// The rotating anchor is chosen before any radiance is observed and remains
// inside its cell even at a clipped edge of the viewport.
fn cell_anchor(cell: vec2u) -> vec2u {
    let width = stride();
    let phase = vec2u(constants.render_frame, constants.render_frame / width) % width;
    return cell + min(phase, size() - min(cell, size() - 1u) - 1u);
}

fn shade_anchor(local: vec2u, branch: u32, count: u32) -> OpticalReceiver {
    let layer = branch * LAYERS_PER_PATH;
    let slot = textureLoad(paths, local, layer + 2u, 0).w;
    if slot == 0u || slot == INTERPOLATED_PATH { return OpticalReceiver(); }
    var guide = load_guide(local, layer);
    guide.radiance = measure(local, layer, slot, guide, count);
    return guide;
}

@compute @workgroup_size(8, 8)
fn shade_cells(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
    let width = stride();
    let angle = pixel_angle(view.clip_from_view, view.main_pass_viewport.w);
    let step = select(1u, 2u, width == 1u && angle > 0.0024);
    let index = id.xy + origin() / width;
    let group = index / 8u;
    select_proposal_tile(group);
    let cell = ((group / step) * (8u * step) + (index % 8u) * step + group % step) * width;
    let pixel = cell_anchor(cell);
    let local = pixel - origin();
    var terminals: CameraTerminals;
    let valid = all(pixel < size());
    if valid {
        // A shared observation represents the angular area of its whole cell.
        // Pool light proposals before the visibility ray for a shared receiver.
        let count = max(lighting_sample_count(angle * f32(width)), select(1u, 2u, width > 1u));
        terminals.transmitted.receiver = shade_anchor(local, 0u, count);
        terminals.reflected.receiver = shade_anchor(local, 1u, count);
    }
    if width > 1u {
        if valid {
            textureStore(raw_output, id.xy, 0, vec4f(terminals.transmitted.receiver.radiance, 1.0));
            textureStore(raw_output, id.xy, 1, vec4f(terminals.reflected.receiver.radiance, 1.0));
        }
        return;
    }
    share_terminals(lane, terminals);
    workgroupBarrier();
    if !valid { return; }
    let t = filtered_receiver(lane, terminals.transmitted.receiver, false, f32(width * step));
    let r = filtered_receiver(lane, terminals.reflected.receiver, true, f32(width * step));
    textureStore(radiance_output, local, 0, vec4f(t.radiance, 1.0));
    textureStore(radiance_output, local, 1, vec4f(r.radiance, 1.0));
}

// Each axis uses the measured receiver at the middle of the filter. A
// twelve-cell halo covers the tails of the spatial kernel across workgroups.
var<workgroup> neighborhood: array<OpticalReceiver, 256>;

fn filter_line(group: vec3u, id: vec2u, lane: u32, vertical: bool) {
    let w = stride();
    let n = min(size() - origin(), textureDimensions(paths));
    let cells = (n + w - 1u) / w;
    let tile = vec2i(group.xy * 8u);
    let branch = group.z;
    let layer = branch * LAYERS_PER_PATH;
    for (var i = lane; i < 256u; i += 64u) {
        let d = vec2i(i32(i & 31u) - 12, i32(i >> 5u));
        let cell = tile + select(d, d.yx, vertical);
        var sample: OpticalReceiver;
        if all(cell >= vec2i(0)) && all(vec2u(cell) < cells) {
            let pixel = cell_anchor(origin() + vec2u(cell) * w) - origin();
            let slot = textureLoad(paths, pixel, layer + 2u, 0).w;
            if slot != 0u && slot != INTERPOLATED_PATH { sample = load_guide(pixel, layer); }
            sample.radiance = textureLoad(raw_samples, cell, branch, 0).rgb;
        }
        neighborhood[i] = sample;
    }
    workgroupBarrier();
    let cell = group.xy * 8u + id;
    if any(cell >= cells) { return; }
    let xy = select(id, id.yx, vertical);
    let index = i32(xy.x + 12u + 32u * xy.y);
    let centre = neighborhood[index];
    var result = centre.radiance;
    if centre.slope > 0.0 {
        var sum = vec3f(0.0);
        var total = 0.0;
        for (var i = -12; i <= 12; i++) {
            let sample = neighborhood[index + i];
            // A broad lobe admits a wider spatial kernel at the same
            // world-space separation and still tests its actual normals.
            let scale = clamp(0.25 * inverseSqrt(centre.slope), 0.5, 1.0);
            let weight = receiver_weight(centre, sample, scale * f32(abs(i)), f32(w) / scale);
            sum += weight * sample.radiance;
            total += weight;
        }
        result = sum / max(total, 1e-8);
    }
    let destination = select(cell, cell_anchor(origin() + cell * w) - origin(), vertical);
    textureStore(radiance_output, destination, branch, vec4f(result, 1.0));
}

@compute @workgroup_size(8, 8)
fn filter_rows(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) id: vec3u,
    @builtin(local_invocation_index) lane: u32) {
    filter_line(group, id.xy, lane, false);
}

@compute @workgroup_size(8, 8)
fn filter_columns(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) id: vec3u,
    @builtin(local_invocation_index) lane: u32) {
    filter_line(group, id.xy, lane, true);
}

// Reuse a real paid receiver only within the footprint of its scattering lobe.
fn compatible_sample(pixel: vec2u, layer: u32, guide: OpticalReceiver) -> vec2u {
    let w = stride();
    let cell = pixel / w;
    let current = cell_anchor(cell * w);
    let dir = select(vec2i(-1), vec2i(1), pixel >= current);
    for (var i = 0u; i < 4u; i++) {
        let candidate_cell = vec2i(cell) + vec2i(vec2u(i & 1u, i >> 1u)) * dir;
        if any(candidate_cell < vec2i(0)) || any(vec2u(candidate_cell)*w >= size()) { continue; }
        let a = cell_anchor(vec2u(candidate_cell) * w);
        if a.y < origin().y { continue; }
        let local = a - origin();
        if local.y >= textureDimensions(paths).y { continue; }
        let slot = textureLoad(paths, local, layer + 2u, 0).w;
        if slot == 0u || slot == INTERPOLATED_PATH { continue; }
        let distance_in_cells = distance(vec2f(a), vec2f(pixel)) / f32(w);
        if receiver_weight(guide, load_guide(local, layer), distance_in_cells, f32(w)) >= 0.65 {
            return local;
        }
    }
    return vec2u(0xffffffffu);
}

@compute @workgroup_size(16, 16)
fn shade_edges(@builtin(global_invocation_id) id: vec3u,
    @builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    if lane == 0u { atomicStore(&job_count, 0u); }
    workgroupBarrier();
    let pixel = origin() + id.xy;
    if all(pixel < size()) && any(cell_anchor(pixel / stride() * stride()) != pixel) {
        for (var branch = 0u; branch < 2u; branch++) {
            let layer = branch * LAYERS_PER_PATH;
            let slot = textureLoad(paths, id.xy, layer + 2u, 0).w;
            if slot == 0u || slot == INTERPOLATED_PATH { continue; }
            let guide = load_guide(id.xy, layer);
            if guide.slope > 0.0 {
                let source = compatible_sample(pixel, layer, guide);
                if source.x != 0xffffffffu {
                    textureStore(radiance_output, id.xy, branch, vec4f(vec2f(source), 0.0, 0.0));
                    continue;
                }
            }
            jobs[atomicAdd(&job_count, 1u)] = lane * 2u + branch;
        }
    }
    workgroupBarrier();
    let count = lighting_sample_count(pixel_angle(view.clip_from_view, view.main_pass_viewport.w));
    let total = atomicLoad(&job_count);
    for (var i = lane; i < total; i += 256u) {
        let job = jobs[i];
        let local = tile_pixel(group.xy, job / 2u);
        let branch = job & 1u;
        let layer = branch * LAYERS_PER_PATH;
        let slot = textureLoad(paths, local, layer + 2u, 0).w;
        select_proposal_tile((origin() + local) / (stride() * 8u));
        let value = measure(local, layer, slot, load_guide(local, layer), count);
        textureStore(radiance_output, local, branch, vec4f(value, 1.0));
    }
}

@compute @workgroup_size(8, 8)
fn compose_paths(@builtin(global_invocation_id) id: vec3u) {
    let pixel = origin() + id.xy;
    if any(pixel >= size()) { return; }
    var scattered = vec3f(0.0);
    for (var branch = 0u; branch < 2u; branch++) {
        let path = textureLoad(paths, id.xy, branch * LAYERS_PER_PATH + 2u, 0);
        if path.w == INTERPOLATED_PATH { return; }
        if path.w == 0u { continue; }
        var signal = textureLoad(radiance, id.xy, branch, 0);
        if signal.w == 0.0 { signal = textureLoad(radiance, vec2u(signal.xy), branch, 0); }
        scattered += bitcast<vec3f>(path.xyz) * signal.rgb;
    }
    if all(scattered == vec3f(0.0)) { return; }
    let attachment = attachment_pixel(pixel);
    let base = textureLoad(view_output, attachment);
    textureStore(view_output, attachment, vec4f(base.rgb + scattered * view.exposure, base.a));
}

@compute @workgroup_size(8, 8)
fn reconstruct_paths(@builtin(global_invocation_id) id: vec3u) {
    let w = geometry_width();
    // Only the intermediate two-pixel lattice can carry a four-pixel stencil.
    let local = select(id.xy, 2u * id.xy + phase_for(2u), w > 2u);
    let pixel = origin() + local;
    if any(pixel >= size()) { return; }
    let header = textureLoad(paths, local, 2, 0);
    if header.w != INTERPOLATED_PATH || header.y != w { return; }
    let start = enclosing_samples(local, w);
    let xy = vec2f(local - start) / f32(w);
    let q = attachment_pixel(origin() + start);
    var sum = vec4f(0.0);
    var total = 0.0;
    for (var i = 0u; i < 4u; i++) {
        if (header.x & (1u << i)) == 0u { continue; }
        let weight = corner_weight(i, xy);
        sum += weight * textureLoad(view_output, q + w * vec2u(i & 1u, i >> 1u));
        total += weight;
    }
    textureStore(view_output, attachment_pixel(pixel), sum / total);
}
