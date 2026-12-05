import bevy_pbr::render::utils::{rand_f, rand_vec2f, rand_range_u};
import bevy_render::maths::orthonormalize;
import bevy_render::utils::octahedral_encode;
import bevy_solarik::realtime::caustics::{PHOTON_SIDE, BUCKETS, Photon, bucket, grid_position, kernel_radius, level_radius, width_level};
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
    heads: array<atomic<u32>, BUCKETS>,
    photons: array<Photon>,
}
@group(1) @binding(0) var<storage, read_write> output: WritableMap;

fn first_boundary(origin: vec3f, direction: vec3f, limit: f32) -> SceneHit {
    return scene_hit_from_triangle(trace_triangle_ray_impl(origin, direction, 0.0, limit, RAY_FLAG_FORCE_OPAQUE, 0x7eu, vec2f(0.0)));
}

fn deposit(index: u32, position: vec3f, face: vec3f, outgoing: vec3f, power: vec3f, spread: f32) {
    let radius = kernel_radius();
    let width = u32(round(clamp(spread / radius, 0.0, 2.0) * 127.5));
    let level = width_level(width);
    let bit = 1u << level;
    if (atomicLoad(&output.support_mask) & bit) == 0u { atomicOr(&output.support_mask, bit); }
    let cell = vec3i(floor(grid_position(position, level_radius(radius, level))));
    let next = atomicExchange(&output.heads[bucket(cell, level)], index + 1u);
    let directions = pack4x8unorm(vec4f(octahedral_encode(face), octahedral_encode(outgoing)));
    output.photons[index] = Photon(position, next | (width << 24u), power, directions);
}

@compute @workgroup_size(8, 8)
fn emit_photons(@builtin(global_invocation_id) id: vec3u) {
    let index = id.x + PHOTON_SIDE * id.y;
    var rng = index * 747796405u + 2891336453u;
    let count = sky_light.directional_light_count;
    if count == 0u { return; }
    let sun = directional_lights[rand_range_u(count, &rng)];
    let angle = rand_vec2f(&rng);
    let cosine = mix(sun.cos_theta_max, 1.0, angle.x);
    let sine = sqrt(max(0.0, (1.0 - cosine) * (1.0 + cosine)));
    let phi = 6.2831853 * angle.y;
    let to_sun = orthonormalize(sun.direction_to_light) * vec3f(sine*cos(phi), sine*sin(phi), cosine);

    let frame = orthonormalize(to_sun);
    let half_size = (sky_light.solid_max.xyz - sky_light.solid_min.xyz) * 0.5;
    let extent = vec3f(dot(abs(frame[0]), half_size), dot(abs(frame[1]), half_size), dot(abs(to_sun), half_size));
    let uv = (vec2f(id.xy) + rand_vec2f(&rng)) / f32(PHOTON_SIDE);
    let center = sky_light.solid_min.xyz + half_size;
    var origin = center + frame * vec3f((2.0 * uv - 1.0) * extent.xy, extent.z + kernel_radius());
    var direction = -to_sun;
    var hit = first_boundary(origin, direction, 2.0 * (extent.z + kernel_radius()));
    if !scene_hit_is_triangle(hit) { return; }
    let entry = origin + direction * hit.t;
    let entry_normal = outward_normal(hit.triangle.slot, hit.triangle.primitive);
    let upstream = boundary_offset(entry, entry_normal, to_sun);
    let visibility = trace_shadow_transmission(upstream, to_sun, ray_max_distance());
    let area_per_packet = 4.0 * extent.x * extent.y / f32(PHOTON_SIDE * PHOTON_SIDE);
    var power = sun.luminance * (sun.inverse_pdf * f32(count) * area_per_packet)
        * visibility.rgb * directional_light_transmittance(entry, to_sun);
    if !any(power > vec3f(0.0)) { return; }
    var medium = AIR;
    var transmitted = false;
    var last_boundary = entry;
    // Use part of the finite source's free-flight footprint as the density bandwidth.
    let angular_spread = 0.5 * sqrt(max(0.0, 1.0 - sun.cos_theta_max * sun.cos_theta_max));
    for (var bounce = 0u; bounce < 24u; bounce++) {
        let position = origin + direction * hit.t;
        if bounce != 0u { power *= medium_transmission(medium, hit.t) * fog_transmission(origin, direction, hit.t); }
        let material = scene_hit_material(hit);
        if (material.flags & MATERIAL_FLAG_SOLID_DIELECTRIC) != 0u {
            last_boundary = position;
            let boundary = solid_boundary(hit, position, direction, medium);
            // Fresnel branch probabilities partition power. The radiance-mode
            // eta-squared factor used by eye paths does not apply to photon flux.
            if boundary.optics.fresnel == 1.0 || rand_f(&rng) < boundary.optics.fresnel {
                direction = reflect(direction, boundary.normal);
            } else {
                direction = boundary.optics.transmitted;
                medium = boundary.destination;
                transmitted = true;
                if !hit.triangle.front_face {
                    // Test the far side over the same numerical interval skipped by
                    // the boundary offset. A solid resting directly on a receiver
                    // must deliver power to its top face on this crossing.
                    let span = 4.0 * length(boundary_offset(position, boundary.normal, direction) - position);
                    let probe = position - direction * span;
                    let contact = trace_shadow_ray(probe, direction, 0.0, 2.0 * span, RAY_FLAG_NONE, false);
                    if scene_hit_is_triangle(contact) && contact.triangle.front_face
                        && (scene_hit_material(contact).flags & (MATERIAL_FLAG_ALPHA_BLEND | MATERIAL_FLAG_DIFFUSE_BLEND)) == 0u {
                        let face = outward_normal(contact.triangle.slot, contact.triangle.primitive);
                        deposit(index, probe + direction * contact.t, face, -direction, power, 0.0);
                        return;
                    }
                }
            }
            origin = boundary_offset(position, boundary.normal, direction);
        } else {
            let outward = outward_normal(hit.triangle.slot, hit.triangle.primitive);
            let face = faceForward(outward, direction, outward);
            if (material.flags & (MATERIAL_FLAG_ALPHA_BLEND | MATERIAL_FLAG_DIFFUSE_BLEND)) == 0u {
                if transmitted {
                    deposit(index, position, face, -direction, power, distance(position, last_boundary) * angular_spread);
                }
                return;
            }
            let surface = resolve_ray_hit_full(hit);
            let alpha = clamp(scene_hit_alpha(hit, surface), 0.0, 1.0);
            if (material.flags & MATERIAL_FLAG_ALPHA_BLEND) != 0u {
                power *= thin_glass_weights(-direction, face, surface.material.base_color, alpha, surface.material.reflectance).rgb;
            } else { power *= 1.0 - alpha; }
            origin = boundary_offset(position, face, direction);
        }
        if !any(power > vec3f(0.0)) { return; }
        hit = trace_shadow_ray(origin, direction, 0.0, ray_max_distance(), RAY_FLAG_NONE, true);
        if !scene_hit_is_triangle(hit) { return; }
        if any(medium != AIR) && (scene_hit_material(hit).flags & MATERIAL_FLAG_SOLID_DIELECTRIC) == 0u {
            // TLAS traversal may return either triangle at a shared boundary.
            // Apply the refractive interface first if the opaque surface is coincident.
            let point = origin + direction * hit.t;
            let tolerance = 0.000004 * max(1.0, max(abs(point.x), max(abs(point.y), abs(point.z))));
            let boundary = first_boundary(origin, direction, hit.t + tolerance);
            if scene_hit_is_triangle(boundary) && !boundary.triangle.front_face && abs(boundary.t - hit.t) <= tolerance {
                hit = boundary;
            }
        }
    }
}
