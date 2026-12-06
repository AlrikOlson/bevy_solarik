import bevy_solarik::scene::fog::segment_transmission;
@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::sampling::sample_light_footprint;
@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::raytracing_scene_bindings::trace_glass_ray_filtered;
import bevy_solarik::scene::brdf::has_zero_scattering;
import bevy_solarik::scene::solid_boundary::{medium_at, sample_solid};
import bevy_solarik::scene::raytracing_scene_bindings::MATERIAL_FLAG_SOLID_DIELECTRIC;
import bevy_solarik::filtered_canopy_scene::forest_set_seed;
import bevy_solarik::scene::scene_hit::scene_hit_is_miss;
import bevy_solarik::scene::raytracing_scene_bindings::scene_hit_material;
import bevy_solarik::scene::raytracing_scene_bindings::scene_hit_alpha;
@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::raytracing_scene_bindings::primary_ray_cone;
@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::raytracing_scene_bindings::advance_ray_cone;
@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::raytracing_scene_bindings::scatter_ray_cone;
@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::raytracing_scene_bindings::resolve_ray_hit_filtered;
import bevy_solarik::scene::path_roulette::apply_russian_roulette;
import bevy_pbr::render::utils::rand_f;
import bevy_pbr::render::utils::rand_u;
import bevy_pbr::render::utils::rand_vec2f;
import bevy_render::view::View;
import bevy_solarik::scene::brdf::evaluate_brdf;
import bevy_solarik::scene::brdf::evaluate_and_sample_brdf;
import bevy_solarik::scene::brdf::evaluate_brdf_pdf;
import bevy_solarik::scene::brdf::has_continuous_scattering;
import bevy_solarik::scene::sampling::analytic_light_radiance;
import bevy_solarik::scene::sampling::sample_random_light_transmitted;
import bevy_solarik::scene::sampling::random_emissive_light_solid_angle_pdf;
import bevy_solarik::scene::sampling::power_heuristic;
import bevy_solarik::scene::sky_light::sample_sky_light;
import bevy_solarik::scene::sky_table::sky_table_pdf;
import bevy_solarik::scene::raytracing_scene_bindings::emitted_radiance;
import bevy_solarik::scene::raytracing_scene_bindings::trace_glass_ray;
import bevy_solarik::scene::raytracing_scene_bindings::materials;
import bevy_solarik::scene::raytracing_scene_bindings::material_ids;
import bevy_solarik::scene::raytracing_scene_bindings::MATERIAL_FLAG_ALPHA_BLEND;
import bevy_solarik::scene::raytracing_scene_bindings::MATERIAL_FLAG_DIFFUSE_BLEND;
import bevy_solarik::scene::raytracing_scene_bindings::resolve_material_alpha;
import bevy_solarik::scene::raytracing_scene_bindings::resolve_ray_hit_full;
import bevy_solarik::scene::raytracing_scene_bindings::sample_sky;
import bevy_solarik::scene::raytracing_scene_bindings::ResolvedRayHitFull;
import bevy_solarik::scene::raytracing_scene_bindings::RAY_T_MIN;
import bevy_solarik::scene::raytracing_scene_bindings::ray_max_distance;
import bevy_solarik::scene::thin_glass::thin_glass_weights;
import bevy_solarik::scene::thin_glass::sample_thin_glass;
import bevy_solarik::scene::thin_glass::offset_thin_glass_ray;
@if(PATH_PROBES) import bevy_pbr::render::utils::sample_cosine_hemisphere;
@if(PATH_PROBES) import bevy_render::maths::PI;
@if(PATH_PROBES) import bevy_solarik::scene::raytracing_scene_bindings::trace_ray;
@if(PATH_PROBES) import bevy_solarik::scene::scene_hit::scene_hit_is_triangle;
@if((SUBSURFACE_TRANSPORT)) import bevy_solarik::scene::subsurface::subsurface_walk;
@if((SUBSURFACE_TRANSPORT)) import bevy_solarik::scene::brdf::{view_facing_normal, evaluate_subsurface_exit, sample_subsurface_exit, subsurface_exit_pdf};

enable wgpu_ray_query;





@group(1) @binding(0) var accumulation_texture: texture_storage_2d<rgba32float, read_write>;
@group(1) @binding(1) var view_output: texture_storage_2d<rgba16float, write>;
@group(1) @binding(2) var<uniform> view: View;
@group(1) @binding(3) var<uniform> sampling: vec4u; // restart, seed offset, sample count, reserved

// A probe replaces a camera pixel (`PathtracerProbes`): the film texel with
// the probe's index holds its result. For `PROBE_IRRADIANCE`, `position` is a
// point of a surface with unit normal `direction`. For the other kinds,
// `position` is the origin of a ray along unit `direction`, and the result
// describes the first surface on that ray.
struct Probe {
    position: vec3f,
    kind: u32,
    direction: vec3f,
    unused: f32,
}
@if(PATH_PROBES) @group(1) @binding(4) var<storage, read> probes: array<Probe>;
const PROBE_IRRADIANCE: u32 = 0u;
const PROBE_HIT_POSITION: u32 = 1u;
const PROBE_HIT_NORMAL: u32 = 2u;
const PROBE_HIT_COLOUR: u32 = 3u;
// Each channel of a hit position when the ray meets no surface (`Probe::MISS`).
const PROBE_MISS: f32 = 1.0e30;

var<workgroup> eye_medium: vec4f;

@compute @workgroup_size(8, 8, 1)
fn pathtrace(@builtin(global_invocation_id) global_id: vec3u, @builtin(local_invocation_index) local: u32) {
    if local == 0u { eye_medium = medium_at(view.world_position); }
    workgroupBarrier();
    if any(global_id.xy >= vec2u(view.viewport.zw)) {
        return;
    }

    var old_color = vec4f(0.0);
    if sampling.x == 0u {
        old_color = textureLoad(accumulation_texture, global_id.xy);
    }

    let batch = max(sampling.z, 1u);
    var sum = vec3f(0.0);
    for (var i = 0u; i < batch; i++) {
        sum += trace_sample(global_id.xy, u32(old_color.a) + i);
    }
    let count = old_color.a + f32(batch);
    let new_color = mix(old_color.rgb, sum / f32(batch), f32(batch) / count);
    textureStore(accumulation_texture, global_id.xy, vec4(new_color, count));
    let output_pixel = vec2u(view.viewport.xy) + global_id.xy;
    textureStore(view_output, output_pixel, vec4(new_color * view.exposure, 1.0));
@if(PATHTRACER_DEBUG_SAMPLE_COUNT) {
    textureStore(view_output, output_pixel, vec4(encode_sample_count(count), 1.0));
}
}

fn trace_sample(pixel: vec2u, sample_index: u32) -> vec3f {
    // Seed from the sample count so restarting this pixel also restarts its sequence.
    let pixel_index = pixel.x + pixel.y * u32(view.viewport.z);
    let frame_index = sample_index * 5782582u + sampling.y;
    var rng = pixel_index + frame_index;
    forest_set_seed(vec2u(pixel_index,frame_index));

@if(PATH_PROBES) {
    if pixel_index >= arrayLength(&probes) { return vec3(0.0); }
    let probe = probes[pixel_index];
    if probe.kind != PROBE_IRRADIANCE { return probe_first_surface(probe); }
    // The first ray leaves the probe's surface as a ray leaves a real surface.
    var ray_origin = probe.position + probe.direction * RAY_T_MIN;
    var ray_direction = probe.direction;
    let orthographic = false;
    var ray_t_min = RAY_T_MIN;
}
@if(!PATH_PROBES) {
    // Jitter inside the pixel so a still camera can resolve edges across samples.
    let pixel_center = vec2<f32>(pixel) + 0.5;
    let jitter = rand_vec2f(&rng) - 0.5;
    let pixel_uv = (pixel_center + jitter) / view.viewport.zw;
    let pixel_ndc = (pixel_uv * 2.0) - 1.0;
    let primary_ray_target = view.world_from_clip * vec4(pixel_ndc.x, -pixel_ndc.y, 1.0, 1.0);
    var ray_origin = view.world_position;
    var ray_direction = normalize((primary_ray_target.xyz / primary_ray_target.w) - ray_origin);
    let orthographic = view.clip_from_view[3].w == 1.0;
    if orthographic {
        let near = primary_ray_target.xyz / primary_ray_target.w;
        let mid = view.world_from_clip * vec4(pixel_ndc.x, -pixel_ndc.y, 0.5, 1.0);
        ray_direction = normalize(mid.xyz / mid.w - near);
        let forward = -view.world_from_view[2].xyz;
        ray_origin = near - ray_direction * (dot(near - view.world_position, forward) / dot(ray_direction, forward));
    }
    var ray_t_min = 0.0;
}
@if(RAY_MATERIAL_FOOTPRINTS && !PATH_PROBES) {
    var cone = primary_ray_cone(view.clip_from_view, view.viewport.zw, 0.0);
}
@if(RAY_MATERIAL_FOOTPRINTS && PATH_PROBES) {
    // A probe has no pixel footprint: its paths read every texture at the finest level.
    var cone = vec2f(0.0);
}

    var radiance = vec3(0.0);
    var throughput = vec3(1.0);
    var p_bounce = 0.0;
    var previous_scatter_position = ray_origin;
    var medium = eye_medium;
    if orthographic { medium = medium_at(ray_origin); }
    var glass_interactions = 0u;
    var scattering_bounces = 0u;
    var analytic_owned = false;
@if(PATH_PROBES) {
    // Irradiance at the probe: one light sample and one cosine-distributed
    // ray, weighted against each other as at a diffuse surface hit in the loop
    // below. A cosine-distributed ray that returns radiance L adds irradiance
    // pi L, so the path starts with throughput pi.
    previous_scatter_position = probe.position;
    medium = medium_at(ray_origin);
    let probe_light = sample_random_light_transmitted(probe.position, probe.direction, probe.direction, &rng);
    let light_cosine = saturate(dot(probe.direction, probe_light.light.wi));
    var light_weight = 1.0;
    if probe_light.light.brdf_rays_can_hit {
        light_weight = power_heuristic(probe_light.light.solid_angle_pdf,
            light_cosine / PI * probe_light.continuation_probability);
    }
    radiance = light_weight * probe_light.light.radiance * probe_light.light.inverse_pdf * light_cosine;
    let probe_sky = sample_sky_light(probe.position, probe.direction, 0.0, &rng);
    if probe_sky.light.inverse_pdf > 0.0 {
        let sky_cosine = saturate(dot(probe.direction, probe_sky.light.wi));
        radiance += power_heuristic(probe_sky.light.solid_angle_pdf, sky_cosine / PI * probe_sky.continuation_probability)
            * probe_sky.light.radiance * probe_sky.light.inverse_pdf * sky_cosine;
    }
    ray_direction = sample_cosine_hemisphere(probe.direction, &rng);
    p_bounce = saturate(dot(probe.direction, ray_direction)) / PI;
    throughput = vec3(PI);
}
    loop {
@if(RAY_MATERIAL_FOOTPRINTS) {
        let ray = trace_glass_ray_filtered(ray_origin, ray_direction, ray_t_min, ray_max_distance(), cone);
}
@if(!RAY_MATERIAL_FOOTPRINTS) {
        let ray = trace_glass_ray(ray_origin, ray_direction, ray_t_min, ray_max_distance());
}
        radiance += throughput * analytic_light_radiance(ray_origin, ray_direction,
            select(ray.t, ray_max_distance(), scene_hit_is_miss(ray)), analytic_owned, previous_scatter_position, medium.xyz);
        if !scene_hit_is_miss(ray) {
            throughput *= segment_transmission(medium, ray_origin, ray_direction, ray.t);
@if(RAY_MATERIAL_FOOTPRINTS) {
            cone = advance_ray_cone(cone, ray.t);
}
            let material = scene_hit_material(ray);
            if (material.flags & MATERIAL_FLAG_SOLID_DIELECTRIC) != 0u {
                if glass_interactions >= 32u { break; }
                glass_interactions += 1u;
                let position = ray_origin + ray_direction * ray.t;
                let next = sample_solid(ray, position, ray_direction, medium, rand_f(&rng));
                throughput *= next.weight;
                medium = next.medium;
                ray_direction = next.direction;
                ray_origin = next.origin;
                ray_t_min = 0.0;
                p_bounce = 0.0;
                analytic_owned = true;
                previous_scatter_position = position;
                continue;
            }
@if(RAY_MATERIAL_FOOTPRINTS) {
            let ray_hit = resolve_ray_hit_filtered(ray, ray_direction, cone);
}
@if(!(RAY_MATERIAL_FOOTPRINTS)) {
            let ray_hit = resolve_ray_hit_full(ray);
}
            let wo = -ray_direction;
            if (material.flags & MATERIAL_FLAG_DIFFUSE_BLEND) != 0u {
                let alpha = clamp(scene_hit_alpha(ray, ray_hit), 0.0, 1.0);
                if rand_f(&rng) >= alpha {
                    if glass_interactions >= 32u { break; }
                    glass_interactions += 1u;
                    p_bounce *= 1.0 - alpha;
                    ray_origin = offset_thin_glass_ray(ray_hit.world_position,
                        ray_hit.geometric_world_normal, ray_direction, RAY_T_MIN);
                    ray_t_min = RAY_T_MIN;
                    continue;
                }
                // Accepted coverage uses the ordinary surface BRDF and emission.
            }
            if (material.flags & MATERIAL_FLAG_ALPHA_BLEND) != 0u {
                // Bound chains of parallel panes/mirrors without consuming the
                // opaque BRDF path. Truncation loses only the remaining energy.
                if glass_interactions >= 32u { break; }
                glass_interactions += 1u;
                let alpha = clamp(scene_hit_alpha(ray, ray_hit), 0.0, 1.0);
                var emission_weight = 1.0;
                if p_bounce != 0.0 {
                    emission_weight = power_heuristic(p_bounce, random_emissive_light_solid_angle_pdf(ray_hit, previous_scatter_position));
                }
                radiance += emission_weight * throughput * alpha * emitted_radiance(ray_hit, wo);
                // Geometric normal avoids normal maps bending transmission or
                // reflecting a ray through the wrong side of a thin interface.
                let weights = thin_glass_weights(wo, ray_hit.geometric_world_normal,
                    ray_hit.material.base_color, alpha, ray_hit.material.reflectance);
                let next = sample_thin_glass(wo, ray_hit.geometric_world_normal,
                    ray_hit.material.base_color, alpha, ray_hit.material.reflectance, rand_f(&rng));
                throughput *= next.throughput;
                if all(throughput <= vec3(0.0)) { break; }
@if(RAY_MATERIAL_FOOTPRINTS) {
                if next.reflected { cone = scatter_ray_cone(cone, ray_hit.normal_spread, 0.0); }
}
                ray_direction = next.wi;
                ray_origin = offset_thin_glass_ray(ray_hit.world_position,
                    ray_hit.geometric_world_normal, ray_direction, RAY_T_MIN);
                ray_t_min = RAY_T_MIN;
                // A delta reflection cannot compete with the prior NEE ray.
                // Straight-through transmission keeps that competition alive.
                analytic_owned = analytic_owned || next.reflected;
                if next.reflected { p_bounce = 0.0; previous_scatter_position = ray_hit.world_position; }
                else { p_bounce *= 1.0 - weights.a; }
                continue;
            }
            glass_interactions = 0u;

            // Emissive contribution
            var mis_weight = 1.0;
            if p_bounce != 0.0 { // Not first bounce
                let p_light = random_emissive_light_solid_angle_pdf(ray_hit, previous_scatter_position);
                mis_weight = power_heuristic(p_bounce, p_light);
            }
            radiance += mis_weight * throughput * emitted_radiance(ray_hit, wo);

            if has_zero_scattering(ray_hit.material) { break; }

            // Light sampling integrates the continuous part of the BSDF.
            if has_continuous_scattering(ray_hit.material) {
@if(RAY_MATERIAL_FOOTPRINTS) {
                let shadow_sample = sample_light_footprint(ray_hit.world_position,
                    ray_hit.world_normal, ray_hit.geometric_world_normal, ray_hit.ray_cone.x, &rng);
}
@if(!RAY_MATERIAL_FOOTPRINTS) {
                let shadow_sample = sample_random_light_transmitted(ray_hit.world_position,
                    ray_hit.world_normal, ray_hit.geometric_world_normal, &rng);
}
                let direct_lighting = shadow_sample.light;

                mis_weight = 1.0;
                if direct_lighting.brdf_rays_can_hit {
                    let pdf_of_bounce = evaluate_brdf_pdf(wo, direct_lighting.wi, ray_hit.world_normal, ray_hit.material);
                    mis_weight = power_heuristic(direct_lighting.solid_angle_pdf, pdf_of_bounce * shadow_sample.continuation_probability);
                }

                let direct_lighting_brdf = evaluate_brdf(wo, direct_lighting.wi, ray_hit.world_normal, ray_hit.material);
                radiance += mis_weight * throughput * direct_lighting.radiance * direct_lighting.inverse_pdf * direct_lighting_brdf;

                // The sky is no entry of the light list: one direction drawn
                // by the sky's brightness, weighted against the BRDF-sampled
                // ray that can leave the scene in the same direction.
@if(RAY_MATERIAL_FOOTPRINTS) {
                let sky_light = sample_sky_light(ray_hit.world_position, ray_hit.geometric_world_normal, ray_hit.ray_cone.x, &rng);
}
@if(!RAY_MATERIAL_FOOTPRINTS) {
                let sky_light = sample_sky_light(ray_hit.world_position, ray_hit.geometric_world_normal, 0.0, &rng);
}
                if sky_light.light.inverse_pdf > 0.0 {
                    let sky_bounce_pdf = evaluate_brdf_pdf(wo, sky_light.light.wi, ray_hit.world_normal, ray_hit.material);
                    radiance += power_heuristic(sky_light.light.solid_angle_pdf, sky_bounce_pdf * sky_light.continuation_probability)
                        * throughput * sky_light.light.radiance * sky_light.light.inverse_pdf
                        * evaluate_brdf(wo, sky_light.light.wi, ray_hit.world_normal, ray_hit.material);
                }
            }

            // Sample new ray direction from the material BRDF for next bounce and apply BRDF
            var next_bounce = evaluate_and_sample_brdf(wo, ray_hit.world_normal, ray_hit.material, &rng);
            var scatter_position = ray_hit.world_position;
            var scatter_normal = ray_hit.geometric_world_normal;
@if(SUBSURFACE_TRANSPORT) {
            if next_bounce.subsurface {
                // The diffuse share walks beneath the surface to its exit,
                // which is lit through the exit lobe; the path continues there.
                let facing = faceForward(ray_hit.triangle_world_normal, -wo, ray_hit.triangle_world_normal);
                let exit = subsurface_walk(ray.triangle.slot, ray.triangle.primitive, ray_hit.world_position,
                    view_facing_normal(ray_hit.world_normal, wo), facing, wo, ray_hit.material, &rng);
                let carried = next_bounce.throughput * exit.throughput;
                if all(carried <= vec3(0.0)) { break; }
                let surface = exit.surface;
@if(RAY_MATERIAL_FOOTPRINTS) {
                let exit_sample = sample_light_footprint(surface.world_position,
                    surface.world_normal, surface.geometric_world_normal, ray_hit.ray_cone.x, &rng);
}
@if(!RAY_MATERIAL_FOOTPRINTS) {
                let exit_sample = sample_random_light_transmitted(surface.world_position,
                    surface.world_normal, surface.geometric_world_normal, &rng);
}
                let exit_light = exit_sample.light;
                var exit_mis = 1.0;
                if exit_light.brdf_rays_can_hit {
                    exit_mis = power_heuristic(exit_light.solid_angle_pdf,
                        subsurface_exit_pdf(exit_light.wi, surface.world_normal) * exit_sample.continuation_probability);
                }
                radiance += exit_mis * throughput * carried * exit_light.radiance * exit_light.inverse_pdf
                    * evaluate_subsurface_exit(exit_light.wi, surface.world_normal, surface.material);
@if(RAY_MATERIAL_FOOTPRINTS) {
                let exit_sky = sample_sky_light(surface.world_position, surface.geometric_world_normal, ray_hit.ray_cone.x, &rng);
}
@if(!RAY_MATERIAL_FOOTPRINTS) {
                let exit_sky = sample_sky_light(surface.world_position, surface.geometric_world_normal, 0.0, &rng);
}
                if exit_sky.light.inverse_pdf > 0.0 {
                    radiance += power_heuristic(exit_sky.light.solid_angle_pdf,
                            subsurface_exit_pdf(exit_sky.light.wi, surface.world_normal) * exit_sky.continuation_probability)
                        * throughput * carried * exit_sky.light.radiance * exit_sky.light.inverse_pdf
                        * evaluate_subsurface_exit(exit_sky.light.wi, surface.world_normal, surface.material);
                }
                next_bounce = sample_subsurface_exit(surface.world_normal, surface.material, &rng);
                next_bounce.throughput *= carried;
                scatter_position = surface.world_position;
                scatter_normal = surface.geometric_world_normal;
            }
}
            if all(next_bounce.throughput <= vec3(0.0)) { break; }
@if(RAY_MATERIAL_FOOTPRINTS) {
            cone = scatter_ray_cone(cone, ray_hit.normal_spread, next_bounce.sampled_roughness);
}
            ray_direction = next_bounce.wi;
            ray_origin = offset_thin_glass_ray(scatter_position, scatter_normal, ray_direction, RAY_T_MIN);
            ray_t_min = RAY_T_MIN;
            previous_scatter_position = scatter_position;
            p_bounce = next_bounce.solid_angle_pdf;
            analytic_owned = next_bounce.is_delta;
            throughput *= next_bounce.throughput;

            scattering_bounces += 1u;
            var survival_draw = rand_u(&rng);
            if scattering_bounces == 1u {
                // Randomize the one-dimensional dyadic strata per pixel and seed.
                // Dark coatings otherwise get very few first-bounce samples per film.
                var scramble = (pixel_index ^ 0xa511e9b3u) + sampling.y * 0x9e3779b9u;
                survival_draw = reverseBits(sample_index) ^ rand_u(&scramble);
            }
            if !apply_russian_roulette(&throughput, scattering_bounces, survival_draw) { break; }
        } else {
            // The ray left the scene: it sees the sky. A ray whose direction
            // was sampled from a continuous lobe competes with the sky sample
            // of the vertex that it left (`sample_sky_light`). A camera ray
            // and a ray after a mirror reflection or a pass through solid
            // glass have no such sample (`p_bounce` is 0) and take the sky
            // whole.
            var sky_weight = 1.0;
            if p_bounce != 0.0 { sky_weight = power_heuristic(p_bounce, sky_table_pdf(ray_direction)); }
            radiance += sky_weight * throughput * segment_transmission(medium, ray_origin, ray_direction, ray_max_distance()) * sample_sky(ray_direction);
            break;
        }
    }

    return radiance;
}

// The first surface on a probe's ray, as the realtime renderer's indirect rays
// find it: glass does not stop the ray. `Probe::hit` documents the results.
@if(PATH_PROBES)
fn probe_first_surface(probe: Probe) -> vec3f {
    let ray = trace_ray(probe.position, probe.direction, 0.0, ray_max_distance(), RAY_FLAG_NONE);
    if scene_hit_is_miss(ray) {
        if probe.kind == PROBE_HIT_POSITION { return vec3(PROBE_MISS); }
        if probe.kind == PROBE_HIT_NORMAL || probe.kind == PROBE_HIT_COLOUR { return vec3(0.0); }
        return vec3(0.0, 0.0, -1.0);
    }
    let hit = resolve_ray_hit_full(ray);
    if probe.kind == PROBE_HIT_POSITION { return hit.world_position; }
    if probe.kind == PROBE_HIT_NORMAL { return hit.geometric_world_normal; }
    if probe.kind == PROBE_HIT_COLOUR { return hit.material.base_color; }
    var flags = 0.0;
    if any(hit.material.emissive != vec3(0.0)) { flags += 1.0; }
    if scene_hit_is_triangle(ray) && !ray.triangle.front_face {
        flags += select(2.0, 4.0, hit.material.double_sided);
    }
    return vec3(flags, hit.material.diffuse_transmission, ray.t);
}

// Diagnostic only: little-endian RGB bytes, decoded to linear for an sRGB
// screenshot target. Disable tonemapping and all postprocessing when reading.
// Independent of camera exposure; clamps at the largest 24-bit integer.
fn encode_sample_count(samples: f32) -> vec3<f32> {
    let count = u32(clamp(samples, 0.0, 16777215.0));
    let srgb = vec3<f32>(f32(count & 255u), f32((count >> 8u) & 255u),
        f32((count >> 16u) & 255u)) / 255.0;
    return select(pow((srgb + 0.055) / 1.055, vec3(2.4)), srgb / 12.92,
        srgb <= vec3(0.04045));
}
