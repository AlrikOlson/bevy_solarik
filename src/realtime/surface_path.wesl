@if(VIEW_LIGHT_PROPOSALS) import bevy_solarik::realtime::presample_light_tiles::sample_view_light;
@if(VIEW_LIGHT_PROPOSALS) import bevy_solarik::scene::brdf::view_facing_normal;
@if(!VIEW_LIGHT_PROPOSALS) import bevy_solarik::scene::sky_light::sample_scene_light;
import bevy_solarik::scene::sky_light::{has_light_samples, sky_ray_weight};
@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::raytracing_scene_bindings::trace_glass_ray_filtered;
@if(UNTEXTURED_TRIANGLES || OPAQUE_TRANSPORT) import bevy_solarik::scene::raytracing_scene_bindings::{constant_absorber, constant_emitter_radiance};
import bevy_solarik::scene::brdf::has_zero_scattering;
import bevy_solarik::scene::solid_boundary::{medium_at, sample_solid};
import bevy_solarik::scene::fog::{segment_transmission, sky_through_segment};
import bevy_solarik::scene::raytracing_scene_bindings::MATERIAL_FLAG_SOLID_DIELECTRIC;
import bevy_solarik::scene::scene_hit::scene_hit_is_miss;
import bevy_solarik::scene::raytracing_scene_bindings::scene_hit_material;
import bevy_solarik::scene::raytracing_scene_bindings::scene_hit_alpha;
@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::raytracing_scene_bindings::primary_ray_cone;
@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::raytracing_scene_bindings::advance_ray_cone;
@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::raytracing_scene_bindings::scatter_ray_cone;
@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::raytracing_scene_bindings::resolve_ray_hit_filtered;
@if((PRIMARY_CANOPY_DIRECT_ONLY)) import bevy_solarik::realtime::primary_light_trace::light_trace_set;
@if((PRIMARY_CANOPY_DIRECT_ONLY)) import bevy_solarik::realtime::primary_light_trace::light_trace_set_u;
import bevy_pbr::render::utils::{rand_f, rand_u};
import bevy_solarik::scene::path_roulette::apply_russian_roulette;
import bevy_solarik::scene::brdf::evaluate_brdf;
import bevy_solarik::scene::brdf::evaluate_and_sample_brdf;
import bevy_solarik::scene::brdf::evaluate_brdf_pdf;
import bevy_solarik::scene::sampling::analytic_light_radiance_with_sun;
@if(FOCUSED_SURFACES && !OPAQUE_TRANSPORT) import bevy_solarik::realtime::caustics::{focused_sunlight, has_focused_sunlight};
@if(FOCUSED_SURFACES && !OPAQUE_TRANSPORT && FOCUSED_SCREEN) import bevy_solarik::realtime::caustic_screen::screen_focused_sunlight;
@if(FOCUSED_SURFACES && !OPAQUE_TRANSPORT) import bevy_solarik::scene::brdf::evaluate_specular_brdf;
import bevy_solarik::scene::sampling::random_emissive_light_solid_angle_pdf;
import bevy_solarik::scene::sampling::power_heuristic;
import bevy_solarik::scene::raytracing_scene_bindings::emitted_radiance;
import bevy_solarik::scene::raytracing_scene_bindings::trace_glass_ray;
import bevy_solarik::scene::raytracing_scene_bindings::resolve_ray_hit_full;
import bevy_solarik::scene::raytracing_scene_bindings::ResolvedRayHitFull;
import bevy_solarik::scene::raytracing_scene_bindings::materials;
import bevy_solarik::scene::raytracing_scene_bindings::material_ids;
import bevy_solarik::scene::raytracing_scene_bindings::resolve_material_alpha;
import bevy_solarik::scene::raytracing_scene_bindings::MATERIAL_FLAG_ALPHA_BLEND;
import bevy_solarik::scene::raytracing_scene_bindings::MATERIAL_FLAG_DIFFUSE_BLEND;
import bevy_solarik::scene::raytracing_scene_bindings::RAY_T_MIN;
import bevy_solarik::scene::raytracing_scene_bindings::ray_max_distance;
import bevy_solarik::scene::brdf::has_continuous_scattering;
import bevy_solarik::scene::thin_glass::thin_glass_weights;
import bevy_solarik::scene::thin_glass::sample_thin_glass;
import bevy_solarik::scene::thin_glass::offset_thin_glass_ray;

enable wgpu_ray_query;




// A separate estimator avoids feeding two-sided samples to one-sided caches.
// Four ordinary scattering events; final vertex uses NEE alone. Thin panes
// have a separate 32-event budget between ordinary vertices.
fn shade_surface_path(initial: ResolvedRayHitFull, initial_wo: vec3<f32>, rng: ptr<function, u32>) -> vec3<f32> {
@if(PRIMARY_CANOPY_DIRECT_ONLY) {
    light_trace_set(8u,vec4f(initial.material.base_color,initial.material.roughness));
    light_trace_set(9u,vec4f(initial.material.metallic,initial.material.reflectance,initial.material.diffuse_transmission,initial.material.perceptual_roughness));
    light_trace_set_u(16u,vec4u(bitcast<vec3u>(emitted_radiance(initial,initial_wo)),*rng));
}
    return emitted_radiance(initial, initial_wo) + shade_surface_scattering(initial, initial_wo, rng);
}

// The incoming path owns initial emission and its MIS weight. This entry
// point adds only scattering, so a secondary handoff cannot count it twice.
fn shade_surface_scattering(initial: ResolvedRayHitFull, initial_wo: vec3<f32>, rng: ptr<function, u32>) -> vec3<f32> {
    if has_zero_scattering(initial.material) { return vec3f(0.0); }
    let medium = medium_at(initial.world_position + initial_wo * RAY_T_MIN);
    return focused_receiver_light(initial, initial_wo) + scatter_in_medium(initial, initial_wo, medium, false, rng);
}

// Focused sunlight that `hit` sends toward `wo`. The light field stores it,
// so it does not depend on the path's random numbers: a caller that shades
// one surface point with several paths adds it once.
fn focused_receiver_light(hit: ResolvedRayHitFull, wo: vec3f) -> vec3f {
@if(FOCUSED_SURFACES && !OPAQUE_TRANSPORT) {
    if has_focused_sunlight() && hit.material.metallic < 1.0 {
@if(FOCUSED_SCREEN) {
        return screen_focused_sunlight(hit.world_position, hit.world_normal, wo, hit.material);
}
@if(!FOCUSED_SCREEN) {
        return focused_sunlight(hit.world_position, hit.world_normal, wo, hit.material);
}
    }
}
    return vec3f(0.0);
}

fn scatter_in_medium(initial: ResolvedRayHitFull, initial_wo: vec3f, incident_medium: vec4f, first_direct_sampled: bool, rng: ptr<function, u32>) -> vec3f {
    var hit = initial;
@if(RAY_MATERIAL_FOOTPRINTS) {
    var cone = initial.ray_cone;
}
    var wo = initial_wo;
@if(OPAQUE_TRANSPORT) { let medium = vec4f(0.0, 0.0, 0.0, 1.0); }
@if(!OPAQUE_TRANSPORT) { var medium = incident_medium; }
    var throughput = vec3(1.0);
    var radiance = vec3(0.0);
@if(FOCUSED_SURFACES && !OPAQUE_TRANSPORT) {
    // The caller adds the focused sunlight at `initial`; see `focused_receiver_light`.
    let focused_receiver = has_focused_sunlight() && initial.material.metallic < 1.0;
}
@if(PRIMARY_CANOPY_DIRECT_ONLY) {
    // Incomplete lighting ablation, enabled only on the debug primary consumer.
    let vertex_count = 1u;
}
@if(!(PRIMARY_CANOPY_DIRECT_ONLY)) {
    let vertex_count = 4u;
}
    for (var bounce = 0u; bounce < vertex_count; bounce += 1u) {
        let last = bounce + 1u == vertex_count;
        if (!first_direct_sampled || bounce != 0u) && has_continuous_scattering(hit.material) && has_light_samples() {
@if(VIEW_LIGHT_PROPOSALS) {
@if(RAY_MATERIAL_FOOTPRINTS) { let diameter = hit.ray_cone.x; }
@if(!RAY_MATERIAL_FOOTPRINTS) { let diameter = 0.0; }
            let hemisphere = select(view_facing_normal(hit.world_normal, wo), vec3f(0.0), hit.material.diffuse_transmission > 0.0);
            let shadow = sample_view_light(hit.world_position, hit.world_normal, hit.geometric_world_normal, diameter, hemisphere, rng);
}
@if(!VIEW_LIGHT_PROPOSALS && RAY_MATERIAL_FOOTPRINTS) {
            let shadow = sample_scene_light(hit.world_position, hit.world_normal, hit.geometric_world_normal, hit.ray_cone.x, rng);
}
@if(!VIEW_LIGHT_PROPOSALS && !RAY_MATERIAL_FOOTPRINTS) {
            let shadow = sample_scene_light(hit.world_position, hit.world_normal, hit.geometric_world_normal, 0.0, rng);
}
            let light = shadow.light;
            var weight = 1.0;
            if light.brdf_rays_can_hit && !last {
                weight = power_heuristic(light.solid_angle_pdf,
                    evaluate_brdf_pdf(wo, light.wi, hit.world_normal, hit.material) * shadow.continuation_probability);
            }
            radiance += throughput * light.radiance * light.inverse_pdf * weight
                * evaluate_brdf(wo, light.wi, hit.world_normal, hit.material);
@if(PRIMARY_CANOPY_DIRECT_ONLY) {
            light_trace_set(15u,vec4f(evaluate_brdf(wo,light.wi,hit.world_normal,hit.material),weight));
}
        }
        if last { break; }
        let next = evaluate_and_sample_brdf(wo, hit.world_normal, hit.material, rng);
        throughput *= next.throughput;
        // A hidden receiver can see a bright source only after another
        // refraction. Give its first nonzero BSDF connection a real ray.
        if first_direct_sampled && bounce == 0u {
            if all(throughput <= vec3f(0.0)) { return radiance; }
        } else if !apply_russian_roulette(&throughput, bounce + 1u, rand_u(rng)) {
            return radiance;
        }
@if(RAY_MATERIAL_FOOTPRINTS) {
        cone = scatter_ray_cone(cone, hit.normal_spread, next.sampled_roughness);
}
        var previous_position = hit.world_position;
        var wi = next.wi;
        var path_pdf = next.solid_angle_pdf;
        var delta = next.is_delta;
        var origin = offset_thin_glass_ray(hit.world_position, hit.geometric_world_normal, wi, RAY_T_MIN);
        var minimum = RAY_T_MIN;
        var sun_weight = vec3f(1.0);
@if(FOCUSED_SURFACES && !OPAQUE_TRANSPORT) {
        var connects_to_field = focused_receiver && bounce == 0u && !next.is_delta;
        var directional_specular = vec3f(1.0);
        if connects_to_field {
            // The field owns diffuse sunlight after a solid reflection or
            // transmission; the same backward sample still owns its glossy lobe
            // and local emitters.
            let specular = evaluate_specular_brdf(wo, wi, hit.world_normal, hit.material);
            directional_specular = saturate(specular / max(next.throughput * next.solid_angle_pdf, vec3f(1e-12)));
        }
}
        for (var panes = 0u; panes <= 32u; panes += 1u) {
@if(RAY_MATERIAL_FOOTPRINTS) {
            let ray = trace_glass_ray_filtered(origin, wi, minimum, ray_max_distance(), cone);
}
@if(!RAY_MATERIAL_FOOTPRINTS) {
            let ray = trace_glass_ray(origin, wi, minimum, ray_max_distance());
}
            minimum = RAY_T_MIN;
            radiance += throughput * analytic_light_radiance_with_sun(origin, wi,
                select(ray.t, ray_max_distance(), scene_hit_is_miss(ray)), delta, previous_position, medium.xyz, sun_weight);
            if scene_hit_is_miss(ray) {
                // The ray left the scene: it sees the sky. The sky's radiance
                // takes the weight that emission takes at a hit: 1 on a delta
                // path, else the power heuristic against the density of the
                // light samples, which is 0 where the sky is not sampled as
                // a light.
                var sky_weight = 1.0;
                if !delta { sky_weight = sky_ray_weight(path_pdf, wi); }
                return radiance + throughput * sky_weight * sky_through_segment(medium, origin, wi);
            }
@if(RAY_MATERIAL_FOOTPRINTS) {
            cone = advance_ray_cone(cone, ray.t);
}
            throughput *= segment_transmission(medium, origin, wi, ray.t);
            let raw = scene_hit_material(ray);
@if(!OPAQUE_TRANSPORT) {
            if (raw.flags & MATERIAL_FLAG_SOLID_DIELECTRIC) != 0u {
                if panes == 32u { return radiance; }
                let position = origin + wi * ray.t;
                let branch = sample_solid(ray, position, wi, medium, rand_f(rng));
@if(FOCUSED_SURFACES) {
                if connects_to_field { sun_weight = directional_specular; }
}
                throughput *= branch.weight;
                medium = branch.medium;
                wi = branch.direction;
                origin = branch.origin;
                minimum = 0.0;
                path_pdf = 0.0;
                delta = true;
                previous_position = position;
                continue;
            }
}
@if(UNTEXTURED_TRIANGLES || OPAQUE_TRANSPORT) {
            // A delta path owns emission at this hit without a competing light
            // sample. A constant emitter needs neither UVs nor a surface frame.
            if delta && constant_absorber(raw) {
                return radiance + throughput * constant_emitter_radiance(ray, raw, -wi);
            }
}
@if(RAY_MATERIAL_FOOTPRINTS) {
            let candidate = resolve_ray_hit_filtered(ray, wi, cone);
}
@if(!(RAY_MATERIAL_FOOTPRINTS)) {
            let candidate = resolve_ray_hit_full(ray);
}
@if(OPAQUE_TRANSPORT) { let alpha = 1.0; let glass = false; }
@if(!OPAQUE_TRANSPORT) {
            let glass = (raw.flags & MATERIAL_FLAG_ALPHA_BLEND) != 0u;
            let coverage = (raw.flags & MATERIAL_FLAG_DIFFUSE_BLEND) != 0u;
            if (glass || coverage) && panes == 32u { return radiance; }
            let alpha = clamp(scene_hit_alpha(ray, candidate), 0.0, 1.0);
            if coverage && rand_f(rng) >= alpha {
                path_pdf *= 1.0 - alpha;
                origin = offset_thin_glass_ray(candidate.world_position, candidate.geometric_world_normal, wi, RAY_T_MIN);
                continue;
            }
}
            var emission_weight = 1.0;
            if !delta {
                emission_weight = power_heuristic(path_pdf,
                    random_emissive_light_solid_angle_pdf(candidate, previous_position));
            }
            radiance += throughput * emitted_radiance(candidate, -wi) * emission_weight * select(1.0, alpha, glass);
@if(!OPAQUE_TRANSPORT) {
            if glass {
                let weights = thin_glass_weights(-wi, candidate.geometric_world_normal,
                    candidate.material.base_color, alpha, candidate.material.reflectance);
                let branch = sample_thin_glass(-wi, candidate.geometric_world_normal,
                    candidate.material.base_color, alpha, candidate.material.reflectance, rand_f(rng));
                throughput *= branch.throughput;
                if all(throughput <= vec3(0.0)) { return radiance; }
                if !branch.reflected { path_pdf *= 1.0 - weights.a; }
                delta = delta || branch.reflected;
                if branch.reflected {
                    previous_position = candidate.world_position;
@if(FOCUSED_SURFACES) {
                    connects_to_field = false;
                    sun_weight = vec3f(1.0);
}
                }
@if(RAY_MATERIAL_FOOTPRINTS) {
                if branch.reflected { cone = scatter_ray_cone(cone, candidate.normal_spread, 0.0); }
}
                wi = branch.wi;
                origin = offset_thin_glass_ray(candidate.world_position, candidate.geometric_world_normal, wi, RAY_T_MIN);
                continue;
            }
}
            if has_zero_scattering(candidate.material) { return radiance; }
            hit = candidate;
            wo = -wi;
            break;
        }
    }
    return radiance;
}
