@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::sampling::sample_light_footprint;
@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::raytracing_scene_bindings::trace_glass_ray_filtered;
@if(UNTEXTURED_TRIANGLES) import bevy_solarik::scene::raytracing_scene_bindings::constant_absorber;
import bevy_solarik::realtime::opaque_sampling::shading_pixel;
import bevy_solarik::realtime::camera_visibility::{raster_hidden, raster_incident_medium};
import bevy_solarik::scene::brdf::has_zero_scattering;
import bevy_solarik::scene::solid_boundary::{medium_at, sample_solid};
import bevy_solarik::scene::dielectric::medium_transmission;
import bevy_solarik::scene::raytracing_scene_bindings::MATERIAL_FLAG_SOLID_DIELECTRIC;
import bevy_solarik::filtered_canopy_scene::forest_set_seed;
import bevy_solarik::scene::scene_hit::scene_hit_is_miss;
@if((DLSS_RR_GUIDE_BUFFERS)) import bevy_solarik::scene::motion_vectors::surface_motion_vector;
import bevy_solarik::scene::raytracing_scene_bindings::scene_hit_material;
import bevy_solarik::scene::raytracing_scene_bindings::scene_hit_alpha;
@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::raytracing_scene_bindings::primary_ray_cone;
@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::raytracing_scene_bindings::advance_ray_cone;
@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::raytracing_scene_bindings::scatter_ray_cone;
@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::raytracing_scene_bindings::resolve_ray_hit_filtered;
import bevy_solarik::scene::path_roulette::apply_russian_roulette;
import bevy_pbr::render::pbr_functions::calculate_diffuse_color;
import bevy_pbr::render::pbr_functions::calculate_F0;
import bevy_pbr::render::utils::rand_vec2f;
import bevy_pbr::render::utils::rand_f;
import bevy_pbr::render::utils::rand_u;
import bevy_pbr::render::utils::sample_cosine_hemisphere;
import bevy_render::view::View;
import bevy_solarik::scene::brdf::evaluate_brdf;
import bevy_solarik::scene::brdf::evaluate_specular_brdf;
import bevy_solarik::scene::brdf::sample_specular_brdf;
import bevy_solarik::scene::brdf::sample_brdf_lobes;
import bevy_solarik::scene::brdf::evaluate_diffuse_brdf;
import bevy_solarik::scene::brdf::specular_brdf_pdf;
import bevy_solarik::scene::brdf::view_facing_normal;
import bevy_solarik::scene::brdf::evaluate_brdf_pdf;
import bevy_solarik::scene::brdf::has_continuous_scattering;
import bevy_solarik::realtime::surface_path::shade_surface_scattering;
import bevy_solarik::realtime::gbuffer_utils::{gpixel_resolve, pixel_angle, lighting_sample_count, camera_outgoing};
import bevy_solarik::realtime::gbuffer_utils::ResolvedGPixel;
import bevy_solarik::scene::sampling::analytic_light_radiance;
import bevy_solarik::scene::sampling::shade_gi_connection;
import bevy_solarik::scene::sampling::sample_random_light_transmitted;
import bevy_solarik::scene::sampling::random_emissive_light_solid_angle_pdf;
import bevy_solarik::scene::sampling::power_heuristic;
import bevy_solarik::scene::thin_glass::thin_glass_weights;
import bevy_solarik::scene::thin_glass::sample_thin_glass;
import bevy_solarik::scene::thin_glass::offset_thin_glass_ray;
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
import bevy_solarik::scene::raytracing_scene_bindings::MIRROR_ROUGHNESS_THRESHOLD;
import bevy_solarik::realtime::world_cache_query::query_world_cache;
import bevy_solarik::realtime::world_cache_query::get_cell_size;
import bevy_solarik::realtime::world_cache_query::WORLD_CACHE_CELL_LIFETIME;
import bevy_solarik::realtime::realtime_bindings::view_output;
import bevy_solarik::realtime::realtime_bindings::gi_reservoirs_a;
import bevy_solarik::realtime::realtime_bindings::gbuffer;
import bevy_solarik::realtime::realtime_bindings::depth_buffer;
import bevy_solarik::realtime::realtime_bindings::view;
import bevy_solarik::realtime::realtime_bindings::attachment_pixel;

@if((DLSS_RR_GUIDE_BUFFERS)) import bevy_solarik::realtime::realtime_bindings::diffuse_albedo;
@if((DLSS_RR_GUIDE_BUFFERS)) import bevy_solarik::realtime::realtime_bindings::specular_albedo;
@if((DLSS_RR_GUIDE_BUFFERS)) import bevy_solarik::realtime::realtime_bindings::normal_roughness;
@if((DLSS_RR_GUIDE_BUFFERS)) import bevy_solarik::realtime::realtime_bindings::specular_motion_vectors;
@if((DLSS_RR_GUIDE_BUFFERS)) import bevy_solarik::realtime::realtime_bindings::previous_view;
@if((DLSS_RR_GUIDE_BUFFERS)) import bevy_solarik::realtime::resolve_dlss_rr_textures::env_brdf_approx2;

enable wgpu_ray_query;





struct SpecularSettings { frame_index: u32, samples_per_pixel: u32, visibility_flags: u32, reconstruct: u32 }
var<immediate> settings: SpecularSettings;

const DIFFUSE_GI_REUSE_ROUGHNESS_THRESHOLD: f32 = 0.4;
const SPECULAR_GI_FOR_DI_ROUGHNESS_THRESHOLD: f32 = 0.0225;

@compute @workgroup_size(8, 8, 1)
fn specular_gi(@builtin(global_invocation_id) dispatch: vec3<u32>) {
    let global_id = vec3u(shading_pixel(dispatch.xy, settings.visibility_flags), 0u);
    if any(global_id.xy >= vec2u(view.main_pass_viewport.zw)) { return; }

    let pixel_index = global_id.x + global_id.y * u32(view.main_pass_viewport.z);
    var rng = pixel_index + settings.frame_index;
    forest_set_seed(vec2u(pixel_index,settings.frame_index^0x57a7619bu));

    let depth = textureLoad(depth_buffer, attachment_pixel(global_id.xy), 0);
    if depth == 0.0 || raster_hidden(global_id.xy, settings.visibility_flags) { return; }
    let surface = gpixel_resolve(textureLoad(gbuffer, attachment_pixel(global_id.xy), 0), depth, global_id.xy, view.main_pass_viewport.zw, view.world_from_clip);

    if has_zero_scattering(surface.material) { return; }
    let wo_unnormalized = view.world_position - surface.world_position;
    let wo_length = length(wo_unnormalized);
    let wo = camera_outgoing(surface.world_position, view.view_from_world, view.clip_from_view);

    var radiance: vec3<f32>;
    if surface.material.roughness > DIFFUSE_GI_REUSE_ROUGHNESS_THRESHOLD {
        // Surface is very rough, reuse the ReSTIR GI reservoir
        let gi_reservoir = gi_reservoirs_a[pixel_index];
        let wi = normalize(gi_reservoir.sample_point_world_position - surface.world_position);
        radiance = shade_gi_connection(surface.world_position, surface.world_normal,
            gi_reservoir.sample_point_world_position, gi_reservoir.radiance, gi_reservoir.unbiased_contribution_weight);
        radiance *= evaluate_specular_brdf(wo, wi, surface.world_normal, surface.material);
    } else if settings.samples_per_pixel > 1u && surface.material.roughness <= MIRROR_ROUGHNESS_THRESHOLD {
        radiance = sample_reflection_footprint(global_id.xy, depth, surface, &rng);
    } else {
        let count = select(1u, lighting_sample_count(pixel_angle(view.clip_from_view, view.main_pass_viewport.w)),
            settings.reconstruct != 0u && surface.material.roughness > MIRROR_ROUGHNESS_THRESHOLD);
        let incident = raster_incident_medium(global_id.xy, settings.visibility_flags, dot(wo, surface.world_normal) > 0.0);
        for (var i = 0u; i < count; i++) {
            radiance += trace_primary_specular(global_id.xy, surface, wo, wo_length, 1.0, incident, &rng);
        }
        radiance /= f32(count);
    }
    radiance *= view.exposure;

    var pixel_color = textureLoad(view_output, attachment_pixel(global_id.xy));
    pixel_color += vec4(radiance, 0.0);
    textureStore(view_output, attachment_pixel(global_id.xy), pixel_color);

@if(VISUALIZE_WORLD_CACHE) {
    textureStore(view_output, attachment_pixel(global_id.xy), vec4(query_world_cache(surface.world_position, surface.world_normal, view.world_position, ray_max_distance(), WORLD_CACHE_CELL_LIFETIME, &rng) * view.exposure, 1.0));
}
}

fn unproject_sample(ndc: vec2f, depth: f32) -> vec3f {
    let h = view.world_from_clip * vec4f(ndc, depth, 1.0);
    return h.xyz / h.w;
}

// The G-buffer owns primary visibility and all other lighting terms. Only
// transfer the specular origin/normal to a nearby sample on a compatible
// surface. At a depth or material boundary retain the raster primary.
fn sample_reflection_footprint(pixel: vec2u, depth: f32, center: ResolvedGPixel, rng: ptr<function,u32>) -> vec3f {
    let pixel_to_ndc = vec2f(2.0, -2.0) / view.main_pass_viewport.zw;
    let center_ndc = (vec2f(pixel) + 0.5) * pixel_to_ndc + vec2f(-1.0, 1.0);
    let pixel_width = distance(center.world_position, unproject_sample(center_ndc + pixel_to_ndc, depth));
    let center_outgoing = normalize(unproject_sample(center_ndc, 1.0) - unproject_sample(center_ndc, 0.5));
    var sum = vec3f(0.0);
    for (var i = 0u; i < 4u; i++) {
        let stratum = vec2f(f32(i & 1u), f32(i >> 1u));
        let offset = (stratum + rand_vec2f(rng)) * 0.5 - 0.5;
        let ndc = center_ndc + offset * pixel_to_ndc;
        let near = unproject_sample(ndc, 1.0);
        let direction = normalize(unproject_sample(ndc, 0.5) - near);
@if(RAY_MATERIAL_FOOTPRINTS) {
        let ray = trace_glass_ray_filtered(near, direction, 0.0, ray_max_distance(), primary_ray_cone(view.clip_from_view, view.main_pass_viewport.zw * 2.0, distance(view.world_position,near)));
}
@if(!RAY_MATERIAL_FOOTPRINTS) {
        let ray = trace_glass_ray(near, direction, 0.0, ray_max_distance());
}
        var surface = center;
        var outgoing = center_outgoing;
        if !scene_hit_is_miss(ray) {
@if(RAY_MATERIAL_FOOTPRINTS) {
            let cone = primary_ray_cone(view.clip_from_view, view.main_pass_viewport.zw * 2.0,
                distance(view.world_position, near) + ray.t);
            let hit = resolve_ray_hit_filtered(ray, direction, cone);
}
@if(!(RAY_MATERIAL_FOOTPRINTS)) {
            let hit = resolve_ray_hit_full(ray);
}
            let plane_gap = abs(dot(hit.world_position - center.world_position, center.world_normal));
            let flags = scene_hit_material(ray).flags;
            if (flags & (MATERIAL_FLAG_ALPHA_BLEND | MATERIAL_FLAG_DIFFUSE_BLEND | MATERIAL_FLAG_SOLID_DIELECTRIC)) == 0u
                && hit.material.roughness <= MIRROR_ROUGHNESS_THRESHOLD
                && abs(hit.material.metallic - center.material.metallic) < 0.01
                && dot(hit.world_normal, center.world_normal) > 0.95
                && plane_gap <= max(RAY_T_MIN, 0.5 * pixel_width) {
                surface.world_position = hit.world_position;
                surface.world_normal = hit.world_normal;
                outgoing = -direction;
            }
        }
        sum += trace_primary_specular(pixel, surface, outgoing, distance(view.world_position, surface.world_position), 2.0, vec4f(0.0), rng);
    }
    return sum * 0.25;
}

fn trace_primary_specular(pixel: vec2u, surface: ResolvedGPixel, wo: vec3f, distance: f32, samples_per_axis: f32, incident: vec4f, rng: ptr<function, u32>) -> vec3f {
    let next = sample_specular_brdf(wo, surface.world_normal, surface.material, rng);
    if all(next.throughput <= vec3(0.0)) { return vec3(0.0); }
    return next.throughput * trace_glossy_in_medium(pixel, surface, distance, next.wi,
        next.solid_angle_pdf, next.is_delta, samples_per_axis, incident, rng);
}

fn trace_glossy_path(pixel_id: vec2<u32>, primary_surface: ResolvedGPixel, initial_ray_t: f32, initial_wi: vec3<f32>, initial_p_bounce: f32, initial_is_delta: bool, samples_per_axis: f32, rng: ptr<function, u32>) -> vec3<f32> {
    return trace_glossy_in_medium(pixel_id, primary_surface, initial_ray_t, initial_wi,
        initial_p_bounce, initial_is_delta, samples_per_axis, vec4f(0.0), rng);
}

fn trace_glossy_in_medium(pixel_id: vec2<u32>, primary_surface: ResolvedGPixel, initial_ray_t: f32, initial_wi: vec3<f32>, initial_p_bounce: f32, initial_is_delta: bool, samples_per_axis: f32, incident: vec4f, rng: ptr<function, u32>) -> vec3<f32> {
    var radiance = vec3(0.0);
    var throughput = vec3(1.0);

    var ray_origin = primary_surface.world_position + (primary_surface.world_normal * RAY_T_MIN);
    var wi = initial_wi;
    var medium = incident;
    if medium.w == 0.0 { medium = medium_at(ray_origin); }
    var minimum = RAY_T_MIN;
    var p_bounce = initial_p_bounce;
    var previous_scatter_position = primary_surface.world_position;
    var path_roughness = primary_surface.material.roughness;
@if(RAY_MATERIAL_FOOTPRINTS) {
    var cone = scatter_ray_cone(
        primary_ray_cone(view.clip_from_view, view.main_pass_viewport.zw * samples_per_axis, initial_ray_t),
        0.0, primary_surface.material.roughness);
}
    var glass_interactions = 0u;
    var delta_reflection = initial_is_delta;
    var analytic_owned = primary_surface.material.roughness <= SPECULAR_GI_FOR_DI_ROUGHNESS_THRESHOLD;

@if(DLSS_RR_GUIDE_BUFFERS) {
    var mirror_rotations = reflection_matrix(primary_surface.world_normal);
    var psr_finished = false;
}

    // At the third opaque hit (or earlier for a wide footprint), only the diffuse
    // lobe moves into the irradiance cache. Reflections keep their direction.
    let max_glossy_hits = 8u;
    let max_mirror_hits = 24u;
    // Preserve the previous worst-case traversal allowance: three opaque hits,
    // each preceded by at most 32 thin interactions. A long mirror chain shares it.
    let max_segments = 3u * (32u + 1u);
    var segments = 0u;
    var sharp_chain = initial_is_delta;
    var cache_diffuse = false;
    for (var i = 0u; i < max_mirror_hits && segments < max_segments;) {
        segments += 1u;
@if(RAY_MATERIAL_FOOTPRINTS) {
        let ray = trace_glass_ray_filtered(ray_origin, wi, minimum, ray_max_distance(), cone);
}
@if(!RAY_MATERIAL_FOOTPRINTS) {
        let ray = trace_glass_ray(ray_origin, wi, minimum, ray_max_distance());
}
        minimum = RAY_T_MIN;
        radiance += throughput * analytic_light_radiance(ray_origin, wi,
            select(ray.t, ray_max_distance(), scene_hit_is_miss(ray)), analytic_owned, previous_scatter_position, medium.xyz);
        if scene_hit_is_miss(ray) {
            // The ray left the scene: it sees the sky. Nothing else samples
            // the sky for this lobe (the sky is not in the light list), so
            // the whole contribution belongs here.
            radiance += throughput * medium_transmission(medium, ray_max_distance()) * sample_sky(wi);
            break;
        }
@if(RAY_MATERIAL_FOOTPRINTS) {
        cone = advance_ray_cone(cone, ray.t);
}
        throughput *= medium_transmission(medium, ray.t);
        let material = scene_hit_material(ray);
        if (material.flags & MATERIAL_FLAG_SOLID_DIELECTRIC) != 0u {
            if glass_interactions >= 32u { break; }
            glass_interactions += 1u;
            let position = ray_origin + wi * ray.t;
            let next = sample_solid(ray, position, wi, medium, rand_f(rng));
            throughput *= next.weight;
            medium = next.medium;
            wi = next.direction;
            ray_origin = next.origin;
            minimum = 0.0;
            delta_reflection = true;
            analytic_owned = true;
            p_bounce = 0.0;
            previous_scatter_position = position;
@if(DLSS_RR_GUIDE_BUFFERS) {
            psr_finished = true;
}
            continue;
        }
@if(UNTEXTURED_TRIANGLES && !DLSS_RR_GUIDE_BUFFERS) {
        if delta_reflection && constant_absorber(material) {
            radiance += throughput * material.emissive;
            break;
        }
}
@if(RAY_MATERIAL_FOOTPRINTS) {
        let ray_hit = resolve_ray_hit_filtered(ray, wi, cone);
}
@if(!(RAY_MATERIAL_FOOTPRINTS)) {
        let ray_hit = resolve_ray_hit_full(ray);
}
        if (material.flags & MATERIAL_FLAG_DIFFUSE_BLEND) != 0u {
@if(DLSS_RR_GUIDE_BUFFERS) {
            psr_finished = true;
}
            let alpha = clamp(scene_hit_alpha(ray, ray_hit), 0.0, 1.0);
            if rand_f(rng) >= alpha {
                if glass_interactions >= 32u { break; }
                glass_interactions += 1u;
                p_bounce *= 1.0 - alpha;
                ray_origin = offset_thin_glass_ray(ray_hit.world_position,
                    ray_hit.geometric_world_normal, wi, RAY_T_MIN);
                continue;
            }
        }
        if (material.flags & MATERIAL_FLAG_ALPHA_BLEND) != 0u {
            if glass_interactions >= 32u { break; }
            glass_interactions += 1u;
            let alpha = clamp(scene_hit_alpha(ray, ray_hit), 0.0, 1.0);
            let emission_weight = emissive_mis_weight(delta_reflection, i, primary_surface.material.roughness,
                p_bounce, ray_hit, previous_scatter_position);
            radiance += throughput * emission_weight * alpha * emitted_radiance(ray_hit.material, -wi);
            let weights = thin_glass_weights(-wi, ray_hit.geometric_world_normal,
                ray_hit.material.base_color, alpha, ray_hit.material.reflectance);
            let next = sample_thin_glass(-wi, ray_hit.geometric_world_normal,
                ray_hit.material.base_color, alpha, ray_hit.material.reflectance, rand_f(rng));
            throughput *= next.throughput;
            if all(throughput <= vec3(0.0)) { break; }
@if(RAY_MATERIAL_FOOTPRINTS) {
            if next.reflected { cone = scatter_ray_cone(cone, ray_hit.normal_spread, 0.0); }
}
            wi = next.wi;
            ray_origin = offset_thin_glass_ray(ray_hit.world_position,
                ray_hit.geometric_world_normal, wi, RAY_T_MIN);
            // Straight transmission keeps the preceding NEE competition; a
            // delta reflection bends away from it and owns subsequent emission.
            delta_reflection = delta_reflection || next.reflected;
            analytic_owned = analytic_owned || next.reflected;
            if next.reflected { previous_scatter_position = ray_hit.world_position; }
            if !next.reflected { p_bounce *= 1.0 - weights.a; }
@if(DLSS_RR_GUIDE_BUFFERS) {
            // A stochastic glass branch cannot provide stable single-surface
            // PSR guides. Retain the raster primary guides for this path.
            psr_finished = true;
}
            continue;
        }
        glass_interactions = 0u;

        let wo = -wi;

        // Add emissive contribution
        let mis_weight = emissive_mis_weight(delta_reflection, i, primary_surface.material.roughness, p_bounce, ray_hit, previous_scatter_position);
        radiance += throughput * mis_weight * emitted_radiance(ray_hit.material, -wi);

        // Primary surface replacement for perfect mirrors
        // https://developer.nvidia.com/blog/rendering-perfect-reflections-and-refractions-in-path-traced-games/#primary_surface_replacement
@if(DLSS_RR_GUIDE_BUFFERS) {
        if !psr_finished && primary_surface.material.roughness <= MIRROR_ROUGHNESS_THRESHOLD && primary_surface.material.metallic > 0.9999 {
            if ray_hit.material.roughness <= MIRROR_ROUGHNESS_THRESHOLD && ray_hit.material.metallic > 0.9999 {
                mirror_rotations = mirror_rotations * reflection_matrix(ray_hit.world_normal);
            } else {
                psr_finished = true;
                replace_primary_surface(pixel_id, ray_hit, mirror_rotations, primary_surface.world_position);
            }
        }
}

        if has_zero_scattering(ray_hit.material) { break; }

        // Two-sided leaf radiance cannot terminate in the one-sided cache.
        // The incoming emission/MIS and PSR above remain owned by this path;
        // continue scattering with the bounded two-sided surface estimator.
        if ray_hit.material.diffuse_transmission > 0.0 || ray_hit.material.lommel {
            radiance += throughput * shade_surface_scattering(ray_hit, wo, rng);
            break;
        }

        if i >= 2u {
            cache_diffuse = true;
        } else if !cache_diffuse && path_roughness > DIFFUSE_GI_REUSE_ROUGHNESS_THRESHOLD {
            var rng_copy = *rng;
            let cell_size = get_cell_size(ray_hit.world_position, view.world_position, &rng_copy);
            cache_diffuse = ray.t > sqrt(3.0) * cell_size;
        }
        if cache_diffuse {
            radiance += throughput * cached_diffuse_scattering(ray_hit, wo, ray.t, rng);
        }

        // Only an uninterrupted sharp reflection can resolve nested mirror images.
        let sharp_surface = ray_hit.material.roughness <= MIRROR_ROUGHNESS_THRESHOLD;
        let limit = select(max_glossy_hits, max_mirror_hits, sharp_chain && sharp_surface);
        let last = i + 1u >= limit || segments == max_segments;
        let direct = select(has_continuous_scattering(ray_hit.material),
            ray_hit.material.roughness > MIRROR_ROUGHNESS_THRESHOLD, cache_diffuse);
        if direct {
            radiance += throughput * sample_glossy_direct(ray_hit, wo, cache_diffuse, last, rng);
        }
        if last { break; }
        let next = sample_brdf_lobes(wo, ray_hit.world_normal, ray_hit.material, cache_diffuse, rng);
        throughput *= next.throughput;
        if all(throughput <= vec3(0.0)) { break; }
@if(RAY_MATERIAL_FOOTPRINTS) {
        cone = scatter_ray_cone(cone, ray_hit.normal_spread, next.sampled_roughness);
}
        wi = next.wi;
        ray_origin = offset_thin_glass_ray(ray_hit.world_position, ray_hit.geometric_world_normal, wi, RAY_T_MIN);
        p_bounce = next.solid_angle_pdf;
        path_roughness += next.sampled_roughness;
        previous_scatter_position = ray_hit.world_position;
        delta_reflection = next.is_delta;
        sharp_chain = sharp_chain && next.is_delta;
        analytic_owned = next.is_delta;
        i += 1u;

        if !apply_russian_roulette(&throughput, i, rand_u(rng)) { break; }
    }

    return radiance;
}

// The cell stores cosine-integrated incident radiance (irradiance). Under its
// direction-independent approximation, a cosine sample integrates the actual
// coated diffuse BRDF. evaluate_diffuse_brdf already includes the cosine and 1/pi.
fn cached_diffuse_scattering(hit: ResolvedRayHitFull, wo: vec3f, ray_t: f32, rng: ptr<function, u32>) -> vec3f {
    if hit.material.metallic >= 1.0 || all(hit.material.base_color <= vec3f(0.0)) { return vec3f(0.0); }
    let normal = view_facing_normal(hit.world_normal, wo);
    let wi = sample_cosine_hemisphere(normal, rng);
    let cosine = dot(normal, wi);
    if cosine < 0.0001 { return vec3f(0.0); }
    let diffuse = evaluate_diffuse_brdf(wo, wi, normal, hit.material) / cosine;
    return diffuse * query_world_cache(hit.world_position, hit.geometric_world_normal,
        view.world_position, ray_t, WORLD_CACHE_CELL_LIFETIME, rng);
}

fn sample_glossy_direct(hit: ResolvedRayHitFull, wo: vec3f, specular_only: bool, last: bool, rng: ptr<function, u32>) -> vec3f {
@if(RAY_MATERIAL_FOOTPRINTS) {
    let shadow = sample_light_footprint(hit.world_position, hit.world_normal, hit.geometric_world_normal, hit.ray_cone.x, rng);
}
@if(!RAY_MATERIAL_FOOTPRINTS) {
    let shadow = sample_random_light_transmitted(hit.world_position, hit.world_normal, hit.geometric_world_normal, rng);
}
    let light = shadow.light;
    let normal = view_facing_normal(hit.world_normal, wo);
    var brdf: vec3f;
    var pdf = 0.0;
    let compete = light.brdf_rays_can_hit && !last;
    if specular_only {
        brdf = evaluate_specular_brdf(wo, light.wi, normal, hit.material);
        if compete { pdf = specular_brdf_pdf(wo, light.wi, normal, hit.material.roughness); }
    } else {
        brdf = evaluate_brdf(wo, light.wi, normal, hit.material);
        if compete { pdf = evaluate_brdf_pdf(wo, light.wi, normal, hit.material); }
    }
    var weight = 1.0;
    if compete { weight = power_heuristic(light.solid_angle_pdf, pdf * shadow.continuation_probability); }
    return weight * light.radiance * light.inverse_pdf * brdf;
}

fn emissive_mis_weight(delta: bool, i: u32, initial_roughness: f32, p_bounce: f32, ray_hit: ResolvedRayHitFull, previous_position: vec3<f32>) -> f32 {
    if delta { return 1.0; }
    if i == 0u {
        if initial_roughness <= SPECULAR_GI_FOR_DI_ROUGHNESS_THRESHOLD { return 1.0; }
        if initial_roughness > DIFFUSE_GI_REUSE_ROUGHNESS_THRESHOLD { return 0.0; }
    }
    return power_heuristic(p_bounce, random_emissive_light_solid_angle_pdf(ray_hit, previous_position));
}

// https://en.wikipedia.org/wiki/Householder_transformation
@if((DLSS_RR_GUIDE_BUFFERS))
fn reflection_matrix(plane_normal: vec3f) -> mat3x3<f32> {
    // N times Nᵀ.
    let n_nt = mat3x3<f32>(
        plane_normal * plane_normal.x,
        plane_normal * plane_normal.y,
        plane_normal * plane_normal.z,
    );
    let identity_matrix = mat3x3<f32>(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
    return identity_matrix - n_nt * 2.0;
}

@if((DLSS_RR_GUIDE_BUFFERS))
fn replace_primary_surface(pixel_id: vec2<u32>, ray_hit: ResolvedRayHitFull, mirror_rotations: mat3x3<f32>, primary_surface_world_position: vec3<f32>) {
    // Simplification: Apply all rotations in the chain around the first mirror, rather than applying each rotation around its respective mirror
    let virtual_position = (mirror_rotations * (ray_hit.world_position - primary_surface_world_position)) + primary_surface_world_position;
    let virtual_previous_frame_position = (mirror_rotations * (ray_hit.previous_frame_world_position - primary_surface_world_position)) + primary_surface_world_position;
    let specular_motion_vector = surface_motion_vector(virtual_position, virtual_previous_frame_position, view, previous_view);

    let F0 = calculate_F0(ray_hit.material.base_color, ray_hit.material.metallic, vec3(ray_hit.material.reflectance));
    let wo = normalize(view.world_position - virtual_position);
    let virtual_normal = normalize(mirror_rotations * ray_hit.world_normal);

    textureStore(specular_motion_vectors, pixel_id, vec4(specular_motion_vector, vec2(0.0)));
    textureStore(diffuse_albedo, pixel_id, vec4(calculate_diffuse_color(ray_hit.material.base_color, ray_hit.material.metallic, 0.0, 0.0), 0.0));
    textureStore(specular_albedo, pixel_id, vec4(env_brdf_approx2(F0, ray_hit.material.roughness, virtual_normal, wo), 0.0));
    textureStore(normal_roughness, pixel_id, vec4(virtual_normal, ray_hit.material.perceptual_roughness));
}
