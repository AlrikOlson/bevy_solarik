import bevy_solarik::scene::fog::{segment_transmission, sky_through_segment};
@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::raytracing_scene_bindings::trace_glass_ray_filtered;
@if(UNTEXTURED_TRIANGLES || OPAQUE_TRANSPORT) import bevy_solarik::scene::raytracing_scene_bindings::{constant_absorber, constant_emitter_radiance};
@if(VIEW_LIGHT_PROPOSALS) import bevy_solarik::realtime::presample_light_tiles::sample_view_light;
import bevy_solarik::realtime::mirror_motion::{MIRROR_READY, MIRROR_TEXTURED_EMISSION};
import bevy_solarik::realtime::opaque_sampling::shading_pixel;
import bevy_solarik::realtime::camera_visibility::{raster_hidden, raster_incident_medium};
import bevy_solarik::scene::brdf::has_zero_scattering;
import bevy_solarik::scene::solid_boundary::{medium_at, sample_solid};
import bevy_solarik::scene::raytracing_scene_bindings::MATERIAL_FLAG_SOLID_DIELECTRIC;
import bevy_solarik::filtered_canopy_scene::forest_set_seed;
import bevy_solarik::scene::scene_hit::scene_hit_is_miss;
@if(DLSS_RR_GUIDE_BUFFERS) import bevy_solarik::realtime::mirror_motion::{MirrorPath, VirtualSurface, first_mirror, append_mirror, terminal_surface, is_mirror};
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
import bevy_solarik::scene::sky_light::{sky_light_share, sky_ray_weight, sample_scene_light};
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
import bevy_solarik::scene::raytracing_scene_bindings::ResolvedRayHitFull;
import bevy_solarik::scene::raytracing_scene_bindings::RAY_T_MIN;
import bevy_solarik::scene::raytracing_scene_bindings::ray_max_distance;
import bevy_solarik::scene::raytracing_scene_bindings::MIRROR_ROUGHNESS_THRESHOLD;
import bevy_solarik::realtime::world_cache_query::query_world_cache_with_support;
import bevy_solarik::realtime::world_cache_query::get_cell_size;
import bevy_solarik::realtime::world_cache_query::WORLD_CACHE_CELL_LIFETIME;
import bevy_solarik::realtime::surface_light::{SurfaceLight, light_factors, add_light};
import bevy_solarik::realtime::realtime_bindings::gbuffer;
import bevy_solarik::realtime::realtime_bindings::depth_buffer;
import bevy_solarik::realtime::realtime_bindings::view;
import bevy_solarik::realtime::realtime_bindings::attachment_pixel;

@if((DLSS_RR_GUIDE_BUFFERS)) import bevy_solarik::realtime::realtime_bindings::diffuse_albedo;
@if((DLSS_RR_GUIDE_BUFFERS)) import bevy_solarik::realtime::realtime_bindings::specular_albedo;
@if((DLSS_RR_GUIDE_BUFFERS)) import bevy_solarik::realtime::realtime_bindings::normal_roughness;
@if((DLSS_RR_GUIDE_BUFFERS)) import bevy_solarik::realtime::realtime_bindings::specular_motion_vectors;
@if((DLSS_RR_GUIDE_BUFFERS)) import bevy_solarik::realtime::realtime_bindings::dlss_rr_depth;
@if((DLSS_RR_GUIDE_BUFFERS)) import bevy_solarik::realtime::resolve_dlss_rr_textures::env_brdf_approx2;

enable wgpu_ray_query;

@if(NATIVE_MIRROR_SAMPLING) @group(1) @binding(31) var mirror_guides: texture_2d<u32>;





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
    if surface.material.roughness > DIFFUSE_GI_REUSE_ROUGHNESS_THRESHOLD { return; }
    let wo_unnormalized = view.world_position - surface.world_position;
    let wo_length = length(wo_unnormalized);
    let wo = camera_outgoing(surface.world_position, view.view_from_world, view.clip_from_view);

@if(NATIVE_MIRROR_SAMPLING) {
    if (settings.reconstruct & 2u) != 0u && surface.material.metallic == 1.0
        && surface.material.roughness <= MIRROR_ROUGHNESS_THRESHOLD && !surface.material.lommel
        && (textureLoad(mirror_guides, global_id.xy, 0).w & MIRROR_READY) != 0u { return; }
}
    var radiance: vec3<f32>;
    var footprint_samples = select(1u, 4u, settings.samples_per_pixel > 1u);
@if(NATIVE_MIRROR_SAMPLING) {
    if footprint_samples == 1u && (settings.reconstruct & 4u) != 0u && surface.material.roughness <= MIRROR_ROUGHNESS_THRESHOLD
        && (textureLoad(mirror_guides, global_id.xy, 0).w & MIRROR_TEXTURED_EMISSION) != 0u {
        footprint_samples = 2u;
    }
}
    // A sharp surface with several samples spreads them over the pixel's
    // footprint. Both ways of sampling trace their paths at the one call
    // below: the driver compiles a copy of the whole path tracer for each
    // call site that reaches it.
    let footprint = footprint_samples > 1u && surface.material.roughness <= MIRROR_ROUGHNESS_THRESHOLD;
    var count = footprint_samples;
    var incident = vec4f(0.0);
    if !footprint {
        count = select(1u, lighting_sample_count(pixel_angle(view.clip_from_view, view.main_pass_viewport.w)),
            settings.reconstruct != 0u && surface.material.roughness > MIRROR_ROUGHNESS_THRESHOLD);
        incident = raster_incident_medium(global_id.xy, settings.visibility_flags, dot(wo, surface.world_normal) > 0.0);
    }
    for (var i = 0u; i < count; i++) {
        var origin = ReflectionOrigin(surface, wo, wo_length);
        if footprint { origin = reflection_footprint_origin(global_id.xy, depth, surface, count, i, &rng); }
        radiance += trace_primary_specular(global_id.xy, origin.surface, origin.outgoing, origin.distance,
            select(1.0, 2.0, footprint), incident, &rng);
    }
    radiance /= f32(count);
    let factors = light_factors(surface.material, surface.world_normal, wo);
    add_light(global_id.xy, SurfaceLight(vec3f(0.0), radiance / factors.specular));
}

fn unproject_sample(ndc: vec2f, depth: f32) -> vec3f {
    let h = view.world_from_clip * vec4f(ndc, depth, 1.0);
    return h.xyz / h.w;
}

// The G-buffer owns primary visibility and all other lighting terms. Only
// transfer the specular origin/normal to a nearby sample on a compatible
// surface. At a depth or material boundary retain the raster primary.
//
// Returns where sample `index` of `count` starts its reflection; the caller traces it.
fn reflection_footprint_origin(pixel: vec2u, depth: f32, center: ResolvedGPixel, count: u32, index: u32, rng: ptr<function,u32>) -> ReflectionOrigin {
    let pixel_to_ndc = vec2f(2.0, -2.0) / view.main_pass_viewport.zw;
    let center_ndc = (vec2f(pixel) + 0.5) * pixel_to_ndc + vec2f(-1.0, 1.0);
    let pixel_width = distance(center.world_position, unproject_sample(center_ndc + pixel_to_ndc, depth));
    let center_outgoing = normalize(unproject_sample(center_ndc, 1.0) - unproject_sample(center_ndc, 0.5));
    // The first frame of new emissive detail samples opposite quadrants. Rotate
    // the diagonal across pixels and frames. The four-sample mode visits all four.
    let parity = (pixel.x + pixel.y + settings.frame_index) & 1u;
    let quadrant = select(index, (3u * index) ^ parity, count == 2u);
    let stratum = vec2f(f32(quadrant & 1u), f32(quadrant >> 1u));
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
    return ReflectionOrigin(surface, outgoing, distance(view.world_position, surface.world_position));
}

// The surface point a reflection path starts at, the direction back to the
// camera and the distance from the camera.
struct ReflectionOrigin {
    surface: ResolvedGPixel,
    outgoing: vec3f,
    distance: f32,
}

fn trace_primary_specular(pixel: vec2u, surface: ResolvedGPixel, wo: vec3f, distance: f32, samples_per_axis: f32, incident: vec4f, rng: ptr<function, u32>) -> vec3f {
    let next = sample_specular_brdf(wo, surface.world_normal, surface.material, rng);
    if all(next.throughput <= vec3(0.0)) { return vec3(0.0); }
    // Give low-energy glossy lobes a bounded fraction of native shading work.
    // Delta paths keep every silhouette. Surviving continuous paths carry their reciprocal probability.
    var weight = next.throughput;
    let angle = pixel_angle(view.clip_from_view, view.main_pass_viewport.w);
    if settings.reconstruct != 0u && !next.is_delta && angle > 0.0 && angle <= 0.00125 {
        let peak = max(weight.x, max(weight.y, weight.z));
        let probability = clamp(4.0 * peak, 0.25, 1.0);
        if probability < 1.0 && rand_f(rng) >= probability { return vec3f(0.0); }
        weight /= probability;
    }
    return weight * trace_glossy_in_medium(pixel, surface, distance, next.wi,
        next.solid_angle_pdf, next.is_delta, samples_per_axis, incident, samples_per_axis == 1.0, rng);
}

fn trace_glossy_path(pixel_id: vec2<u32>, primary_surface: ResolvedGPixel, initial_ray_t: f32, initial_wi: vec3<f32>, initial_p_bounce: f32, initial_is_delta: bool, samples_per_axis: f32, rng: ptr<function, u32>) -> vec3<f32> {
    return trace_glossy_in_medium(pixel_id, primary_surface, initial_ray_t, initial_wi,
        initial_p_bounce, initial_is_delta, samples_per_axis, vec4f(0.0), false, rng);
}

fn trace_glossy_in_medium(pixel_id: vec2<u32>, primary_surface: ResolvedGPixel, initial_ray_t: f32, initial_wi: vec3<f32>, initial_p_bounce: f32, initial_is_delta: bool, samples_per_axis: f32, incident: vec4f, primary_guide: bool, rng: ptr<function, u32>) -> vec3<f32> {
    var radiance = vec3(0.0);
    var throughput = vec3(1.0);

    var ray_origin = primary_surface.world_position + (primary_surface.world_normal * RAY_T_MIN);
    var wi = initial_wi;
@if(OPAQUE_TRANSPORT) { let medium = vec4f(0.0,0.0,0.0,1.0); }
@if(!OPAQUE_TRANSPORT) {
    var medium = incident;
    if medium.w == 0.0 { medium = medium_at(ray_origin); }
}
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
    var mirrors: MirrorPath;
    var guide = primary_guide && initial_is_delta && is_mirror(primary_surface.material);
    if guide {
        mirrors = first_mirror(pixel_id, primary_surface.world_position, primary_surface.world_normal);
        guide = mirrors.identity != 0u;
    }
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
            // The ray left the scene: it sees the sky. The sky's radiance
            // takes the weight that a hit on an emitting mesh takes here.
            let sky_weight = sky_mis_weight(delta_reflection, i, primary_surface.material.roughness, p_bounce, wi);
            radiance += throughput * sky_weight * sky_through_segment(medium, ray_origin, wi);
            break;
        }
@if(RAY_MATERIAL_FOOTPRINTS) {
        cone = advance_ray_cone(cone, ray.t);
}
        throughput *= segment_transmission(medium, ray_origin, wi, ray.t);
        let material = scene_hit_material(ray);
@if(!OPAQUE_TRANSPORT) {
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
            guide = false;
}
            continue;
        }
}
@if(UNTEXTURED_TRIANGLES || OPAQUE_TRANSPORT) {
        var terminal_guide = false;
@if(DLSS_RR_GUIDE_BUFFERS) {
        terminal_guide = guide;
}
        if !terminal_guide && delta_reflection && constant_absorber(material) {
            radiance += throughput * constant_emitter_radiance(ray, material, -wi);
            break;
        }
}
@if(RAY_MATERIAL_FOOTPRINTS) {
        let ray_hit = resolve_ray_hit_filtered(ray, wi, cone);
}
@if(!(RAY_MATERIAL_FOOTPRINTS)) {
        let ray_hit = resolve_ray_hit_full(ray);
}
@if(!OPAQUE_TRANSPORT) {
        if (material.flags & MATERIAL_FLAG_DIFFUSE_BLEND) != 0u {
@if(DLSS_RR_GUIDE_BUFFERS) {
            guide = false;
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
            radiance += throughput * emission_weight * alpha * emitted_radiance(ray_hit, -wi);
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
            guide = false;
}
            continue;
        }
        glass_interactions = 0u;
}

        let wo = -wi;

        // Add emissive contribution
        let mis_weight = emissive_mis_weight(delta_reflection, i, primary_surface.material.roughness, p_bounce, ray_hit, previous_scatter_position);
        radiance += throughput * mis_weight * emitted_radiance(ray_hit, -wi);

@if(DLSS_RR_GUIDE_BUFFERS) {
        if guide {
            if is_mirror(ray_hit.material) {
                mirrors = append_mirror(mirrors, ray, ray_hit);
                guide = mirrors.identity != 0u;
            } else {
                let terminal = terminal_surface(mirrors, ray, ray_hit);
                if terminal.key != 0u {
                    replace_primary_surface(pixel_id, ray_hit, terminal);
                }
                guide = false;
            }
        }
}

        if has_zero_scattering(ray_hit.material) { break; }

        // Two-sided leaf radiance cannot terminate in the one-sided cache.
        // The incoming emission/MIS and PSR above remain owned by this path;
        // continue scattering with the bounded two-sided surface estimator.
        //
        // That estimator also ends a path whose cache cell is not available.
        // Both cases reach it at the one call below, because the driver
        // compiles a copy of the estimator for each call site.
        var ends_in_scattering = ray_hit.material.diffuse_transmission > 0.0 || ray_hit.material.lommel;
        if !ends_in_scattering {
            if i >= 2u {
                cache_diffuse = true;
            } else if !cache_diffuse && path_roughness > DIFFUSE_GI_REUSE_ROUGHNESS_THRESHOLD {
                var rng_copy = *rng;
                let cell_size = get_cell_size(ray_hit.world_position, view.world_position, &rng_copy);
                cache_diffuse = ray.t > sqrt(3.0) * cell_size;
            }
            if cache_diffuse {
                let scatter = cached_diffuse_scattering(ray_hit, wo, ray.t, rng);
                radiance += throughput * scatter.rgb;
                ends_in_scattering = scatter.w > 0.0;
            }
        }
        if ends_in_scattering {
            radiance += throughput * shade_surface_scattering(ray_hit, wo, rng);
            break;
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
fn cached_diffuse_scattering(hit: ResolvedRayHitFull, wo: vec3f, ray_t: f32, rng: ptr<function, u32>) -> vec4f {
    if hit.material.metallic >= 1.0 || all(hit.material.base_color <= vec3f(0.0)) { return vec4f(0.0); }
    let normal = view_facing_normal(hit.world_normal, wo);
    let wi = sample_cosine_hemisphere(normal, rng);
    let cosine = dot(normal, wi);
    if cosine < 0.0001 { return vec4f(0.0); }
    let cached = query_world_cache_with_support(hit.world_position, hit.geometric_world_normal,
        view.world_position, ray_t, WORLD_CACHE_CELL_LIFETIME, rng);
    if cached.w < -1.0 {
        // Pool pressure: a `w` of 1 asks the caller to evaluate the hit with
        // the full estimator and end the path, so that estimator's direct
        // and glossy terms are counted once.
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }
    let diffuse = evaluate_diffuse_brdf(wo, wi, normal, hit.material) / cosine;
    return vec4f(diffuse * cached.rgb, 0.0);
}

fn sample_glossy_direct(hit: ResolvedRayHitFull, wo: vec3f, specular_only: bool, last: bool, rng: ptr<function, u32>) -> vec3f {
@if(VIEW_LIGHT_PROPOSALS) {
@if(RAY_MATERIAL_FOOTPRINTS) { let diameter = hit.ray_cone.x; }
@if(!RAY_MATERIAL_FOOTPRINTS) { let diameter = 0.0; }
    let shadow = sample_view_light(hit.world_position, hit.world_normal, hit.geometric_world_normal, diameter, view_facing_normal(hit.world_normal, wo), rng);
}
@if(!VIEW_LIGHT_PROPOSALS && RAY_MATERIAL_FOOTPRINTS) {
    let shadow = sample_scene_light(hit.world_position, hit.world_normal, hit.geometric_world_normal, hit.ray_cone.x, rng);
}
@if(!VIEW_LIGHT_PROPOSALS && !RAY_MATERIAL_FOOTPRINTS) {
    let shadow = sample_scene_light(hit.world_position, hit.world_normal, hit.geometric_world_normal, 0.0, rng);
}
    let light = shadow.light;
    if all(light.radiance == vec3f(0.0)) { return vec3f(0.0); }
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

// The weight of the sky's radiance on a ray of this path that leaves the
// scene in the direction `wi`: the weight that `emissive_mis_weight` gives a
// hit on an emitting mesh, with the density of sky samples in place of the
// mesh's. 1 where the sky image is not sampled as a light (`sky_light.wesl`).
fn sky_mis_weight(delta: bool, i: u32, initial_roughness: f32, p_bounce: f32, wi: vec3f) -> f32 {
    if delta || sky_light_share() == 0.0 { return 1.0; }
    if i == 0u {
        if initial_roughness <= SPECULAR_GI_FOR_DI_ROUGHNESS_THRESHOLD { return 1.0; }
        if initial_roughness > DIFFUSE_GI_REUSE_ROUGHNESS_THRESHOLD { return 0.0; }
    }
    return sky_ray_weight(p_bounce, wi);
}

@if(DLSS_RR_GUIDE_BUFFERS)
fn replace_primary_surface(pixel_id: vec2u, ray_hit: ResolvedRayHitFull, surface: VirtualSurface) {
    let F0 = calculate_F0(ray_hit.material.base_color, ray_hit.material.metallic, vec3(ray_hit.material.reflectance));
    let wo = normalize(view.world_position - surface.position);
    let virtual_normal = surface.normal;
    textureStore(dlss_rr_depth, pixel_id, vec4f(surface.depths.x));
    textureStore(specular_motion_vectors, pixel_id, vec4f(surface.motion, 0.0, 0.0));
    textureStore(diffuse_albedo, pixel_id, vec4(calculate_diffuse_color(ray_hit.material.base_color, ray_hit.material.metallic, 0.0, 0.0), 0.0));
    textureStore(specular_albedo, pixel_id, vec4(env_brdf_approx2(F0, ray_hit.material.roughness, virtual_normal, wo), 0.0));
    textureStore(normal_roughness, pixel_id, vec4(virtual_normal, ray_hit.material.perceptual_roughness));
}
