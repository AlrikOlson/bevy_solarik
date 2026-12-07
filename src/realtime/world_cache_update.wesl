import bevy_solarik::realtime::history_confidence::HISTORY_CONFIDENCE;
import bevy_solarik::realtime::light_change::{frame_light_change, light_change_relights_cache};
import bevy_solarik::realtime::surface_path::shade_surface_scattering;
@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::raytracing_scene_bindings::{trace_surface_ray, advance_ray_cone};
@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::sampling::trace_light_footprint;
import bevy_solarik::realtime::realtime_bindings::world_cache;
import bevy_solarik::filtered_canopy_scene::forest_set_seed;
import bevy_solarik::scene::scene_hit::scene_hit_is_miss;
@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::raytracing_scene_bindings::primary_ray_cone;
@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::raytracing_scene_bindings::resolve_ray_hit_filtered;
import bevy_core_pipeline::tonemapping::tonemapping_luminance as luminance;
import bevy_pbr::render::utils::rand_f;
import bevy_pbr::render::utils::rand_range_u;
import bevy_pbr::render::utils::sample_cosine_hemisphere;
import bevy_render::maths::PI;
import bevy_render::view::View;
import bevy_solarik::realtime::presample_light_tiles::{resolved_light_proposal, light_tile_count};
import bevy_solarik::scene::sampling::calculate_resolved_light_contribution;
import bevy_solarik::scene::sampling::trace_light_transmission_with_support;
import bevy_solarik::scene::sampling::trace_shadow_transmission_impl;
import bevy_solarik::scene::raytracing_scene_bindings::trace_ray;
import bevy_solarik::scene::raytracing_scene_bindings::resolve_ray_hit_full;
import bevy_solarik::scene::raytracing_scene_bindings::sample_sky;
import bevy_solarik::scene::sky_light::{sky_ray_weight, sky_sample_weight, sky_light_share};
import bevy_solarik::scene::sampling::LIGHT_SAMPLE_SKY;
import bevy_solarik::scene::raytracing_scene_bindings::RAY_T_MIN;
import bevy_solarik::scene::raytracing_scene_bindings::ray_max_distance;
import bevy_solarik::realtime::world_cache_priority::selected_world_cache_cell_count;
import bevy_solarik::realtime::world_cache_priority::PRIORITY_UPDATED_COUNT;
import bevy_solarik::realtime::world_cache_query::WORLD_CACHE_MAX_TEMPORAL_SAMPLES;
import bevy_solarik::realtime::world_cache_query::WORLD_CACHE_DIRECT_LIGHT_SAMPLE_COUNT;
import bevy_solarik::realtime::world_cache_query::WORLD_CACHE_MAX_GI_RAY_DISTANCE;
import bevy_solarik::realtime::world_cache_query::CELL_DIAGONAL_EDGES;
import bevy_solarik::realtime::realtime_bindings::WORLD_CACHE_CELL_UPDATES_SOFT_CAP;
import bevy_solarik::realtime::world_cache_query::query_two_sided_world_cache_with_support;
import bevy_solarik::realtime::realtime_bindings::view;
import bevy_solarik::realtime::realtime_bindings::constants;
import bevy_solarik::realtime::realtime_bindings::world_cache_active_cells_count;
import bevy_solarik::realtime::realtime_bindings::world_cache_b;
import bevy_solarik::scene::brdf::{view_facing_normal, specular_albedo, sample_specular_brdf, evaluate_specular_brdf, evaluate_diffuse_brdf, has_zero_scattering};
import bevy_solarik::scene::coating::coating_sample;
import bevy_solarik::scene::raytracing_scene_bindings::{emitted_radiance, ResolvedRayHitFull};
import bevy_solarik::scene::thin_glass::offset_thin_glass_ray;

enable wgpu_ray_query;




@compute @workgroup_size(64, 1, 1)
fn sample_di(@builtin(workgroup_id) workgroup_id: vec3<u32>, @builtin(global_invocation_id) active_cell_id: vec3<u32>) {
    if active_cell_id.x >= selected_world_cache_cell_count() { return; }

    let record = world_cache.work_indices[active_cell_id.x];
    take_offered_point(record);
    let cell_index = world_cache.records[record].hash_slot;
    let geometry_data = world_cache.records[record].geometry;
    var rng = cell_index + constants.frame_index;
    forest_set_seed(vec2u(cell_index,constants.frame_index^0x4173bda1u));

    let new_radiance = sample_random_light_ris(geometry_data.world_position, geometry_data.world_normal, workgroup_id.xy, &rng);

    world_cache.active_cells_new_radiance[active_cell_id.x] = new_radiance;
}

@compute @workgroup_size(64, 1, 1)
fn sample_gi(@builtin(workgroup_id) workgroup_id: vec3<u32>, @builtin(global_invocation_id) active_cell_id: vec3<u32>) {
    if active_cell_id.x >= selected_world_cache_cell_count() { return; }

    let record = world_cache.work_indices[active_cell_id.x];
    let cell_index = world_cache.records[record].hash_slot;
    let geometry_data = world_cache.records[record].geometry;
    var rng = cell_index + constants.frame_index;
    forest_set_seed(vec2u(cell_index,constants.frame_index^0x79b4da17u));

    let ray_direction = sample_cosine_hemisphere(geometry_data.world_normal, &rng);
    // Traced to the end of the world so that geometry beyond the GI ray
    // distance is not mistaken for sky; such far hits contribute nothing, as
    // upstream's shorter ray had them.
@if(RAY_MATERIAL_FOOTPRINTS) {
    let receiver_cone = primary_ray_cone(view.clip_from_view, view.main_pass_viewport.zw, distance(view.world_position,geometry_data.world_position));
    let ray = trace_surface_ray(geometry_data.world_position + geometry_data.world_normal * RAY_T_MIN, ray_direction, ray_max_distance(), receiver_cone);
}
@if(!RAY_MATERIAL_FOOTPRINTS) {
    let ray = trace_ray(geometry_data.world_position + (geometry_data.world_normal * RAY_T_MIN), ray_direction, RAY_T_MIN, ray_max_distance(), RAY_FLAG_NONE);
}
    // trace_ray skips thin panes when finding the endpoint. Apply their energy
    // to this new cache sample once, excluding the endpoint itself.
    let connection_distance = select(ray.t - RAY_T_MIN, ray_max_distance(), scene_hit_is_miss(ray));
    var pending = world_cache.active_cells_new_radiance[active_cell_id.x];
    pending.w = max(pending.w, connection_distance + 2.0 * RAY_T_MIN);
    var incoming = vec3f(0.0);
    if scene_hit_is_miss(ray) {
        // Escaped to the sky: cosine sampling turns radiance into irradiance
        // with a factor of pi, the same units the cached direct light is in.
        // Where the sky image is sampled as a light (`sky_light.wesl`), this
        // ray shares the sky's light with the sky samples of `sample_di` by
        // the power heuristic; elsewhere the weight is 1.
        incoming = PI * sample_sky(ray_direction)
            * sky_ray_weight(dot(geometry_data.world_normal, ray_direction) / PI, ray_direction);
    } else if ray.t <= WORLD_CACHE_MAX_GI_RAY_DISTANCE {
@if(RAY_MATERIAL_FOOTPRINTS) {
        let cone = advance_ray_cone(receiver_cone, ray.t);
        let ray_hit = resolve_ray_hit_filtered(ray, ray_direction, cone);
}
@if(!(RAY_MATERIAL_FOOTPRINTS)) {
        let ray_hit = resolve_ray_hit_full(ray);
}
        let cell_life = atomicLoad(&world_cache.life[cell_index]) & 255u;
        let radiance = query_two_sided_world_cache_with_support(ray_hit.world_position, ray_hit.geometric_world_normal, ray_hit.material.diffuse_transmission, view.world_position, ray.t, cell_life, &rng);
        if radiance.w < -1.0 || (radiance.w < 0.0 && cache_light_discarded()) {
            // The old neighborhood has no current radiance. A cosine ray carries
            // pi times fresh outgoing scattering. Direct sampling owns emission.
            incoming = PI * shade_surface_scattering(ray_hit, -ray_direction, &rng);
            // The fallback traces several segments whose combined bounds are unknown.
            pending.w = bitcast<f32>(0x7f800000u);
        } else {
            let reflected = specular_bounce(ray_hit, -ray_direction, cell_life, workgroup_id.xy, &rng);
            incoming = cached_albedo(ray_hit, -ray_direction, false, &rng) * radiance.rgb + PI * reflected.rgb;
            pending.w = max(pending.w, distance(geometry_data.world_position, ray_hit.world_position) + max(radiance.w, reflected.w));
        }
    }
    if any(incoming != vec3f(0.0)) {
        let origin = geometry_data.world_position + geometry_data.world_normal * RAY_T_MIN;
        pending = vec4f(pending.rgb + incoming * trace_shadow_transmission_impl(origin, ray_direction, connection_distance, false).rgb, pending.w);
    }
    world_cache.active_cells_new_radiance[active_cell_id.x] = pending;
}

// The specular lobe's directional albedo above which `specular_bounce` always
// traces its ray. Below it the ray is traced with a probability equal to the
// albedo's share of this value, and its result is divided by that probability.
const SPECULAR_BOUNCE_FULL_ALBEDO: f32 = 0.25;

// The factor between the irradiance that the cache holds at `hit` and pi
// times the radiance that `hit` sends toward `wo`, under the cache's
// approximation that light arrives at `hit` evenly from all directions: the
// directional albedo of the coated diffuse lobe, estimated with one
// cosine-distributed direction, plus that of the specular lobe when
// `with_specular` is set. A surface whose diffuse light the coated lobe does
// not describe (particles, subsurface scattering, diffuse transmission)
// keeps its base colour.
fn cached_albedo(hit: ResolvedRayHitFull, wo: vec3f, with_specular: bool, rng: ptr<function, u32>) -> vec3f {
    let material = hit.material;
    if material.lommel || material.subsurface || material.diffuse_transmission > 0.0 { return material.base_color; }
    let normal = view_facing_normal(hit.world_normal, wo);
    let cosine_out = dot(normal, wo);
    if cosine_out < 0.0001 { return vec3f(0.0); }
    var albedo = vec3f(0.0);
    let wi = sample_cosine_hemisphere(normal, rng);
    let cosine_in = dot(normal, wi);
    if cosine_in >= 0.0001 { albedo = PI * evaluate_diffuse_brdf(wo, wi, normal, material) / cosine_in; }
    if with_specular {
        albedo += specular_albedo(coating_sample(cosine_out, material.perceptual_roughness, material.reflectance), material);
    }
    return albedo;
}

// Light proposals that `specular_bounce` resamples for its one shadow ray.
const SPECULAR_BOUNCE_LIGHT_PROPOSALS: u32 = 8u;

// Radiance that the specular lobe of `hit` sends toward `wo`, in rgb, and
// in w the length of the path beyond `hit` that supplied it. The cache holds
// irradiance, which describes the light that a diffuse lobe reflects; a
// mirror or a glossy surface reflects the light of a narrow cone of
// directions, so this function samples that cone:
//
// - `SPECULAR_BOUNCE_LIGHT_PROPOSALS` light proposals of the tile, resampled
//   by the light that the lobe would reflect from each, with one shadow ray:
//   the emitters, and the sky where it is sampled as a light. A mirror
//   reflects none of them, because no proposal lies in its one direction;
// - one ray drawn from the lobe for all other light. Where it leaves the
//   scene it takes a sky that is not sampled as a light. Where it hits a
//   surface it takes the cached irradiance there times the surface's diffuse
//   and specular directional albedo. The ray of a mirror also takes the
//   emission of the surface that it hits and a sky that is sampled as a light.
//
// The function runs with a probability that follows the lobe's directional
// albedo (`SPECULAR_BOUNCE_FULL_ALBEDO`), so a surface without a specular
// lobe costs nothing. The lobe keeps the material's roughness: with a
// roughness of at least 0.2 in its place, the cells of a wall that a metal
// floor of roughness 0.09 lights hold 10% less light
// (`cells_of_a_wall_lit_by_way_of_a_metal_floor_hold_the_path_traced_light`).
fn specular_bounce(hit: ResolvedRayHitFull, wo: vec3f, cell_life: u32, workgroup_id: vec2<u32>, rng: ptr<function, u32>) -> vec4f {
    let material = hit.material;
    if material.lommel || material.diffuse_transmission > 0.0 { return vec4f(0.0); }
    let normal = view_facing_normal(hit.world_normal, wo);
    let cosine_out = dot(normal, wo);
    if cosine_out < 0.0001 { return vec4f(0.0); }
    let albedo = specular_albedo(coating_sample(cosine_out, material.perceptual_roughness, material.reflectance), material);
    let survive = min(luminance(albedo) / SPECULAR_BOUNCE_FULL_ALBEDO, 1.0);
    if survive <= 0.0 || rand_f(rng) >= survive { return vec4f(0.0); }

    var radiance = vec3f(0.0);
    var reach = 0.0;
    var workgroup_rng = (workgroup_id.x * 5782582u) + workgroup_id.y;
    let tile = rand_range_u(light_tile_count(), &workgroup_rng) * 1024u;
    var weight_sum = 0.0;
    var selected = vec3f(0.0);
    var selected_target = 0.0;
    var selected_position = vec4f(0.0);
    var selected_wi = vec3f(0.0);
    for (var i = 0u; i < SPECULAR_BOUNCE_LIGHT_PROPOSALS; i++) {
        let proposal = resolved_light_proposal(tile + rand_range_u(1024u, rng));
        let light = calculate_resolved_light_contribution(proposal, hit.world_position, normal);
        let scattered = light.radiance * evaluate_specular_brdf(wo, light.wi, normal, material);
        let target_function = luminance(scattered);
        let resampling_weight = target_function * light.inverse_pdf / f32(SPECULAR_BOUNCE_LIGHT_PROPOSALS);
        weight_sum += resampling_weight;
        if resampling_weight > 0.0 && rand_f(rng) < resampling_weight / weight_sum {
            selected = scattered;
            selected_target = target_function;
            selected_position = proposal.world_position;
            selected_wi = light.wi;
        }
    }
    if selected_target > 0.0 {
        let shadow = trace_light_transmission_with_support(
            offset_thin_glass_ray(hit.world_position, hit.geometric_world_normal, selected_wi, RAY_T_MIN), selected_position);
        radiance += selected * (weight_sum / selected_target) * shadow.energy.rgb;
        reach = shadow.distance + RAY_T_MIN;
    }

    let next = sample_specular_brdf(wo, hit.world_normal, material, rng);
    if any(next.throughput > vec3f(0.0)) {
        let origin = offset_thin_glass_ray(hit.world_position, hit.geometric_world_normal, next.wi, RAY_T_MIN);
        let ray = trace_ray(origin, next.wi, RAY_T_MIN, ray_max_distance(), RAY_FLAG_NONE);
        let length = select(ray.t - RAY_T_MIN, ray_max_distance(), scene_hit_is_miss(ray));
        var incoming = vec3f(0.0);
        if scene_hit_is_miss(ray) {
            if next.is_delta || sky_light_share() == 0.0 { incoming = sample_sky(next.wi); }
        } else if ray.t <= WORLD_CACHE_MAX_GI_RAY_DISTANCE {
            let end = resolve_ray_hit_full(ray);
            if next.is_delta { incoming = emitted_radiance(end, -next.wi); }
            if !has_zero_scattering(end.material) {
                let cached = query_two_sided_world_cache_with_support(end.world_position, end.geometric_world_normal,
                    end.material.diffuse_transmission, view.world_position, ray.t, cell_life, rng);
                if cached.w >= 0.0 {
                    incoming += cached_albedo(end, -next.wi, true, rng) * cached.rgb / PI;
                    reach = max(reach, length + cached.w);
                }
            }
        }
        reach = max(reach, length);
        if any(incoming != vec3f(0.0)) {
            radiance += next.throughput * incoming * trace_shadow_transmission_impl(origin, next.wi, length, false).rgb;
        }
    }
    return vec4f(radiance / survive, reach);
}

// Moves the stored point and normal of the cell of `record` to the surface point and normal of
// one of the lookups that reached the cell since its last update (`offer_point` in
// world_cache_query.wesl), when there is one. No lookup runs in this dispatch.
fn take_offered_point(record: u32) {
    if atomicLoad(&world_cache.records[record].offer) == 0u { return; }
    world_cache.records[record].geometry.world_position = world_cache.records[record].offered_position;
    world_cache.records[record].geometry.world_normal = world_cache.records[record].offered_normal;
    atomicStore(&world_cache.records[record].offer, 0u);
}

// This frame resets the cache or discards its light after a large measured
// lighting change (light_change.wesl).
fn cache_light_discarded() -> bool {
    return (constants.reset & 1u) != 0u || light_change_relights_cache();
}

@compute @workgroup_size(64, 1, 1)
fn blend_new_samples(@builtin(global_invocation_id) active_cell_id: vec3<u32>) {
    let selected_count = selected_world_cache_cell_count();
    if active_cell_id.x >= selected_count { return; }

    let record = world_cache.work_indices[active_cell_id.x];
    let old_radiance = world_cache.records[record].radiance;
    let pending = world_cache.active_cells_new_radiance[active_cell_id.x];
    let new_radiance = pending.rgb;
    let luminance_delta = world_cache.records[record].luminance_delta;

    // https://bsky.app/profile/gboisse.bsky.social/post/3m5blga3ftk2a
    let sample_count = min(old_radiance.a + 1.0, WORLD_CACHE_MAX_TEMPORAL_SAMPLES);
    let update_probability = min(1.0, f32(WORLD_CACHE_CELL_UPDATES_SOFT_CAP) / f32(world_cache_active_cells_count));
    var blend_amount = cache_blend_amount(sample_count, luminance(old_radiance.rgb), luminance_delta, update_probability);
    if cache_light_discarded() {
        blend_amount = 1.0;
    } else if (constants.reset & HISTORY_CONFIDENCE) != 0u {
        // After a light or bounded geometry change, new samples replace at
        // least the fraction of the view's direct light that changed.
        blend_amount = max(blend_amount, frame_light_change());
    }

    let blended_radiance = mix(old_radiance.rgb, new_radiance, blend_amount);
    let blended_luminance_delta = select(mix(luminance_delta, luminance(blended_radiance) - luminance(old_radiance.rgb), 1.0 / 8.0), 0.0, cache_light_discarded());

    // Exponential history retains old contributions unless fully replaced.
    // Round support outward; nonfinite support deliberately fails local reuse.
    // The cell's diagonal is added because earlier and later updates trace from
    // other points of the cell (`take_offered_point`).
    let new_support = pending.w * 1.00001 + 0.01
        + CELL_DIAGONAL_EDGES * world_cache.records[record].cell_size;
    let old_support = world_cache.records[record].geometry.support_radius;
    world_cache.records[record].geometry.support_radius = select(
        max(old_support, new_support), new_support, blend_amount == 1.0);
    world_cache.records[record].radiance = vec4(blended_radiance, sample_count);
    world_cache.records[record].luminance_delta = blended_luminance_delta;
    world_cache.records[record].geometry.last_traced_frame = constants.render_frame;
    if active_cell_id.x % 64u == 0u {
        atomicAdd(&world_cache_b[PRIORITY_UPDATED_COUNT], min(64u, selected_count - active_cell_id.x));
    }
}

// Convert the history horizon from rendered frames to successful cell updates.
// Otherwise the update budget silently stretches history as the cache grows.
fn cache_blend_amount(sample_count: f32, old_luminance: f32, luminance_delta: f32, update_probability: f32) -> f32 {
    let alpha = abs(luminance_delta) / max(old_luminance, 0.001);
    let max_sample_count = mix(WORLD_CACHE_MAX_TEMPORAL_SAMPLES, 1.0, pow(saturate(alpha), 1.0 / 8.0));
    let frame_limited_samples = max(1.0, 16.0 * clamp(update_probability, 0.0, 1.0));
    return 1.0 / min(sample_count, min(max_sample_count, frame_limited_samples));
}

fn sample_random_light_ris(world_position: vec3<f32>, world_normal: vec3<f32>, workgroup_id: vec2<u32>, rng: ptr<function, u32>) -> vec4<f32> {
    var workgroup_rng = (workgroup_id.x * 5782582u) + workgroup_id.y;
    let light_tile_start = rand_range_u(light_tile_count(), &workgroup_rng) * 1024u;

    var weight_sum = 0.0;
    var selected_sample_radiance = vec3(0.0);
    var selected_sample_target_function = 0.0;
    var selected_sample_world_position = vec4(0.0);
    let mis_weight = 1.0 / f32(WORLD_CACHE_DIRECT_LIGHT_SAMPLE_COUNT);
    for (var i = 0u; i < WORLD_CACHE_DIRECT_LIGHT_SAMPLE_COUNT; i++) {
        let tile_sample = light_tile_start + rand_range_u(1024u, rng);
        let resolved_light_sample = resolved_light_proposal(tile_sample);
        let light_contribution = calculate_resolved_light_contribution(resolved_light_sample, world_position, world_normal);

        var contribution = light_contribution.radiance * saturate(dot(light_contribution.wi, world_normal));
        // A sample of the sky image takes the weight that complements the
        // cosine ray of `sample_gi`.
        if resolved_light_sample.world_position.w == LIGHT_SAMPLE_SKY {
            contribution *= sky_sample_weight(light_contribution.solid_angle_pdf, dot(light_contribution.wi, world_normal));
        }
        let target_function = luminance(contribution);
        let resampling_weight = mis_weight * (target_function * light_contribution.inverse_pdf);

        weight_sum += resampling_weight;

        if rand_f(rng) < resampling_weight / weight_sum {
            selected_sample_radiance = contribution;
            selected_sample_target_function = target_function;
            selected_sample_world_position = resolved_light_sample.world_position;
        }
    }

    var support_radius = 0.0;
    var unbiased_contribution_weight = 0.0;
    if any(selected_sample_radiance > vec3(0.0)) {
        let inverse_target_function = select(0.0, 1.0 / selected_sample_target_function, selected_sample_target_function > 0.0);
        unbiased_contribution_weight = weight_sum * inverse_target_function;

@if(RAY_MATERIAL_FOOTPRINTS) {
        let width = primary_ray_cone(view.clip_from_view, view.main_pass_viewport.zw, distance(view.world_position,world_position)).x;
        let shadow = trace_light_footprint(world_position + world_normal * RAY_T_MIN, selected_sample_world_position, width);
}
@if(!RAY_MATERIAL_FOOTPRINTS) {
        let shadow = trace_light_transmission_with_support(world_position + (world_normal * RAY_T_MIN), selected_sample_world_position);
}
        selected_sample_radiance *= shadow.energy.rgb;
        support_radius = shadow.distance + RAY_T_MIN;
    }

    return vec4(selected_sample_radiance * unbiased_contribution_weight, support_radius);
}
