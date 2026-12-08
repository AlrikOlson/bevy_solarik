import bevy_solarik::realtime::history_confidence::{HISTORY_CONFIDENCE, history_confidence};
import bevy_solarik::realtime::realtime_bindings::light_confidence;
@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::raytracing_scene_bindings::{trace_surface_ray, advance_ray_cone};
import bevy_solarik::realtime::realtime_bindings::sky_changed;
@if(UNTEXTURED_TRIANGLES || OPAQUE_TRANSPORT) import bevy_solarik::scene::raytracing_scene_bindings::{constant_absorber, scene_hit_material};
import bevy_solarik::realtime::opaque_sampling::{shading_pixel, spatial_source};
import bevy_solarik::realtime::gbuffer_utils::{mirror_pixel, previous_sample_pixel};
import bevy_solarik::realtime::camera_visibility::raster_hidden;
import bevy_solarik::scene::brdf::has_zero_scattering;
import bevy_solarik::filtered_canopy_scene::forest_set_seed;
import bevy_solarik::scene::scene_hit::scene_hit_is_miss;
@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::raytracing_scene_bindings::primary_ray_cone;
@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::raytracing_scene_bindings::resolve_ray_hit_filtered;
import bevy_core_pipeline::tonemapping::tonemapping_luminance as luminance;
import bevy_pbr::prepass::bindings::PreviousViewUniforms;
import bevy_pbr::render::utils::rand_f;
import bevy_pbr::render::utils::sample_disk;
import bevy_render::maths::PI;
import bevy_render::view::View;
import bevy_solarik::scene::brdf::{evaluate_diffuse_brdf, evaluate_specular_brdf};
import bevy_solarik::realtime::surface_path::shade_surface_scattering;
import bevy_solarik::realtime::sky_sampling::sample_sky_mixture;
import bevy_solarik::realtime::gbuffer_utils::{gpixel_resolve, camera_outgoing};
import bevy_solarik::realtime::gbuffer_utils::pixel_dissimilar;
import bevy_solarik::realtime::gbuffer_utils::permute_pixel;
import bevy_solarik::scene::sky_light::{sky_light_share, sample_scene_light};
import bevy_solarik::scene::sampling::shade_gi_connection;
import bevy_solarik::scene::sampling::balance_heuristic;
import bevy_solarik::scene::sampling::isnan;
import bevy_solarik::scene::raytracing_scene_bindings::trace_ray;
import bevy_solarik::scene::raytracing_scene_bindings::resolve_ray_hit_full;
import bevy_solarik::scene::raytracing_scene_bindings::sample_sky;
import bevy_solarik::scene::raytracing_scene_bindings::RAY_T_MIN;
import bevy_solarik::scene::raytracing_scene_bindings::ray_max_distance;
import bevy_solarik::realtime::world_cache_query::query_two_sided_world_cache_with_support;
import bevy_solarik::realtime::world_cache_query::WORLD_CACHE_CELL_LIFETIME;
import bevy_solarik::realtime::surface_light::{
    SurfaceLight, without_diffuse_factor, light_factors, add_light, sampling_colour, store_occluder_sample,
};
import bevy_solarik::realtime::realtime_bindings::gi_reservoirs_a;
import bevy_solarik::realtime::realtime_bindings::gi_reservoirs_b;
import bevy_solarik::realtime::realtime_bindings::gbuffer;
import bevy_solarik::realtime::realtime_bindings::depth_buffer;
import bevy_solarik::realtime::realtime_bindings::motion_vectors;
import bevy_solarik::realtime::gbuffer_utils::matching_previous_surface;
import bevy_solarik::realtime::gbuffer_utils::retain_surface;
import bevy_solarik::realtime::realtime_bindings::view;
import bevy_solarik::realtime::realtime_bindings::attachment_pixel;
import bevy_solarik::realtime::realtime_bindings::constants;
import bevy_solarik::realtime::realtime_bindings::{Reservoir, PackedReservoir};
import bevy_pbr::deferred::types::{pack_24bit_normal_and_flags, unpack_24bit_normal};
import bevy_render::utils::{octahedral_encode, octahedral_decode};
import bevy_solarik::realtime::specular_gi::DIFFUSE_GI_REUSE_ROUGHNESS_THRESHOLD;
@if((REGIONAL_HISTORY)) import bevy_solarik::scene::raytracing_scene_bindings::scene_support_is_valid;

// https://intro-to-restir.cwyman.org/presentations/2023ReSTIR_Course_Notes.pdf
enable wgpu_ray_query;




const SPATIAL_REUSE_RADIUS_PIXELS = 30.0;
const CONFIDENCE_WEIGHT_CAP = 8.0;
// Confidence limits influence, not lifetime. Bright old samples can keep winning.
const MAX_GI_SAMPLE_AGE = 16.0;
// Where a sample that escaped to the sky is said to sit: far enough along its
// ray that the resampling jacobians read as 1 and the neighbours' visibility
// re-trace covers the whole scene, and under ray_max_distance().
const SKY_SAMPLE_DISTANCE = 10000.0;

@compute @workgroup_size(8, 8, 1)
fn initial_and_temporal(@builtin(global_invocation_id) dispatch: vec3<u32>) {
    let global_id = vec3u(shading_pixel(dispatch.xy, constants.reset), 0u);
    if any(global_id.xy >= vec2u(view.main_pass_viewport.zw)) { return; }

    let pixel_index = global_id.x + global_id.y * u32(view.main_pass_viewport.z);
    var rng = pixel_index + constants.frame_index;
    forest_set_seed(vec2u(pixel_index,constants.frame_index^0x7a78b931u));

    let depth = textureLoad(depth_buffer, attachment_pixel(global_id.xy), 0);
    if depth == 0.0 || raster_hidden(global_id.xy, constants.reset) {
        gi_reservoirs_b[pixel_index] = PackedReservoir();
        return;
    }
    let packed = textureLoad(gbuffer, attachment_pixel(global_id.xy), 0);
    if mirror_pixel(packed) { return; }
    let surface = gpixel_resolve(packed, depth, global_id.xy, view.main_pass_viewport.zw, view.world_from_clip);
    if has_zero_scattering(surface.material) || (surface.material.metallic > 0.9999 && surface.material.roughness <= DIFFUSE_GI_REUSE_ROUGHNESS_THRESHOLD) {
        gi_reservoirs_b[pixel_index] = PackedReservoir();
        return;
    }

    // This frame's occluder sample (surface_light.wesl); negative when the
    // pixel drew no direction.
    var occluder = -1.0;
    let initial_reservoir = generate_initial_reservoir(surface.world_position, surface.world_normal, &rng, &occluder);
    if occluder >= 0.0 { store_occluder_sample(global_id.xy, occluder); }
@if(CAMERA_CACHE_SOURCE) {
    gi_reservoirs_b[pixel_index] = pack_reservoir(initial_reservoir);
}
@if(!CAMERA_CACHE_SOURCE) {
    let temporal = load_temporal_reservoir(global_id.xy, depth, surface.world_position, surface.world_normal);
    let merge_result = merge_reservoirs(initial_reservoir, surface.world_position, surface.world_normal, sampling_colour(surface.material.base_color) / PI,
        temporal.reservoir, temporal.world_position, temporal.world_normal, temporal.diffuse_brdf, &rng);

    gi_reservoirs_b[pixel_index] = pack_reservoir(merge_result.merged_reservoir);
}
}

@compute @workgroup_size(8, 8, 1)
fn spatial_and_shade(@builtin(global_invocation_id) dispatch: vec3<u32>) {
    let global_id = vec3u(shading_pixel(dispatch.xy, constants.reset), 0u);
    if any(global_id.xy >= vec2u(view.main_pass_viewport.zw)) { return; }

    let pixel_index = global_id.x + global_id.y * u32(view.main_pass_viewport.z);
    var rng = pixel_index + constants.frame_index;
    forest_set_seed(vec2u(pixel_index,constants.frame_index^0x17917811u));

    let depth = textureLoad(depth_buffer, attachment_pixel(global_id.xy), 0);
    let packed_surface = textureLoad(gbuffer, attachment_pixel(global_id.xy), 0);
    let visible_depth = select(depth, 0.0, raster_hidden(global_id.xy, constants.reset));
    if mirror_pixel(packed_surface) {
        // No light reservoirs exist for this surface. One invalid depth prevents temporal reads.
        retain_surface(global_id.xy, 0.0, packed_surface);
        return;
    }
    retain_surface(global_id.xy, visible_depth, packed_surface);
    if visible_depth == 0.0 {
        gi_reservoirs_a[pixel_index] = PackedReservoir();
        return;
    }
    let surface = gpixel_resolve(packed_surface, depth, global_id.xy, view.main_pass_viewport.zw, view.world_from_clip);
    if has_zero_scattering(surface.material) || (surface.material.metallic > 0.9999 && surface.material.roughness <= DIFFUSE_GI_REUSE_ROUGHNESS_THRESHOLD) {
        gi_reservoirs_a[pixel_index] = PackedReservoir();
        return;
    }

    let input_reservoir = unpack_reservoir(gi_reservoirs_b[pixel_index]);
    let spatial = load_spatial_reservoir(global_id.xy, depth, surface.world_position, surface.world_normal, &rng);
    let merge_result = merge_reservoirs(input_reservoir, surface.world_position, surface.world_normal, sampling_colour(surface.material.base_color) / PI,
        spatial.reservoir, spatial.world_position, spatial.world_normal, spatial.diffuse_brdf, &rng);
    var combined_reservoir = merge_result.merged_reservoir;

    // Endpoint radiance, age and unoccluded weights survive spatial reuse.
    gi_reservoirs_a[pixel_index] = pack_reservoir(combined_reservoir);

    let wo = camera_outgoing(surface.world_position, view.view_from_world, view.clip_from_view);
    // Both lobes use the same selected endpoint and its current visibility.
    let arriving = shade_gi_connection(surface.world_position, surface.world_normal, combined_reservoir.sample_point_world_position, combined_reservoir.radiance, combined_reservoir.unbiased_contribution_weight);
    var light = SurfaceLight(arriving * evaluate_diffuse_brdf(wo, merge_result.wi, surface.world_normal,
        without_diffuse_factor(surface.material)), vec3f(0.0));
    if surface.material.roughness > DIFFUSE_GI_REUSE_ROUGHNESS_THRESHOLD {
        light.specular = arriving * evaluate_specular_brdf(wo, merge_result.wi, surface.world_normal, surface.material)
            / light_factors(surface.material, surface.world_normal, wo).specular;
    }
    add_light(global_id.xy, light);
}


// One new indirect lighting sample of the surface point. `occluder` receives
// the point's occluder sample (surface_light.wesl): w / t for a ray of length t
// metres that hit a surface, where w is the cosine-weighted density of the
// ray's direction divided by the density it was drawn from, and 0 for a ray
// that left the scene or a direction below the surface.
fn generate_initial_reservoir(world_position: vec3<f32>, world_normal: vec3<f32>, rng: ptr<function, u32>,
    occluder: ptr<function, f32>) -> Reservoir {
    var reservoir = empty_reservoir();
@if(REGIONAL_HISTORY) {
    // Unknown path transport fails closed for bounded regional reuse.
    reservoir.support_radius = ray_max_distance();
}

    let direction_sample = sample_sky_mixture(world_normal, rng);
    let ray_direction = direction_sample.direction;
    // A full-sphere sky draw below the receiver has zero contribution.
    // Do not resample it: conditioning would change the mixture PDF.
    if dot(world_normal, ray_direction) <= 0.0 {
        *occluder = 0.0;
        reservoir.confidence_weight = 1.0;
        reservoir.sample_point_world_position = world_position + ray_direction * SKY_SAMPLE_DISTANCE;
        reservoir.sample_point_world_normal = -ray_direction;
        return reservoir;
    }
@if(RAY_MATERIAL_FOOTPRINTS) {
    let receiver_cone = primary_ray_cone(view.clip_from_view, view.main_pass_viewport.zw, distance(view.world_position,world_position));
    let ray = trace_surface_ray(world_position + world_normal * RAY_T_MIN, ray_direction, ray_max_distance(), receiver_cone);
}
@if(!RAY_MATERIAL_FOOTPRINTS) {
    let ray = trace_ray(world_position + (world_normal * RAY_T_MIN), ray_direction, RAY_T_MIN, ray_max_distance(), RAY_FLAG_NONE);
}

    if scene_hit_is_miss(ray) {
        *occluder = 0.0;
        // The ray left the scene: it sees the sky. The sample point is a far
        // point on the ray facing back at us, so reuse, the jacobian and the
        // neighbours' visibility test work as for any other sample; its
        // radiance is the sky's, already the outgoing radiance toward us.
        reservoir.sample_point_world_position = world_position + ray_direction * SKY_SAMPLE_DISTANCE;
        reservoir.sample_point_world_normal = -ray_direction;
        reservoir.confidence_weight = 1.0;
        // Where the sky image is sampled as a light (`scene/sky_light.wesl`),
        // the light samples of direct light own the sky's light at a camera
        // pixel, as they own an emitting mesh, and this sample is an endpoint
        // without radiance.
        if sky_light_share() == 0.0 {
            reservoir.radiance = sample_sky(ray_direction);
            reservoir.unbiased_contribution_weight = direction_sample.inverse_pdf;
        }
        return reservoir;
    }

    *occluder = dot(world_normal, ray_direction) / PI * direction_sample.inverse_pdf / max(ray.t, 1e-4);
@if(UNTEXTURED_TRIANGLES || OPAQUE_TRANSPORT) {
    // Direct lighting owns an emissive mesh. A black absorbing surface
    // with no emission still supplies a real, zero-radiance GI endpoint.
    let raw = scene_hit_material(ray);
    if constant_absorber(raw) && any(raw.emissive > vec3f(0.0)) { return reservoir; }
}
@if(RAY_MATERIAL_FOOTPRINTS) {
    let cone = advance_ray_cone(receiver_cone, ray.t);
    let sample_point = resolve_ray_hit_filtered(ray, ray_direction, cone);
}
@if(!(RAY_MATERIAL_FOOTPRINTS)) {
    let sample_point = resolve_ray_hit_full(ray);
}

    if any(sample_point.material.emissive != vec3(0.0)) {
        return reservoir;
    }

    reservoir.sample_point_world_position = sample_point.world_position;
    reservoir.sample_point_world_normal = sample_point.world_normal;
    if sample_point.material.diffuse_transmission > 0.0 {
        // One reservoir holds outgoing radiance for the sampled leaf side.
        // Use the physical plane for its Jacobian support: a tilted shading
        // normal must not let that radiance be reused across the leaf.
        let triangle_normal = sample_point.triangle_world_normal;
        reservoir.sample_point_world_normal = select(-triangle_normal, triangle_normal,
            dot(triangle_normal, world_position - sample_point.world_position) >= 0.0);
    }
    reservoir.confidence_weight = 1.0;

    // Particulate radiance depends on emission angle. It cannot be recovered
    // by multiplying cached hemisphere irradiance by a Lambert coefficient.
    // The path estimator shades such an endpoint, and an endpoint whose cache
    // entry is not filled, at the one call below: the driver compiles a copy
    // of the estimator for each call site.
    var shade_endpoint = sample_point.material.lommel;
@if(!(NO_WORLD_CACHE)) {
    var cached = vec4f(0.0);
    if !shade_endpoint {
        // A moving scene can invalidate entries before their deferred update.
        // Negative support means an unfilled entry, not a physically black result.
        cached = query_two_sided_world_cache_with_support(sample_point.world_position,
            sample_point.geometric_world_normal, sample_point.material.diffuse_transmission,
            view.world_position, ray.t, WORLD_CACHE_CELL_LIFETIME, rng);
        // Preserve transport through several canopy layers when animated
        // geometry invalidates entries faster than the deferred cache update.
        // This bounded estimator already includes the endpoint's BSDF.
        shade_endpoint = cached.w < 0.0;
    }
}
    if shade_endpoint {
        reservoir.radiance = shade_surface_scattering(sample_point,
            normalize(world_position - sample_point.world_position), rng);
        reservoir.unbiased_contribution_weight = direction_sample.inverse_pdf;
        return reservoir;
    }

@if(!(NO_WORLD_CACHE)) {
    reservoir.radiance = cached.rgb;
    reservoir.unbiased_contribution_weight = direction_sample.inverse_pdf;
@if(REGIONAL_HISTORY) {
    reservoir.support_radius = max(ray.t + RAY_T_MIN, cached.w) * 1.00001 + 0.01;
}
}
@if(NO_WORLD_CACHE) {
@if(RAY_MATERIAL_FOOTPRINTS) {
    let direct_lighting = sample_scene_light(sample_point.world_position, sample_point.world_normal, sample_point.geometric_world_normal, sample_point.ray_cone.x, rng).light;
}
@if(!RAY_MATERIAL_FOOTPRINTS) {
    let direct_lighting = sample_scene_light(sample_point.world_position, sample_point.world_normal, sample_point.geometric_world_normal, 0.0, rng).light;
}
    let light_cosine = dot(direct_lighting.wi, sample_point.world_normal);
    var diffuse_cosine = saturate(light_cosine);
    if sample_point.material.diffuse_transmission > 0.0 {
        let t = sample_point.material.diffuse_transmission;
        diffuse_cosine = abs(light_cosine) * select(1.0 - t, t, light_cosine < 0.0);
    }
    reservoir.radiance = direct_lighting.radiance * diffuse_cosine;
    reservoir.unbiased_contribution_weight = direct_lighting.inverse_pdf * direction_sample.inverse_pdf;
}

    let sample_point_diffuse_brdf = sample_point.material.base_color / PI;
    reservoir.radiance *= sample_point_diffuse_brdf;

    return reservoir;
}

fn load_temporal_reservoir(pixel_id: vec2<u32>, depth: f32, world_position: vec3<f32>, world_normal: vec3<f32>) -> NeighborInfo {
    let motion_vector = textureLoad(motion_vectors, attachment_pixel(pixel_id), 0).xy;
    let temporal_pixel_id_float = round(vec2<f32>(pixel_id) - (motion_vector * view.main_pass_viewport.zw));
    var point_temporal_pixel_id = vec2<u32>(temporal_pixel_id_float);

    // A bounded geometry change without measured confidence discards all temporal samples.
    let measured = (constants.reset & HISTORY_CONFIDENCE) != 0u;
    if sky_changed() || (constants.reset & 1u) != 0u || ((constants.reset & 6u) == 2u && !measured) {
        return NeighborInfo(empty_reservoir(), vec3(0.0), vec3(0.0), vec3(0.0));
    }

    if any(temporal_pixel_id_float < vec2(0.0)) || any(temporal_pixel_id_float >= view.main_pass_viewport.zw) {
        point_temporal_pixel_id = pixel_id;
    }

    let permuted_temporal_pixel_id = permute_pixel(point_temporal_pixel_id, constants.frame_index, view.main_pass_viewport.zw);
    var temporal = load_temporal_reservoir_inner(previous_sample_pixel(permuted_temporal_pixel_id), depth, world_position, world_normal);

    temporal.reservoir = age_temporal_reservoir(temporal.reservoir);
    // After a light or bounded geometry change the previous sample keeps a
    // share of its weight equal to the measured confidence of this pixel. Its
    // stored radiance predates the change, so a changed region drops it.
    if measured {
        temporal.reservoir.confidence_weight *= history_confidence(light_confidence, pixel_id);
    }

    return temporal;
}

fn age_temporal_reservoir(input: Reservoir) -> Reservoir {
    var reservoir = input;
    reservoir.sample_age += 1.0;
    if reservoir.sample_age >= MAX_GI_SAMPLE_AGE {
        return empty_reservoir();
    }
    reservoir.confidence_weight = min(reservoir.confidence_weight, CONFIDENCE_WEIGHT_CAP);
    return reservoir;
}

fn load_temporal_reservoir_inner(temporal_pixel_id: vec2<u32>, depth: f32, world_position: vec3<f32>, world_normal: vec3<f32>) -> NeighborInfo {
    let temporal_surface = matching_previous_surface(temporal_pixel_id, depth, world_position, world_normal);
    if !temporal_surface.valid {
        return NeighborInfo(empty_reservoir(), vec3(0.0), vec3(0.0), vec3(0.0));
    }

    let temporal_pixel_index = temporal_pixel_id.x + temporal_pixel_id.y * u32(view.main_pass_viewport.z);
    let temporal_reservoir = unpack_reservoir(gi_reservoirs_a[temporal_pixel_index]);
@if(REGIONAL_HISTORY) {
    if (constants.reset & 4u) != 0u && !scene_support_is_valid(temporal_reservoir.sample_point_world_position, temporal_reservoir.support_radius) {
        return NeighborInfo(empty_reservoir(), vec3f(0.0), vec3f(0.0), vec3f(0.0));
    }
}

    return NeighborInfo(temporal_reservoir, temporal_surface.world_position, temporal_surface.world_normal, sampling_colour(temporal_surface.material.base_color) / PI);
}

fn load_spatial_reservoir(pixel_id: vec2<u32>, depth: f32, world_position: vec3<f32>, world_normal: vec3<f32>, rng: ptr<function, u32>) -> NeighborInfo {
    for (var i = 0u; i < 5u; i++) {
        let spatial_pixel_id = spatial_source(get_neighbor_pixel_id(pixel_id, SPATIAL_REUSE_RADIUS_PIXELS, rng), constants.reset);

        if any(spatial_pixel_id >= vec2u(view.main_pass_viewport.zw)) { continue; }
        let spatial_depth = textureLoad(depth_buffer, attachment_pixel(spatial_pixel_id), 0);
        let packed = textureLoad(gbuffer, attachment_pixel(spatial_pixel_id), 0);
        if mirror_pixel(packed) { continue; }
        let spatial_surface = gpixel_resolve(packed, spatial_depth, spatial_pixel_id, view.main_pass_viewport.zw, view.world_from_clip);
        let spatial_diffuse_brdf = sampling_colour(spatial_surface.material.base_color) / PI;
        if pixel_dissimilar(depth, world_position, spatial_surface.world_position, world_normal, spatial_surface.world_normal, view) {
            continue;
        }

        let spatial_pixel_index = spatial_pixel_id.x + spatial_pixel_id.y * u32(view.main_pass_viewport.z);
        let spatial_reservoir = unpack_reservoir(gi_reservoirs_b[spatial_pixel_index]);
        return NeighborInfo(spatial_reservoir, spatial_surface.world_position, spatial_surface.world_normal, spatial_diffuse_brdf);
    }

    return NeighborInfo(empty_reservoir(), world_position, world_normal, vec3(0.0));
}

fn get_neighbor_pixel_id(center_pixel_id: vec2<u32>, search_radius: f32, rng: ptr<function, u32>) -> vec2<u32> {
    var spatial_id = vec2<f32>(center_pixel_id) + sample_disk(search_radius, rng);
    spatial_id = clamp(spatial_id, vec2(0.0), view.main_pass_viewport.zw - 1.0);
    return vec2<u32>(spatial_id);
}

struct NeighborInfo {
    reservoir: Reservoir,
    world_position: vec3<f32>,
    world_normal: vec3<f32>,
    diffuse_brdf: vec3<f32>,
}

fn jacobian(
    new_world_position: vec3<f32>,
    original_world_position: vec3<f32>,
    sample_point_world_position: vec3<f32>,
    sample_point_world_normal: vec3<f32>,
) -> f32 {
    let r = new_world_position - sample_point_world_position;
    let q = original_world_position - sample_point_world_position;
    let rl = length(r);
    let ql = length(q);
    let phi_r = saturate(dot(r / rl, sample_point_world_normal));
    let phi_q = saturate(dot(q / ql, sample_point_world_normal));
    let jacobian = (phi_r * ql * ql) / (phi_q * rl * rl);
    return select(jacobian, 0.0, isinf(jacobian) || isnan(jacobian));
}

fn isinf(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7fffffffu) == 0x7f800000u;
}

// A temporal input has at most eight samples after admission, and the fresh
// endpoint adds one. Larger spatial counts are capped to eight by the next
// temporal read. Every retained age is in 0..16.
fn pack_reservoir(r: Reservoir) -> PackedReservoir {
    let flags = (u32(r.sample_age) << 4u) | min(u32(r.confidence_weight), 15u);
    var normal = 0u;
    if any(r.sample_point_world_normal != vec3f(0.0)) {
        normal = pack_24bit_normal_and_flags(octahedral_encode(r.sample_point_world_normal), 0u);
        // Opposite octahedral corners decode to the same south pole.
        // Reserve the all-zero code for an empty endpoint's zero normal.
        normal = select(normal, 0xffffffu, normal == 0u);
    }
    var stored: PackedReservoir;
    stored.position = r.sample_point_world_position;
    stored.normal_age_count = normal | (flags << 24u);
    stored.radiance = r.radiance;
    stored.weight = r.unbiased_contribution_weight;
@if(REGIONAL_HISTORY) { stored.support_radius = r.support_radius; }
    return stored;
}

fn unpack_reservoir(stored: PackedReservoir) -> Reservoir {
    var r: Reservoir;
    r.sample_point_world_position = stored.position;
    let bits = stored.normal_age_count;
    if (bits & 0xffffffu) != 0u {
        r.sample_point_world_normal = octahedral_decode(unpack_24bit_normal(bits));
    }
    r.sample_age = f32(bits >> 28u);
    r.confidence_weight = f32((bits >> 24u) & 15u);
    r.radiance = stored.radiance;
    r.unbiased_contribution_weight = stored.weight;
@if(REGIONAL_HISTORY) { r.support_radius = stored.support_radius; }
    return r;
}

fn empty_reservoir() -> Reservoir {
    return Reservoir();
}

struct ReservoirMergeResult {
    merged_reservoir: Reservoir,
    selected_sample_radiance: vec3<f32>,
    wi: vec3<f32>,
}

// `canonical_diffuse_brdf` and `other_diffuse_brdf` weight the colour channels
// of a sample's radiance in each receiver's target function. Callers pass
// `sampling_colour` of the base colour over pi: the stored diffuse light
// excludes the base colour and neighbouring pixels use it, so a receiver with
// a black or saturated base colour must keep samples of every colour.
fn merge_reservoirs(
    canonical_reservoir: Reservoir,
    canonical_world_position: vec3<f32>,
    canonical_world_normal: vec3<f32>,
    canonical_diffuse_brdf: vec3<f32>,
    other_reservoir: Reservoir,
    other_world_position: vec3<f32>,
    other_world_normal: vec3<f32>,
    other_diffuse_brdf: vec3<f32>,
    rng: ptr<function, u32>,
) -> ReservoirMergeResult {
    // Radiances for resampling
    let canonical_sample_wi = normalize(canonical_reservoir.sample_point_world_position - canonical_world_position);
    let other_sample_wi = normalize(other_reservoir.sample_point_world_position - canonical_world_position);

    // Target functions for resampling and MIS
    let canonical_target_function_canonical_sample = luminance(
        canonical_reservoir.radiance * saturate(dot(canonical_sample_wi, canonical_world_normal)) * canonical_diffuse_brdf
    );
    let canonical_target_function_other_sample = luminance(
        other_reservoir.radiance * saturate(dot(other_sample_wi, canonical_world_normal)) * canonical_diffuse_brdf
    );

    // Extra target functions for MIS
    let other_target_function_canonical_sample = luminance(
        canonical_reservoir.radiance * saturate(dot(normalize(canonical_reservoir.sample_point_world_position - other_world_position), other_world_normal)) * other_diffuse_brdf
    );
    let other_target_function_other_sample = luminance(
        other_reservoir.radiance * saturate(dot(normalize(other_reservoir.sample_point_world_position - other_world_position), other_world_normal)) * other_diffuse_brdf
    );

    // Jacobians for resampling and MIS
    let canonical_target_function_other_sample_jacobian = jacobian(
        canonical_world_position,
        other_world_position,
        other_reservoir.sample_point_world_position,
        other_reservoir.sample_point_world_normal
    );
    let other_target_function_canonical_sample_jacobian = jacobian(
        other_world_position,
        canonical_world_position,
        canonical_reservoir.sample_point_world_position,
        canonical_reservoir.sample_point_world_normal
    );

    // Don't merge samples with huge jacobians, as it explodes the variance
    if canonical_target_function_other_sample_jacobian > 1.2 || other_target_function_canonical_sample_jacobian > 1.2 {
        return ReservoirMergeResult(canonical_reservoir, canonical_reservoir.radiance, canonical_sample_wi);
    }

    // Resampling weight for canonical sample
    let canonical_sample_mis_weight = balance_heuristic(
        canonical_reservoir.confidence_weight * canonical_target_function_canonical_sample,
        other_reservoir.confidence_weight * other_target_function_canonical_sample * other_target_function_canonical_sample_jacobian,
    );
    let canonical_sample_resampling_weight = canonical_sample_mis_weight * canonical_target_function_canonical_sample * canonical_reservoir.unbiased_contribution_weight;

    // Resampling weight for other sample
    let other_sample_mis_weight = balance_heuristic(
        other_reservoir.confidence_weight * other_target_function_other_sample,
        canonical_reservoir.confidence_weight * canonical_target_function_other_sample * canonical_target_function_other_sample_jacobian,
    );
    let other_sample_resampling_weight = other_sample_mis_weight * canonical_target_function_other_sample * other_reservoir.unbiased_contribution_weight * canonical_target_function_other_sample_jacobian;

    // Perform resampling
    var combined_reservoir = empty_reservoir();
    combined_reservoir.confidence_weight = canonical_reservoir.confidence_weight + other_reservoir.confidence_weight;
    let weight_sum = canonical_sample_resampling_weight + other_sample_resampling_weight;

    if rand_f(rng) < other_sample_resampling_weight / weight_sum {
        combined_reservoir.sample_point_world_position = other_reservoir.sample_point_world_position;
        combined_reservoir.sample_point_world_normal = other_reservoir.sample_point_world_normal;
        combined_reservoir.radiance = other_reservoir.radiance;
        combined_reservoir.sample_age = other_reservoir.sample_age;
@if(REGIONAL_HISTORY) {
        combined_reservoir.support_radius = max(other_reservoir.support_radius,
            canonical_reservoir.support_radius + distance(canonical_reservoir.sample_point_world_position, other_reservoir.sample_point_world_position));
}

        let inverse_target_function = select(0.0, 1.0 / canonical_target_function_other_sample, canonical_target_function_other_sample > 0.0);
        combined_reservoir.unbiased_contribution_weight = weight_sum * inverse_target_function;

        return ReservoirMergeResult(combined_reservoir, other_reservoir.radiance, other_sample_wi);
    } else {
        combined_reservoir.sample_point_world_position = canonical_reservoir.sample_point_world_position;
        combined_reservoir.sample_point_world_normal = canonical_reservoir.sample_point_world_normal;
        combined_reservoir.radiance = canonical_reservoir.radiance;
        combined_reservoir.sample_age = canonical_reservoir.sample_age;
@if(REGIONAL_HISTORY) {
        combined_reservoir.support_radius = max(canonical_reservoir.support_radius,
            other_reservoir.support_radius + distance(canonical_reservoir.sample_point_world_position, other_reservoir.sample_point_world_position));
}

        let inverse_target_function = select(0.0, 1.0 / canonical_target_function_canonical_sample, canonical_target_function_canonical_sample > 0.0);
        combined_reservoir.unbiased_contribution_weight = weight_sum * inverse_target_function;

        return ReservoirMergeResult(combined_reservoir, canonical_reservoir.radiance, canonical_sample_wi);
    }
}
