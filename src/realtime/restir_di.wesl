import bevy_solarik::realtime::analytic_direct::{DirectSample, analytic_light_count, sample_analytic_lights};
@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::sampling::trace_light_footprint;
@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::raytracing_scene_bindings::primary_ray_cone;
import bevy_solarik::realtime::opaque_sampling::{shading_pixel, spatial_source};
import bevy_solarik::realtime::gbuffer_utils::{mirror_pixel, previous_sample_pixel};
import bevy_pbr::render::rgb9e5::rgb9e5_to_vec3_;
import bevy_solarik::realtime::camera_visibility::raster_hidden;
import bevy_solarik::realtime::direct_receiver::{DirectReceiver, direct_receiver, light_target};
import bevy_solarik::scene::brdf::has_zero_scattering;
import bevy_solarik::scene::raytracing_scene_bindings::ResolvedMaterial;
import bevy_solarik::filtered_canopy_scene::forest_set_seed;
import bevy_pbr::prepass::bindings::PreviousViewUniforms;
import bevy_pbr::render::utils::rand_f;
import bevy_pbr::render::utils::rand_range_u;
import bevy_pbr::render::utils::sample_disk;
import bevy_render::view::View;
import bevy_solarik::scene::brdf::evaluate_diffuse_brdf;
import bevy_solarik::scene::brdf::{evaluate_specular_brdf, specular_brdf_pdf, view_facing_normal};
import bevy_solarik::scene::sampling::power_heuristic;
import bevy_solarik::realtime::specular_gi::DIFFUSE_GI_REUSE_ROUGHNESS_THRESHOLD;
import bevy_solarik::realtime::gbuffer_utils::{ResolvedGPixel, gpixel_resolve, camera_outgoing, pixel_angle, lighting_sample_count};
import bevy_solarik::realtime::gbuffer_utils::pixel_dissimilar;
import bevy_solarik::realtime::gbuffer_utils::permute_pixel;
import bevy_solarik::realtime::gbuffer_utils::raster_reconstruction_error;
import bevy_solarik::realtime::presample_light_tiles::{resolved_light_proposal, light_tile_count};
import bevy_solarik::scene::sampling::LightSample;
import bevy_solarik::scene::sampling::ResolvedLightSample;
import bevy_solarik::scene::sampling::NULL_LIGHT_ID;
import bevy_solarik::scene::sampling::calculate_resolved_light_contribution;
import bevy_solarik::scene::sampling::resolve_and_calculate_light_contribution;
import bevy_solarik::scene::sampling::resolve_light_sample;
import bevy_solarik::scene::sampling::trace_light_transmission;
import bevy_solarik::scene::sampling::balance_heuristic;
import bevy_solarik::scene::raytracing_scene_bindings::light_sources;
import bevy_solarik::scene::raytracing_scene_bindings::previous_frame_light_id_translations;
import bevy_solarik::scene::raytracing_scene_bindings::LIGHT_NOT_PRESENT_THIS_FRAME;
import bevy_solarik::scene::raytracing_scene_bindings::RAY_T_MIN;
import bevy_solarik::scene::raytracing_scene_bindings::offset_surface_ray;
import bevy_solarik::realtime::specular_gi::SPECULAR_GI_FOR_DI_ROUGHNESS_THRESHOLD;
import bevy_solarik::realtime::realtime_bindings::view_output;
import bevy_solarik::realtime::realtime_bindings::light_tile_samples;
import bevy_solarik::realtime::realtime_bindings::di_reservoirs_a;
import bevy_solarik::realtime::realtime_bindings::di_reservoirs_b;
import bevy_solarik::realtime::realtime_bindings::gbuffer;
import bevy_solarik::realtime::realtime_bindings::depth_buffer;
import bevy_solarik::realtime::realtime_bindings::motion_vectors;
import bevy_solarik::realtime::gbuffer_utils::matching_previous_surface;
import bevy_solarik::realtime::realtime_bindings::{view, previous_view};
import bevy_solarik::realtime::realtime_bindings::attachment_pixel;
import bevy_solarik::realtime::realtime_bindings::constants as lighting_constants;
import bevy_solarik::realtime::history_confidence::BLOCK;
import bevy_render::maths::PI;
import bevy_solarik::realtime::light_change::{
    FRAME_SEED_STEP, block_grid, half_precision, previous_direct_luminance, store_direct_luminance, store_gradient,
};

// https://intro-to-restir.cwyman.org/presentations/2023ReSTIR_Course_Notes.pdf
// https://d1qx31qr3h6wln.cloudfront.net/publications/ReSTIR%20GI.pdf

enable wgpu_ray_query;


const INITIAL_SAMPLES = 8u;
const SPATIAL_REUSE_RADIUS_PIXELS = 30.0;
const CONFIDENCE_WEIGHT_CAP = 20.0;
@if((RASTER_SUBPIXEL_BITS))
const RASTER_SUBPIXEL_STEP = 1.0 / f32(1u << constants::RASTER_SUBPIXEL_BITS);
// Vulkan's guaranteed minimum, used by tools without adapter specialization.
@if((!(RASTER_SUBPIXEL_BITS)))
const RASTER_SUBPIXEL_STEP = 1.0 / 16.0;

// Sharp metal has no diffuse lobe. Its reflected ray owns its direct light.
fn needs_light_reservoir(m: ResolvedMaterial) -> bool {
    return !has_zero_scattering(m) && (m.lommel || m.metallic < 1.0 || m.roughness > SPECULAR_GI_FOR_DI_ROUGHNESS_THRESHOLD);
}

@compute @workgroup_size(8, 8, 1)
fn initial_and_temporal(@builtin(global_invocation_id) dispatch: vec3<u32>) {
    if analytic_light_count() > 0u { return; }
    let global_id = vec3u(shading_pixel(dispatch.xy, lighting_constants.reset), 0u);
    if any(global_id.xy >= vec2u(view.main_pass_viewport.zw)) { return; }

    let pixel_index = global_id.x + global_id.y * u32(view.main_pass_viewport.z);
    var rng = pixel_index + lighting_constants.frame_index;
    forest_set_seed(vec2u(pixel_index,lighting_constants.frame_index));

    let depth = textureLoad(depth_buffer, attachment_pixel(global_id.xy), 0);
    if depth == 0.0 || raster_hidden(global_id.xy, lighting_constants.reset) {
        store_reservoir_b(global_id.xy, empty_reservoir());
        return;
    }
    let packed = textureLoad(gbuffer, attachment_pixel(global_id.xy), 0);
    if mirror_pixel(packed) { return; }
    let surface = gpixel_resolve(packed, depth, global_id.xy, view.main_pass_viewport.zw, view.world_from_clip);

    if !needs_light_reservoir(surface.material) {
        store_reservoir_b(global_id.xy, empty_reservoir());
        return;
    }
    let receiver = direct_receiver(surface.world_position, surface.world_normal, surface.material, camera_outgoing(surface.world_position, view.view_from_world, view.clip_from_view));
    // A wider angular pixel covers more incident directions. Draw more of the
    // existing emitter candidates while retaining a single shadow connection.
    let samples = INITIAL_SAMPLES * lighting_sample_count(pixel_angle(view.clip_from_view, view.main_pass_viewport.w));
    let initial_reservoir = generate_initial_reservoir(receiver, global_id.xy / 8u, samples, &rng);
    let temporal = load_temporal_reservoir(global_id.xy, depth, surface.world_position, surface.world_normal);
    let merge_result = merge_reservoirs(NeighborInfo(initial_reservoir, receiver), temporal, &rng);

    store_reservoir_b(global_id.xy, merge_result.merged_reservoir);
}

@compute @workgroup_size(8, 8, 1)
fn spatial_and_shade(@builtin(global_invocation_id) dispatch: vec3<u32>) {
    let global_id = vec3u(shading_pixel(dispatch.xy, lighting_constants.reset), 0u);
    if any(global_id.xy >= vec2u(view.main_pass_viewport.zw)) { return; }

    let pixel_index = global_id.x + global_id.y * u32(view.main_pass_viewport.z);
    var rng = pixel_index + lighting_constants.frame_index;
    forest_set_seed(vec2u(pixel_index,lighting_constants.frame_index));

    let depth = textureLoad(depth_buffer, attachment_pixel(global_id.xy), 0);
    if depth == 0.0 {
        store_reservoir_a(global_id.xy, empty_reservoir());
        return;
    }
    if raster_hidden(global_id.xy, lighting_constants.reset) {
        store_reservoir_a(global_id.xy, empty_reservoir());
        textureStore(view_output, attachment_pixel(global_id.xy), vec4f(0.0, 0.0, 0.0, 1.0));
        return;
    }
    let packed = textureLoad(gbuffer, attachment_pixel(global_id.xy), 0);
    if mirror_pixel(packed) {
        textureStore(view_output, attachment_pixel(global_id.xy), vec4f(rgb9e5_to_vec3_(packed.g) * view.exposure, 1.0));
        return;
    }
    let surface = gpixel_resolve(packed, depth, global_id.xy, view.main_pass_viewport.zw, view.world_from_clip);

    if !needs_light_reservoir(surface.material) {
        store_reservoir_a(global_id.xy, empty_reservoir());
        textureStore(view_output, attachment_pixel(global_id.xy), vec4f(surface.material.emissive * view.exposure, 1.0));
        return;
    }
    let wo = camera_outgoing(surface.world_position, view.view_from_world, view.clip_from_view);
    let receiver = direct_receiver(surface.world_position, surface.world_normal, surface.material, wo);
    let count = analytic_light_count();
    var sample: DirectSample;
    if count != 0u {
        sample = sample_analytic_lights(receiver, count, &rng);
        // A scene may acquire another lamp or a mesh emitter on the next frame.
        store_reservoir_a(global_id.xy, empty_reservoir());
    } else {
        let canonical = NeighborInfo(load_reservoir_b(global_id.xy), receiver);
        let spatial = load_spatial_reservoir(global_id.xy, depth, surface.world_position, surface.world_normal, &rng);
        let result = merge_reservoirs(canonical, spatial, &rng);
        store_reservoir_a(global_id.xy, result.merged_reservoir);
        sample = reservoir_sample(result);
    }
    if all(sample.energy == vec3f(0.0)) {
        store_direct_luminance(global_id.xy, 0.0);
        textureStore(view_output, attachment_pixel(global_id.xy), vec4f(surface.material.emissive * view.exposure, 1.0));
        return;
    }

    let direct = shade_direct(global_id.xy, depth, surface, wo, sample);
    store_direct_luminance(global_id.xy, change_luminance(direct, surface, sample.wi));
    textureStore(view_output, attachment_pixel(global_id.xy), vec4((direct.light + surface.material.emissive) * view.exposure, 1.0));
}

struct DirectShading {
    // Light the pixel reflects towards the camera.
    light: vec3f,
    // Light that reaches the surface through the shadow ray, before the BRDF.
    arriving: vec3f,
}

// Exposed luminance that the gradient pass compares between frames. A
// subsurface material's diffuse light leaves at other points, so its change
// is measured from the light arriving at this point, weighted by a Lambertian
// BRDF of its base colour.
fn change_luminance(shading: DirectShading, surface: ResolvedGPixel, wi: vec3f) -> f32 {
    var light = shading.light;
    if surface.material.subsurface {
        light += shading.arriving * surface.material.base_color / PI * max(dot(surface.world_normal, wi), 0.0);
    }
    return dot(light * view.exposure, vec3f(0.2126, 0.7152, 0.0722));
}

// Direct light of `sample` at a camera pixel: one shadow connection times the
// diffuse BRDF and, above the glossy roughness threshold, the specular BRDF.
fn shade_direct(pixel: vec2u, depth: f32, surface: ResolvedGPixel, wo: vec3f, sample: DirectSample) -> DirectShading {
    var raster_error = 0.0;
    // Finite-canopy and Gaussian primary surfaces write analytic intersection
    // depth. Ordinary raster meshes (including VG) retain the snapping bound.
    if (textureLoad(gbuffer, attachment_pixel(pixel), 0).a & 0x28000000u) == 0u {
        raster_error = raster_reconstruction_error(pixel, depth, surface.world_normal,
            view.main_pass_viewport.zw, view.world_from_clip, RASTER_SUBPIXEL_STEP);
    }
    let connection = shade_direct_sample(sample, surface.world_position, surface.world_normal, raster_error);
    var brdf = evaluate_diffuse_brdf(wo, sample.wi, surface.world_normal, surface.material);
    if surface.material.roughness > SPECULAR_GI_FOR_DI_ROUGHNESS_THRESHOLD {
        var weight = 1.0;
        // The independent glossy ray also sees mesh emitters. Partition their
        // common integrand even when the light proposal has been resampled.
        if sample.mesh_pdf > 0.0 && surface.material.roughness <= DIFFUSE_GI_REUSE_ROUGHNESS_THRESHOLD {
            let normal = view_facing_normal(surface.world_normal, wo);
            let bsdf_pdf = specular_brdf_pdf(wo, sample.wi, normal, surface.material.roughness);
            weight = power_heuristic(sample.mesh_pdf, bsdf_pdf * connection.a);
        }
        brdf += weight * evaluate_specular_brdf(wo, sample.wi, surface.world_normal, surface.material);
    }
    return DirectShading(connection.rgb * brdf, connection.rgb);
}

// One thread per 3 x 3 pixel block (light_change.wesl). Of the block's pixels
// that the previous frame shaded, take the one whose previous direct luminance
// was largest, shade its previous light sample again at its current surface
// with this frame's lights and ray-tracing scene, and store the absolute
// change and the larger of the two luminances. After Schied et al. (HPG 2018)
// and RTXDI's ComputeGradients.hlsl, which shades the previous sample forward
// in the same way when no previous-frame ray-tracing scene exists.
@compute @workgroup_size(8, 8, 1)
fn light_gradients(@builtin(global_invocation_id) id: vec3u) {
    let grid = block_grid();
    if any(id.xy >= grid) { return; }
    let size = vec2u(view.main_pass_viewport.zw);
    var previous_luminance = -1.0;
    var pixel = vec2u(0u);
    var previous_pixel = vec2u(0u);
    for (var i = 0u; i < BLOCK * BLOCK; i++) {
        let candidate = id.xy * BLOCK + vec2u(i % BLOCK, i / BLOCK);
        if any(candidate >= size) || textureLoad(depth_buffer, attachment_pixel(candidate), 0) == 0.0 { continue; }
        let motion = textureLoad(motion_vectors, attachment_pixel(candidate), 0).xy;
        let source = round(vec2f(candidate) - motion * view.main_pass_viewport.zw);
        if any(source < vec2f(0.0)) || any(source >= view.main_pass_viewport.zw) { continue; }
        let luminance = previous_direct_luminance(vec2u(source));
        if luminance > previous_luminance {
            previous_luminance = luminance;
            pixel = candidate;
            previous_pixel = vec2u(source);
        }
    }
    var gradient = vec2f(0.0);
    if previous_luminance >= 0.0 {
        // A block that was dark still measures a light that turned on.
        let now = half_precision(reshaded_direct_luminance(pixel, previous_pixel));
        gradient = vec2f(abs(now - previous_luminance), max(now, previous_luminance));
    }
    store_gradient(0u, id.x + id.y * grid.x, gradient);
}

// Exposed luminance of the previous frame's direct light sample of
// `previous_pixel`, shaded at the current surface of `pixel`.
fn reshaded_direct_luminance(pixel: vec2u, previous_pixel: vec2u) -> f32 {
    let depth = textureLoad(depth_buffer, attachment_pixel(pixel), 0);
    let packed = textureLoad(gbuffer, attachment_pixel(pixel), 0);
    if mirror_pixel(packed) { return 0.0; }
    let surface = gpixel_resolve(packed, depth, pixel, view.main_pass_viewport.zw, view.world_from_clip);
    if !needs_light_reservoir(surface.material) { return 0.0; }
    let wo = camera_outgoing(surface.world_position, view.view_from_world, view.clip_from_view);
    let receiver = direct_receiver(surface.world_position, surface.world_normal, surface.material, wo);
    var sample: DirectSample;
    let count = analytic_light_count();
    if count != 0u {
        // spatial_and_shade drew the previous sample from this random sequence.
        let previous_index = previous_pixel.x + previous_pixel.y * u32(view.main_pass_viewport.z);
        var rng = previous_index + lighting_constants.frame_index - FRAME_SEED_STEP;
        sample = sample_analytic_lights(receiver, count, &rng);
    } else {
        var reservoir = load_reservoir_a(previous_pixel);
        if !reservoir_valid(reservoir) { return 0.0; }
        let light_id = previous_frame_light_id_translations[reservoir.sample.light_id >> 16u];
        if light_id == LIGHT_NOT_PRESENT_THIS_FRAME { return 0.0; }
        reservoir.sample.light_id = (light_id << 16u) | (reservoir.sample.light_id & 0xFFFFu);
        let resolved = resolve_light_sample(reservoir.sample, light_sources[light_id]);
        let contribution = resolved_reservoir_contribution(reservoir, resolved, receiver);
        sample = DirectSample(resolved.world_position, contribution.wi,
            contribution.radiance * reservoir.unbiased_contribution_weight, contribution.mesh_pdf);
    }
    if all(sample.energy == vec3f(0.0)) { return 0.0; }
    return change_luminance(shade_direct(pixel, depth, surface, wo, sample), surface, sample.wi);
}

fn reservoir_sample(result: ReservoirMergeResult) -> DirectSample {
    if !reservoir_valid(result.merged_reservoir) { return DirectSample(); }
    return DirectSample(result.selected_light_world_position, result.wi,
        result.selected_sample_radiance * result.merged_reservoir.unbiased_contribution_weight, result.mesh_pdf);
}

fn shade_direct_sample(sample: DirectSample, world_position: vec3<f32>, world_normal: vec3<f32>, raster_error: f32) -> vec4f {
@if(RAY_MATERIAL_FOOTPRINTS) {
    let width = primary_ray_cone(view.clip_from_view, view.main_pass_viewport.zw, distance(view.world_position,world_position)).x;
    let transmission = trace_light_footprint(offset_surface_ray(world_position,world_normal,view.world_position,raster_error), sample.endpoint, width).energy;
}
@if(!RAY_MATERIAL_FOOTPRINTS) {
    let transmission = trace_light_transmission(offset_surface_ray(world_position, world_normal, view.world_position, raster_error),
        sample.endpoint);
}
    return vec4f(sample.energy * transmission.rgb, transmission.a);
}

fn generate_initial_reservoir(receiver: DirectReceiver, workgroup_id: vec2<u32>, samples: u32, rng: ptr<function, u32>) -> Reservoir {
    var workgroup_rng = (workgroup_id.x * 5782582u) + workgroup_id.y;
    let light_tile_start = rand_range_u(light_tile_count(), &workgroup_rng) * 1024u;

    var reservoir = empty_reservoir();
    var weight_sum = 0.0;
    let mis_weight = 1.0 / f32(samples);

    var reservoir_target_function = 0.0;
    var selected_tile_sample = 0u;
    for (var i = 0u; i < samples; i++) {
        let tile_sample = light_tile_start + rand_range_u(1024u, rng);
        let resolved_light_sample = resolved_light_proposal(tile_sample);
        let light_contribution = calculate_resolved_light_contribution(resolved_light_sample, receiver.position, receiver.normal);

        let target_function = light_target(receiver, light_contribution.radiance, light_contribution.wi);
        let resampling_weight = mis_weight * (target_function * light_contribution.inverse_pdf);

        weight_sum += resampling_weight;

        if rand_f(rng) < resampling_weight / weight_sum {
            reservoir_target_function = target_function;
            selected_tile_sample = tile_sample;
        }
    }

    if reservoir_target_function != 0.0 {
        reservoir.sample = light_tile_samples[selected_tile_sample];
    }

    if reservoir_valid(reservoir) {
        let inverse_target_function = select(0.0, 1.0 / reservoir_target_function, reservoir_target_function > 0.0);
        reservoir.unbiased_contribution_weight = weight_sum * inverse_target_function;
    }

    reservoir.confidence_weight = 1.0;
    return reservoir;
}

fn load_temporal_reservoir(pixel_id: vec2<u32>, depth: f32, world_position: vec3<f32>, world_normal: vec3<f32>) -> NeighborInfo {
    let motion_vector = textureLoad(motion_vectors, attachment_pixel(pixel_id), 0).xy;
    let temporal_pixel_id_float = round(vec2<f32>(pixel_id) - (motion_vector * view.main_pass_viewport.zw));
    var point_temporal_pixel_id = vec2<u32>(temporal_pixel_id_float);

    // DI reservoirs keep unshadowed weights. Temporal reuse re-evaluates each
    // previous light with this frame's light data, and shading traces fresh
    // visibility, so only a global reset discards them. Moved or deformed
    // occluders and moved or recoloured lights keep them.
    if (lighting_constants.reset & 1u) != 0u {
        return NeighborInfo(empty_reservoir(), DirectReceiver());
    }

    if any(temporal_pixel_id_float < vec2(0.0)) || any(temporal_pixel_id_float >= view.main_pass_viewport.zw) {
        point_temporal_pixel_id = pixel_id;
    }

    let permuted_temporal_pixel_id = permute_pixel(point_temporal_pixel_id, lighting_constants.frame_index, view.main_pass_viewport.zw);
    var temporal = load_temporal_reservoir_inner(previous_sample_pixel(permuted_temporal_pixel_id), depth, world_position, world_normal);

    // An empty receiver has no previous light to look up.
    if !reservoir_valid(temporal.reservoir) { return temporal; }

    // A despawned light also loses its previous sample.
    let previous_light_id = temporal.reservoir.sample.light_id >> 16u;
    let triangle_id = temporal.reservoir.sample.light_id & 0xFFFFu;
    let light_id = previous_frame_light_id_translations[previous_light_id];
    if light_id == LIGHT_NOT_PRESENT_THIS_FRAME {
        return NeighborInfo(empty_reservoir(), DirectReceiver());
    }
    temporal.reservoir.sample.light_id = (light_id << 16u) | triangle_id;

    temporal.reservoir.confidence_weight = min(temporal.reservoir.confidence_weight, CONFIDENCE_WEIGHT_CAP);

    return temporal;
}

fn load_temporal_reservoir_inner(temporal_pixel_id: vec2<u32>, depth: f32, world_position: vec3<f32>, world_normal: vec3<f32>) -> NeighborInfo {
    let temporal_surface = matching_previous_surface(temporal_pixel_id, depth, world_position, world_normal);
    if !temporal_surface.valid {
        return NeighborInfo(empty_reservoir(), DirectReceiver());
    }

    let temporal_reservoir = load_reservoir_a(temporal_pixel_id);
    let wo = camera_outgoing(temporal_surface.world_position, previous_view.view_from_world, previous_view.clip_from_view);
    return NeighborInfo(temporal_reservoir, direct_receiver(temporal_surface.world_position, temporal_surface.world_normal, temporal_surface.material, wo));
}

fn load_spatial_reservoir(pixel_id: vec2<u32>, depth: f32, world_position: vec3<f32>, world_normal: vec3<f32>, rng: ptr<function, u32>) -> NeighborInfo {
    for (var i = 0u; i < 5u; i++) {
        let spatial_pixel_id = spatial_source(get_neighbor_pixel_id(pixel_id, SPATIAL_REUSE_RADIUS_PIXELS, rng), lighting_constants.reset);

        if any(spatial_pixel_id >= vec2u(view.main_pass_viewport.zw)) { continue; }
        let spatial_depth = textureLoad(depth_buffer, attachment_pixel(spatial_pixel_id), 0);
        let packed = textureLoad(gbuffer, attachment_pixel(spatial_pixel_id), 0);
        if mirror_pixel(packed) { continue; }
        let spatial_surface = gpixel_resolve(packed, spatial_depth, spatial_pixel_id, view.main_pass_viewport.zw, view.world_from_clip);
        if spatial_depth == 0.0 { continue; }
        if pixel_dissimilar(depth, world_position, spatial_surface.world_position, world_normal, spatial_surface.world_normal, view) {
            continue;
        }

        let spatial_reservoir = load_reservoir_b(spatial_pixel_id);
        return NeighborInfo(spatial_reservoir, direct_receiver(spatial_surface.world_position, spatial_surface.world_normal, spatial_surface.material,
            camera_outgoing(spatial_surface.world_position, view.view_from_world, view.clip_from_view)));
    }

    return NeighborInfo(empty_reservoir(), DirectReceiver());
}

fn get_neighbor_pixel_id(center_pixel_id: vec2<u32>, search_radius: f32, rng: ptr<function, u32>) -> vec2<u32> {
    var spatial_id = vec2<f32>(center_pixel_id) + sample_disk(search_radius, rng);
    spatial_id = clamp(spatial_id, vec2(0.0), view.main_pass_viewport.zw - 1.0);
    return vec2<u32>(spatial_id);
}

struct NeighborInfo { reservoir: Reservoir, receiver: DirectReceiver }

struct Reservoir {
    sample: LightSample,
    confidence_weight: f32,
    unbiased_contribution_weight: f32,
}

fn empty_reservoir() -> Reservoir {
    return Reservoir(
        LightSample(NULL_LIGHT_ID, 0u),
        0.0,
        0.0,
    );
}

fn reservoir_valid(reservoir: Reservoir) -> bool {
    return reservoir.sample.light_id != NULL_LIGHT_ID;
}

fn pack_reservoir(reservoir: Reservoir) -> vec4<u32> {
    let weights = bitcast<vec2<u32>>(vec2<f32>(reservoir.confidence_weight, reservoir.unbiased_contribution_weight));
    return vec4<u32>(reservoir.sample.light_id, reservoir.sample.seed, weights);
}

fn store_reservoir_a(pixel: vec2<u32>, reservoir: Reservoir) {
    textureStore(di_reservoirs_a, pixel, pack_reservoir(reservoir));
}

fn store_reservoir_b(pixel: vec2<u32>, reservoir: Reservoir) {
    di_reservoirs_b[pixel.x + pixel.y * u32(view.main_pass_viewport.z)] = pack_reservoir(reservoir);
}

fn unpack_reservoir(packed: vec4<u32>) -> Reservoir {
    let weights = bitcast<vec2<f32>>(packed.zw);
    return Reservoir(LightSample(packed.x, packed.y), weights.x, weights.y);
}

fn load_reservoir_a(pixel: vec2<u32>) -> Reservoir {
    return unpack_reservoir(textureLoad(di_reservoirs_a, pixel));
}

fn load_reservoir_b(pixel: vec2<u32>) -> Reservoir {
    return unpack_reservoir(di_reservoirs_b[pixel.x + pixel.y * u32(view.main_pass_viewport.z)]);
}

struct ReservoirMergeResult {
    merged_reservoir: Reservoir,
    selected_sample_radiance: vec3<f32>,
    wi: vec3<f32>,
    selected_light_world_position: vec4<f32>,
    mesh_pdf: f32,
}

fn merge_reservoirs(canonical: NeighborInfo, other: NeighborInfo, rng: ptr<function, u32>) -> ReservoirMergeResult {
    let canonical_reservoir = canonical.reservoir;
    let other_reservoir = other.reservoir;
    // Resolve each light sample once, then evaluate at both positions
    var canonical_resolved: ResolvedLightSample;
    if reservoir_valid(canonical_reservoir) {
        canonical_resolved = resolve_light_sample(canonical_reservoir.sample, light_sources[canonical_reservoir.sample.light_id >> 16u]);
    }
    var other_resolved: ResolvedLightSample;
    if reservoir_valid(other_reservoir) {
        other_resolved = resolve_light_sample(other_reservoir.sample, light_sources[other_reservoir.sample.light_id >> 16u]);
    }

    // Contributions for resampling (evaluate resolved samples at canonical position)
    let canonical_contribution_canonical_sample = resolved_reservoir_contribution(canonical_reservoir, canonical_resolved, canonical.receiver);
    let canonical_contribution_other_sample = resolved_reservoir_contribution(other_reservoir, other_resolved, canonical.receiver);

    // Extra contributions for MIS (evaluate resolved samples at other position)
    let other_contribution_canonical_sample = resolved_reservoir_contribution(canonical_reservoir, canonical_resolved, other.receiver);
    let other_contribution_other_sample = resolved_reservoir_contribution(other_reservoir, other_resolved, other.receiver);

    // Resampling weight for canonical sample
    let canonical_sample_mis_weight = balance_heuristic(
        canonical_reservoir.confidence_weight * canonical_contribution_canonical_sample.target_function,
        other_reservoir.confidence_weight * other_contribution_canonical_sample.target_function,
    );
    let canonical_sample_resampling_weight = canonical_sample_mis_weight * canonical_contribution_canonical_sample.target_function * canonical_reservoir.unbiased_contribution_weight;

    // Resampling weight for other sample
    let other_sample_mis_weight = balance_heuristic(
        other_reservoir.confidence_weight * other_contribution_other_sample.target_function,
        canonical_reservoir.confidence_weight * canonical_contribution_other_sample.target_function,
    );
    let other_sample_resampling_weight = other_sample_mis_weight * canonical_contribution_other_sample.target_function * other_reservoir.unbiased_contribution_weight;

    // Perform resampling
    var combined_reservoir = empty_reservoir();
    combined_reservoir.confidence_weight = canonical_reservoir.confidence_weight + other_reservoir.confidence_weight;
    let weight_sum = canonical_sample_resampling_weight + other_sample_resampling_weight;

    if rand_f(rng) < other_sample_resampling_weight / weight_sum {
        combined_reservoir.sample = other_reservoir.sample;

        let inverse_target_function = select(0.0, 1.0 / canonical_contribution_other_sample.target_function, canonical_contribution_other_sample.target_function > 0.0);
        combined_reservoir.unbiased_contribution_weight = weight_sum * inverse_target_function;

        return ReservoirMergeResult(combined_reservoir, canonical_contribution_other_sample.radiance, canonical_contribution_other_sample.wi, other_resolved.world_position, canonical_contribution_other_sample.mesh_pdf);
    } else {
        combined_reservoir.sample = canonical_reservoir.sample;

        let inverse_target_function = select(0.0, 1.0 / canonical_contribution_canonical_sample.target_function, canonical_contribution_canonical_sample.target_function > 0.0);
        combined_reservoir.unbiased_contribution_weight = weight_sum * inverse_target_function;

        return ReservoirMergeResult(combined_reservoir, canonical_contribution_canonical_sample.radiance, canonical_contribution_canonical_sample.wi, canonical_resolved.world_position, canonical_contribution_canonical_sample.mesh_pdf);
    }
}

struct ReservoirContribution {
    radiance: vec3<f32>,
    target_function: f32,
    wi: vec3<f32>,
    mesh_pdf: f32,
}

fn resolved_reservoir_contribution(reservoir: Reservoir, resolved: ResolvedLightSample, receiver: DirectReceiver) -> ReservoirContribution {
    if !reservoir_valid(reservoir) { return ReservoirContribution(vec3(0.0), 0.0, vec3(0.0), 0.0); }
    let light_contribution = calculate_resolved_light_contribution(resolved, receiver.position, receiver.normal);
    let target_function = light_target(receiver, light_contribution.radiance, light_contribution.wi);
    let pdf = light_contribution.solid_angle_pdf * light_sources[reservoir.sample.light_id >> 16u].selection_probability;
    return ReservoirContribution(light_contribution.radiance, target_function, light_contribution.wi, pdf);
}
