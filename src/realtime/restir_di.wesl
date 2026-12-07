import bevy_solarik::realtime::analytic_direct::{DirectSample, analytic_light_count, sample_analytic_lights,
    sample_analytic_light, analytic_light_centre, analytic_light_radius, analytic_penumbra_width};
@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::sampling::trace_light_footprint;
@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::raytracing_scene_bindings::primary_ray_cone;
import bevy_solarik::realtime::opaque_sampling::{shading_pixel, spatial_source};
import bevy_solarik::realtime::gbuffer_utils::{mirror_pixel, previous_sample_pixel};
import bevy_pbr::render::rgb9e5::vec3_to_rgb9e5_;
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
import bevy_solarik::scene::sampling::{SKY_LIGHT_ID, LIGHT_SAMPLE_SKY};
import bevy_solarik::scene::sky_light::{resolve_scene_light_sample, light_selection_probability, sky_sample_weight, sky_light_share};
import bevy_solarik::scene::sampling::{trace_light_transmission_with_support, ShadowTransmission};
import bevy_solarik::scene::sampling::balance_heuristic;
import bevy_solarik::scene::raytracing_scene_bindings::previous_frame_light_id_translations;
import bevy_solarik::scene::raytracing_scene_bindings::LIGHT_NOT_PRESENT_THIS_FRAME;
import bevy_solarik::scene::raytracing_scene_bindings::RAY_T_MIN;
import bevy_solarik::scene::raytracing_scene_bindings::offset_surface_ray;
import bevy_solarik::realtime::specular_gi::SPECULAR_GI_FOR_DI_ROUGHNESS_THRESHOLD;
import bevy_solarik::realtime::realtime_bindings::direct_light_samples;
import bevy_solarik::realtime::surface_light::{SurfaceLight, diffuse_factor, without_diffuse_factor, light_factors, store_light};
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
// Bit of the lighting constants: the opaque denoiser runs for this view. The
// light of analytic lights then skips it: `sample_direct_light` shades every
// camera pixel and `direct_light.wesl` adds the light after the denoiser.
const DIRECT_LIGHT_SPLIT = 0x800u;
// Largest stored ratio of a shaded sample to the unshadowed light at the light
// centres. It exceeds 1 only where part of a large disk or sphere lies below
// the horizon or in a narrow glossy lobe.
const MAX_DIRECT_RATIO = 1024.0;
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
    // Analytic lights with their own shadow rays need no reservoir. A sky
    // image that is sampled as a light needs one in every scene.
    if analytic_light_count() > 0u && sky_light_share() == 0.0 { return; }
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
        return;
    }
    // This pass stores the light of every pixel it shades, and zero where it
    // finds none. The indirect and specular passes add to the stored light.
    let packed = textureLoad(gbuffer, attachment_pixel(global_id.xy), 0);
    if mirror_pixel(packed) {
        store_light(global_id.xy, SurfaceLight());
        return;
    }
    let surface = gpixel_resolve(packed, depth, global_id.xy, view.main_pass_viewport.zw, view.world_from_clip);

    if !needs_light_reservoir(surface.material) {
        store_reservoir_a(global_id.xy, empty_reservoir());
        store_light(global_id.xy, SurfaceLight());
        return;
    }
    let wo = camera_outgoing(surface.world_position, view.view_from_world, view.clip_from_view);
    let receiver = direct_receiver(surface.world_position, surface.world_normal, surface.material, wo);
    // `count` analytic lights have their own shadow rays: in `sample_direct_light`
    // when the opaque denoiser runs (`split`), else here, as one sample.
    let count = analytic_light_count();
    let split = count != 0u && (lighting_constants.reset & DIRECT_LIGHT_SPLIT) != 0u;
    // The reservoirs carry the listed lights of every other scene, and the
    // light of a sky image that is sampled as a light in every scene.
    let reservoirs = count == 0u || sky_light_share() > 0.0;
    if split && !reservoirs {
        // A scene may acquire another lamp or a mesh emitter on the next frame.
        store_reservoir_a(global_id.xy, empty_reservoir());
        store_light(global_id.xy, SurfaceLight());
        return;
    }
    // Up to three light samples reach the pixel, each through one shadow ray:
    // [0] one of the analytic lights, [1] the reservoir's sample, and [2] in
    // a scene whose sky image is sampled as a light a sample of the broad
    // part of the sky, which the reservoirs leave out (`sun_like_share`). One
    // loop traces them, so that the pass holds one shadow ray call.
    var samples: array<DirectSample, 3>;
    var broad_share = 0.0;
    // `light_gradients` repeats this draw of the random sequence in the next frame.
    if count != 0u && !split { samples[0] = sample_analytic_lights(receiver, count, &rng); }
    if reservoirs {
        let canonical = NeighborInfo(load_reservoir_b(global_id.xy), receiver);
        let spatial = load_spatial_reservoir(global_id.xy, depth, surface.world_position, surface.world_normal, &rng);
        let result = merge_reservoirs(canonical, spatial, &rng);
        store_reservoir_a(global_id.xy, result.merged_reservoir);
        samples[1] = reservoir_sample(result);
        let broad = select_broad_sky(surface, receiver, global_id.xy / 8u, &rng);
        samples[2] = broad.sample;
        broad_share = broad.share;
    } else {
        store_reservoir_a(global_id.xy, empty_reservoir());
    }
    // The gradient pass shades this sample again in the next frame: the
    // analytic lights' where they exist, else the reservoir's.
    let measured = select(1u, 0u, count != 0u);
    var lobes = DirectLobes();
    var changed = 0.0;
    for (var i = 0u; i < 3u; i++) {
        let light = samples[i];
        if all(light.energy == vec3f(0.0)) { continue; }
        let connection = direct_connection(global_id.xy, depth, surface, light);
        var brdf: DirectLobes;
        if i == 2u {
            brdf = broad_sky_lobes(surface, wo, light, broad_share);
        } else {
            brdf = direct_brdf_lobes(surface, wo, light, connection.energy.a);
        }
        let shaded = DirectLobes(connection.energy.rgb * brdf.diffuse, connection.energy.rgb * brdf.specular);
        if i == measured {
            changed = change_luminance(with_diffuse_factor(shaded, surface.material), connection.energy.rgb, surface, light.wi);
        }
        lobes = DirectLobes(lobes.diffuse + shaded.diffuse, lobes.specular + shaded.specular);
    }
    // With `split`, `sample_direct_light` stores the luminance that the
    // gradient pass compares.
    if !split { store_direct_luminance(global_id.xy, changed); }
    if all(lobes.diffuse == vec3f(0.0)) && all(lobes.specular == vec3f(0.0)) {
        store_light(global_id.xy, SurfaceLight());
        return;
    }
    let factors = light_factors(surface.material, surface.world_normal, wo);
    store_light(global_id.xy, SurfaceLight(lobes.diffuse, lobes.specular / factors.specular));
}

// A BRDF value, or the light a pixel reflects towards the camera, split by
// lobe. The diffuse part is divided by the surface's diffuse factor
// (surface_light.wesl).
struct DirectLobes {
    diffuse: vec3f,
    specular: vec3f,
}

struct DirectShading {
    // Light the pixel reflects towards the camera, split by lobe.
    lobes: DirectLobes,
    // Light that reaches the surface through the shadow ray, before the BRDF.
    arriving: vec3f,
    // Distance along the shadow ray to an opaque blocker, or -1 when light passed.
    blocker: f32,
}

// Both parts of `lobes` together, with the surface's diffuse factor.
fn with_diffuse_factor(lobes: DirectLobes, material: ResolvedMaterial) -> vec3f {
    return diffuse_factor(material) * lobes.diffuse + lobes.specular;
}

// Exposed luminance that the gradient pass compares between frames, for
// `light` that the pixel reflects towards the camera from the direction `wi`
// of light `arriving` at it. A subsurface material's diffuse light leaves at
// other points, so its change is measured from the light arriving at this
// point, weighted by a Lambertian BRDF of its base colour.
fn change_luminance(light: vec3f, arriving: vec3f, surface: ResolvedGPixel, wi: vec3f) -> f32 {
    var changed = light;
    if surface.material.subsurface {
        changed += arriving * surface.material.base_color / PI * max(dot(surface.world_normal, wi), 0.0);
    }
    return dot(changed * view.exposure, vec3f(0.2126, 0.7152, 0.0722));
}

fn shaded_change_luminance(shading: DirectShading, surface: ResolvedGPixel, wi: vec3f) -> f32 {
    return change_luminance(with_diffuse_factor(shading.lobes, surface.material), shading.arriving, surface, wi);
}

// Direct light of `sample` at a camera pixel: one shadow connection times the
// diffuse BRDF and, above the glossy roughness threshold, the specular BRDF.
// Light that reaches the camera pixel's surface from the sample through its
// shadow ray, in rgb, and the ray's transmission in a.
fn direct_connection(pixel: vec2u, depth: f32, surface: ResolvedGPixel, sample: DirectSample) -> ShadowTransmission {
    var raster_error = 0.0;
    // Finite-canopy and Gaussian primary surfaces write analytic intersection
    // depth. Ordinary raster meshes (including VG) retain the snapping bound.
    if (textureLoad(gbuffer, attachment_pixel(pixel), 0).a & 0x28000000u) == 0u {
        raster_error = raster_reconstruction_error(pixel, depth, surface.world_normal,
            view.main_pass_viewport.zw, view.world_from_clip, RASTER_SUBPIXEL_STEP);
    }
    return shade_direct_sample(sample, surface.world_position, surface.world_normal, raster_error);
}

fn blocker_distance(connection: ShadowTransmission) -> f32 {
    return select(-1.0, connection.distance, connection.energy.a == 0.0);
}

fn shade_direct(pixel: vec2u, depth: f32, surface: ResolvedGPixel, wo: vec3f, sample: DirectSample) -> DirectShading {
    let connection = direct_connection(pixel, depth, surface, sample);
    let brdf = direct_brdf_lobes(surface, wo, sample, connection.energy.a);
    return DirectShading(DirectLobes(connection.energy.rgb * brdf.diffuse, connection.energy.rgb * brdf.specular),
        connection.energy.rgb, blocker_distance(connection));
}

// The diffuse BRDF and, above the glossy roughness threshold, the specular
// BRDF towards `sample`, both with the cosine. `transmitted` is the fraction
// of the shadow ray that reached the light.
fn direct_response(surface: ResolvedGPixel, wo: vec3f, sample: DirectSample, transmitted: f32) -> vec3f {
    return with_diffuse_factor(direct_brdf_lobes(surface, wo, sample, transmitted), surface.material);
}

// The two lobes of `direct_response`, the diffuse one without the surface's
// diffuse factor.
fn direct_brdf_lobes(surface: ResolvedGPixel, wo: vec3f, sample: DirectSample, transmitted: f32) -> DirectLobes {
    // A reservoir's sample of the sky image carries the sun-like part of the
    // sky's light: its light times `sun_like_share`. `select_broad_sky` adds
    // the rest with a sample of its own.
    var sky_weight = 1.0;
    if sample.endpoint.w == LIGHT_SAMPLE_SKY {
        sky_weight = sun_like_share(sample.mesh_pdf, surface.world_normal, sample.wi);
    }
    var brdf = DirectLobes(sky_weight
        * evaluate_diffuse_brdf(wo, sample.wi, surface.world_normal, without_diffuse_factor(surface.material)), vec3f(0.0));
    if surface.material.roughness > SPECULAR_GI_FOR_DI_ROUGHNESS_THRESHOLD {
        var weight = sky_weight;
        // The independent glossy ray also sees mesh emitters. Partition their
        // common integrand even when the light proposal has been resampled.
        if sample.mesh_pdf > 0.0 && surface.material.roughness <= DIFFUSE_GI_REUSE_ROUGHNESS_THRESHOLD {
            let normal = view_facing_normal(surface.world_normal, wo);
            let bsdf_pdf = specular_brdf_pdf(wo, sample.wi, normal, surface.material.roughness);
            weight = power_heuristic(sample.mesh_pdf, bsdf_pdf * transmitted);
        }
        brdf.specular = weight * evaluate_specular_brdf(wo, sample.wi, surface.world_normal, surface.material);
    }
    return brdf;
}

// The share of a sky sample's light that the reservoirs carry at a surface
// with the normal `normal`: `sky_sample_weight`, the power heuristic of the
// sample's density `sample_pdf` per steradian against the density of a
// cosine-distributed direction. It is near 1 for a direction that light
// samples find far more often than a cosine-distributed direction would (the
// sun) and near 0 for the rest of the sky.
//
// One reservoir for the whole sky would select the sun at most pixels,
// because its unshadowed light is the largest. In the sun's shadow that
// sample is blocked, and the sky's remaining light would arrive only in the
// few frames in which the reservoir selects another direction, each time
// with a large weight. Two samples avoid that: the reservoir's sample for
// this share, and `select_broad_sky` for its complement.
fn sun_like_share(sample_pdf: f32, normal: vec3f, wi: vec3f) -> f32 {
    return sky_sample_weight(sample_pdf, dot(normal, wi));
}

// Light proposals that `select_broad_sky` resamples per pixel.
const BROAD_SKY_SAMPLES = 8u;

// A sample of the broad part of the sky image's light and the share of its
// light that belongs to that part.
struct BroadSkySample {
    // `energy` is the sky's radiance times the reciprocal of the sample's
    // density, without shadows; zero when no sample was selected.
    sample: DirectSample,
    // 1 - `sun_like_share` of the sample.
    share: f32,
}

// Selects the pixel's sample of the broad part of the sky image: each sky
// proposal's light times 1 - `sun_like_share`. Resamples `BROAD_SKY_SAMPLES`
// proposals of the light tile of the pixel's workgroup by that light without
// shadows. The caller traces one shadow ray to the sample and shades it with
// `broad_sky_lobes`. No sample in a scene whose sky is not sampled as a light.
fn select_broad_sky(surface: ResolvedGPixel, receiver: DirectReceiver, workgroup_id: vec2u, rng: ptr<function, u32>) -> BroadSkySample {
    if sky_light_share() == 0.0 { return BroadSkySample(); }
    var tile_rng = workgroup_id.x * 5782582u + workgroup_id.y;
    let tile_start = rand_range_u(light_tile_count(), &tile_rng) * 1024u;
    var chosen: DirectSample;
    var chosen_target = 0.0;
    var chosen_share = 0.0;
    var total = 0.0;
    for (var i = 0u; i < BROAD_SKY_SAMPLES; i++) {
        let proposal = resolved_light_proposal(tile_start + rand_range_u(1024u, rng));
        if proposal.world_position.w != LIGHT_SAMPLE_SKY { continue; }
        let light = calculate_resolved_light_contribution(proposal, receiver.position, receiver.normal);
        let share = 1.0 - sun_like_share(light.solid_angle_pdf, surface.world_normal, light.wi);
        let unshadowed = light_target(receiver, light.radiance, light.wi) * share;
        let weight = unshadowed * light.inverse_pdf;
        if !(weight > 0.0) { continue; }
        total += weight;
        if rand_f(rng) * total < weight {
            chosen = DirectSample(proposal.world_position, light.wi, light.radiance, light.solid_angle_pdf);
            chosen_target = unshadowed;
            chosen_share = share;
        }
    }
    if chosen_target == 0.0 { return BroadSkySample(); }
    // The mean of the proposals' weights estimates the light without shadows.
    chosen.energy *= total / (f32(BROAD_SKY_SAMPLES) * chosen_target);
    return BroadSkySample(chosen, chosen_share);
}

// The BRDF lobes towards a sample of `select_broad_sky`, both with the cosine
// and with the sample's share. The sample lights the diffuse lobe and, above
// the roughness at which no glossy ray is traced, the glossy lobe; below that
// roughness the glossy ray and the reservoir's sample share the glossy lobe
// (`direct_brdf_lobes`).
fn broad_sky_lobes(surface: ResolvedGPixel, wo: vec3f, sample: DirectSample, share: f32) -> DirectLobes {
    var lobes = DirectLobes(share
        * evaluate_diffuse_brdf(wo, sample.wi, surface.world_normal, without_diffuse_factor(surface.material)), vec3f(0.0));
    if surface.material.roughness > DIFFUSE_GI_REUSE_ROUGHNESS_THRESHOLD {
        lobes.specular = share * evaluate_specular_brdf(wo, sample.wi, surface.world_normal, surface.material);
    }
    return lobes;
}

// Largest relative error allowed from evaluating a light's BRDF at the light
// centre instead of averaging it over the light. For a GGX lobe of width alpha
// and a light of angular radius rho the error is at most rho^2 / (8 alpha^2):
// 0.53% for the sun (rho = 0.00465 rad) at the smallest alpha of the direct
// pass, 0.0225. A diffuse lobe counts as alpha = 1.
const CENTRE_SHADING_ERROR = 0.01;

// Light of all analytic lights at a camera pixel, each light through its own
// shadow ray, for DIRECT_LIGHT_SPLIT.
struct AnalyticShading {
    // Light the pixel reflects towards the camera.
    light: vec3f,
    // The same light without shadows, each light evaluated at its centre.
    unshadowed: vec3f,
    // Exposed luminance for the light change measurement (change_luminance).
    luminance: f32,
    // Widest penumbra in metres behind a blocker of any light's shadow ray.
    penumbra: f32,
    // Some light was shaded in a sampled direction across it, and that
    // direction changed its unshadowed light by more than 1% of its value at
    // the light centre.
    direction_noise: bool,
}

fn shade_analytic_lights(pixel: vec2u, depth: f32, surface: ResolvedGPixel, wo: vec3f, receiver: DirectReceiver,
    count: u32, rng: ptr<function, u32>) -> AnalyticShading {
    var result: AnalyticShading;
    let glossy = surface.material.roughness > SPECULAR_GI_FOR_DI_ROUGHNESS_THRESHOLD;
    let lobe = select(1.0, surface.material.roughness, glossy);
    for (var i = 0u; i < count; i++) {
        // Lights small against the BRDF lobe are shaded at their centre and
        // only the shadow ray samples a direction across them, so the ratio
        // of shaded to unshadowed light is the ray's transmission alone.
        let radius = analytic_light_radius(i, surface.world_position);
        let at_centre_only = radius * radius <= 8.0 * CENTRE_SHADING_ERROR * lobe * lobe;
        let centre = analytic_light_centre(i, surface.world_position);
        var at_centre = vec3f(0.0);
        if any(centre.energy > vec3f(0.0)) {
            at_centre = centre.energy * direct_response(surface, wo, centre, 1.0);
            result.unshadowed += at_centre;
        }
        let sample = sample_analytic_light(i, surface.world_position, rng);
        if !(light_target(receiver, sample.energy, sample.wi) > 0.0) {
            result.direction_noise = result.direction_noise || any(at_centre > vec3f(0.0));
            continue;
        }
        let connection = direct_connection(pixel, depth, surface, sample);
        var light: vec3f;
        if at_centre_only {
            light = at_centre * select(vec3f(0.0), connection.energy.rgb / sample.energy, sample.energy > vec3f(0.0));
        } else {
            // An analytic light has no mesh MIS weight, so the response does
            // not depend on the transmission.
            let response = direct_response(surface, wo, sample, 1.0);
            light = connection.energy.rgb * response;
            let sampled = sample.energy * response;
            result.direction_noise = result.direction_noise || any(abs(sampled - at_centre) > 0.01 * at_centre);
        }
        let blocker = blocker_distance(connection);
        result.light += light;
        result.luminance += change_luminance(light, connection.energy.rgb, surface, sample.wi);
        if blocker >= 0.0 {
            result.penumbra = max(result.penumbra, analytic_penumbra_width(i, surface.world_position, blocker));
        }
    }
    return result;
}

// Every camera pixel of a scene lit by analytic lights, when DIRECT_LIGHT_SPLIT
// is set. It stores, in exposed units, the unshadowed light of all analytic
// lights evaluated at their centres, and per colour channel the ratio of the
// shaded light to it. For lights shaded at their centre (CENTRE_SHADING_ERROR)
// the ratio is the shadow rays' transmission weighted by each light's
// unshadowed light. It also stores the widest penumbra width behind a blocker,
// and in bit 0 of the last word whether a light shaded in a sampled direction
// made the ratio vary for reasons other than shadows. direct_light.wesl filters
// the ratio and multiplies it by the unshadowed light.
@compute @workgroup_size(8, 8, 1)
fn sample_direct_light(@builtin(global_invocation_id) id: vec3u) {
    let pixel = id.xy;
    let size = vec2u(view.main_pass_viewport.zw);
    if any(pixel >= size) { return; }
    let count = analytic_light_count();
    let depth = textureLoad(depth_buffer, attachment_pixel(pixel), 0);
    let packed = textureLoad(gbuffer, attachment_pixel(pixel), 0);
    if count == 0u || depth == 0.0 || raster_hidden(pixel, lighting_constants.reset) || mirror_pixel(packed) {
        textureStore(direct_light_samples, pixel, vec4u(0u));
        return;
    }
    let surface = gpixel_resolve(packed, depth, pixel, view.main_pass_viewport.zw, view.world_from_clip);
    if !needs_light_reservoir(surface.material) {
        textureStore(direct_light_samples, pixel, vec4u(0u));
        return;
    }
    let wo = camera_outgoing(surface.world_position, view.view_from_world, view.clip_from_view);
    let receiver = direct_receiver(surface.world_position, surface.world_normal, surface.material, wo);
    // light_gradients repeats this random sequence in the next frame.
    let pixel_index = pixel.x + pixel.y * size.x;
    var rng = pixel_index + lighting_constants.frame_index;
    forest_set_seed(vec2u(pixel_index, lighting_constants.frame_index));
    let shading = shade_analytic_lights(pixel, depth, surface, wo, receiver, count, &rng);
    store_direct_luminance(pixel, shading.luminance);
    let ratio = select(vec3f(0.0), min(shading.light / shading.unshadowed, vec3f(MAX_DIRECT_RATIO)),
        shading.unshadowed > vec3f(0.0));
    textureStore(direct_light_samples, pixel, vec4u(vec3_to_rgb9e5_(shading.unshadowed * view.exposure),
        pack2x16float(ratio.rg), pack2x16float(vec2f(ratio.b, shading.penumbra)), u32(shading.direction_noise)));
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
        // spatial_and_shade or sample_direct_light drew the previous sample
        // from this random sequence.
        let previous_index = previous_pixel.x + previous_pixel.y * u32(view.main_pass_viewport.z);
        var rng = previous_index + lighting_constants.frame_index - FRAME_SEED_STEP;
        if (lighting_constants.reset & DIRECT_LIGHT_SPLIT) != 0u {
            return shade_analytic_lights(pixel, depth, surface, wo, receiver, count, &rng).luminance;
        }
        sample = sample_analytic_lights(receiver, count, &rng);
    } else {
        var reservoir = load_reservoir_a(previous_pixel);
        if !reservoir_valid(reservoir) { return 0.0; }
        reservoir.sample.light_id = current_light_id(reservoir.sample.light_id);
        if !reservoir_valid(reservoir) { return 0.0; }
        let resolved = resolve_scene_light_sample(reservoir.sample);
        let contribution = resolved_reservoir_contribution(reservoir, resolved, receiver);
        sample = DirectSample(resolved.world_position, contribution.wi,
            contribution.radiance * reservoir.unbiased_contribution_weight, contribution.mesh_pdf);
    }
    if all(sample.energy == vec3f(0.0)) { return 0.0; }
    return shaded_change_luminance(shade_direct(pixel, depth, surface, wo, sample), surface, sample.wi);
}

fn reservoir_sample(result: ReservoirMergeResult) -> DirectSample {
    if !reservoir_valid(result.merged_reservoir) { return DirectSample(); }
    return DirectSample(result.selected_light_world_position, result.wi,
        result.selected_sample_radiance * result.merged_reservoir.unbiased_contribution_weight, result.mesh_pdf);
}

// Light of `sample` that reaches `world_position` through one shadow ray (rgb),
// the fraction of the ray that passed (a), and the blocker distance.
fn shade_direct_sample(sample: DirectSample, world_position: vec3<f32>, world_normal: vec3<f32>, raster_error: f32) -> ShadowTransmission {
@if(RAY_MATERIAL_FOOTPRINTS) {
    let width = primary_ray_cone(view.clip_from_view, view.main_pass_viewport.zw, distance(view.world_position,world_position)).x;
    var shadow = trace_light_footprint(offset_surface_ray(world_position,world_normal,view.world_position,raster_error), sample.endpoint, width);
}
@if(!RAY_MATERIAL_FOOTPRINTS) {
    var shadow = trace_light_transmission_with_support(offset_surface_ray(world_position, world_normal, view.world_position, raster_error),
        sample.endpoint);
}
    shadow.energy = vec4f(sample.energy * shadow.energy.rgb, shadow.energy.a);
    return shadow;
}

fn generate_initial_reservoir(receiver: DirectReceiver, workgroup_id: vec2<u32>, samples: u32, rng: ptr<function, u32>) -> Reservoir {
    var workgroup_rng = (workgroup_id.x * 5782582u) + workgroup_id.y;
    let light_tile_start = rand_range_u(light_tile_count(), &workgroup_rng) * 1024u;

    var reservoir = empty_reservoir();
    var weight_sum = 0.0;
    let mis_weight = 1.0 / f32(samples);
    let own_shadow_rays = analytic_light_count() != 0u;

    var reservoir_target_function = 0.0;
    var selected_tile_sample = 0u;
    for (var i = 0u; i < samples; i++) {
        let tile_sample = light_tile_start + rand_range_u(1024u, rng);
        let resolved_light_sample = resolved_light_proposal(tile_sample);
        let light_contribution = calculate_resolved_light_contribution(resolved_light_sample, receiver.position, receiver.normal);

        var target_function = light_target(receiver, light_contribution.radiance, light_contribution.wi);
        if resolved_light_sample.world_position.w == LIGHT_SAMPLE_SKY {
            // The share of the sample that `direct_brdf_lobes` shades.
            target_function *= sun_like_share(light_contribution.solid_angle_pdf, receiver.normal, light_contribution.wi);
        } else if own_shadow_rays {
            // Analytic lights with their own shadow rays are no light of the reservoir.
            target_function = 0.0;
        }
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
    temporal.reservoir.sample.light_id = current_light_id(temporal.reservoir.sample.light_id);
    if !reservoir_valid(temporal.reservoir) {
        return NeighborInfo(empty_reservoir(), DirectReceiver());
    }

    temporal.reservoir.confidence_weight = min(temporal.reservoir.confidence_weight, CONFIDENCE_WEIGHT_CAP);

    return temporal;
}

// This frame's `light_id` of a sample that a reservoir stored in the previous
// frame, or `NULL_LIGHT_ID` when its light left the scene. The sky image keeps
// its id; a sky sample of a sky that is no longer sampled as a light resolves
// to a sample without light.
fn current_light_id(previous: u32) -> u32 {
    if previous == SKY_LIGHT_ID { return previous; }
    let light_id = previous_frame_light_id_translations[previous >> 16u];
    if light_id == LIGHT_NOT_PRESENT_THIS_FRAME { return NULL_LIGHT_ID; }
    return (light_id << 16u) | (previous & 0xFFFFu);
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
        canonical_resolved = resolve_scene_light_sample(canonical_reservoir.sample);
    }
    var other_resolved: ResolvedLightSample;
    if reservoir_valid(other_reservoir) {
        other_resolved = resolve_scene_light_sample(other_reservoir.sample);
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
    var target_function = light_target(receiver, light_contribution.radiance, light_contribution.wi);
    let pdf = light_contribution.solid_angle_pdf * light_selection_probability(reservoir.sample.light_id);
    if resolved.world_position.w == LIGHT_SAMPLE_SKY {
        target_function *= sun_like_share(pdf, receiver.normal, light_contribution.wi);
    } else if analytic_light_count() != 0u {
        // A sample that a reservoir kept from a frame in which the scene's
        // lights had no shadow rays of their own.
        target_function = 0.0;
    }
    return ReservoirContribution(light_contribution.radiance, target_function, light_contribution.wi, pdf);
}
