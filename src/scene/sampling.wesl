import bevy_solarik::scene::fog::fog_transmission;
import bevy_solarik::scene::solid_boundary::{medium_at, scene_has_solid_media, may_hit_primary_glass};
import bevy_solarik::scene::dielectric::medium_transmission;
@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::raytracing_scene_bindings::{trace_shadow_ray_filtered, resolve_ray_hit_filtered, advance_ray_cone};
import bevy_solarik::scene::raytracing_scene_bindings::trace_shadow_blocker;
import bevy_solarik::scene::scene_hit::scene_hit_is_miss;
import bevy_solarik::scene::raytracing_scene_bindings::scene_hit_material;
import bevy_solarik::scene::raytracing_scene_bindings::scene_hit_alpha;
import bevy_solarik::scene::raytracing_scene_bindings::scene_requires_ordered_transport;
@if((PRIMARY_CANOPY_DIRECT_ONLY)) import bevy_solarik::realtime::primary_light_trace::light_trace_set;
import bevy_pbr::render::pbr_lighting::D_GGX;
import bevy_pbr::render::utils::rand_f;
import bevy_pbr::render::utils::rand_vec2f;
import bevy_pbr::render::utils::rand_u;
import bevy_pbr::render::utils::rand_range_u;
import bevy_render::maths::PI_2;
import bevy_render::maths::orthonormalize;
import bevy_solarik::scene::thin_glass::thin_glass_weights;
import bevy_solarik::scene::raytracing_scene_bindings::sky_light;
import bevy_solarik::scene::raytracing_scene_bindings::directional_light_transmittance;
import bevy_solarik::scene::raytracing_scene_bindings::trace_shadow_ray;
import bevy_solarik::scene::raytracing_scene_bindings::resolve_ray_hit_full;
import bevy_solarik::scene::raytracing_scene_bindings::MATERIAL_FLAG_ALPHA_BLEND;
import bevy_solarik::scene::raytracing_scene_bindings::MATERIAL_FLAG_ALPHA_MASK;
import bevy_solarik::scene::raytracing_scene_bindings::trace_ray;
import bevy_solarik::scene::raytracing_scene_bindings::RAY_T_MIN;
import bevy_solarik::scene::raytracing_scene_bindings::ray_max_distance;
import bevy_solarik::scene::raytracing_scene_bindings::light_sources;
import bevy_solarik::scene::raytracing_scene_bindings::directional_lights;
import bevy_solarik::scene::raytracing_scene_bindings::local_lights;
import bevy_solarik::scene::raytracing_scene_bindings::LightSource;
import bevy_solarik::scene::raytracing_scene_bindings::LIGHT_SOURCE_KIND_DIRECTIONAL;
import bevy_solarik::scene::raytracing_scene_bindings::light_source_is_emissive_mesh;
import bevy_solarik::scene::raytracing_scene_bindings::resolve_triangle_data_full;
import bevy_solarik::scene::raytracing_scene_bindings::{geometry_ids, transforms, load_vertices, transformed_triangle_area, emitter_trial_acceptance};
import bevy_solarik::scene::raytracing_scene_bindings::materials;
import bevy_solarik::scene::raytracing_scene_bindings::material_ids;
import bevy_solarik::scene::raytracing_scene_bindings::resolve_material_alpha;
import bevy_solarik::scene::raytracing_scene_bindings::MATERIAL_FLAG_DIFFUSE_BLEND;
import bevy_solarik::scene::raytracing_scene_bindings::ResolvedRayHitFull;
import bevy_solarik::scene::raytracing_scene_bindings::MIRROR_ROUGHNESS_THRESHOLD;
import bevy_solarik::scene::raytracing_scene_bindings::emits_toward;
import bevy_solarik::scene::collimated::collimated_weight;
import bevy_solarik::scene::raytracing_scene_bindings::{tlas, candidate_is_solid, RAY_VISIBLE, RAY_SHADOW_ONLY};
import bevy_solarik::scene::scene_hit::{scene_coarse, scene_triangle};
import bevy_solarik::filtered_canopy_scene::{forest_trace_scene_impl, forest_next_seed};

enable wgpu_ray_query;




fn power_heuristic(f: f32, g: f32) -> f32 {
    return balance_heuristic(f * f, g * g);
}

fn balance_heuristic(f: f32, g: f32) -> f32 {
    // Need to guard against NaNs since ReSTIR reservoirs can have UCW=0
    if f == 0.0 {
        return 0.0;
    }
    return max(0.0, 1.0 / (1.0 + (g / f)));
}

// https://gpuopen.com/download/[REDACTED:high-entropy].pdf (Listing 1)
// Result is invalid when output.z <= 0.0, and must be discarded
fn sample_ggx_vndf(wi_tangent: vec3<f32>, roughness: f32, rng: ptr<function, u32>) -> vec3<f32> {
    // Mirror BRDF case
    if roughness <= MIRROR_ROUGHNESS_THRESHOLD {
        return vec3(-wi_tangent.xy, wi_tangent.z);
    }

    let i = wi_tangent;
    let rand = rand_vec2f(rng);
    let i_std = normalize(vec3(i.xy * roughness, i.z));
    let phi = PI_2 * rand.x;
    let a = roughness;
    let s = 1.0 + length(vec2(i.xy));
    let a2 = a * a;
    let s2 = s * s;
    let k = (1.0 - a2) * s2 / (s2 + a2 * i.z * i.z);
    let b = select(i_std.z, k * i_std.z, i.z > 0.0);
    let z = fma(1.0 - rand.y, 1.0 + b, -b);
    let sin_theta = sqrt(saturate(1.0 - z * z));
    let o_std = vec3(sin_theta * cos(phi), sin_theta * sin(phi), z);
    let m_std = i_std + o_std;
    let m = normalize(vec3(m_std.xy * roughness, m_std.z));
    return 2.0 * dot(i, m) * m - i;
}

fn ggx_vndf_sample_invalid(ray_tangent: vec3<f32>) -> bool {
    return !(ray_tangent.z > 0.0);
}

// https://gpuopen.com/download/[REDACTED:high-entropy].pdf (Listing 2)
fn ggx_vndf_pdf(wi_tangent: vec3<f32>, wo_tangent: vec3<f32>, roughness: f32) -> f32 {
    // Ideal reflection is a discrete event with zero solid-angle density.
    if roughness <= MIRROR_ROUGHNESS_THRESHOLD { return 0.0; }

    let i = wi_tangent;
    let o = wo_tangent;
    let m = normalize(i + o);
    let ndf = D_GGX(roughness, saturate(m.z));
    let ai = roughness * i.xy;
    let len2 = dot(ai, ai);
    let t = sqrt(len2 + i.z * i.z);
    var pdf: f32;
    if i.z >= 0.0 {
        let a = roughness;
        let s = 1.0 + length(i.xy);
        let a2 = a * a;
        let s2 = s * s;
        let k = (1.0 - a2) * s2 / (s2 + a2 * i.z * i.z);
        pdf = ndf / (2.0 * (k * i.z + t));
    } else {
        pdf = ndf * (t - i.z) / (2.0 * len2);
    }

    return select(pdf, 0.0, isnan(pdf));
}

fn isnan(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u;
}

const NULL_LIGHT_ID = 0xFFFFFFFFu;
// The `light_id` of a sample of the sky image (`sky_light.wesl`). Its `seed`
// holds the direction as a cell of the sky table. It is no entry of
// `light_sources`.
const SKY_LIGHT_ID: u32 = 0xFFFFFFFEu;


struct LightSample {
    light_id: u32,
    seed: u32,
}

// What kind of light a resolved sample came from, in world_position.w.
// (Typed: the shader composer only exports typed constants across modules.)
const LIGHT_SAMPLE_DIRECTIONAL: f32 = 0.0;   // xyz is the direction to the light
const LIGHT_SAMPLE_EMISSIVE_MESH: f32 = 1.0; // xyz is a point on a triangle that emits from its front face
const LIGHT_SAMPLE_LOCAL: f32 = 2.0;         // xyz is a point on a point/spot light's sphere
const LIGHT_SAMPLE_TWO_SIDED_MESH: f32 = 3.0; // xyz is a point on a triangle that emits from both faces
const LIGHT_SAMPLE_SKY: f32 = 4.0;           // xyz is the direction to a point of the sky image

// The sample's xyz is a direction and its light is infinitely far away.
fn light_sample_is_direction(kind: f32) -> bool {
    return kind == LIGHT_SAMPLE_DIRECTIONAL || kind == LIGHT_SAMPLE_SKY;
}

struct ResolvedLightSample {
    world_position: vec4<f32>,
    world_normal: vec3<f32>,
    radiance: vec3<f32>,
    inverse_pdf: f32,
    // Point and spot lights only: the cone axis, cos(outer) and cos(inner)
    // (-1 = no cone) and the raster path's range. Receiver-dependent, so
    // they are applied in calculate_resolved_light_contribution, not here.
    spot_direction: vec3<f32>,
    spot_cos: vec2<f32>,
    range: f32,
}

struct LightContribution {
    radiance: vec3<f32>,
    inverse_pdf: f32,
    wi: vec3<f32>,
    brdf_rays_can_hit: bool,
    // Solid-angle density for MIS only; inverse_pdf remains in area measure.
    solid_angle_pdf: f32,
}

struct LightContributionNoPdf {
    radiance: vec3<f32>,
    wi: vec3<f32>,
}

struct GenerateRandomLightSampleResult {
    light_sample: LightSample,
    resolved_light_sample: ResolvedLightSample,
}

fn sample_random_light(ray_origin: vec3<f32>, origin_world_normal: vec3<f32>, rng: ptr<function, u32>) -> LightContribution {
    let sample = generate_random_light_sample(rng);
    var light_contribution = calculate_resolved_light_contribution(sample.resolved_light_sample, ray_origin, origin_world_normal);
    light_contribution.radiance *= trace_light_visibility(ray_origin, sample.resolved_light_sample.world_position);
    return light_contribution;
}

// A thin diffuse receiver can see lights on either side. Evaluate geometry
// at the true surface; offset only the visibility ray toward the sampled side.
fn sample_random_light_two_sided(ray_origin: vec3<f32>, origin_world_normal: vec3<f32>, geometric_normal: vec3<f32>, rng: ptr<function, u32>) -> LightContribution {
    let sample = generate_random_light_sample(rng);
    var contribution = calculate_resolved_light_contribution(sample.resolved_light_sample, ray_origin, origin_world_normal);
    let side = select(-1.0, 1.0, dot(geometric_normal, contribution.wi) >= 0.0);
    let origin = ray_origin + geometric_normal * (side * RAY_T_MIN);
    contribution.radiance *= trace_light_visibility(origin, sample.resolved_light_sample.world_position);
    return contribution;
}

// Convert area density to solid angle at the previous scattering vertex.
fn area_to_solid_angle_pdf(area_pdf: f32, distance_squared: f32, light_cosine: f32) -> f32 {
    if area_pdf <= 0.0 || distance_squared <= 0.0 { return 0.0; }
    return area_pdf * distance_squared / max(abs(light_cosine), 0.000001);
}

fn random_emissive_light_solid_angle_pdf(hit: ResolvedRayHitFull, previous_position: vec3<f32>) -> f32 {
    let delta = hit.world_position - previous_position;
    let distance_squared = dot(delta, delta);
    if distance_squared <= 0.0 { return 0.0; }
    // A light sample reaches `previous_position` only from a face that emits.
    if !emits_toward(hit.material.double_sided, hit.triangle_world_normal, -delta) { return 0.0; }
    let cosine = dot(-delta / sqrt(distance_squared), hit.triangle_world_normal);
    return area_to_solid_angle_pdf(random_emissive_light_pdf(hit), distance_squared, cosine);
}

fn random_emissive_light_pdf(hit: ResolvedRayHitFull) -> f32 {
    if hit.triangle_area <= 0.0 { return 0.0; }
    return hit.light_probability * hit.triangle_probability / hit.triangle_area;
}

fn generate_random_light_sample(rng: ptr<function, u32>) -> GenerateRandomLightSampleResult {
    let light_count = arrayLength(&light_sources);
    if light_count == 0u {
        return GenerateRandomLightSampleResult(LightSample(NULL_LIGHT_ID, 0u), ResolvedLightSample());
    }
    let bin_id = rand_range_u(light_count, rng);
    let bin = light_sources[bin_id];
    let light_id = select(bin.alias_index, bin_id, rand_f(rng) < bin.alias_threshold);

    let light_source = light_sources[light_id];
    // The minimum-sized storage binding holds a zero record in a dark scene.
    if light_source.selection_probability <= 0.0 {
        return GenerateRandomLightSampleResult(LightSample(NULL_LIGHT_ID, 0u), ResolvedLightSample());
    }

    var triangle_id = 0u;
    if light_source_is_emissive_mesh(light_source) {
        triangle_id = sample_emitter_triangle(light_source.id, rng);
    }

    let seed = rand_u(rng);
    let light_sample = LightSample((light_id << 16u) | triangle_id, seed);

    var resolved_light_sample = resolve_light_sample(light_sample, light_source);
    resolved_light_sample.inverse_pdf /= light_source.selection_probability;

    return GenerateRandomLightSampleResult(light_sample, resolved_light_sample);
}

fn sample_emitter_triangle(slot: u32, rng: ptr<function, u32>) -> u32 {
    let g = geometry_ids[slot];
    let acceptance = emitter_trial_acceptance(g);
    if acceptance >= 0.01 && acceptance <= 0.99 {
        let transform = transforms[slot];
        let linear = mat3x3f(transform[0].xyz, transform[1].xyz, transform[2].xyz);
        for (var attempt = 0u; attempt < 4u; attempt++) {
            let triangle = rand_range_u(g.triangle_count, rng);
            let area = transformed_triangle_area(linear, load_vertices(g, triangle));
            if rand_f(rng) < area / g.max_triangle_area { return triangle; }
        }
    }
    return rand_range_u(g.triangle_count, rng);
}

fn resolve_light_sample(light_sample: LightSample, light_source: LightSource) -> ResolvedLightSample {
    if light_source.kind == LIGHT_SOURCE_KIND_DIRECTIONAL {
        let directional_light = directional_lights[light_source.id];

@if(!NO_DIRECTIONAL_LIGHT_SOFT_SHADOWS) {
        // Sample a random direction within a cone whose base is the sun approximated as a disk
        // https://www.realtimerendering.com/raytracinggems/unofficial_RayTracingGems_v1.9.pdf#0004286901.INDD%3ASec30%3A305
        var rng = light_sample.seed;
        let random = rand_vec2f(&rng);
        let cos_theta = (1.0 - random.x) + random.x * directional_light.cos_theta_max;
        let sin_theta = sqrt(1.0 - cos_theta * cos_theta);
@if(PRIMARY_CANOPY_DIRECT_ONLY) {
        light_trace_set(19u,vec4f(random,cos_theta,sin_theta));
}
        let phi = random.y * PI_2;
        let x = cos(phi) * sin_theta;
        let y = sin(phi) * sin_theta;
        var direction_to_light = vec3(x, y, cos_theta);

        // Rotate the ray so that the cone it was sampled from is aligned with the light direction
        direction_to_light = orthonormalize(directional_light.direction_to_light) * direction_to_light;
}
@if(!(!NO_DIRECTIONAL_LIGHT_SOFT_SHADOWS)) {
        let direction_to_light = directional_light.direction_to_light;
}

        return ResolvedLightSample(
            vec4(direction_to_light, LIGHT_SAMPLE_DIRECTIONAL),
            -direction_to_light,
            directional_light.luminance,
            directional_light.inverse_pdf,
            vec3(0.0, 0.0, 1.0),
            vec2(-1.0),
            0.0,
        );
    } else if !light_source_is_emissive_mesh(light_source) {
        // A point or spot light: a point uniformly on its sphere, with the
        // sphere's outward normal, surface radiance and area. The sample is
        // resolved without a receiver (the tiles presample it, and the
        // resampling re-resolves it at other pixels), so the whole sphere is
        // sampled rather than the cap a receiver would see; the far half has
        // cos_theta_light <= 0 and falls out of the resampling at no cost.
        // Expectation at a facing receiver: radiance × π r² / d², the light's
        // intensity over d², which is what the raster path computes.
        let light = local_lights[light_source.id];
        let direction = uniform_sphere_direction(light_sample.seed);

        return ResolvedLightSample(
            vec4(light.position + direction * light.radius, LIGHT_SAMPLE_LOCAL),
            direction,
            light.radiance,
            light.inverse_pdf,
            light.direction,
            vec2(light.cos_outer, light.cos_inner),
            light.range,
        );
    } else {
        let triangle_id = light_sample.light_id & 0xFFFFu;
        let barycentrics = triangle_barycentrics(light_sample.seed);
        let triangle_data = resolve_triangle_data_full(light_source.id, triangle_id, barycentrics);

        let raw_material = materials[material_ids[light_source.id]];
        var emission = triangle_data.material.emissive.rgb;
        let coverage_flags = MATERIAL_FLAG_DIFFUSE_BLEND | MATERIAL_FLAG_ALPHA_BLEND | MATERIAL_FLAG_ALPHA_MASK;
        if (raw_material.flags & coverage_flags) != 0u {
            let alpha = clamp(resolve_material_alpha(raw_material, triangle_data.uv) * triangle_data.vertex_alpha, 0.0, 1.0);
            if (raw_material.flags & MATERIAL_FLAG_ALPHA_MASK) != 0u {
                emission *= select(0.0, 1.0, alpha >= raw_material.alpha_cutoff);
            } else {
                emission *= alpha;
            }
        }
        return ResolvedLightSample(
            vec4(triangle_data.world_position,
                select(LIGHT_SAMPLE_EMISSIVE_MESH, LIGHT_SAMPLE_TWO_SIDED_MESH, triangle_data.material.double_sided)),
            triangle_data.triangle_world_normal,
            emission,
            triangle_data.triangle_area / max(triangle_data.triangle_probability, 1e-30),
            raw_material.emission_cone.xyz,
            vec2(raw_material.emission_cone.w, 0.0),
            select(0.0, -2.0, raw_material.emission_cone.w > 0.0),
        );
    }
}

fn calculate_resolved_light_contribution(resolved_light_sample: ResolvedLightSample, ray_origin: vec3<f32>, origin_world_normal: vec3<f32>) -> LightContribution {
    let positional = !light_sample_is_direction(resolved_light_sample.world_position.w);
    let ray = resolved_light_sample.world_position.xyz - select(vec3(0.0), ray_origin, positional);
    let light_distance = length(ray);
    if light_distance <= 0.0 || resolved_light_sample.inverse_pdf <= 0.0 { return LightContribution(); }
    let wi = ray / light_distance;

    // A triangle of a double-sided material emits from both faces
    // (`emits_toward`); every other light emits toward its normal's side.
    let two_sided = resolved_light_sample.world_position.w == LIGHT_SAMPLE_TWO_SIDED_MESH;
    let light_cosine = dot(-wi, resolved_light_sample.world_normal);
    let cos_theta_light = select(saturate(light_cosine), abs(light_cosine), two_sided);
    let light_distance_squared = light_distance * light_distance;

    var radiance = resolved_light_sample.radiance * (cos_theta_light / light_distance_squared);
    if resolved_light_sample.world_position.w == LIGHT_SAMPLE_LOCAL {
        radiance *= local_light_attenuation(resolved_light_sample, wi, light_distance_squared);
    }

    if resolved_light_sample.range == -2.0 {
        radiance *= collimated_weight(vec4(resolved_light_sample.spot_direction, resolved_light_sample.spot_cos.x), -wi);
    }

    // A BRDF ray meets the light of an emissive mesh when it hits the mesh, and
    // the light of the sky image when it leaves the scene. The other lights
    // are reached by next-event estimation alone, so their MIS weight is 1.
    // A sky sample has unit distance and unit cosine, so the conversion below
    // returns its density per steradian unchanged.
    let brdf_rays_can_hit = two_sided || resolved_light_sample.world_position.w == LIGHT_SAMPLE_EMISSIVE_MESH
        || resolved_light_sample.world_position.w == LIGHT_SAMPLE_SKY;
    var solid_angle_pdf = 0.0;
    if brdf_rays_can_hit && resolved_light_sample.inverse_pdf > 0.0 {
        solid_angle_pdf = area_to_solid_angle_pdf(1.0 / resolved_light_sample.inverse_pdf,
            light_distance_squared, light_cosine);
    }
    return LightContribution(radiance, resolved_light_sample.inverse_pdf, wi, brdf_rays_can_hit, solid_angle_pdf);
}

// The raster path's cone and range on a point or spot light sample
// (bevy_pbr's pbr_lighting.wgsl: Filament's smooth cone and range window),
// so both paths compute the same irradiance from the same lamp. `wi` points
// from the receiver to the sample.
fn local_light_attenuation(sample: ResolvedLightSample, wi: vec3<f32>, light_distance_squared: f32) -> f32 {
    var attenuation = 1.0;
    let cos_outer = sample.spot_cos.x;
    if cos_outer > -1.0 {
        let cd = dot(sample.spot_direction, -wi);
        let t = saturate((cd - cos_outer) / max(sample.spot_cos.y - cos_outer, 1e-4));
        attenuation = t * t;
    }
    let factor = light_distance_squared / (sample.range * sample.range);
    let window = saturate(1.0 - factor * factor);
    return attenuation * window * window;
}

// Virtual emitters are additive and do not occlude geometry or one another.
// Only an estimator excluded from NEE may collect these hits. Ordinary NEE
// keeps full weight; straight panes retain ownership until a scattering event.
fn analytic_light_radiance(origin: vec3<f32>, wi: vec3<f32>, limit: f32, owned: bool, scatter_position: vec3<f32>, extinction: vec3f) -> vec3<f32> {
    return analytic_light_radiance_with_sun(origin, wi, limit, owned, scatter_position, extinction, vec3f(1.0));
}

fn analytic_light_radiance_with_sun(origin: vec3f, wi: vec3f, limit: f32, owned: bool,
    scatter_position: vec3f, extinction: vec3f, sun_weight: vec3f) -> vec3f {
    if !owned || limit <= RAY_T_MIN { return vec3(0.0); }
    var radiance = vec3(0.0);
    for (var i = 0u; i < sky_light.local_light_count; i += 1u) {
        let light = local_lights[i];
        let offset = origin - light.position;
        let b = dot(offset, wi);
        let c = dot(offset, offset) - light.radius * light.radius;
        let discriminant = b * b - c;
        if discriminant <= 0.0 { continue; }
        // Near side only: the sphere emits outwards, including for inside rays.
        let t = -b - sqrt(discriminant);
        if t <= RAY_T_MIN || t >= limit { continue; }
        let sample = ResolvedLightSample(vec4(origin + t * wi, LIGHT_SAMPLE_LOCAL),
            normalize(origin + t * wi - light.position), light.radiance,
            light.inverse_pdf, light.direction, vec2(light.cos_outer, light.cos_inner), light.range);
        // Straight panes move the traversal origin, not the lighting receiver.
        let light_ray = sample.world_position.xyz - scatter_position;
        let distance_squared = dot(light_ray, light_ray);
        if distance_squared > 0.0 {
            radiance += fog_transmission(origin, wi, t) * exp(-extinction * t) * light.radiance * local_light_attenuation(sample,
                light_ray / sqrt(distance_squared), distance_squared);
        }
    }
    if limit == ray_max_distance() {
        for (var i = 0u; i < sky_light.directional_light_count; i += 1u) {
            let light = directional_lights[i];
            if light.cos_theta_max < 1.0 && dot(wi, light.direction_to_light) >= light.cos_theta_max {
                radiance += fog_transmission(origin, wi, limit) * exp(-extinction * limit) * light.luminance * sun_weight;
            }
        }
    }
    return radiance;
}

// A uniformly distributed direction on the unit sphere from a seed.
fn uniform_sphere_direction(seed: u32) -> vec3<f32> {
    var rng = seed;
    let random = rand_vec2f(&rng);
    let z = 1.0 - 2.0 * random.x;
    let r = sqrt(max(1.0 - z * z, 0.0));
    let phi = PI_2 * random.y;
    return vec3(r * cos(phi), r * sin(phi), z);
}

fn resolve_and_calculate_light_contribution(light_sample: LightSample, ray_origin: vec3<f32>, origin_world_normal: vec3<f32>) -> LightContributionNoPdf {
    let resolved_light_sample = resolve_light_sample(light_sample, light_sources[light_sample.light_id >> 16u]);
    let light_contribution = calculate_resolved_light_contribution(resolved_light_sample, ray_origin, origin_world_normal);
    return LightContributionNoPdf(light_contribution.radiance, light_contribution.wi);
}

struct TransmittedLightContribution {
    light: LightContribution,
    continuation_probability: f32,
}

// RGB transport is intentionally separate from scalar ReSTIR visibility.
fn sample_random_light_transmitted(ray_origin: vec3<f32>, world_normal: vec3<f32>, geometric_normal: vec3<f32>, rng: ptr<function, u32>) -> TransmittedLightContribution {
    return sample_light_footprint(ray_origin, world_normal, geometric_normal, 0.0, rng);
}
fn sample_light_footprint(ray_origin: vec3f, world_normal: vec3f, geometric_normal: vec3f, diameter: f32, rng: ptr<function, u32>) -> TransmittedLightContribution {
    let sample = generate_random_light_sample(rng).resolved_light_sample;
    return connect_light_sample(sample, ray_origin, world_normal, geometric_normal, diameter, vec3f(0.0));
}

fn connect_light_sample(sample: ResolvedLightSample, ray_origin: vec3f, world_normal: vec3f, geometric_normal: vec3f, diameter: f32, hemisphere: vec3f) -> TransmittedLightContribution {
    var light = calculate_resolved_light_contribution(sample, ray_origin, world_normal);
    // A zero hemisphere accepts both sides for transmissive materials.
    if dot(hemisphere, light.wi) < 0.0 { light.radiance = vec3f(0.0); }
    if light.inverse_pdf <= 0.0 || all(light.radiance == vec3f(0.0)) { return TransmittedLightContribution(light, 0.0); }
    let side = select(-1.0, 1.0, dot(geometric_normal, light.wi) >= 0.0);
    let origin = ray_origin + geometric_normal * (side * RAY_T_MIN);
@if(RAY_MATERIAL_FOOTPRINTS) {
    let transmission = trace_light_footprint(origin, sample.world_position, diameter).energy;
}
@if(!RAY_MATERIAL_FOOTPRINTS) {
    let transmission = trace_light_transmission(origin, sample.world_position);
}
@if(PRIMARY_CANOPY_DIRECT_ONLY) {
    light_trace_set(10u,sample.world_position);
    light_trace_set(11u,vec4f(sample.radiance,sample.inverse_pdf));
    light_trace_set(12u,vec4f(light.wi,light.solid_angle_pdf));
    light_trace_set(13u,vec4f(light.radiance,light.inverse_pdf));
    light_trace_set(14u,transmission);
}
    light.radiance *= transmission.rgb;
    return TransmittedLightContribution(light, transmission.a);
}

// A GI reservoir stores outgoing endpoint radiance, never receiver transmission.
// Both diffuse and rough-specular consumers evaluate the current connection.
fn shade_gi_connection(world_position: vec3<f32>, world_normal: vec3<f32>, endpoint: vec3<f32>, radiance: vec3<f32>, weight: f32) -> vec3<f32> {
    if weight <= 0.0 || all(radiance <= vec3(0.0)) { return vec3(0.0); }
    let origin = world_position + world_normal * RAY_T_MIN;
    let ordered = scene_requires_ordered_transport();
    if ordered && trace_point_visibility(origin, endpoint) == 0.0 { return vec3(0.0); }
    let delta = endpoint - origin;
    let distance = length(delta);
    if distance <= RAY_T_MIN { return vec3(0.0); }
    let transmission = trace_shadow_transmission_impl(origin, delta / distance, distance - RAY_T_MIN, !ordered);
    return radiance * weight * transmission.rgb;
}

// Connection energy and competing straight-through BSDF probability.
struct ShadowTransmission {
    energy: vec4<f32>,
    // Furthest geometry position that could have affected this sample.
    distance: f32,
}
fn trace_light_transmission(origin: vec3<f32>, light_position: vec4<f32>) -> vec4<f32> {
    return trace_light_transmission_with_support(origin, light_position).energy;
}
fn trace_light_transmission_with_support(origin: vec3<f32>, light_position: vec4<f32>) -> ShadowTransmission {
    return trace_light_footprint(origin, light_position, 0.0);
}

// Parallel light rays retain the receiver footprint. A point-light connection converges at the emitter.
//
// Both kinds of light trace their shadow at the one call below. The driver
// compiles a copy of the whole shadow trace for each call site that reaches
// it, and its compile time grows with the square of that code.
fn trace_light_footprint(origin: vec3f, light_position: vec4f, diameter: f32) -> ShadowTransmission {
    var direction = light_position.xyz;
    var distance = ray_max_distance();
    var spread = 0.0;
    if !light_sample_is_direction(light_position.w) {
        let delta = light_position.xyz - origin;
        distance = length(delta);
        if distance <= RAY_T_MIN { return ShadowTransmission(vec4(0.0), 0.0); }
        direction = delta / distance;
        spread = -diameter / distance;
    }
    var shadow = trace_shadow_transmission_with_support(origin, direction, distance - RAY_T_MIN, true, vec2f(diameter, spread));
    // A directional light comes from beyond the air. The sky image holds the
    // radiance that arrives below the air.
    if light_position.w == LIGHT_SAMPLE_DIRECTIONAL {
        shadow.energy = vec4(shadow.energy.rgb * directional_light_transmittance(origin, direction), shadow.energy.a);
    }
    return shadow;
}

// RGB straight-through energy plus probability of the competing BSDF path.
// Preserve one ray origin and advance t_min, so panes cannot extend past the light.
fn trace_shadow_transmission(origin: vec3<f32>, direction: vec3<f32>, ray_t_max: f32) -> vec4<f32> {
    return trace_shadow_transmission_impl(origin, direction, ray_t_max, true);
}

// GI endpoint/visibility tracing already samples diffuse alpha coverage.
fn trace_shadow_transmission_impl(origin: vec3<f32>, direction: vec3<f32>, ray_t_max: f32, include_coverage: bool) -> vec4<f32> {
    return trace_shadow_transmission_with_support(origin, direction, ray_t_max, include_coverage, vec2f(0.0)).energy;
}
fn trace_shadow_transmission_with_support(origin: vec3<f32>, direction: vec3<f32>, ray_t_max: f32, include_coverage: bool, cone: vec2f) -> ShadowTransmission {
    var shadow = trace_surface_shadow(origin, direction, ray_t_max, include_coverage, cone);
    if any(shadow.energy.rgb > vec3f(0.0)) {
        shadow.energy = vec4f(shadow.energy.rgb * fog_transmission(origin, direction, ray_t_max), shadow.energy.a);
    }
    return shadow;
}

fn trace_surface_shadow(origin: vec3f, direction: vec3f, ray_t_max: f32, include_coverage: bool, cone: vec2f) -> ShadowTransmission {
    // Only actual admitted TLAS materials decide this shortcut. Mixed panes
    // and diffuse coverage retain the complete ordered transport below.
    if !scene_requires_ordered_transport() {
        // GI endpoints already have ordinary coverage. A closed boundary can
        // still block the sampled straight connection.
        let has_shadow_only = (sky_light.material_transport_flags & 128u) != 0u;
        if ray_t_max < RAY_T_MIN || (!include_coverage && !has_shadow_only && (!scene_has_solid_media() || !may_hit_primary_glass(origin, direction, ray_t_max))) {
            return ShadowTransmission(vec4(1.0), max(ray_t_max, 0.0));
        }
@if(RAY_MATERIAL_FOOTPRINTS) {
        let hit = trace_shadow_ray_filtered(origin, direction, RAY_T_MIN, ray_t_max, RAY_FLAG_TERMINATE_ON_FIRST_HIT, true, cone);
}
@if(!RAY_MATERIAL_FOOTPRINTS) {
        let hit = trace_shadow_blocker(origin, direction, RAY_T_MIN, ray_t_max);
}
        if !scene_hit_is_miss(hit) { return ShadowTransmission(vec4(0.0), hit.t); }
        return ShadowTransmission(vec4(medium_transmission(medium_at(origin), ray_t_max), 1.0), ray_t_max);
    }
    // One traversal gathers every pane and diffuse layer the ray crosses.
    var light = ShadowLight(vec4(medium_transmission(medium_at(origin), ray_t_max), 1.0), SHADOW_UNBLOCKED, 0u);
    trace_shadow_layers(&light, origin, direction, ray_t_max, include_coverage, cone);
    if light.blocker < SHADOW_UNBLOCKED { return ShadowTransmission(vec4(0.0), light.blocker); }
    return ShadowTransmission(light.transmission, max(ray_t_max, 0.0));
}

// No surface stopped the light.
const SHADOW_UNBLOCKED: f32 = 3.0e38;
// More layers than this stop the light.
const SHADOW_MAX_LAYERS: u32 = 32u;
// The layers one traversal can gather. A ray that crosses more walks them.
const SHADOW_GATHERED_LAYERS: u32 = 4u;

// The light a shadow ray still carries, the distance at which a surface or
// its layers stopped it, and how many layers it has crossed.
struct ShadowLight {
    transmission: vec4f,
    blocker: f32,
    count: u32,
}

// A pane or a diffuse layer that a traversal reported.
struct ShadowLayer {
    t: f32,
    slot: u32,
    primitive: u32,
    barycentrics: vec2f,
    front_face: bool,
}

// The layers of one traversal, nearest first.
struct GatheredLayers {
    layers: array<ShadowLayer, SHADOW_GATHERED_LAYERS>,
    count: u32,
    overflow: bool,
}

// A pane or diffuse coverage, which light passes; anything else blocks it.
fn is_shadow_layer(flags: u32) -> bool {
    return (flags & (MATERIAL_FLAG_ALPHA_BLEND | MATERIAL_FLAG_DIFFUSE_BLEND)) != 0u;
}

// Keeps a reported layer in order of distance. The hardware reports the
// layers of a traversal in any order, and may report one twice.
fn gather_shadow_layer(gathered: ptr<function, GatheredLayers>, layer: ShadowLayer) {
    if (*gathered).count == SHADOW_GATHERED_LAYERS {
        (*gathered).overflow = true;
        return;
    }
    var index = (*gathered).count;
    while index > 0u && (*gathered).layers[index - 1u].t > layer.t {
        (*gathered).layers[index] = (*gathered).layers[index - 1u];
        index -= 1u;
    }
    (*gathered).layers[index] = layer;
    (*gathered).count += 1u;
}

// Passes the light through the gathered layers that lie before
// `nearest_surface`, nearest first, and stops it at that surface. The result
// is that of one closest-hit traversal per layer: such a traversal starts
// RAY_T_MIN past the layer before it, so a layer closer than that to the one
// before it does not count, nor does a layer reported twice.
fn fold_shadow_layers(light: ptr<function, ShadowLight>, gathered: ptr<function, GatheredLayers>, nearest_surface: f32, direction: vec3f, include_coverage: bool, cone: vec2f) {
    var next_start = 0.0;
    for (var index = 0u; index < (*gathered).count; index += 1u) {
        let layer = (*gathered).layers[index];
        if layer.t >= nearest_surface { break; }
        if layer.t < next_start { continue; }
        next_start = layer.t + RAY_T_MIN;
        (*light).count += 1u;
        if (*light).count > SHADOW_MAX_LAYERS {
            (*light).blocker = layer.t;
            return;
        }
        let ray = scene_triangle(layer.t, layer.slot, layer.primitive, layer.barycentrics, layer.front_face);
@if(RAY_MATERIAL_FOOTPRINTS) {
        let hit = resolve_ray_hit_filtered(ray, direction, advance_ray_cone(cone, ray.t));
}
@if(!RAY_MATERIAL_FOOTPRINTS) {
        let hit = resolve_ray_hit_full(ray);
}
        let alpha = clamp(scene_hit_alpha(ray, hit), 0.0, 1.0);
        if (scene_hit_material(ray).flags & MATERIAL_FLAG_ALPHA_BLEND) != 0u {
            let weights = thin_glass_weights(-direction, hit.geometric_world_normal,
                hit.material.base_color, alpha, hit.material.reflectance);
            (*light).transmission *= vec4(weights.rgb, 1.0 - weights.a);
        } else if include_coverage {
            (*light).transmission *= 1.0 - alpha;
        }
        if all((*light).transmission.rgb <= vec3(0.0)) {
            (*light).blocker = layer.t;
            return;
        }
    }
    if nearest_surface < SHADOW_UNBLOCKED { (*light).blocker = nearest_surface; }
}
// End shadow transport

// The traversals of a shadow ray through panes and diffuse layers.
//
// Opaque and cut-out hits commit as in any closest-hit query, and the nearest
// of them is the surface that stops the light. A pane or diffuse layer is
// gathered and left uncommitted, so the query runs on past it and one
// traversal finds them all. `fold_shadow_layers` then passes the light
// through the gathered layers.
//
// With alpha testing off a pane is built opaque and commits like a wall, and
// a ray can cross more layers than one traversal gathers. Such a ray starts
// over and walks its layers nearest first: each traversal commits the next
// layer, and the one after starts past it.
//
// Both ways share one ray query, one forest check and one call that resolves
// a layer's material. The driver compiles a copy of this function for every
// shadow ray in a pass, and its compile time grows with the square of that
// code.
fn trace_shadow_layers(light: ptr<function, ShadowLight>, origin: vec3f, direction: vec3f, ray_t_max: f32, include_coverage: bool, cone: vec2f) {
    let relative_min = max(max(abs(origin.x), abs(origin.y)), abs(origin.z)) * sky_light.relative_ray_min;
    let maximum = min(ray_t_max, ray_max_distance());
@if(FULL_COVERAGE_TRIANGLES) {
    // Every surface is built opaque and commits.
    let query_flags = RAY_FLAG_FORCE_OPAQUE;
    var walk = true;
}
@if(!FULL_COVERAGE_TRIANGLES) {
    let query_flags = RAY_FLAG_NONE;
    var walk = false;
}
    var t_min = RAY_T_MIN;
    // The gathering traversal, then at most 32 layers and the traversal past them.
    for (var traversal = 0u; traversal <= SHADOW_MAX_LAYERS + 1u && t_min <= ray_t_max; traversal += 1u) {
        var gathered: GatheredLayers;
        var query: ray_query;
        rayQueryInitialize(&query, tlas, RayDesc(query_flags, RAY_VISIBLE | RAY_SHADOW_ONLY,
            min(max(t_min, relative_min), maximum), maximum, origin, direction));
        while rayQueryProceed(&query) {
@if(!FULL_COVERAGE_TRIANGLES) {
            let candidate = rayQueryGetCandidateIntersection(&query);
            if candidate.kind != RAY_QUERY_INTERSECTION_TRIANGLE || !candidate_is_solid(candidate, true, origin, direction, cone) { continue; }
            if walk || !is_shadow_layer(materials[material_ids[candidate.instance_custom_data]].flags) {
                rayQueryConfirmIntersection(&query);
            } else {
                gather_shadow_layer(&gathered, ShadowLayer(candidate.t, candidate.instance_custom_data,
                    candidate.primitive_index, candidate.barycentrics, candidate.front_face));
            }
}
        }
        if gathered.overflow {
            walk = true;
            continue;
        }
        let committed = rayQueryGetCommittedIntersection(&query);
        var nearest_surface = SHADOW_UNBLOCKED;
        var reach = maximum;
        if committed.kind != RAY_QUERY_INTERSECTION_NONE {
            reach = committed.t;
            if !is_shadow_layer(materials[material_ids[committed.instance_custom_data]].flags) {
                nearest_surface = committed.t;
            } else if walk {
                gather_shadow_layer(&gathered, ShadowLayer(committed.t, committed.instance_custom_data,
                    committed.primitive_index, committed.barycentrics, committed.front_face));
            } else {
                walk = true;
                continue;
            }
        }
@if(!FULL_COVERAGE_TRIANGLES && !TRIANGLES_ONLY) {
        let event = forest_trace_scene_impl(origin, direction, t_min, reach, forest_next_seed(), false);
        if event.event.normal_hit.w > 0.0 { nearest_surface = min(nearest_surface, scene_coarse(event).t); }
}
        fold_shadow_layers(light, &gathered, nearest_surface, direction, include_coverage, cone);
        if (*light).blocker < SHADOW_UNBLOCKED || !walk || gathered.count == 0u { return; }
        t_min = gathered.layers[0].t + RAY_T_MIN;
    }
}

fn trace_light_visibility(ray_origin: vec3<f32>, light_sample_world_position: vec4<f32>) -> f32 {
    var ray_direction = light_sample_world_position.xyz;
    var ray_t_max = ray_max_distance();

    if !light_sample_is_direction(light_sample_world_position.w) {
        let ray = ray_direction - ray_origin;
        let dist = length(ray);
        ray_direction = ray / dist;
        ray_t_max = dist - RAY_T_MIN;
    }

    if ray_t_max < RAY_T_MIN { return 0.0; }

    let ray_hit = trace_shadow_ray(ray_origin, ray_direction, RAY_T_MIN, ray_t_max, RAY_FLAG_TERMINATE_ON_FIRST_HIT, false);
    if !scene_hit_is_miss(ray_hit) { return 0.0; }
    return fog_transmission(ray_origin, ray_direction, ray_t_max);
}

fn trace_point_visibility(ray_origin: vec3<f32>, point: vec3<f32>) -> f32 {
    let ray = point - ray_origin;
    let dist = length(ray);
    let ray_direction = ray / dist;

    let ray_t_max = dist - RAY_T_MIN;
    if ray_t_max < RAY_T_MIN { return 0.0; }

    let ray_hit = trace_shadow_ray(ray_origin, ray_direction, RAY_T_MIN, ray_t_max, RAY_FLAG_TERMINATE_ON_FIRST_HIT, false);
    return f32(scene_hit_is_miss(ray_hit));
}

// https://www.realtimerendering.com/raytracinggems/unofficial_RayTracingGems_v1.9.pdf#0004286901.INDD%3ASec22%3A297
fn triangle_barycentrics(seed: u32) -> vec3<f32> {
    var rng = seed;
    var barycentrics = rand_vec2f(&rng);
    if barycentrics.x + barycentrics.y > 1.0 { barycentrics = 1.0 - barycentrics; }
    return vec3(1.0 - barycentrics.x - barycentrics.y, barycentrics);
}
