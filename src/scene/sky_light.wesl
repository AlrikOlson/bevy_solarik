import bevy_pbr::render::utils::rand_f;
import bevy_render::maths::PI;
import bevy_solarik::scene::raytracing_scene_bindings::{RAY_T_MIN, ray_max_distance, sample_sky, sky_light, light_sources};
import bevy_solarik::scene::sampling::{LightContribution, TransmittedLightContribution, trace_shadow_transmission_with_support};
import bevy_solarik::scene::sampling::{LightSample, ResolvedLightSample, GenerateRandomLightSampleResult, SKY_LIGHT_ID, LIGHT_SAMPLE_SKY};
import bevy_solarik::scene::sampling::{generate_random_light_sample, resolve_light_sample, connect_light_sample, power_heuristic};
import bevy_solarik::scene::sky_table::{sample_sky_table, sky_table_pdf, sky_table_total, sky_luminance_variance};
import bevy_solarik::scene::sky_table::{sample_sky_table_stored, sky_table_stored_direction};

// Light of the scene's sky image, sampled by the sky's brightness.
//
// `sample_sky_light` is the estimator of the reference path tracer, which
// draws one sky direction of its own at every scattering point.
//
// The functions after it treat the sky image as one more light of the light
// list, for a renderer that draws one light sample among all lights (the
// realtime renderer's light tiles and reservoirs). They apply when the
// variance of the sky's luminance is above `SKY_LIGHT_VARIANCE`: the sky's
// light then comes from so small a part of the sphere that a ray drawn from
// a surface's own lobe points at it too seldom, and that its shadows have
// edges. In such a scene:
//
// - `generate_light_sample` returns a sample of the sky image with the
//   probability `sky_light_share` and a sample of the light list otherwise;
// - a sky sample is a light sample that a scattered ray can also reach, with
//   the density `sky_light_pdf` per steradian, as an emitting mesh is;
// - a ray that leaves the scene takes the sky's radiance times a weight, so
//   that light samples and rays together count the sky's light once. Where
//   a light sample was drawn at the ray's origin and competes with the ray,
//   the weight is `sky_ray_weight`, and the light sample of a
//   cosine-distributed ray's origin takes the complement `sky_sample_weight`
//   (a world cache update). Where the estimator lets its light samples own
//   every light that a ray could also reach, the weight is 0 (the first
//   indirect ray of a camera pixel, whose two light samples
//   `restir_di.wesl` describes). Where no light sample was drawn, it is 1
//   (a mirror reflection, a camera ray).
//
// In every other scene `sky_light_share` and `sky_light_pdf` are 0, no sky
// sample is drawn, and a ray that leaves the scene takes the sky whole.

// One direction drawn by the sky's brightness (`sky_table.wesl`), connected to
// the surface point `position` as a light sample is connected: `radiance` is
// the sky's radiance times the transmission of panes, coverage and fog on the
// way, `inverse_pdf` and `solid_angle_pdf` describe the direction's density
// per steradian, and `continuation_probability` is the probability that a
// BRDF-sampled ray in the same direction passes the panes on the way.
// `inverse_pdf` is 0 when the sky holds no light or the connection is blocked.
// `diameter` is the width in metres of the ray footprint at `position`.
fn sample_sky_light(position: vec3f, geometric_normal: vec3f, diameter: f32, rng: ptr<function, u32>) -> TransmittedLightContribution {
    var light = LightContribution(vec3f(0.0), 0.0, vec3f(0.0), true, 0.0);
    if !(sky_table_total() > 0.0) { return TransmittedLightContribution(light, 0.0); }
    let direction = sample_sky_table(rng);
    let pdf = sky_table_pdf(direction);
    let sky = sample_sky(direction);
    if !(pdf > 0.0) || all(sky == vec3f(0.0)) { return TransmittedLightContribution(light, 0.0); }
    let side = select(-1.0, 1.0, dot(geometric_normal, direction) >= 0.0);
    let origin = position + geometric_normal * (side * RAY_T_MIN);
    let shadow = trace_shadow_transmission_with_support(origin, direction, ray_max_distance() - RAY_T_MIN, true, vec2f(diameter, 0.0)).energy;
    if all(shadow.rgb == vec3f(0.0)) { return TransmittedLightContribution(light, 0.0); }
    light = LightContribution(sky * shadow.rgb, 1.0 / pdf, direction, true, pdf);
    return TransmittedLightContribution(light, shadow.a);
}

// The variance of the sky's luminance (`sky_luminance_variance`) above which
// the sky image is sampled as a light. A sky whose light comes evenly from a
// cone of 11.4 degrees half-angle has the variance 100; the house benchmark's
// sky with the sun has 62,529 and the studio skies of the other benchmark
// scenes have 0.6 to 8.8.
const SKY_LIGHT_VARIANCE: f32 = 100.0;

// `sky_light_share` of this shader invocation; negative before the first
// call. The value is the same for every call of a frame, and a reservoir
// merge asks for it several times per pixel.
var<private> invocation_sky_light_share: f32 = -1.0;

// The share of light samples that point at the sky image: 0 when the sky is
// not sampled as a light, 1 in a scene without listed lights, else one half.
fn sky_light_share() -> f32 {
    if invocation_sky_light_share < 0.0 {
        invocation_sky_light_share = 0.0;
        if sky_luminance_variance() > SKY_LIGHT_VARIANCE {
            invocation_sky_light_share = select(0.5, 1.0, sky_light.listed_light_count == 0u);
        }
    }
    return invocation_sky_light_share;
}

// The scene offers light samples: of a listed light or of the sky image.
fn has_light_samples() -> bool {
    return sky_light.listed_light_count > 0u || sky_light_share() > 0.0;
}

// The probability per steradian that a light sample points at the sky image
// in `direction`. 0 when the sky is not sampled as a light.
fn sky_light_pdf(direction: vec3f) -> f32 {
    let share = sky_light_share();
    if share == 0.0 { return 0.0; }
    return share * sky_table_pdf(direction);
}

// The weight of the sky's radiance on a ray that leaves the scene in
// `direction`, when a light sample was drawn at the ray's origin and competes
// with the ray: the power heuristic of the ray's density `ray_pdf` per
// steradian against the density of light samples in that direction. 1 when
// the sky is not sampled as a light.
fn sky_ray_weight(ray_pdf: f32, direction: vec3f) -> f32 {
    return power_heuristic(ray_pdf, sky_light_pdf(direction));
}

// The weight of a sky sample at a point where a cosine-distributed ray also
// gathers the sky's light: the power heuristic of the sample's density
// `sample_pdf` per steradian against the ray's density, cosine / pi. `cosine`
// is the cosine between the sample's direction and the normal that the ray is
// drawn around. `sky_ray_weight` of that ray's density is the complement.
fn sky_sample_weight(sample_pdf: f32, cosine: f32) -> f32 {
    return power_heuristic(sample_pdf, max(cosine, 0.0) / PI);
}

// The sky sample whose direction the word `seed` of `sample_sky_table_stored`
// holds, without the share of light samples that the sky takes:
// `inverse_pdf` is the reciprocal of the direction's density per steradian
// in the sky table. A sample without light when the sky is not sampled as a
// light.
fn resolve_sky_light_sample(seed: u32) -> ResolvedLightSample {
    var sample: ResolvedLightSample;
    if sky_light_share() == 0.0 { return sample; }
    let direction = sky_table_stored_direction(seed);
    let pdf = sky_table_pdf(direction);
    if !(pdf > 0.0) { return sample; }
    sample.world_position = vec4f(direction, LIGHT_SAMPLE_SKY);
    sample.world_normal = -direction;
    sample.radiance = sample_sky(direction);
    sample.inverse_pdf = 1.0 / pdf;
    sample.spot_direction = vec3f(0.0, 0.0, 1.0);
    sample.spot_cos = vec2f(-1.0);
    return sample;
}

// One light sample of the scene: of the sky image with the probability
// `sky_light_share`, else of the light list. `inverse_pdf` includes the
// probability of that choice. A scene whose sky is not sampled as a light
// draws the same random numbers as `generate_random_light_sample`.
fn generate_light_sample(rng: ptr<function, u32>) -> GenerateRandomLightSampleResult {
    let share = sky_light_share();
    if share > 0.0 && rand_f(rng) < share {
        let light_sample = LightSample(SKY_LIGHT_ID, sample_sky_table_stored(rng));
        var resolved = resolve_sky_light_sample(light_sample.seed);
        resolved.inverse_pdf /= share;
        return GenerateRandomLightSampleResult(light_sample, resolved);
    }
    var sample = generate_random_light_sample(rng);
    sample.resolved_light_sample.inverse_pdf /= 1.0 - share;
    return sample;
}

// The resolved form of a stored light sample of a listed light or of the sky
// image, without the probability of its selection.
fn resolve_scene_light_sample(light_sample: LightSample) -> ResolvedLightSample {
    if light_sample.light_id == SKY_LIGHT_ID { return resolve_sky_light_sample(light_sample.seed); }
    return resolve_light_sample(light_sample, light_sources[light_sample.light_id >> 16u]);
}

// The probability with which `generate_light_sample` selects the light of a
// stored sample's `light_id`.
fn light_selection_probability(light_id: u32) -> f32 {
    let share = sky_light_share();
    if light_id == SKY_LIGHT_ID { return share; }
    return light_sources[light_id >> 16u].selection_probability * (1.0 - share);
}

// One light sample of the scene, connected to the surface point `position`
// through one shadow ray. `diameter` is the width in metres of the ray
// footprint at `position`.
fn sample_scene_light(position: vec3f, normal: vec3f, geometric_normal: vec3f, diameter: f32, rng: ptr<function, u32>) -> TransmittedLightContribution {
    return connect_light_sample(generate_light_sample(rng).resolved_light_sample, position, normal, geometric_normal, diameter, vec3f(0.0));
}
