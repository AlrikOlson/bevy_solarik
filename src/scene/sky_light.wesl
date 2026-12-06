import bevy_solarik::scene::raytracing_scene_bindings::{RAY_T_MIN, ray_max_distance, sample_sky};
import bevy_solarik::scene::sampling::{LightContribution, TransmittedLightContribution, trace_shadow_transmission_with_support};
import bevy_solarik::scene::sky_table::{sample_sky_table, sky_table_pdf, sky_table_total};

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
