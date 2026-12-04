import bevy_solarik::scene::raytracing_scene_bindings::{brdf_dfg_lut, brdf_dfg_lut_sampler};

// R and G are the directional and cosine-weighted average of the compensated
// dielectric lobe. B and A integrate the conductor's two Schlick basis terms.
fn coating_sample(cosine: f32, roughness: f32, reflectance: f32) -> vec4f {
    let size = vec3f(textureDimensions(brdf_dfg_lut));
    let point = vec3f(sqrt(saturate(cosine)), saturate(roughness), saturate(reflectance));
    return textureSampleLevel(brdf_dfg_lut, brdf_dfg_lut_sampler, (point * (size - 1.0) + 0.5) / size, 0.0);
}
