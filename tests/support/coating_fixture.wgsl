// Test table for reflectances 0 and 0.5. The smooth row uses the exact Fresnel
// interface and its independently integrated cosine-weighted average at IOR 1.5.
// The rough stand-in is constant so normal handling can be tested independently.
fn coating_sample(cosine: f32, roughness: f32, reflectance: f32) -> vec4f {
    let schlick = pow(1.0 - saturate(cosine), 5.0);
    if reflectance == 0.0 { return vec4f(0.0, 0.0, 1.0-schlick, schlick); }
    if roughness > 0.5 { return vec4f(0.07, 0.07, 0.5, 0.05); }
    return vec4f(dielectric_fresnel(cosine, 1.5), 0.09177796, 1.0-schlick, schlick);
}
