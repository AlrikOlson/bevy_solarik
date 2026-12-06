import bevy_core_pipeline::tonemapping::tonemapping_luminance as luminance;
import bevy_solarik::scene::raytracing_scene_bindings::ResolvedMaterial;
import bevy_solarik::scene::brdf::view_facing_normal;
import bevy_solarik::realtime::specular_gi::SPECULAR_GI_FOR_DI_ROUGHNESS_THRESHOLD;
import bevy_solarik::realtime::surface_light::sampling_colour;

struct DirectReceiver {
    position: vec3f,
    normal: vec3f,
    outgoing: vec3f,
    diffuse: vec3f,
    specular: vec3f,
    alpha2: f32,
    transmission: f32,
}

fn direct_receiver(position: vec3f, normal: vec3f, m: ResolvedMaterial, wo: vec3f) -> DirectReceiver {
    let f0 = mix(vec3f(0.16 * m.reflectance * m.reflectance), m.base_color, m.metallic);
    let excludes_direct_gloss = m.roughness <= SPECULAR_GI_FOR_DI_ROUGHNESS_THRESHOLD || m.lommel;
    // A surface with a metalness of 1 has no diffuse lobe.
    var diffuse = vec3f(0.0);
    if m.metallic < 1.0 { diffuse = sampling_colour(m.base_color * (1.0 - m.metallic)); }
    return DirectReceiver(position, view_facing_normal(normal, wo), wo, diffuse,
        select(f0, vec3f(0.0), excludes_direct_gloss), m.roughness * m.roughness, m.diffuse_transmission);
}

// A positive unoccluded target for both the diffuse and rough glossy light
// integrands. The final shader evaluates the actual coated BRDF and visibility.
fn light_target(receiver: DirectReceiver, incident: vec3f, wi: vec3f) -> f32 {
    let cosine = dot(receiver.normal, wi);
    if cosine < 0.0 {
        return luminance(incident * receiver.diffuse) * receiver.transmission * -cosine;
    }
    let nl = saturate(cosine);
    if nl == 0.0 { return 0.0; }
    var response = receiver.diffuse * (1.0 - receiver.transmission);
    if any(receiver.specular > vec3f(0.0)) {
        let h = normalize(wi + receiver.outgoing);
        let nh = saturate(dot(receiver.normal, h));
        let d = 1.0 + nh * nh * (receiver.alpha2 - 1.0);
        let nv = saturate(dot(receiver.normal, receiver.outgoing));
        response += receiver.specular * receiver.alpha2 / (4.0 * max(nv, nl) * d * d);
    }
    return luminance(incident * max(response, vec3f(1e-6)) * nl);
}
