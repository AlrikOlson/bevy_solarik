// Lookup in a measured latitude-longitude HDR environment.
fn sample_sky(wi: vec3f) -> vec3f {
    let uv = vec2f(fract(0.5 + atan2(wi.x, -wi.z) / (2.0 * PI)), acos(clamp(wi.y, -1.0, 1.0)) / PI);
    let xy = min(vec2u(uv * vec2f(panorama_size)), panorama_size - 1u);
    return patches[xy.x + xy.y * panorama_size.x].weight;
}
