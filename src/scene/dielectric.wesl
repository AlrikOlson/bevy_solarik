// A medium is packed with the material: inverse-metre RGB extinction, absolute IOR.
const AIR = vec4f(0.0, 0.0, 0.0, 1.0);

// These four physical coefficients identify a homogeneous optical medium,
// including when the same boundary is returned by either touching mesh.
fn medium_key(volume: vec4f) -> u32 {
    let v = bitcast<vec4u>(volume);
    var hash = (2166136261u ^ v.x) * 16777619u;
    hash = (hash ^ v.y) * 16777619u;
    hash = (hash ^ v.z) * 16777619u;
    return (hash ^ v.w) * 16777619u;
}

fn medium_transmission(medium: vec4f, metres: f32) -> vec3f {
    return exp(-medium.xyz * max(0.0, metres));
}

struct DielectricInterface {
    transmitted: vec3f,
    fresnel: f32,
    radiance_scale: f32,
}

// Both directions point along the path. The normal faces the incident medium.
fn dielectric_interface(wi: vec3f, normal: vec3f, incident: f32, destination: f32) -> DielectricInterface {
    if incident == destination { return DielectricInterface(wi, 0.0, 1.0); }
    let eta = incident / destination;
    let cosine = clamp(-dot(wi, normal), 0.0, 1.0);
    let sin2 = eta * eta * (1.0 - cosine * cosine);
    if sin2 >= 1.0 { return DielectricInterface(vec3f(0.0), 1.0, 0.0); }
    let ct = sqrt(1.0 - sin2);
    let rs = (eta * cosine - ct) / (eta * cosine + ct);
    let rp = (cosine - eta * ct) / (cosine + eta * ct);
    let wt = normalize(eta * wi + (eta * cosine - ct) * normal);
    return DielectricInterface(wt, 0.5 * (rs * rs + rp * rp), eta * eta);
}
