alias SceneHit = Intersection;
alias ResolvedRayHitFull = Hit;
fn sample_sky(wi: vec3f) -> vec3f { return vec3f(0.0); }

// Synthetic scene I/O for the renderer-owned query boundary.
fn scene_hit_is_miss(ray: Intersection) -> bool { return ray.kind == 0u; }
fn scene_hit_material(ray: Intersection) -> Material { return materials[material_ids[ray.instance_custom_data]]; }
fn scene_hit_alpha(ray: Intersection, resolved: Hit) -> f32 { return resolve_material_alpha(scene_hit_material(ray), resolved.uv); }
@group(0) @binding(0) var<storage> inputs: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> output: vec4<f32>;
const RAY_T_MIN = 0.0001;
const RAY_T_MAX = 100000.0;
fn ray_max_distance() -> f32 { return RAY_T_MAX; }
const RAY_QUERY_INTERSECTION_NONE = 0u;
const MATERIAL_FLAG_ALPHA_BLEND = 4u;
const MATERIAL_FLAG_DIFFUSE_BLEND = 16u;
// These synthetic scenes use ordinary, nondirectional emission from both faces.
fn emitted_radiance(hit: Hit, outgoing: vec3f) -> vec3f { return hit.material.emissive; }
fn constant_emitter_radiance(ray: Intersection, m: Material, outgoing: vec3f) -> vec3f { return m.emissive; }
struct Intersection { kind: u32, instance_custom_data: u32, t: f32 }
struct Material { flags: u32, emissive: vec3f }
var<private> materials: array<Material, 2>;
var<private> material_ids: array<u32, 2>;
struct ResolvedMaterial { base_color: vec3f, emissive: vec3f, reflectance: f32, perceptual_roughness: f32, roughness: f32, metallic: f32 }
struct ResolvedGPixel { world_position: vec3f, world_normal: vec3f, material: ResolvedMaterial }
struct Hit { world_position: vec3f, geometric_world_normal: vec3f, material: ResolvedMaterial, uv: vec2f }
fn trace_glass_ray(origin: vec3f, direction: vec3f, tmin: f32, tmax: f32) -> Intersection {
    let plane = floor(origin.z) + 1.0;
    let t = plane - origin.z;
    let wall_t = inputs[2].x - origin.z;
    if inputs[2].x > 0.0 && wall_t >= tmin && wall_t <= tmax && (plane > inputs[1].x || wall_t < t) {
        return Intersection(1u, 1u, wall_t);
    }
    if plane > inputs[1].x || t > tmax { return Intersection(0u, 0u, 0.0); }
    return Intersection(1u, 0u, t);
}
var<private> current_origin: vec3f;
fn resolve_ray_hit_full(ray: Intersection) -> Hit {
    let position = current_origin + vec3(0.0, 0.0, ray.t);
    current_origin = position + vec3(0.0, 0.0, RAY_T_MIN);
    return Hit(position, vec3(0.0, 0.0, -1.0), ResolvedMaterial(inputs[0].xyz, vec3(inputs[1].w), inputs[1].z, 0.0, 0.0, 0.0), vec2(0.0));
}
fn shade_surface_path(hit: Hit, wo: vec3f, rng: ptr<function, u32>) -> vec3f { return inputs[2].yzw; }
fn resolve_material_alpha(material: Material, uv: vec2f) -> f32 { return inputs[0].w; }
fn trace_glossy_path(pixel: vec2u, surface: ResolvedGPixel, distance: f32, wi: vec3f, pdf: f32, delta: bool, samples_per_axis: f32, rng: ptr<function, u32>) -> vec3f {
    return vec3(f32(delta && pdf == 0.0), 0.0, 0.0);
}
@compute @workgroup_size(1)
fn probe() {
    materials[0].flags = select(MATERIAL_FLAG_ALPHA_BLEND, MATERIAL_FLAG_DIFFUSE_BLEND, inputs[3].x > 0.0);
    materials[1].flags = 0u;
    material_ids[1] = 1u;
    var rng = 0u;
    var endpoints: CameraTerminals;
    output = composite_primary_glass(vec2u(0u), vec3(0.0), vec3(0.0, 0.0, 1.0), inputs[1].y, vec3(1.0), AIR, &rng, false, &endpoints);
}
fn rand_f(rng: ptr<function, u32>) -> f32 { return 0.5; }
fn analytic_light_radiance(o: vec3f, d: vec3f, limit: f32, owned: bool, scatter: vec3f, extinction: vec3f) -> vec3f { return vec3f(0.0); }
fn has_zero_scattering(m: ResolvedMaterial) -> bool { return false; }
fn rand_u(rng: ptr<function, u32>) -> u32 { return 0x80000000u; }
fn constant_absorber(m: Material) -> bool { return false; }
fn shade_optical_endpoint(hit: Hit, wo: vec3f, medium: vec4f, rng: ptr<function, u32>) -> vec3f {
    return shade_surface_path(hit, wo, rng);
}
fn optical_event(chain: u32, ray: Intersection, bounce: bool) -> u32 { return chain; }
fn optical_receiver(ray: Intersection, hit: Hit, outgoing: vec3f, medium: vec4f, chain: u32, path_length: f32) -> OpticalReceiver { return OpticalReceiver(); }

@compute @workgroup_size(8, 8)
fn check_endpoint_population(@builtin(local_invocation_index) lane: u32) {
    var endpoints: CameraTerminals;
    let row = lane / 8u;
    var receiver = OpticalReceiver(vec3f(0), 17u, vec3f(0,0,1), 811u,
        vec3f(0,0,1), 0.3, inputs[0].rgb, 1.0);
    if row > 0u { receiver.radiance = vec3f(1000.0); }
    switch row {
        case 1u: { receiver.chain += 1u; }
        case 2u: { receiver.material += 1u; }
        case 3u: { receiver.position.z += 1.0; }
        case 4u: { receiver.outgoing = vec3f(0,1,0); }
        case 5u: { receiver.normal = vec3f(1,0,0); }
        case 6u: { receiver.position.x += 100.0; }
        case 7u: { receiver.slope = 0.0; }
        default: {}
    }
    endpoints.transmitted.receiver = receiver;
    endpoints.reflected.receiver = receiver;
    if row == 0u { endpoints.reflected.receiver.radiance = inputs[1].rgb; }
    share_terminals(lane, endpoints);
    workgroupBarrier();
    if lane == 0u {
        let t = filtered_receiver(lane, receiver, false, 1.0);
        let r = filtered_receiver(lane, receiver, true, 1.0);
        output = vec4f(0.5 * t.radiance + 0.25 * r.radiance, 1.0);
    }
}
