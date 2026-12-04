alias ResolvedMaterial = Material;
alias SceneHit = Ray;
// Synthetic scene I/O for the renderer-owned query boundary.
fn scene_hit_is_miss(ray: Ray) -> bool { return ray.kind == 0u; }
fn scene_hit_material(ray: Ray) -> RawMaterial {
    let pane_flags = select(MATERIAL_FLAG_ALPHA_BLEND, MATERIAL_FLAG_DIFFUSE_BLEND, config[2].x > 0.0);
    return RawMaterial(select(0u, pane_flags, ray.instance_custom_data == 0u));
}
fn scene_hit_alpha(ray: Ray, resolved: ResolvedRayHitFull) -> f32 { return config[0].a; }

// These synthetic scenes use ordinary, nondirectional emission.
fn emitted_radiance(m: Material, outgoing: vec3f) -> vec3f { return m.emissive; }
struct Material { base_color: vec3f, emissive: vec3f, roughness: f32, metallic: f32, reflectance: f32, diffuse_transmission: f32, lommel: bool }
struct ResolvedGPixel { world_position: vec3f, world_normal: vec3f, material: Material }
struct ResolvedRayHitFull { world_position: vec3f, world_normal: vec3f, geometric_world_normal: vec3f, material: Material, uv: vec2f }
struct Ray { kind: u32, instance_custom_data: u32, t: f32, incident_z: f32, position: vec3f }
struct RawMaterial { flags: u32 }
struct View { world_position: vec3f }
struct ShadowSample { light: Light, continuation_probability: f32 }
struct Light { wi: vec3f, inverse_pdf: f32, brdf_rays_can_hit: bool, radiance: vec3f, solid_angle_pdf: f32 }
const RAY_T_MIN: f32 = 0.001;
const RAY_T_MAX: f32 = 10000.0;
fn ray_max_distance() -> f32 { return RAY_T_MAX; }
const RAY_QUERY_INTERSECTION_NONE: u32 = 0u;
const RAY_FLAG_NONE: u32 = 0u;
const MATERIAL_FLAG_ALPHA_BLEND: u32 = 1u;
const MATERIAL_FLAG_DIFFUSE_BLEND: u32 = 16u;
const MIRROR_ROUGHNESS_THRESHOLD: f32 = 0.002;
const DIFFUSE_GI_REUSE_ROUGHNESS_THRESHOLD: f32 = 0.4;
const SPECULAR_GI_FOR_DI_ROUGHNESS_THRESHOLD: f32 = 0.0225;
const WORLD_CACHE_CELL_LIFETIME: u32 = 1u;
const PI: f32 = 3.14159265;
var<private> view: View;
var<private> steps: u32;
var<private> replacements: u32;
fn reflection_matrix(n: vec3f) -> mat3x3f {
    return mat3x3f(vec3(1.0,0.0,0.0), vec3(0.0,1.0,0.0), vec3(0.0,0.0,-1.0));
}
fn replace_primary_surface(pixel: vec2u, hit: ResolvedRayHitFull, rotations: mat3x3f, primary: vec3f) {
    replacements += 1u;
}
@group(0) @binding(0) var<storage> config: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> output: array<vec4f>;
// Parallel panes are one metre apart along -Z, with a white emitter behind
// them and a red emitter on the reflection side. The visit counter is only an observation.
fn trace_glass_ray(origin: vec3f, wi: vec3f, lo: f32, hi: f32) -> Ray {
    steps += 1u;
    let next = max(1.0, floor(-origin.z) + 1.0);
    let pane = wi.z < 0.0 && next <= config[1].z;
    let z = select(-next, 1.0, wi.z > 0.0);
    let t = (z - origin.z) / wi.z;
    return Ray(1u, select(1u, 0u, pane), t, wi.z, origin + t * wi);
}
fn resolve_ray_hit_full(ray: Ray) -> ResolvedRayHitFull {
    var m: Material;
    m.roughness = 1.0;
    m.reflectance = 0.5;
    if ray.instance_custom_data == 0u {
        m.base_color = config[0].rgb;
        m.reflectance = config[1].x;
    } else if config[2].y == 0.0 {
        m.emissive = select(vec3f(1.0), vec3f(1.0, 0.0, 0.0), ray.incident_z > 0.0);
    }
    return ResolvedRayHitFull(ray.position, vec3(0.0, 0.0, 1.0), vec3(0.0, 0.0, 1.0), m, vec2(0.0));
}
fn rand_f(rng: ptr<function, u32>) -> f32 { return config[1].y; }
fn sample_sky(wi: vec3f) -> vec3f { return vec3(0.0); }
fn analytic_light_radiance(origin: vec3f, wi: vec3f, limit: f32, owned: bool, scatter: vec3f, extinction: vec3f) -> vec3f {
    return select(vec3(0.0), vec3(2.0), config[2].y > 0.0 && owned);
}
// These controls prescribe a scattering weight or an absorbing endpoint.
fn sample_brdf_lobes(wo:vec3f, n:vec3f, m:Material, specular_only:bool, rng:ptr<function,u32>) -> Scatter {
    return evaluate_and_sample_brdf(wo, n, m, rng);
}
fn view_facing_normal(n:vec3f, wo:vec3f) -> vec3f { return n; }
fn sample_cosine_hemisphere(n:vec3f, rng:ptr<function,u32>) -> vec3f { return n; }
fn evaluate_diffuse_brdf(wo:vec3f, wi:vec3f, n:vec3f, m:Material) -> vec3f { return vec3f(0); }
fn evaluate_specular_brdf(wo:vec3f, wi:vec3f, n:vec3f, m:Material) -> vec3f { return vec3f(0); }
fn specular_brdf_pdf(wo:vec3f, wi:vec3f, n:vec3f, roughness:f32) -> f32 { return 0.0; }
fn get_cell_size(p: vec3f, eye: vec3f, rng: ptr<function,u32>) -> f32 { return 100.0; }
fn query_world_cache(p: vec3f, n: vec3f, eye: vec3f, t: f32, life: u32, rng: ptr<function,u32>) -> vec3f { return vec3(0.0); }
fn sample_random_light_transmitted(p: vec3f, n: vec3f, geo: vec3f, rng: ptr<function,u32>) -> ShadowSample { return ShadowSample(Light(n,1.0,false,vec3(0.0),0.0),1.0); }
// This opaque/glass fixture has zero leaf transmission; the foliage probe covers the handoff.
fn shade_surface_scattering(hit: ResolvedRayHitFull, wo: vec3f, rng: ptr<function,u32>) -> vec3f { return vec3(0.0); }
fn evaluate_brdf(wo: vec3f, wi: vec3f, n: vec3f, m: Material) -> vec3f { return vec3(0.0); }
struct Scatter { wi: vec3f, throughput: vec3f, solid_angle_pdf: f32, sampled_roughness: f32, is_delta: bool }
fn has_continuous_scattering(m: Material) -> bool { return true; }
fn evaluate_brdf_pdf(wo:vec3f,wi:vec3f,n:vec3f,m:Material)->f32 { return 0.0; }
// Only the incoming light is visible at this absorbing endpoint.
fn evaluate_and_sample_brdf(wo:vec3f,n:vec3f,m:Material,r:ptr<function,u32>)->Scatter { return Scatter(); }
fn random_emissive_light_solid_angle_pdf(hit: ResolvedRayHitFull, previous_position: vec3f) -> f32 { return 0.5; }
fn power_heuristic(a: f32, b: f32) -> f32 { return a*a/(a*a+b*b); }
fn rand_u(rng: ptr<function,u32>) -> u32 { return u32(rand_f(rng) * 16777215.0) << 8u; }
@compute @workgroup_size(1)
fn probe() {
    var rng = 0u;
    let primary = ResolvedGPixel(vec3(0.0),vec3(0.0,0.0,1.0),Material(vec3(1.0),vec3(0.0),config[1].w,1.0,0.5,0.0,false));
    let result = trace_glossy_path(vec2u(0u), primary, 1.0, vec3(0.0,0.0,-1.0), 0.5, primary.material.roughness <= MIRROR_ROUGHNESS_THRESHOLD, 1.0, &rng);
    output[0] = vec4(result, f32(steps));
    output[1] = vec4(f32(replacements));
}
