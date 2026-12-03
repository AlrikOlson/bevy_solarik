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
struct Ray { kind: u32, instance_custom_data: u32, t: f32 }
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
var<private> direction: vec3f;
@group(0) @binding(0) var<storage> config: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> output: array<vec4f>;
// Synthetic intersection stream; all transport and branch handling under test
// comes from the production trace_glossy_path, not a reimplementation.
fn trace_ray(origin: vec3f, wi: vec3f, lo: f32, hi: f32, flags: u32) -> Ray {
    direction = wi;
    return Ray(1u, 1u, 1.0); // legacy traversal skips every pane
}
fn trace_glass_ray(origin: vec3f, wi: vec3f, lo: f32, hi: f32) -> Ray {
    direction = wi;
    steps += 1u;
    if wi.z > 0.0 || steps > u32(config[1].z) { return Ray(1u, 1u, 1.0); }
    return Ray(1u, 0u, 1.0);
}
fn resolve_ray_hit_full(ray: Ray) -> ResolvedRayHitFull {
    var m = Material(vec3(0.0), select(vec3(1.0), vec3(1.0, 0.0, 0.0), direction.z > 0.0), 1.0, 0.0, 0.5, 0.0, false);
    if config[2].y > 0.0 { m.emissive = vec3(0.0); }
    if ray.instance_custom_data == 0u { m = Material(config[0].rgb, vec3(0.0), 1.0, 0.0, config[1].x, 0.0, false); }
    return ResolvedRayHitFull(vec3(0.0, 0.0, -f32(steps)), vec3(0.0, 0.0, 1.0), vec3(0.0, 0.0, 1.0), m, vec2(0.0));
}
fn rand_f(rng: ptr<function, u32>) -> f32 { return config[1].y; }
fn sample_sky(wi: vec3f) -> vec3f { return vec3(0.0); }
fn analytic_light_radiance(origin: vec3f, wi: vec3f, limit: f32, owned: bool, scatter: vec3f) -> vec3f {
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
