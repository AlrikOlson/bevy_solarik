alias ResolvedMaterial = Material;
alias SceneHit = Intersection;
// Unit sky after a prescribed number of opaque scattering events. The first
// event has a known BSDF / sampling-density ratio, all later events have unit
// weight. This isolates roulette while executing both production path loops.
struct View {
    viewport: vec4f,
    world_from_clip: mat4x4f,
    world_position: vec3f,
    exposure: f32,
}
struct Patch { weight: vec3f, bounces: u32 }
struct Material { base_color: vec3f, emissive: vec3f, roughness: f32, metallic: f32, reflectance: f32, diffuse_transmission: f32, lommel: bool }
struct ResolvedRayHitFull { world_position: vec3f, geometric_world_normal: vec3f, world_normal: vec3f, material: Material, uv: vec2f }
struct Intersection { missed: bool, t: f32 }
struct RawMaterial { flags: u32 }
struct ResolvedGPixel { world_position: vec3f, world_normal: vec3f, material: Material }
struct Scatter { wi: vec3f, throughput: vec3f, solid_angle_pdf: f32, sampled_roughness: f32, is_delta: bool }
struct Light { wi: vec3f, solid_angle_pdf: f32, brdf_rays_can_hit: bool, radiance: vec3f, inverse_pdf: f32 }
struct Shadow { light: Light, continuation_probability: f32 }

const MIRROR_ROUGHNESS_THRESHOLD: f32 = 0.001;
const SPECULAR_GI_FOR_DI_ROUGHNESS_THRESHOLD: f32 = 0.0225;
const DIFFUSE_GI_REUSE_ROUGHNESS_THRESHOLD: f32 = 0.4;
const MATERIAL_FLAG_ALPHA_BLEND: u32 = 1u;
const MATERIAL_FLAG_DIFFUSE_BLEND: u32 = 16u;
const WORLD_CACHE_CELL_LIFETIME: u32 = 1u;
const RAY_T_MIN: f32 = 0.001;
const PI: f32 = 3.14159265;

@group(0) @binding(0) var<storage> patches: array<Patch>;
@group(0) @binding(1) var<storage, read_write> visits: array<u32>;
var<private> pixel: u32;
var<private> control: Patch;

fn forest_set_seed(seed: vec2u) {
    pixel = seed.x;
    control = patches[pixel / u32(view.viewport.z)];
}
// One stratum per column, including zero. Only one nontrivial survival draw
// is needed for each control below. The diagnostic is independent of PCG.
fn rand_u(rng: ptr<function, u32>) -> u32 {
    let column = pixel % u32(view.viewport.z);
    let bin = column * (16777216u / u32(view.viewport.z));
    return bin << 8u;
}
fn rand_f(rng: ptr<function, u32>) -> f32 {
    return f32(pixel % u32(view.viewport.z)) / view.viewport.z;
}
fn rand_vec2f(rng: ptr<function, u32>) -> vec2f { return vec2f(0.5); }

fn trace_glass_ray(origin: vec3f, wi: vec3f, lo: f32, hi: f32) -> Intersection {
    visits[pixel] += 1u;
    return Intersection(visits[pixel] > control.bounces, 1.0);
}
fn scene_hit_is_miss(hit: Intersection) -> bool { return hit.missed; }
fn resolve_ray_hit_full(ray: Intersection) -> ResolvedRayHitFull {
    var hit: ResolvedRayHitFull;
    hit.world_normal = vec3f(0.0, 0.0, 1.0);
    hit.geometric_world_normal = hit.world_normal;
    hit.material.roughness = 0.1;
    hit.material.base_color = select(vec3f(1.0), control.weight, visits[pixel] == 1u);
    return hit;
}
fn ray_max_distance() -> f32 { return 1000.0; }
fn scene_hit_material(ray: Intersection) -> RawMaterial { return RawMaterial(0u); }
fn scene_hit_alpha(ray: Intersection, resolved: ResolvedRayHitFull) -> f32 { return 1.0; }
fn emitted_radiance(hit: ResolvedRayHitFull, wo: vec3f) -> vec3f { return vec3f(0.0); }
// A zero-bounce patch supplies a constant environment for camera-history controls.
fn sample_sky(wi: vec3f) -> vec3f { return select(vec3f(1.0), control.weight, control.bounces == 0u); }
fn sample_random_light_transmitted(p: vec3f, n: vec3f, g: vec3f, rng: ptr<function,u32>) -> Shadow { var s: Shadow; return s; }
// The fixture's sky has no sampling table: no sky sample is drawn, and a ray that leaves the scene takes the sky whole.
fn sample_sky_light(p: vec3f, g: vec3f, diameter: f32, rng: ptr<function,u32>) -> Shadow { var s: Shadow; return s; }
fn sky_table_pdf(wi: vec3f) -> f32 { return 0.0; }
fn analytic_light_radiance(p: vec3f, wi: vec3f, hi: f32, owns: bool, scatter: vec3f, extinction: vec3f) -> vec3f { return vec3f(0.0); }
fn random_emissive_light_solid_angle_pdf(hit: ResolvedRayHitFull, p: vec3f) -> f32 { return 0.0; }
fn power_heuristic(p: f32, q: f32) -> f32 { return 1.0; }

fn has_continuous_scattering(m: Material) -> bool { return true; }
fn evaluate_brdf_pdf(wo: vec3f, wi: vec3f, n: vec3f, m: Material) -> f32 { return 0.125; }
fn evaluate_brdf(wo: vec3f, wi: vec3f, n: vec3f, m: Material) -> vec3f { return m.base_color * 0.125; }
fn evaluate_and_sample_brdf(wo: vec3f, n: vec3f, m: Material, rng: ptr<function,u32>) -> Scatter {
    return Scatter(n, m.base_color, 0.125, m.roughness, false);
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
fn get_cell_size(p: vec3f, eye: vec3f, rng: ptr<function,u32>) -> f32 { return 1000.0; }
fn query_world_cache(p: vec3f, n: vec3f, eye: vec3f, t: f32, life: u32, rng: ptr<function,u32>) -> vec3f { return vec3f(0.0); }
fn shade_surface_scattering(hit: ResolvedRayHitFull, wo: vec3f, rng: ptr<function,u32>) -> vec3f { return vec3f(0.0); }

@compute @workgroup_size(8, 8)
fn glossy_control(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= vec2u(view.viewport.zw)) { return; }
    forest_set_seed(vec2u(id.x + id.y * u32(view.viewport.z), 0u));
    var primary: ResolvedGPixel;
    primary.world_normal = vec3f(0,0,1);
    var rng = 0u;
    let radiance = trace_glossy_path(id.xy, primary, 1.0, primary.world_normal, 1.0, false, 1.0, &rng);
    textureStore(accumulation_texture, id.xy, vec4f(radiance, 1.0));
    textureStore(view_output, id.xy, vec4f(radiance, 1.0));
}
