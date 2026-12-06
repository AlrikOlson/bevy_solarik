alias SceneHit = Intersection;
// A smooth painted surface at z=0 sees a unit sky, a finite disk or an annulus
// at z=2. A clear pane at z=1 checks ownership through straight transmission.
struct View { viewport: vec4f, world_from_clip: mat4x4f, world_position: vec3f, exposure: f32 }
struct Patch { metallic: f32, lighting: u32, padding: vec2u }
struct ResolvedMaterial { base_color: vec3f, emissive: vec3f, roughness: f32, perceptual_roughness: f32, metallic: f32, reflectance: f32, diffuse_transmission: f32, gaussian_weight: f32, lommel: bool, subsurface: bool }
struct ResolvedRayHitFull { world_position: vec3f, world_normal: vec3f, geometric_world_normal: vec3f, material: ResolvedMaterial, uv: vec2f }
struct RawMaterial { flags: u32 }
struct ResolvedGPixel { world_position: vec3f, world_normal: vec3f, material: ResolvedMaterial }
struct Intersection { kind: u32, t: f32, position: vec3f }
struct Light { wi: vec3f, radiance: vec3f, inverse_pdf: f32, solid_angle_pdf: f32, brdf_rays_can_hit: bool }
struct Shadow { light: Light, continuation_probability: f32 }

const PI = 3.14159265359;
const PI_2 = 6.28318530718;
const MIRROR_ROUGHNESS_THRESHOLD = 0.001;
const SPECULAR_GI_FOR_DI_ROUGHNESS_THRESHOLD = 0.0225;
const DIFFUSE_GI_REUSE_ROUGHNESS_THRESHOLD = 0.4;
const RAY_T_MIN = 0.00001;
const MATERIAL_FLAG_ALPHA_BLEND = 1u;
const MATERIAL_FLAG_DIFFUSE_BLEND = 16u;
const WORLD_CACHE_CELL_LIFETIME = 1u;
const UP = vec3f(0,0,1);

@group(0) @binding(0) var<storage> patches: array<Patch>;
@group(0) @binding(1) var<storage,read_write> visits: array<u32>;
var<private> pixel: u32;
var<private> control: Patch;
var<private> cache_probe: bool;
var<private> first_cache_visit: u32;

fn forest_set_seed(seed: vec2u) {
    pixel = seed.x;
    control = patches[pixel / u32(view.viewport.z)];
}
fn ray_max_distance() -> f32 { return 10000.0; }
fn receiver() -> ResolvedRayHitFull {
    var hit: ResolvedRayHitFull;
    hit.world_normal = UP;
    hit.geometric_world_normal = UP;
    hit.material.base_color = vec3f(0.8, 0.35, 0.12);
    hit.material.metallic = control.metallic;
    hit.material.reflectance = 0.5;
    if control.lighting == 6u || (cache_probe && control.padding.y == 2u) {
        hit.material.roughness = 0.25;
        hit.material.perceptual_roughness = 0.5;
    }
    return hit;
}
fn has_sky() -> bool { return control.lighting == 0u || control.lighting == 6u; }
fn has_pane() -> bool { return control.lighting == 3u || control.lighting == 5u; }
fn analytic_source() -> bool { return control.lighting == 2u || control.lighting == 3u; }
fn source_cosines() -> vec2f {
    if control.lighting == 4u { return vec2f(0.4, 0.8); }
    return vec2f(0.8, 1.0);
}
fn intersects_source(position: vec3f) -> bool {
    let mu = normalize(vec3f(position.xy, 2.0)).z;
    let bounds = source_cosines();
    return mu >= bounds.x && mu <= bounds.y;
}
fn trace_glass_ray(origin: vec3f, wi: vec3f, lo: f32, hi: f32) -> Intersection {
    visits[pixel] += 1u;
    if cache_probe && control.padding.y != 2u {
        let count = visits[pixel];
        if control.padding.y == 4u {
            if count == 1u { return Intersection(5u, 1.0, origin + wi); }
            if count == 2u { return Intersection(1u, 2.0, origin + 2.0 * wi); }
            return Intersection(0u, hi, vec3f(0));
        }
        if control.padding.y == 3u && (count % 32u) != 0u {
            return Intersection(2u, 0.01, origin + 0.01 * wi);
        }
        if count <= control.padding.x { return Intersection(4u, 2.0, origin + 2.0 * wi); }
        if count == control.padding.x + 1u { return Intersection(1u, 2.0, origin + 2.0 * wi); }
        return Intersection(0u, hi, vec3f(0));
    }
    if wi.z < 0.0 && origin.z > lo {
        let t = -origin.z / wi.z;
        return Intersection(1u, t, origin + t * wi);
    }
    if wi.z > 0.0 {
        if has_pane() && origin.z < 1.0 {
            let t = (1.0-origin.z)/wi.z;
            return Intersection(2u, t, origin+t*wi);
        }
        if !has_sky() && !analytic_source() && origin.z < 2.0 {
            let t = (2.0-origin.z)/wi.z;
            let p = origin + t*wi;
            if intersects_source(p) { return Intersection(3u,t,p); }
        }
    }
    return Intersection(0u,hi,vec3f(0));
}
fn scene_hit_is_miss(hit: Intersection) -> bool { return hit.kind == 0u; }
fn scene_hit_material(hit: Intersection) -> RawMaterial {
    return RawMaterial(select(0u,MATERIAL_FLAG_ALPHA_BLEND,hit.kind == 2u));
}
fn scene_hit_alpha(hit: Intersection, resolved: ResolvedRayHitFull) -> f32 { return select(1.0,0.0,hit.kind == 2u); }
fn resolve_ray_hit_full(ray: Intersection) -> ResolvedRayHitFull {
    if ray.kind == 1u {
        var hit = receiver();
        if cache_probe && control.padding.y == 4u {
            hit.world_normal = -UP;
            hit.geometric_world_normal = -UP;
        }
        return hit;
    }
    if ray.kind == 5u {
        var matte: ResolvedRayHitFull;
        matte.world_position = ray.position;
        matte.world_normal = UP;
        matte.geometric_world_normal = UP;
        matte.material.base_color = vec3f(1);
        return matte;
    }
    if ray.kind == 4u {
        var relay: ResolvedRayHitFull;
        relay.world_position = ray.position;
        let ordinal = select(visits[pixel], visits[pixel] / 32u, control.padding.y == 3u);
        relay.world_normal = select(-UP, UP, (ordinal % 2u) == 1u);
        relay.geometric_world_normal = relay.world_normal;
        relay.material.base_color = vec3f(1);
        relay.material.metallic = 1.0;
        return relay;
    }
    var hit: ResolvedRayHitFull;
    hit.world_normal = -UP;
    hit.geometric_world_normal = -UP;
    hit.world_position = ray.position;
    hit.material.emissive = vec3f(f32(ray.kind == 3u));
    hit.material.lommel = ray.kind == 3u; // Black, absorbing emitter.
    return hit;
}
fn emitted_radiance(hit: ResolvedRayHitFull, wo: vec3f) -> vec3f { return hit.material.emissive; }
fn sample_sky(wi: vec3f) -> vec3f {
    if cache_probe && control.padding.y != 2u {
        // Rotating this azimuthal sky by pi changes a tilted mirror from two to zero.
        // Both skies integrate to pi for every horizontal diffuse receiver.
        let azimuth = wi.x / max(length(wi.xy), 1e-8);
        return vec3f(1.0 + select(azimuth, -azimuth, control.lighting == 1u));
    }
    return vec3f(f32(has_sky()));
}
fn analytic_light_radiance(origin: vec3f, wi: vec3f, limit: f32, owned: bool, scatter: vec3f, extinction: vec3f) -> vec3f {
    if !owned || !analytic_source() || wi.z <= 0.0 || scatter.z > 0.1 { return vec3f(0); }
    let t = (2.0-origin.z)/wi.z;
    return vec3f(f32(t > 0.0 && t < limit && intersects_source(origin+t*wi)));
}
fn sample_random_light_transmitted(p: vec3f, n: vec3f, g: vec3f, rng: ptr<function,u32>) -> Shadow {
    var s: Shadow;
    if (cache_probe && control.padding.y != 2u) || has_sky() || p.z > 0.1 { return s; }
    let bounds = source_cosines();
    let mu = mix(bounds.x,bounds.y,rand_f(rng));
    let phi = PI_2*rand_f(rng);
    let sin_theta = sqrt(max(0.0,1.0-mu*mu));
    let omega = PI_2 * (bounds.y-bounds.x);
    s.light = Light(vec3f(sin_theta*cos(phi),sin_theta*sin(phi),mu),vec3f(1),omega,1.0/omega,!analytic_source());
    s.continuation_probability = 1.0;
    return s;
}
fn random_emissive_light_solid_angle_pdf(hit: ResolvedRayHitFull, previous: vec3f) -> f32 {
    let bounds = source_cosines();
    return select(0.0,1.0/(PI_2*(bounds.y-bounds.x)),hit.material.emissive.x > 0.0 && previous.z < 0.1);
}
fn get_cell_size(p: vec3f, eye: vec3f, rng: ptr<function,u32>) -> f32 { return select(10000.0, 0.1, cache_probe); }
fn query_world_cache(p: vec3f, n: vec3f, eye: vec3f, t: f32, life: u32, rng: ptr<function,u32>) -> vec3f {
    if !cache_probe { return vec3f(0.0); }
    if first_cache_visit == 0u { first_cache_visit = visits[pixel]; }
    if control.padding.y == 2u {
        let mu = source_cosines();
        return vec3f(PI * (mu.y * mu.y - mu.x * mu.x));
    }
    return vec3f(PI);
}
fn luminance(c: vec3f) -> f32 { return dot(c,vec3f(0.2126,0.7152,0.0722)); }
fn initialize(id: vec2u) -> u32 {
    let index = id.x + id.y * u32(view.viewport.z);
    forest_set_seed(vec2u(index,0u));
    return index;
}
fn write_control(id: vec2u, rgb: vec3f) {
    textureStore(accumulation_texture,id,vec4f(rgb,1));
    textureStore(view_output,id,vec4f(rgb,1));
}
@compute @workgroup_size(8,8)
fn surface_control(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= vec2u(view.viewport.zw)) { return; }
    var rng = initialize(id.xy);
    write_control(id.xy,shade_surface_scattering(receiver(),UP,&rng));
}
@compute @workgroup_size(8,8)
fn glossy_control(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= vec2u(view.viewport.zw)) { return; }
    var rng = initialize(id.xy);
    var primary: ResolvedGPixel;
    primary.world_position = view.world_position;
    primary.world_normal = -UP;
    write_control(id.xy,trace_glossy_path(id.xy,primary,0.5,-UP,0.0,true,1.0,&rng));
}
@compute @workgroup_size(8,8)
fn primary_control(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= vec2u(view.viewport.zw)) { return; }
    var rng = initialize(id.xy);
    let hit = receiver();
    let primary = ResolvedGPixel(hit.world_position,hit.world_normal,hit.material);
    write_control(id.xy,trace_primary_specular(id.xy,primary,UP,0.5,1.0,vec4f(0.0),&rng));
}
@compute @workgroup_size(8,8)
fn cache_directional_control(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= vec2u(view.viewport.zw)) { return; }
    var rng = initialize(id.xy);
    cache_probe = true;
    var primary: ResolvedGPixel;
    primary.world_position = view.world_position;
    primary.world_normal = -UP;
    // Exercise the spread handoff immediately, and the depth handoff after two lossless relays.
    primary.material.roughness = select(0.0, 0.6, control.padding.x == 0u && control.padding.y != 4u);
    let wi = select(vec3f(0.5, 0, -sqrt(0.75)), -UP, control.padding.y == 2u || control.padding.y == 4u);
    let sharp_primary = control.padding.y != 1u;
    let radiance = trace_glossy_path(id.xy,primary,0.5,wi,0.0,sharp_primary,1.0,&rng);
    if control.padding.y == 4u { write_control(id.xy,vec3f(f32(first_cache_visit),radiance.rg)); }
    else { write_control(id.xy,radiance); }
}
@compute @workgroup_size(8,8)
fn density_control(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= vec2u(view.viewport.zw)) { return; }
    let index = initialize(id.xy);
    visits[index] = 1u;
    let m = receiver().material;
    write_control(id.xy,vec3f(ggx_vndf_pdf(UP,UP,m.roughness),evaluate_brdf_pdf(UP,UP,UP,m),evaluate_brdf(UP,UP,UP,m).r));
}
