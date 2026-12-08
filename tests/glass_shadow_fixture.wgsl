// Synthetic scene I/O for the renderer-owned query boundary.
fn scene_hit_is_miss(ray: Ray) -> bool { return ray.kind == 0u; }
fn scene_hit_material(ray: Ray) -> RawMaterial { return materials[material_ids[ray.instance_custom_data]]; }
fn scene_hit_alpha(ray: Ray, resolved: ResolvedRayHitFull) -> f32 { return resolve_material_alpha(scene_hit_material(ray), resolved.uv); }
fn scene_requires_ordered_transport() -> bool { return (sky_light.material_transport_flags & (MATERIAL_FLAG_ALPHA_BLEND | MATERIAL_FLAG_DIFFUSE_BLEND)) != 0u; }
struct RawMaterial { flags: u32 }
struct ResolvedMaterial { base_color: vec3f, reflectance: f32 }
struct ResolvedRayHitFull { world_position: vec3f, geometric_world_normal: vec3f, material: ResolvedMaterial, uv: vec2f }
struct Ray { kind: u32, instance_custom_data: u32, t: f32 }
fn scene_triangle(t: f32, slot: u32, primitive: u32, barycentrics: vec2f, front_face: bool) -> Ray { return Ray(1u, slot, t); }
struct SkyLight { material_transport_flags: u32 }
var<private> sky_light: SkyLight;
var<private> work: vec3<u32>;
const MATERIAL_FLAG_ALPHA_BLEND: u32 = 1u;
const MATERIAL_FLAG_DIFFUSE_BLEND: u32 = 2u;
const RAY_QUERY_INTERSECTION_NONE: u32 = 0u;
const RAY_T_MIN: f32 = 0.001;
const RAY_FLAG_TERMINATE_ON_FIRST_HIT: u32 = 1u;
var<private> materials: array<RawMaterial, 1>;
var<private> material_ids: array<u32, 1>;
@group(0) @binding(0) var<storage> config: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> output: array<vec4f>;
fn trace_glass_ray(origin: vec3f, direction: vec3f, lo: f32, hi: f32) -> Ray {
    work.x += 1u;
    let t = ceil(lo);
    if t > config[1].y || t > hi { return Ray(0u,0u,hi); }
    return Ray(1u,0u,t);
}
fn trace_ray(origin: vec3f, direction: vec3f, lo: f32, hi: f32, flags: u32) -> Ray {
    work.y += 1u;
    let solid = config[2].z == 1.0 || config[0].a >= 0.5;
    let hit = config[1].y >= 1.0 && hi >= 1.0 && solid;
    return Ray(u32(hit),0u,1.0);
}
fn resolve_ray_hit_full(ray: Ray) -> ResolvedRayHitFull {
    work.z += 1u;
    return ResolvedRayHitFull(vec3(0.0,0.0,ray.t), vec3(0.0,0.0,1.0),
        ResolvedMaterial(config[0].rgb,config[1].x),vec2(0.0));
}
fn resolve_material_alpha(material: RawMaterial, uv: vec2f) -> f32 { return config[0].a; }
@compute @workgroup_size(1)
fn probe() {
    materials[0].flags = select(MATERIAL_FLAG_ALPHA_BLEND,MATERIAL_FLAG_DIFFUSE_BLEND,config[1].w>0.0);
    if config[2].x>0.0 { materials[0].flags=0u; }
    if config[2].z>0.0 { materials[0].flags=0u; }
    sky_light.material_transport_flags = materials[0].flags;
    let cosine=config[2].y;
    let direction=vec3(sqrt(1.0-cosine*cosine),0.0,cosine);
    output[0]=trace_shadow_transmission_impl(vec3(0.0),direction,config[1].z,
        config[1].w<2.0 && config[2].w==0.0);
    output[1]=vec4(vec3<f32>(work),0.0);
}
fn scene_has_solid_media() -> bool { return false; }
fn fog_transmission(o: vec3f, d: vec3f, t: f32) -> f32 { return 1.0; }
fn may_hit_primary_glass(o: vec3f, d: vec3f, hi: f32) -> bool { return false; }
fn medium_at(o: vec3f) -> vec4f { return vec4f(0, 0, 0, 1); }
fn medium_transmission(m: vec4f, t: f32) -> vec3f { return exp(-m.xyz * t); }
fn trace_shadow_ray(o: vec3f, d: vec3f, lo: f32, hi: f32, flags: u32, include_glass: bool) -> Ray {
    if include_glass { return trace_glass_ray(o, d, lo, hi); }
    return trace_ray(o, d, lo, hi, flags);
}
fn trace_shadow_blocker(o: vec3f, d: vec3f, lo: f32, hi: f32) -> Ray {
    return trace_ray(o,d,lo,hi,RAY_FLAG_TERMINATE_ON_FIRST_HIT);
}
// Panes stand at 1, 2, ... m. One traversal reports them farthest first and
// the nearest twice, as hardware may report layers in any order and more
// than once. config[3].x builds the panes opaque, as with alpha testing off.
// Such a ray, and a ray through more panes than one traversal gathers, walks
// them: one traversal per pane, nearest first.
fn trace_shadow_layers(light: ptr<function, ShadowLight>, o: vec3f, d: vec3f, hi: f32, include_coverage: bool, cone: vec2f) {
    work.x += 1u;
    let count = u32(config[1].y);
    if config[3].x == 0.0 {
        var gathered: GatheredLayers;
        for (var k = count; k > 0u; k -= 1u) {
            if f32(k) <= hi { gather_shadow_layer(&gathered, ShadowLayer(f32(k), 0u, 0u, vec2f(0.0), true)); }
        }
        if count > 0u && hi >= 1.0 { gather_shadow_layer(&gathered, ShadowLayer(1.0, 0u, 0u, vec2f(0.0), true)); }
        if !gathered.overflow {
            fold_shadow_layers(light, &gathered, SHADOW_UNBLOCKED, d, include_coverage, cone);
            return;
        }
    }
    for (var k = 1u; k <= count && f32(k) <= hi; k += 1u) {
        work.x += 1u;
        var next: GatheredLayers;
        gather_shadow_layer(&next, ShadowLayer(f32(k), 0u, 0u, vec2f(0.0), true));
        fold_shadow_layers(light, &next, SHADOW_UNBLOCKED, d, include_coverage, cone);
        if (*light).blocker < SHADOW_UNBLOCKED { return; }
    }
}
