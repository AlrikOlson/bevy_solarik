import bevy_solarik::scene::scene_hit::{SceneHit, scene_hit_is_triangle};
import bevy_solarik::scene::raytracing_scene_bindings::{
    geometry_ids, material_ids, transforms, previous_frame_transforms, triangle_vertex_words, vertex_buffers,
    scene_hit_material, trace_glass_ray, ResolvedRayHitFull, ResolvedMaterial, MIRROR_ROUGHNESS_THRESHOLD, RAY_T_MIN
};
import bevy_solarik::realtime::realtime_bindings::{view, previous_view};
import bevy_solarik::scene::motion_vectors::surface_motion_vector;

// Native camera guide layout: tagged virtual reverse-Z, terminal identity, packed UV motion,
// and previous reverse-Z. Its upper two bits carry signal state and its low two bits carry age.
const MIRROR_DEPTH: u32 = 0x80000000u;
const MIRROR_REUSED: u32 = 0x80000000u;
const MIRROR_EXACT: u32 = 0x40000000u;
const MIRROR_READY: u32 = MIRROR_REUSED | MIRROR_EXACT;
const MIRROR_SPATIAL_CANDIDATE: u32 = 4u;
const MIRROR_TEXTURED_EMISSION: u32 = 8u;
const MIRROR_PRIOR_DEPTH: u32 = 0x3ffffff0u;

struct AffineReflection {
    linear: mat3x3f,
    offset: vec3f,
}

struct MirrorPath {
    current: AffineReflection,
    previous: AffineReflection,
    identity: u32,
}

fn is_mirror(m: ResolvedMaterial) -> bool {
    return m.metallic == 1.0 && !m.lommel && m.roughness <= MIRROR_ROUGHNESS_THRESHOLD;
}

fn append_plane(path: AffineReflection, point: vec3f, normal: vec3f) -> AffineReflection {
    // A reflection maps x to x - 2 n dot(n, x - point). Compose in ray order
    // so the last encountered plane acts first on the terminal surface.
    let twice = 2.0 * (path.linear * normal);
    return AffineReflection(mat3x3f(path.linear[0] - normal.x * twice,
        path.linear[1] - normal.y * twice, path.linear[2] - normal.z * twice),
        path.offset + dot(normal, point) * twice);
}

fn identity_step(key: u32, value: u32) -> u32 {
    return (key ^ value) * 16777619u;
}

fn append_mirror(path: MirrorPath, ray: SceneHit, hit: ResolvedRayHitFull) -> MirrorPath {
    if !scene_hit_is_triangle(ray) || abs(dot(hit.world_normal, hit.triangle_world_normal)) < 0.99999 {
        return MirrorPath();
    }
    let slot = ray.triangle.slot;
    let geometry = geometry_ids[slot];
    // Deformed vertices carry the prior pose in their fifth word.
    let offsets = triangle_vertex_words(geometry, ray.triangle.primitive)
        + select(0u, 4u, geometry.vertex_stride_words == 5u);
    let words = &vertex_buffers[geometry.vertex_buffer_id].words;
    let a = (*words)[offsets.x].xyz;
    let transform = previous_frame_transforms[slot];
    let linear = mat3x3f(transform[0].xyz, transform[1].xyz, transform[2].xyz);
    let face = cross(linear * ((*words)[offsets.y].xyz - a), linear * ((*words)[offsets.z].xyz - a));
    if dot(face, face) <= 1e-24 { return MirrorPath(); }
    return MirrorPath(append_plane(path.current, hit.world_position, hit.triangle_world_normal),
        append_plane(path.previous, hit.previous_frame_world_position, normalize(face)),
        identity_step(identity_step(path.identity, slot), u32(ray.triangle.front_face)) | 1u);
}

fn first_mirror(pixel: vec2u, point: vec3f, normal: vec3f) -> MirrorPath {
    let ndc = ((vec2f(pixel) + 0.5) / view.main_pass_viewport.zw - 0.5) * vec2f(2.0, -2.0);
    let h = view.world_from_clip * vec4f(ndc,1.0,1.0);
    let origin = h.xyz / h.w;
    let segment = point - origin;
    let length_to_plane = length(segment);
    let tolerance = max(2.0 * RAY_T_MIN, length_to_plane * 0.0001);
    if length_to_plane <= 0.0 { return MirrorPath(); }
    let ray = trace_glass_ray(origin, segment / length_to_plane, 0.0, length_to_plane + tolerance);
    if !scene_hit_is_triangle(ray) || abs(ray.t - length_to_plane) > tolerance { return MirrorPath(); }
    // Raster already resolved the primary material. Read only the triangle's positions for its two poses.
    if scene_hit_material(ray).metallic < 254.5/255.0 { return MirrorPath(); }
    let slot = ray.triangle.slot;
    let geometry = geometry_ids[slot];
    let words = &vertex_buffers[geometry.vertex_buffer_id].words;
    let indices = triangle_vertex_words(geometry, ray.triangle.primitive);
    let current = transforms[slot];
    let a = (*words)[indices.x].xyz;
    let linear = mat3x3f(current[0].xyz,current[1].xyz,current[2].xyz);
    let face = normalize(cross(linear * ((*words)[indices.y].xyz-a), linear * ((*words)[indices.z].xyz-a)));
    if abs(dot(normal, face)) < 0.99999 { return MirrorPath(); }
    let prior = indices + select(0u, 4u, geometry.vertex_stride_words == 5u);
    let uv = ray.triangle.barycentrics;
    let local = mat3x3f((*words)[prior.x].xyz, (*words)[prior.y].xyz, (*words)[prior.z].xyz)
        * vec3f(1.0-uv.x-uv.y,uv);
    var hit: ResolvedRayHitFull;
    hit.world_normal = normal;
    hit.triangle_world_normal = face;
    hit.world_position = origin + segment * (ray.t/length_to_plane);
    hit.previous_frame_world_position = (previous_frame_transforms[slot] * vec4f(local,1.0)).xyz;
    let identity = AffineReflection(mat3x3f(1,0,0, 0,1,0, 0,0,1), vec3f(0.0));
    return append_mirror(MirrorPath(identity, identity, 2166136261u), ray, hit);
}

struct VirtualSurface {
    position: vec3f,
    normal: vec3f,
    motion: vec2f,
    grid_motion: vec2f,
    depths: vec2f,
    key: u32,
}

fn terminal_surface(path: MirrorPath, ray: SceneHit, hit: ResolvedRayHitFull) -> VirtualSurface {
    var surface: VirtualSurface;
    if path.identity == 0u || !scene_hit_is_triangle(ray) { return surface; }
    let position = path.current.linear * hit.world_position + path.current.offset;
    let old_position = path.previous.linear * hit.previous_frame_world_position + path.previous.offset;
    let current = view.clip_from_world * vec4f(position, 1.0);
    let previous = previous_view.clip_from_world * vec4f(old_position, 1.0);
    if current.w <= 0.0 || previous.w <= 0.0 { return surface; }
    surface.position = position;
    surface.normal = normalize(path.current.linear * hit.world_normal);
    surface.motion = surface_motion_vector(position, old_position, view, previous_view);
    surface.grid_motion = (current.xy / current.w - previous.xy / previous.w) * vec2f(0.5, -0.5);
    surface.depths = vec2f(current.z / current.w, previous.z / previous.w);
    let slot = ray.triangle.slot;
    let material = pack4x8unorm(vec4f(hit.material.base_color, hit.material.perceptual_roughness));
    surface.key = identity_step(identity_step(identity_step(path.identity, slot), material_ids[slot]), material) | 1u;
    return surface;
}
