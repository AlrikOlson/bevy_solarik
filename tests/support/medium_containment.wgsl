struct Triangle { slot: u32, primitive: u32 }
struct SceneHit { triangle: Triangle }
struct Vertex { position: vec3f }
struct Material { medium: vec4f }
struct Sky { material_transport_flags: u32, solid_min: vec4f, solid_max: vec4f }
const MATERIAL_FLAG_SOLID_DIELECTRIC = 64u;
const MATERIAL_FLAG_ALPHA_BLEND = 4u;
const MATERIAL_FLAG_DIFFUSE_BLEND = 16u;
const sky_light = Sky(64u, vec4f(-2.0), vec4f(6.0));
const materials = array(Material(AIR), Material(vec4f(0,0,0,1.52)),
    Material(vec4f(0,0,0,1.333)), Material(vec4f(0,0,0,1.2)), Material(vec4f(0,0,0,1.7)));
var<private> geometry_ids: array<u32, 42>;
@group(0) @binding(4) var<storage, read> material_ids: array<u32>;
@group(0) @binding(0) var tlas: acceleration_structure;
@group(0) @binding(1) var<storage, read> points: array<vec4f>;
@group(0) @binding(2) var<storage, read> transforms: array<mat4x4f>;
@group(0) @binding(3) var<storage, read_write> results: array<f32>;
fn ray_max_distance() -> f32 { return 100.0; }
fn load_vertices(geometry: u32, primitive: u32) -> array<Vertex, 3> {
    let i = 3u * primitive;
    return array(Vertex(points[i].xyz), Vertex(points[i+1u].xyz), Vertex(points[i+2u].xyz));
}
fn next_medium(origin: vec3f, direction: vec3f) -> f32 {
    var query: ray_query;
    rayQueryInitialize(&query, tlas, RayDesc(RAY_FLAG_FORCE_OPAQUE, 2u, 0.0, 100.0, origin, direction));
    while rayQueryProceed(&query) {}
    let hit = rayQueryGetCommittedIntersection(&query);
    if hit.kind == RAY_QUERY_INTERSECTION_NONE { return 0.0; }
    let ray = SceneHit(Triangle(hit.instance_custom_data, hit.primitive_index));
    return solid_boundary(ray, origin + hit.t * direction, direction, medium_at(origin)).destination.w;
}
@compute @workgroup_size(1)
fn probe() {
    let right = vec3f(1,0,0);
    let left = -right;
    let off_axis = vec3f(0,0.123,0.239);
    let points_x = array(-3.0, -1.4, 0.0, 1.4, 2.5, 5.0, 5.9);
    for (var i=0u; i<7u; i++) {
        results[i] = medium_along(off_axis + points_x[i] * right, right).w;
    }
    results[7] = next_medium(off_axis, right);
    results[8] = next_medium(off_axis + 1.4*right, left);
    results[9] = next_medium(off_axis + 1.4*right, right);
    results[10] = next_medium(off_axis + 2.5*right, left);
    results[11] = next_medium(off_axis + 5.0*right, left);
}
