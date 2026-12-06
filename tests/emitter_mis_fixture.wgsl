const LIGHT_SAMPLE_DIRECTIONAL: f32 = 0.0;
const LIGHT_SAMPLE_EMISSIVE_MESH: f32 = 1.0;
const LIGHT_SAMPLE_LOCAL: f32 = 2.0;
const LIGHT_SAMPLE_TWO_SIDED_MESH: f32 = 3.0;
struct ResolvedMaterial { double_sided: bool }
struct ResolvedRayHitFull {
    world_position: vec3f, triangle_world_normal: vec3f,
    triangle_probability: f32, triangle_area: f32, light_probability: f32,
    material: ResolvedMaterial,
}
fn local_light_attenuation(s: ResolvedLightSample, wi: vec3f, d: f32) -> f32 { return 1.0; }
@group(0) @binding(0) var<storage, read> config: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> output: array<vec4f>;
@compute @workgroup_size(64)
fn probe(@builtin(global_invocation_id) id: vec3u) {
    let a = config[0].x;
    let d = config[0].y;
    let pmf = config[0].z;
    let uv = (vec2f(f32(id.x % 256u), f32(id.x / 256u)) + 0.5) / 256.0 * 2.0 - 1.0;
    let position = vec3(uv * a, d);
    let r2 = dot(position, position);
    let cosine = d / sqrt(r2);
    let area = 4.0 * a * a;
    let cone_radius = config[0].w;
    // config[1].x is the z of the emitter's front-face normal: -1 when the
    // front face points at the receiver at the origin, 1 when the back face
    // does. config[1].y is 1 for a double-sided emitter.
    let normal = vec3(0.0, 0.0, config[1].x);
    let two_sided = config[1].y == 1.0;
    let kind = select(LIGHT_SAMPLE_EMISSIVE_MESH, LIGHT_SAMPLE_TWO_SIDED_MESH, two_sided);
    let sample = ResolvedLightSample(vec4(position,kind), normal,
        vec3(1.0), area/pmf, vec3(0.0,0.0,-1.0), vec2(cone_radius), select(0.0, -2.0, cone_radius > 0.0));
    let light = calculate_resolved_light_contribution(sample, vec3(0.0), vec3(0.0,0.0,1.0));
    let hit = ResolvedRayHitFull(position, normal, 0.5, area/2.0, pmf, ResolvedMaterial(two_sided));
    let hit_pdf = random_emissive_light_solid_angle_pdf(hit, vec3(0.0));
    let brdf_pdf = cosine / 3.141592653589793;
    let w_light = power_heuristic(light.solid_angle_pdf, brdf_pdf);
    let w_bounce = power_heuristic(brdf_pdf, hit_pdf);
    // Quadrature of both strategy expectations, including emitter-selection PMF.
    let radiance = (w_light + w_bounce) * pmf * light.radiance.x * light.inverse_pdf * brdf_pdf;
    output[id.x] = vec4(radiance, hit_pdf, light.solid_angle_pdf, w_light+w_bounce);
    if a == 1.0 && d == 1.0 { check_unequal_triangles(id.x); }
}
struct InstanceGeometryIds { triangle_count: u32, emitter_area: f32, max_triangle_area: f32 }
struct Vertex { position: vec3f }
var<private> geometry_ids: array<InstanceGeometryIds, 1>;
var<private> transforms: array<mat4x4f, 1>;
fn load_vertices(g: InstanceGeometryIds, triangle: u32) -> array<Vertex,3> {
    let b = array(vec3f(2,0,0), vec3f(0,2,0), vec3f(0,0,1), vec3f(1,0,0));
    let c = array(vec3f(0,1,0), vec3f(0,0,2), vec3f(0.5,0,0), vec3f(2,0,0));
    return array(Vertex(vec3f(0)), Vertex(b[triangle]), Vertex(c[triangle]));
}
fn check_unequal_triangles(index: u32) {
    let m = mat3x3f(-2,0,0, 0.5,3,0, 0,0.8,1);
    transforms[0] = mat4x4f(vec4f(m[0],0),vec4f(m[1],0),vec4f(m[2],0),vec4f(2e7,0,0,1));
    var g = InstanceGeometryIds(4u,0.0,0.0);
    var areas: array<f32,4>;
    for (var i=0u; i<4u; i++) {
        areas[i] = transformed_triangle_area(m, load_vertices(g, i));
        g.emitter_area += areas[i];
        g.max_triangle_area = max(g.max_triangle_area, areas[i]);
    }
    geometry_ids[0] = g;
    var rng = index;
    let sample = sample_emitter_triangle(0u, &rng);
    output[65536u + index] = vec4f(f32(sample), emitter_triangle_probability(g, areas[sample]), areas[sample], g.emitter_area);
}
