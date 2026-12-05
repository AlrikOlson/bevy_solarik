// A laterally infinite slab between z = 0 (primitive 0, the entry face) and
// z = −thickness (primitive 1), entered at the origin. The production walk
// replaces its ray query with these two planes.
const PI: f32 = 3.141592653589793;
const PI_2: f32 = 6.283185307179586;

struct Slab {
    // Colour (rgb) and Henyey–Greenstein g (w).
    colour: vec4f,
    // Extinction per metre (rgb) and thickness in metres (w).
    extinction: vec4f,
    // Unit direction towards the light (xyz) and IOR (w).
    incidence: vec4f,
}
@group(0) @binding(0) var<uniform> slab: Slab;
// Two vec4 per walk: exit weight and exit primitive (−1 when none), then the
// exit position and the number of rays the walk traced.
@group(0) @binding(1) var<storage, read_write> exits: array<vec4f>;
// Calls of `walk_intersection` in this invocation: one ray query each.
var<private> rays: u32 = 0u;

fn copysign(a: f32, b: f32) -> f32 {
    return bitcast<f32>((bitcast<u32>(a) & 0x7FFFFFFFu) | (bitcast<u32>(b) & 0x80000000u));
}
fn orthonormalize(z_basis: vec3f) -> mat3x3f {
    let sign = copysign(1.0, z_basis.z);
    let a = -1.0 / (sign + z_basis.z);
    let b = z_basis.x * z_basis.y * a;
    let x_basis = vec3(1.0 + sign * z_basis.x * z_basis.x * a, sign * b, -sign * z_basis.x);
    let y_basis = vec3(b, sign + z_basis.y * z_basis.y * a, -z_basis.y);
    return mat3x3(x_basis, y_basis, z_basis);
}
fn rand_f(state: ptr<function, u32>) -> f32 {
    *state = *state * 747796405u + 2891336453u;
    let word = ((*state >> ((*state >> 28u) + 4u)) ^ *state) * 277803737u;
    return f32((word >> 22u) ^ word) * bitcast<f32>(0x2f800004u);
}
fn rand_vec2f(state: ptr<function, u32>) -> vec2f {
    return vec2(rand_f(state), rand_f(state));
}

fn walk_intersection(slot: u32, excluded: u32, origin: vec3f, direction: vec3f, maximum: f32) -> WalkHit {
    rays += 1u;
    var hit = WalkHit(false, 0.0, 0u, vec2f(0.0));
    if excluded != 0u && direction.z > 0.0 {
        let t = -origin.z / direction.z;
        if t >= 0.0 && t <= maximum { hit = WalkHit(true, t, 0u, vec2f(0.0)); }
    }
    if excluded != 1u && direction.z < 0.0 {
        let t = (-slab.extinction.w - origin.z) / direction.z;
        if t >= 0.0 && t <= maximum && (!hit.found || t < hit.t) { hit = WalkHit(true, t, 1u, vec2f(0.0)); }
    }
    return hit;
}

@compute @workgroup_size(64)
fn walk_slab(@builtin(global_invocation_id) id: vec3u) {
    // Hash the walk index so neighbouring walks start far apart in the sequence.
    var rng = id.x;
    rng = (rng ^ 61u) ^ (rng >> 16u);
    rng *= 9u;
    rng = rng ^ (rng >> 4u);
    rng *= 0x27d4eb2du;
    rng = rng ^ (rng >> 15u);
    let normal = vec3f(0.0, 0.0, 1.0);
    let direction = subsurface_entry_direction(slab.incidence.xyz, normal, normal, 0.0, slab.incidence.w, rand_vec2f(&rng));
    let walk = random_walk(0u, 0u, vec3f(0.0), normal, direction, slab.colour.rgb, slab.extinction.xyz, slab.colour.w, &rng);
    exits[2u * id.x] = vec4f(walk.throughput, select(-1.0, f32(walk.exit.primitive), walk.exit.found));
    exits[2u * id.x + 1u] = vec4f(walk.position, f32(rays));
}
