import bevy_solarik::scene::dielectric::{AIR, DielectricInterface, dielectric_interface};
import bevy_solarik::scene::scene_hit::SceneHit;
import bevy_solarik::scene::raytracing_scene_bindings::{
    MATERIAL_FLAG_SOLID_DIELECTRIC, MATERIAL_FLAG_ALPHA_BLEND, MATERIAL_FLAG_DIFFUSE_BLEND, sky_light, tlas,
    materials, material_ids, geometry_ids, transforms, load_vertices, ray_normal_matrix, ray_max_distance
};

enable wgpu_ray_query;

// Mirror transforms preserve the interior of the authored closed mesh.
fn outward_normal(slot: u32, primitive: u32) -> vec3f {
    let v = load_vertices(geometry_ids[slot], primitive);
    let transform = transforms[slot];
    let linear = mat3x3f(transform[0].xyz, transform[1].xyz, transform[2].xyz);
    return normalize(ray_normal_matrix(linear) * cross(v[1].position - v[0].position, v[2].position - v[0].position));
}

fn scene_has_solid_media() -> bool {
    return (sky_light.material_transport_flags & MATERIAL_FLAG_SOLID_DIELECTRIC) != 0u;
}

// A conservative world bound is published with the same revision as the TLAS.
fn may_hit_primary_glass(origin: vec3f, direction: vec3f, limit: f32) -> bool {
    if (sky_light.material_transport_flags & (MATERIAL_FLAG_ALPHA_BLEND | MATERIAL_FLAG_DIFFUSE_BLEND)) != 0u {
        return true;
    }
    let low = sky_light.solid_min.xyz;
    let high = sky_light.solid_max.xyz;
    let parallel = direction == vec3f(0.0);
    if any(parallel & ((origin < low) | (origin > high))) { return false; }
    let reciprocal = 1.0 / select(direction, vec3f(1.0), parallel);
    let a = (low - origin) * reciprocal;
    let b = (high - origin) * reciprocal;
    let near = select(min(a, b), vec3f(0.0), parallel);
    let far = select(max(a, b), vec3f(limit), parallel);
    return max(0.0, max(near.x, max(near.y, near.z))) <= min(limit, min(far.x, min(far.y, far.z)));
}

// For a closed instance, the first face along a probe is an exit iff its
// origin is inside. The nearest enclosing exit selects the innermost medium.
// One query sees both sides of a touching wall. Candidate order is arbitrary.
fn medium_at(position: vec3f) -> vec4f {
    return medium_along(position, normalize(vec3f(0.368252, 0.881293, 0.296994)));
}

fn medium_along(position: vec3f, probe: vec3f) -> vec4f {
    if !scene_has_solid_media() || any(position < sky_light.solid_min.xyz) || any(position > sky_light.solid_max.xyz) {
        return AIR;
    }
    let limit = ray_max_distance();
    var closest: ray_query;
    rayQueryInitialize(&closest, tlas, RayDesc(RAY_FLAG_FORCE_OPAQUE, 2u, 0.0, limit, position, probe));
    while rayQueryProceed(&closest) {}
    let face = rayQueryGetCommittedIntersection(&closest);
    if face.kind == RAY_QUERY_INTERSECTION_NONE { return AIR; }
    // An exit at the first crossing identifies the innermost enclosing body.
    // An entry may hide an enclosing body or share its face; inspect those candidates below.
    if dot(outward_normal(face.instance_custom_data, face.primitive_index), probe) > 0.0 {
        return materials[material_ids[face.instance_custom_data]].medium;
    }
    var nearest_exit = limit;
    var medium = AIR;
    var base = 0u;
    var query: ray_query;
    loop {
        // Consider eight instance slots at once. A sparse scene advances to
        // the next occupied page, regardless of how many old slots are empty.
        var first: array<f32, 8>;
        for (var i = 0u; i < 8u; i++) { first[i] = -limit; }
        var next_page = 0xffffffffu;
        rayQueryInitialize(&query, tlas, RayDesc(RAY_FLAG_FORCE_NO_OPAQUE, 2u, 0.0, nearest_exit, position, probe));
        while rayQueryProceed(&query) {
            let hit = rayQueryGetCandidateIntersection(&query);
            if hit.kind != RAY_QUERY_INTERSECTION_TRIANGLE { continue; }
            let slot = hit.instance_custom_data;
            if slot < base { continue; }
            if slot - base >= 8u {
                next_page = min(next_page, slot & 0xfffffff8u);
                continue;
            }
            let i = slot - base;
            if hit.t < abs(first[i]) {
                let outward = outward_normal(slot, hit.primitive_index);
                first[i] = select(-hit.t, hit.t, dot(outward, probe) > 0.0);
            }
        }
        for (var i = 0u; i < 8u; i++) {
            if first[i] > 0.0 && first[i] < nearest_exit {
                nearest_exit = first[i];
                medium = materials[material_ids[base + i]].medium;
            }
        }
        if next_page == 0xffffffffu { break; }
        base = next_page;
    }
    return medium;
}

fn boundary_offset(position: vec3f, normal: vec3f, direction: vec3f) -> vec3f {
    let scale = max(vec3f(1.0), abs(position));
    let epsilon = 0.000002 * max(scale.x, max(scale.y, scale.z));
    return position + select(-normal, normal, dot(normal, direction) >= 0.0) * epsilon;
}

struct SolidBoundary {
    normal: vec3f,
    destination: vec4f,
    optics: DielectricInterface,
}
fn solid_boundary(ray: SceneHit, position: vec3f, wi: vec3f, medium: vec4f) -> SolidBoundary {
    let outward = outward_normal(ray.triangle.slot, ray.triangle.primitive);
    let incident_normal = faceForward(outward, wi, outward);
    var destination = materials[material_ids[ray.triangle.slot]].medium;
    if dot(outward, wi) > 0.0 {
        // The other side may be water touching the glass, another enclosing
        // shell, or air. Coincident contact faces are one optical interface.
        destination = medium_along(boundary_offset(position, outward, wi), wi);
    }
    return SolidBoundary(incident_normal, destination, dielectric_interface(wi, incident_normal, medium.w, destination.w));
}

struct SolidSample {
    direction: vec3f,
    medium: vec4f,
    weight: f32,
    origin: vec3f,
}
fn sample_solid(ray: SceneHit, position: vec3f, wi: vec3f, medium: vec4f, u: f32) -> SolidSample {
    let boundary = solid_boundary(ray, position, wi, medium);
    let reflected = u < boundary.optics.fresnel || boundary.optics.fresnel == 1.0;
    let outgoing = select(boundary.optics.transmitted, reflect(wi, boundary.normal), reflected);
    return SolidSample(outgoing, select(boundary.destination, medium, reflected),
        select(boundary.optics.radiance_scale, 1.0, reflected), boundary_offset(position, boundary.normal, outgoing));
}
