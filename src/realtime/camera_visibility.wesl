import bevy_render::utils::{octahedral_encode, octahedral_decode_signed};
import bevy_solarik::scene::dielectric::{medium_key, dielectric_interface};
import bevy_solarik::realtime::gbuffer_utils::reconstruct_world_position;
import bevy_solarik::realtime::realtime_bindings::{view, attachment_pixel, depth_buffer, constants};
import bevy_solarik::scene::raytracing_scene_bindings::{sky_light, RAY_T_MIN, MATERIAL_FLAG_SOLID_DIELECTRIC, ray_max_distance, trace_glass_ray, scene_hit_material};
import bevy_solarik::scene::solid_boundary::{may_hit_primary_glass, scene_has_solid_media, medium_at, outward_normal, far_side_body, body_medium, OUTSIDE, SolidBoundary, solid_boundary};
import bevy_solarik::scene::scene_hit::{SceneHit, scene_triangle, scene_miss, scene_hit_is_triangle};

struct CameraRay {
    origin: vec3f,
    direction: vec3f,
    limit: f32,
}

// Both passes see the same deferred depth and the same lens after Bevy's opaque pass.
fn camera_ray(pixel: vec2u) -> CameraRay {
    let size = view.main_pass_viewport.zw;
    let near = reconstruct_world_position(pixel, 1.0, size, view.world_from_clip);
    let along = reconstruct_world_position(pixel, 0.5, size, view.world_from_clip);
    let direction = normalize(along - near);
    let solid = scene_has_solid_media();
    let origin = select(near, view.world_position, solid && view.clip_from_view[3][3] == 0.0);
    let depth = textureLoad(depth_buffer, attachment_pixel(pixel), 0);
    var limit = ray_max_distance();
    if depth > 0.0 {
        let point = reconstruct_world_position(pixel, depth, size, view.world_from_clip);
        limit = max(0.0, dot(point - origin, direction) - select(RAY_T_MIN, 0.000002, solid));
    }
    return CameraRay(origin, direction, limit);
}

const HAS_CAMERA_HITS: u32 = 0x40000000u;
@group(1) @binding(25) var camera_hits: texture_2d<u32>;
@group(1) @binding(26) var output_hits: texture_storage_2d<rgba32uint, write>;

@group(1) @binding(29) var eye_output: texture_storage_2d<rgba32uint, write>;
@group(1) @binding(30) var camera_medium: texture_2d<u32>;

fn hides_raster(hit: vec4u) -> bool { return (hit.w & 2u) != 0u; }
fn raster_hidden(pixel: vec2u, flags: u32) -> bool {
    if (flags & HAS_CAMERA_HITS) == 0u { return false; }
    return hides_raster(textureLoad(camera_hits, pixel, 0));
}

// A perspective camera ray reaching a front-facing raster surface without
// crossing an interface carries the medium at the eye. Zero requests containment
// at the actual ray origin when the first interface is unknown.
fn raster_incident_medium(pixel: vec2u, flags: u32, front_facing: bool) -> vec4f {
    if front_facing && view.clip_from_view[3][3] == 0.0 && (flags & HAS_CAMERA_HITS) != 0u
        && textureLoad(camera_hits, pixel, 0).x == 0u {
        return bitcast<vec4f>(textureLoad(camera_medium, vec2u(0u), 0));
    }
    return vec4f(0.0);
}

// The hardware may report either coincident triangle at a glass–water contact.
// Record the incident-facing plane normal and actual far medium as the
// interface identity. Depth is checked separately at each native pixel.
fn interface_record(hit: SceneHit, origin: vec3f, direction: vec3f) -> vec2u {
    let outward = outward_normal(hit.triangle.slot, hit.triangle.primitive);
    let n = faceForward(outward, direction, outward);
    let point = origin + direction * hit.t;
    let body = far_side_body(hit.triangle.slot, point, direction, outward);
    let destination = body_medium(body);
    // A common plane can have very different ray lengths at a grazing angle.
    // Encode its camera-relative offset with a relative, micrometre-scale floor.
    let offset = dot(n, point - view.world_position);
    let unit = exp2(floor(log2(max(1.0, abs(offset)))) - 18.0);
    let plane = round(offset / unit) * unit;
    let q = bitcast<vec3u>(vec3i(round(n * 4096.0)));
    var hash = (medium_key(destination) ^ q.x) * 16777619u;
    hash = (hash ^ q.y) * 16777619u;
    hash = (hash ^ q.z) * 16777619u;
    hash = (hash ^ bitcast<u32>(select(plane, 0.0, plane == 0.0))) * 16777619u;
    // Keep the containment result that the native ray already paid for.
    // One denotes air, and two through seven select a published physical body.
    var code = u32(body == OUTSIDE);
    if body != OUTSIDE {
        for (var i = 0u; i < u32(sky_light.solid_min.w); i++) {
            if u32(sky_light.solid_bodies[i].lower.w) == body { code = i + 2u; break; }
        }
    }
    let signature = ((hash << 2u) & 0x1ffffffcu) | (code << 29u);
    // A known destination and geometric normal completely describe this first
    // interface. Keep the primitive for uncached and unindexed containment.
    let packed_normal = pack2x16snorm(2.0 * octahedral_encode(n) - 1.0);
    return vec2u(select(hit.triangle.primitive, packed_normal, code != 0u), signature);
}

fn face_signature(hit: vec4u) -> u32 { return (hit.w & 0x1ffffffcu) >> 2u; }

fn camera_boundary(pixel: vec2u, ray: SceneHit, point: vec3f, direction: vec3f, incident: vec4f) -> SolidBoundary {
    let first = textureLoad(camera_hits, pixel, 0);
    let code = first.w >> 29u;
    if code == 0u { return solid_boundary(ray, point, direction, incident); }
    let normal = octahedral_decode_signed(unpack2x16snorm(first.y));
    var body = OUTSIDE;
    if code >= 2u { body = u32(sky_light.solid_bodies[code - 2u].lower.w); }
    let destination = body_medium(body);
    return SolidBoundary(normal, destination, dielectric_interface(direction, normal, incident.w, destination.w));
}

// Full-coverage triangle scenes only. A closer opaque face can hide a dielectric
// even when raster culling omitted that face. Only a first solid hit owns shading.
@compute @workgroup_size(8, 8)
fn record_camera_hits(@builtin(global_invocation_id) id: vec3u) {
    if all(id.xy == vec2u(0u)) {
        textureStore(eye_output, vec2u(0u), bitcast<vec4u>(medium_at(view.world_position)));
    }
    if any(id.xy >= vec2u(view.main_pass_viewport.zw)) { return; }
    let ray = camera_ray(id.xy);
    var packed = vec4u(0u);
    if ray.limit > 0.0 && may_hit_primary_glass(ray.origin, ray.direction, ray.limit) {
        let hit = trace_glass_ray(ray.origin, ray.direction, 0.0, ray.limit);
        if scene_hit_is_triangle(hit) {
            let solid = (scene_hit_material(hit).flags & MATERIAL_FLAG_SOLID_DIELECTRIC) != 0u;
            packed = vec4u(hit.triangle.slot + 1u, hit.triangle.primitive, bitcast<u32>(hit.t),
                u32(hit.triangle.front_face) | (u32(solid) << 1u));
            if solid && constants.reset != 0u {
                let record = interface_record(hit, ray.origin, ray.direction);
                packed.y = record.x;
                packed.w |= record.y;
            }
        }
    }
    textureStore(output_hits, id.xy, packed);
}

// A solid uses its geometric face normal. A first opaque face before raster
// depth terminates the original camera segment. Neither case consumes barycentrics.
fn saved_camera_hit(pixel: vec2u) -> SceneHit {
    let hit = textureLoad(camera_hits, pixel, 0);
    if hit.x == 0u { return scene_miss(); }
    let primitive = select(hit.y, 0u, (hit.w >> 29u) != 0u);
    return scene_triangle(bitcast<f32>(hit.z), hit.x - 1u, primitive, vec2f(0.0), (hit.w & 1u) != 0u);
}
