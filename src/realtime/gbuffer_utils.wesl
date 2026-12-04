import bevy_pbr::deferred::types::unpack_24bit_normal;
import bevy_pbr::render::rgb9e5::{rgb9e5_to_vec3_, vec3_to_rgb9e5_, MAX_RGB9E5_};
import bevy_render::utils::octahedral_decode;
import bevy_render::view::View;
import bevy_render::maths::PI;
import bevy_solarik::realtime::realtime_bindings::{attachment_pixel, gbuffer, previous_surface, previous_view, view};
import bevy_render::view::depth_ndc_to_view_z;
import bevy_solarik::scene::raytracing_scene_bindings::{ResolvedMaterial, ResolvedRayHitFull};



struct ResolvedGPixel {
    world_position: vec3<f32>,
    world_normal: vec3<f32>,
    material: ResolvedMaterial,
}

fn gpixel_resolve(gpixel: vec4<u32>, depth: f32, pixel_id: vec2<u32>, view_size: vec2<f32>, world_from_clip: mat4x4<f32>) -> ResolvedGPixel {
    let world_position = reconstruct_world_position(pixel_id, depth, view_size, world_from_clip);
    let world_normal = octahedral_decode(unpack_24bit_normal(gpixel.a));

    let base_rough = unpack4x8unorm(gpixel.r);
    let base_color = pow(base_rough.rgb, vec3(2.2));
    let perceptual_roughness = base_rough.a;
    let roughness = perceptual_roughness * perceptual_roughness;
    let props = unpack4x8unorm(gpixel.b);
    let reflectance = props.r;
    let metallic = props.g;
    let emissive = rgb9e5_to_vec3_(gpixel.g);
    let gaussian_weight = select(0.0, props.a, (gpixel.a & 0x08000000u) != 0u);
    let transmission=select(0.0,props.a,(gpixel.a&0x20000000u)!=0u);
    let material = ResolvedMaterial(base_color, emissive, reflectance, perceptual_roughness, roughness, metallic, transmission, vec4(0.0), gaussian_weight, (gpixel.a & 0x10000000u) != 0u);

    return ResolvedGPixel(world_position, world_normal, material);
}

fn reconstruct_world_position(pixel_id: vec2<u32>, depth: f32, view_size: vec2<f32>, world_from_clip: mat4x4<f32>) -> vec3<f32> {
    let uv = (vec2<f32>(pixel_id) + 0.5) / view_size;
    let xy_ndc = (uv - vec2(0.5)) * vec2(2.0, -2.0);
    let world_pos = world_from_clip * vec4(xy_ndc, depth, 1.0);
    return world_pos.xyz / world_pos.w;
}

// Rasterized vertices have quantized framebuffer XY. Interpolating their depth
// and unprojecting the exact pixel centre can therefore fall below the surface.
// Propagate one subpixel step through the homogeneous quotient, onto the normal.
// A full step covers truncation as well as nearest rounding. The caller omits
// this term for analytic primary intersections, whose depth is not interpolated.
fn raster_reconstruction_error(pixel_id: vec2u, depth: f32, normal: vec3f,
    view_size: vec2f, world_from_clip: mat4x4f, subpixel_step: f32) -> f32 {
    let ndc = ((vec2f(pixel_id) + 0.5) / view_size - 0.5) * vec2f(2.0, -2.0);
    let h = world_from_clip * vec4f(ndc, depth, 1.0);
    let position = h.xyz / h.w;
    let dx = (world_from_clip[0].xyz - position * world_from_clip[0].w) / h.w;
    let dy = (world_from_clip[1].xyz - position * world_from_clip[1].w) / h.w;
    return 2.0 * subpixel_step * (abs(dot(normal, dx)) / view_size.x
        + abs(dot(normal, dy)) / view_size.y);
}

// Reject if tangent plane differs more than 0.3% or angle between normals more than 90 degrees
fn pixel_dissimilar(depth: f32, world_position: vec3<f32>, other_world_position: vec3<f32>, normal: vec3<f32>, other_normal: vec3<f32>, view: View) -> bool {
    // https://developer.download.nvidia.com/video/gputechconf/gtc/2020/presentations/s22699-fast-denoising-with-self-stabilizing-recurrent-blurs.pdf#page=45
    let tangent_plane_distance = abs(dot(normal, other_world_position - world_position));
    let view_z = -depth_ndc_to_view_z(depth, view.clip_from_view, view.view_from_clip);

    return tangent_plane_distance / view_z > 0.003 || dot(normal, other_normal) < 0.0;
}

struct TemporalSurface {
    valid: bool,
    world_position: vec3f,
    world_normal: vec3f,
    diffuse_brdf: vec3f,
}

fn matching_previous_surface(pixel: vec2u, depth: f32, position: vec3f, normal: vec3f) -> TemporalSurface {
    let saved = textureLoad(previous_surface, pixel);
    if saved.x == 0u { return TemporalSurface(); }
    let prev = gpixel_resolve(vec4u(saved.y, 0u, 0u, saved.z), bitcast<f32>(saved.x),
        pixel, view.main_pass_viewport.zw, previous_view.world_from_clip);
    let valid = !pixel_dissimilar(depth, position, prev.world_position, normal, prev.world_normal, view);
    return TemporalSurface(valid, prev.world_position, prev.world_normal, prev.material.base_color / PI);
}

// GI spatial shading runs after both temporal passes have finished reading.
fn retain_surface(pixel: vec2u, depth: f32, gbuffer: vec4u) {
    textureStore(previous_surface, pixel, vec4u(bitcast<u32>(depth), gbuffer.r, gbuffer.a, 0u));
}

// The fourth word has no temporal consumers. The final opaque pass fills it,
// after GI has saved the current geometry. Primary refraction reads this
// immutable radiance while continuing to write the HDR target.
fn retain_opaque_radiance(pixel: vec2u, radiance: vec3f) {
    let surface = textureLoad(previous_surface, pixel);
    if all(radiance >= vec3f(0.0)) && all(radiance <= vec3f(MAX_RGB9E5_)) {
        textureStore(previous_surface, pixel, vec4u(surface.xyz, vec3_to_rgb9e5_(radiance)));
    }
}

fn reproject_opaque_radiance(hit: ResolvedRayHitFull, wo: vec3f) -> vec4f {
    if view.clip_from_view[3][3] != 0.0 { return vec4f(0.0); }
    let clip = view.clip_from_world * vec4f(hit.world_position, 1.0);
    if clip.w <= 0.0 { return vec4f(0.0); }
    let uv = clip.xy / clip.w * vec2f(0.5, -0.5) + 0.5;
    if any(uv < vec2f(0.0)) || any(uv >= vec2f(1.0)) { return vec4f(0.0); }
    let size = view.main_pass_viewport.zw;
    let pixel = vec2u(uv * size);
    let record = textureLoad(previous_surface, pixel);
    if record.w == 0u || record.x == 0u { return vec4f(0.0); }

    let packed = textureLoad(gbuffer, attachment_pixel(pixel), 0);
    let surface = gpixel_resolve(packed, bitcast<f32>(record.x), pixel, size, view.world_from_clip);
    let pixel_width = max(2.0 * clip.w / (size * abs(vec2f(view.clip_from_view[0][0], view.clip_from_view[1][1]))), vec2f(1e-7));
    let delta = surface.world_position - hit.world_position;
    if abs(dot(delta, hit.triangle_world_normal)) > 0.15 * length(pixel_width)
        || length(delta) > 2.0 * length(pixel_width)
        || dot(surface.world_normal, hit.world_normal) < 0.99
        || any(abs(surface.material.base_color - hit.material.base_color) > vec3f(0.025))
        || abs(surface.material.perceptual_roughness - hit.material.perceptual_roughness) > 0.01
        || abs(surface.material.metallic - hit.material.metallic) > 0.01
        || abs(surface.material.reflectance - hit.material.reflectance) > 0.01
        || abs(surface.material.diffuse_transmission - hit.material.diffuse_transmission) > 0.01
        || abs(surface.material.gaussian_weight - hit.material.gaussian_weight) > 0.01
        || surface.material.lommel != hit.material.lommel
        || any(hit.material.emissive != vec3f(0.0)) || any(surface.material.emissive != vec3f(0.0)) {
        return vec4f(0.0);
    }
    // Reusing outgoing radiance is directional. Require the angular separation
    // to be smaller than half the material's microfacet slope width.
    let raster_wo = normalize(view.world_position - surface.world_position);
    if 2.0 * (1.0 - dot(raster_wo, wo)) > 0.25 * hit.material.roughness * hit.material.roughness {
        return vec4f(0.0);
    }
    return vec4f(rgb9e5_to_vec3_(record.w), 1.0);
}

fn permute_pixel(pixel_id: vec2<u32>, frame_index: u32, view_size: vec2<f32>) -> vec2<u32> {
    let r = frame_index;
    let offset = vec2(r & 3u, (r >> 2u) & 3u);
    var shifted_pixel_id = pixel_id + offset;
    shifted_pixel_id ^= vec2(3u);
    shifted_pixel_id -= offset;
    return min(shifted_pixel_id, vec2<u32>(view_size - 1.0));
}
