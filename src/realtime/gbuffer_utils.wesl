import bevy_pbr::deferred::types::unpack_24bit_normal;
import bevy_pbr::render::rgb9e5::rgb9e5_to_vec3_;
import bevy_render::utils::octahedral_decode;
import bevy_render::view::View;
import bevy_solarik::realtime::realtime_bindings::{previous_surface, previous_view, view};
import bevy_render::view::depth_ndc_to_view_z;
import bevy_solarik::scene::raytracing_scene_bindings::{ResolvedMaterial, scene_has_subsurface};
import bevy_solarik::subsurface_gbuffer::subsurface_gpixel;



// The G-buffer flag of a surface whose diffuse lobe is the Lommel-Seeliger lobe.
const LOMMEL_SURFACE: u32 = 0x10000000u;

// The G-buffer stores perceptual roughness and metalness in eight-bit channels.
fn mirror_pixel(surface: vec4u) -> bool {
    return (surface.r >> 24u) <= 8u && ((surface.b >> 8u) & 255u) == 255u && (surface.a & LOMMEL_SURFACE) == 0u;
}

// A surface that reflects no light: its base colour, reflectance and metalness
// are all zero. The lighting passes estimate no light for it.
fn absorbing_pixel(surface: vec4u) -> bool {
    return (surface.r & 0xffffffu) == 0u && (surface.b & 0xffffu) == 0u;
}

// Whether the lighting passes estimate diffuse light for the surface
// (surface_light.wesl). A surface with a metalness of 1 has no diffuse lobe.
fn diffuse_pixel(surface: vec4u) -> bool {
    return !absorbing_pixel(surface)
        && (((surface.b >> 8u) & 255u) != 255u || (surface.a & LOMMEL_SURFACE) != 0u);
}

// Whether two surfaces have lobes of the same kinds and weights, so that the
// diffuse light and the specular light stored for one of them
// (surface_light.wesl) are estimates of the other's. The base colour and the
// metalness may differ: the stored light does not include them. The test
// requires equal lobe flags, an equal weight of the Gaussian or transmitted
// lobe, and reflectance bytes at most 8 apart, which changes the stored
// diffuse light by less than 2%. The Lommel lobe's stored light includes the
// base colour, so two Lommel surfaces also need equal base colours. The
// roughness is compared separately (`roughness_similarity`), because only the
// specular light depends on it.
fn same_lobes(a: vec4u, b: vec4u) -> bool {
    if ((a.a ^ b.a) >> 24u) != 0u || ((a.b ^ b.b) >> 24u) != 0u { return false; }
    if (a.a & LOMMEL_SURFACE) != 0u && ((a.r ^ b.r) & 0xffffffu) != 0u { return false; }
    return abs(i32(a.b & 255u) - i32(b.b & 255u)) <= 8;
}

// Weight in 0..1 of the specular light of a surface with perceptual roughness
// byte `other` at a surface with perceptual roughness byte `own`: 1 for equal
// roughness, falling linearly to 0 at a difference of 15% of `own`. NRD uses
// the same fraction for its roughness test.
fn roughness_similarity(own: u32, other: u32) -> f32 {
    return saturate(1.0 - abs(f32(own) - f32(other)) / max(0.15 * f32(own), 0.5));
}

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
    // The subsurface pass replaces the diffuse light of a marked pixel. Until
    // the ray scene publishes a subsurface material, the pixel stays diffuse.
    let subsurface = subsurface_gpixel(gpixel) && scene_has_subsurface();
    // The rasteriser wrote the emission of the face that this pixel shows, so
    // the material's double_sided setting is not needed here.
    let material = ResolvedMaterial(base_color, emissive, reflectance, perceptual_roughness, roughness, metallic, transmission, vec4(0.0), gaussian_weight, (gpixel.a & 0x10000000u) != 0u, subsurface, false);

    return ResolvedGPixel(world_position, world_normal, material);
}

fn reconstruct_world_position(pixel_id: vec2<u32>, depth: f32, view_size: vec2<f32>, world_from_clip: mat4x4<f32>) -> vec3<f32> {
    let uv = (vec2<f32>(pixel_id) + 0.5) / view_size;
    let xy_ndc = (uv - vec2(0.5)) * vec2(2.0, -2.0);
    let world_pos = world_from_clip * vec4(xy_ndc, depth, 1.0);
    return world_pos.xyz / world_pos.w;
}

// Approximate angular size of a central pixel in a perspective view. Parallel
// cameras use one shading sample per receiver and the world-space surface test.
fn pixel_angle(clip_from_view: mat4x4f, height: f32) -> f32 {
    if clip_from_view[3][3] != 0.0 { return 0.0; }
    return 2.0 / (abs(clip_from_view[1][1]) * height);
}

// Nominal 2.4 mrad sample spacing for broad scattering. Coverage stays native.
fn lighting_sample_count(angle: f32) -> u32 {
    let ratio = angle / 0.0024;
    return clamp(u32(ceil(ratio * ratio)), 1u, 8u);
}

// Direction from the shaded point toward its camera, including parallel projections.
fn camera_outgoing(point: vec3f, view_from_world: mat4x4f, clip_from_view: mat4x4f) -> vec3f {
    let view_ray = select(-(view_from_world * vec4f(point, 1.0)).xyz, vec3f(0.0, 0.0, 1.0),
        clip_from_view[3][3] != 0.0);
    let rotation = mat3x3f(view_from_world[0].xyz, view_from_world[1].xyz, view_from_world[2].xyz);
    return normalize(transpose(rotation) * view_ray);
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
    material: ResolvedMaterial,
}

fn matching_previous_surface(pixel: vec2u, depth: f32, position: vec3f, normal: vec3f) -> TemporalSurface {
    let saved = textureLoad(previous_surface, pixel);
    if saved.x == 0u { return TemporalSurface(); }
    let prev = gpixel_resolve(vec4u(saved.y, 0u, saved.w, saved.z), bitcast<f32>(saved.x),
        pixel, view.main_pass_viewport.zw, previous_view.world_from_clip);
    let valid = !pixel_dissimilar(depth, position, prev.world_position, normal, prev.world_normal, view);
    return TemporalSurface(valid, prev.world_position, prev.world_normal, prev.material);
}

// GI spatial shading runs after both temporal passes have finished reading.
fn retain_surface(pixel: vec2u, depth: f32, gbuffer: vec4u) {
    if depth == 0.0 { textureStore(previous_surface, pixel, vec4u(0u)); return; }
    textureStore(previous_surface, pixel, vec4u(bitcast<u32>(depth), gbuffer.r, gbuffer.a, gbuffer.b));
}


fn permute_pixel(pixel_id: vec2<u32>, frame_index: u32, view_size: vec2<f32>) -> vec2<u32> {
    let r = frame_index;
    let offset = vec2(r & 3u, (r >> 2u) & 3u);
    var shifted_pixel_id = pixel_id + offset;
    shifted_pixel_id ^= vec2(3u);
    shifted_pixel_id -= offset;
    return min(shifted_pixel_id, vec2<u32>(view_size - 1.0));
}

// A borrowed pixel has no reservoir of its own. Keep the actual previous
// sampling location so temporal resampling evaluates its original receiver.
fn retain_sample_address(pixel: vec2u, address: u32) {
    textureStore(previous_surface, pixel, vec4u(0u, address, 0xffffffffu, 0u));
}

fn previous_sample_pixel(pixel: vec2u) -> vec2u {
    let saved = textureLoad(previous_surface, pixel);
    if saved.x != 0u || saved.z != 0xffffffffu || saved.y == 0u { return pixel; }
    let width = u32(view.main_pass_viewport.z);
    let index = saved.y - 1u;
    return vec2u(index % width, index / width);
}
