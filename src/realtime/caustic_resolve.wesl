import bevy_solarik::realtime::caustics::{focused_sunlight, has_focused_sunlight, kernel_radius};
import bevy_solarik::realtime::gbuffer_utils::{gpixel_resolve, camera_outgoing, ResolvedGPixel};
import bevy_solarik::realtime::camera_visibility::raster_hidden;
import bevy_solarik::realtime::realtime_bindings::{gbuffer, depth_buffer, view, view_output, attachment_pixel, constants};

struct Anchor {
    position: vec3f,
    valid: u32,
    gbuffer_value: vec4u,
    radiance: vec3f,
}
var<workgroup> anchors: array<Anchor, 64>;

fn radiance_at(surface: ResolvedGPixel) -> vec3f {
    let wo = camera_outgoing(surface.world_position, view.view_from_world, view.clip_from_view);
    return focused_sunlight(surface.world_position, surface.world_normal, wo, surface.material);
}

fn anchor_at(pixel: vec2u, size: vec2f) -> Anchor {
    let texel = attachment_pixel(pixel);
    let depth = textureLoad(depth_buffer, texel, 0);
    if depth == 0.0 || raster_hidden(pixel, constants.reset) { return Anchor(); }
    let raw = textureLoad(gbuffer, texel, 0);
    let surface = gpixel_resolve(raw, depth, pixel, size, view.world_from_clip);
    return Anchor(surface.world_position, 1u, raw, radiance_at(surface));
}

fn compatible(anchor: Anchor, raw: vec4u, surface: ResolvedGPixel, radius: f32) -> bool {
    let delta = surface.world_position - anchor.position;
    return anchor.valid != 0u && all(anchor.gbuffer_value == raw)
        && dot(delta, delta) <= 0.16 * radius * radius
        && abs(dot(delta, surface.world_normal)) <= 0.015 * radius;
}

fn composite(pixel: vec2u, radiance: vec3f) {
    if any(radiance > vec3f(0.0)) {
        let texel = attachment_pixel(pixel);
        let previous = textureLoad(view_output, texel);
        textureStore(view_output, texel, vec4f(previous.rgb + radiance * view.exposure, previous.a));
    }
}

// An 8x8 anchor grid includes the right and bottom interpolation neighbors for
// a 14x14 output tile. Every output texel has one writer. Reconstruct only on
// the same local plane and well inside the smallest physical photon footprint.
@compute @workgroup_size(8, 8)
fn resolve_caustics(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {
    let size = vec2u(view.main_pass_viewport.zw);
    let first = 14u * group.xy + 2u * local.xy;
    let index = local.x + 8u * local.y;
    let illuminated = has_focused_sunlight();
    if illuminated { anchors[index] = anchor_at(min(first, size - vec2u(1u)), vec2f(size)); }
    workgroupBarrier();
    if !illuminated || any(local.xy >= vec2u(7u)) || any(first >= size) { return; }
    let a = anchors[index];
    composite(first, a.radiance);
    let radius = kernel_radius();
    for (var i = 1u; i <= 3u; i++) {
        let step = vec2u(i & 1u, i >> 1u);
        let pixel = first + step;
        if any(pixel >= size) || raster_hidden(pixel, constants.reset) { continue; }
        let texel = attachment_pixel(pixel);
        let depth = textureLoad(depth_buffer, texel, 0);
        if depth == 0.0 { continue; }
        let raw = textureLoad(gbuffer, texel, 0);
        let surface = gpixel_resolve(raw, depth, pixel, vec2f(size), view.world_from_clip);
        let b = anchors[index + step.x];
        let c = anchors[index + 8u * step.y];
        let d = anchors[index + step.x + 8u * step.y];
        if compatible(a, raw, surface, radius) && compatible(b, raw, surface, radius)
            && compatible(c, raw, surface, radius) && compatible(d, raw, surface, radius) {
            composite(pixel, 0.25 * (a.radiance + b.radiance + c.radiance + d.radiance));
        } else {
            composite(pixel, radiance_at(surface));
        }
    }
}
