import bevy_solarik::realtime::camera_visibility::raster_hidden;
import bevy_solarik::realtime::gbuffer_utils::mirror_pixel;
import bevy_solarik::realtime::mirror_motion::{MIRROR_READY, MIRROR_DEPTH, MIRROR_SPATIAL_CANDIDATE};
import bevy_solarik::realtime::gbuffer_utils::{reconstruct_world_position, camera_outgoing, retain_sample_address, retain_surface};
import bevy_solarik::realtime::realtime_bindings::{constants, view, view_output, gbuffer, depth_buffer, attachment_pixel};
import bevy_pbr::deferred::types::unpack_24bit_normal;
import bevy_pbr::render::rgb9e5::rgb9e5_to_vec3_;
import bevy_render::utils::octahedral_decode;

@group(1) @binding(27) var shading_samples: texture_2d<u32>;
@group(1) @binding(28) var sampling_output: texture_storage_2d<rg32uint, write>;
@group(1) @binding(31) var reflected_surfaces: texture_2d<u32>;
@group(1) @binding(34) var mirror_primitives: texture_2d<f32>;
const SPATIAL_MIRROR: u32 = 0x80000000u;
const HAS_SHADING_MAP: u32 = 0x20000000u;
@group(1) @binding(36) var output_blocks: texture_storage_2d<rg32uint, write>;
@group(1) @binding(37) var shading_blocks: texture_2d<u32>;
@group(1) @binding(38) var<storage, read_write> dispatch_args: array<atomic<u32>, 4>;
const BLOCKS_PER_ROW: u32 = 65535u;
const RESOLVED_MIRROR: u32 = 0xfffffffeu;
const NO_SCATTERING_SAMPLE: u32 = 0xffffffffu;

fn sample_address(pixel: vec2u, flags: u32) -> u32 {
    if (flags & HAS_SHADING_MAP) == 0u { return 0u; }
    return textureLoad(shading_samples, pixel, 0).x;
}

// Each listed 8x8 block holds up to 64 native lighting receivers.
fn shading_pixel(id: vec2u, flags: u32) -> vec2u {
    if (flags & HAS_SHADING_MAP) == 0u { return id; }
    let size = vec2u(view.main_pass_viewport.zw);
    let dims = textureDimensions(shading_blocks);
    var block = id.x / 8u;
    if id.y >= 8u {
        let grid = textureLoad(shading_blocks, vec2u(0u, dims.y - 1u), 0).xy;
        block += (id.y / 8u) * grid.y;
        if block >= grid.x { return size; }
    }
    let base = textureLoad(shading_blocks, vec2u(block % dims.x, block / dims.x), 0).xy;
    let work = textureLoad(shading_samples, base + (id & vec2u(7u)), 0).y;
    if work == 0u { return size; }
    return address_pixel(work);
}

fn address_pixel(address: u32) -> vec2u {
    let index = address - 1u;
    let width = u32(view.main_pass_viewport.z);
    return vec2u(index % width, index / width);
}

fn spatial_source(pixel: vec2u, flags: u32) -> vec2u {
    let address = sample_address(pixel, flags);
    if address == 0u { return pixel; }
    if address >= SPATIAL_MIRROR { return vec2u(view.main_pass_viewport.zw); }
    return address_pixel(address);
}

// The G-buffer and first visibility hit are measured at every native pixel.
// Share only a broad, opaque scattering lobe on the same local surface.
fn compatible(pixel: vec2u, anchor: vec2u) -> bool {
    if all(pixel == anchor) || raster_hidden(anchor, constants.reset) { return false; }
    let p = attachment_pixel(pixel);
    let a = attachment_pixel(anchor);
    let surface = textureLoad(gbuffer, p, 0);
    let other = textureLoad(gbuffer, a, 0);
    let slope = pow(unpack4x8unorm(surface.r).a, 2.0);
    if slope <= 0.0225 || surface.r != other.r || surface.b != other.b
        || (surface.a >> 24u) != (other.a >> 24u) || (surface.a & 0x38000000u) != 0u { return false; }
    let depth = textureLoad(depth_buffer, p, 0);
    let other_depth = textureLoad(depth_buffer, a, 0);
    if depth == 0.0 || other_depth == 0.0 { return false; }
    let size = view.main_pass_viewport.zw;
    let position = reconstruct_world_position(pixel, depth, size, view.world_from_clip);
    let point = reconstruct_world_position(anchor, other_depth, size, view.world_from_clip);
    let normal = octahedral_decode(unpack_24bit_normal(surface.a));
    let other_normal = octahedral_decode(unpack_24bit_normal(other.a));
    let wo = camera_outgoing(position, view.view_from_world, view.clip_from_view);
    let other_wo = camera_outgoing(point, view.view_from_world, view.clip_from_view);
    if length(wo-other_wo) + 2.0*length(normal-other_normal) >= 0.5*slope { return false; }
    let span = 2.0 * abs((view.clip_from_world * vec4f(position,1.0)).w) / (size.y * abs(view.clip_from_view[1][1]));
    let delta = point - position;
    if view.clip_from_view[3].w != 0.0 {
        // A wide parallel view can span a large distance on the same plane.
        // Bound the world-space donor separation by the receiver depth and lobe width.
        let eye_depth = abs((view.view_from_world * vec4f(position, 1.0)).z);
        if length(delta) > (slope / 16.0) * eye_depth { return false; }
    }
    let incidence = max(0.1, abs(dot(normal, wo)));
    if length(delta) * incidence > 2.0 * (1.0 + distance(vec2f(pixel), vec2f(anchor))) * span { return false; }
    let tolerance = max(0.25 * span, 1e-6);
    if abs(dot(delta, normal)) <= tolerance { return true; }
    if slope >= 0.125 { return false; }
    // Shading normals bend across a smooth mesh. Raster depth is affine on
    // a triangle, so the opposite sample can establish its geometric plane.
    let opposite = 2 * vec2i(pixel) - vec2i(anchor);
    if any(opposite < vec2i(0)) || any(vec2u(opposite) >= vec2u(size))
        || raster_hidden(vec2u(opposite), constants.reset) { return false; }
    let q = attachment_pixel(vec2u(opposite));
    let preceding = textureLoad(gbuffer, q, 0);
    let preceding_depth = textureLoad(depth_buffer, q, 0);
    if preceding_depth == 0.0 || preceding.r != surface.r || preceding.b != surface.b
        || (preceding.a >> 24u) != (surface.a >> 24u) { return false; }
    let prediction = 2.0 * depth - preceding_depth;
    if prediction <= 0.0 { return false; }
    let plane_point = reconstruct_world_position(anchor, prediction, size, view.world_from_clip);
    return distance(point, plane_point) * incidence <= tolerance;
}

// Offset, inside each stride x stride pixel cell, of the pixel that traces
// its own lighting rays in frame `render_frame`. The offset visits every pixel
// of the cell once in stride * stride frames. The denoiser calls this with the
// same frame number to find the traced pixel of a cell.
fn shaded_offset(render_frame: u32, stride: u32) -> vec2u {
    return vec2u(render_frame, render_frame / stride) % stride;
}

fn coarse_source(pixel: vec2u, stride: u32, phase: vec2u, size: vec2u) -> u32 {
    let own = min(pixel / stride * stride + phase, size - 1u);
    if all(pixel == own) { return 0u; }
    let last_cell = (size - 1u) / stride;
    // The adjacent cell's traced pixel is nearer when this cell's is more than
    // half a cell away. At exactly half a cell, which occurs in cells of even
    // width, this cell's pixel is used: it lies to the left in some frames and
    // to the right in others. Always using the adjacent cell's pixel at half a
    // cell moved a reflection 0.9 pixels left and up in 2- and 4-pixel cells.
    let away = vec2i(pixel) - vec2i(pixel / stride * stride + phase);
    let step = select(vec2i(0), sign(away), 2 * abs(away) > vec2i(i32(stride)));
    let near_cell = vec2u(clamp(vec2i(pixel / stride) + step, vec2i(0), vec2i(last_cell)));
    let nearest = min(near_cell * stride + phase, size - 1u);
    if compatible(pixel, nearest) { return 1u + nearest.x + nearest.y * size.x; }
    if any(nearest != own) && compatible(pixel, own) { return 1u + own.x + own.y * size.x; }
    // A curved highlight can stay inside the lobe along just one screen axis.
    let toward = select(vec2i(-1), vec2i(1), pixel >= nearest);
    for (var axis = 0u; axis < 2u; axis++) {
        let cell = vec2i(near_cell) + select(vec2i(toward.x, 0), vec2i(0, toward.y), axis == 1u);
        if any(cell < vec2i(0)) || any(vec2u(cell) > last_cell) { continue; }
        let anchor = min(vec2u(cell) * stride + phase, size - 1u);
        if any(anchor != own) && compatible(pixel, anchor) { return 1u + anchor.x + anchor.y * size.x; }
    }
    return 0u;
}

// Native rays establish both silhouettes and terminal identities. Share only this
// frame's stochastic shading, with a rotated donor that always traces its own ray.
fn mirror_sample(pixel: vec2u, size: vec2u, material: vec4u) -> u32 {
    let g = textureLoad(reflected_surfaces, pixel, 0);
    if (g.w & MIRROR_READY) != 0u { return RESOLVED_MIRROR; }
    if (g.w & MIRROR_SPATIAL_CANDIDATE) == 0u { return 0u; }
    let phase = vec2u(constants.render_frame, constants.render_frame >> 1u) & vec2u(1u);
    let anchor = (pixel & ~vec2u(1u)) + phase;
    if all(pixel == anchor) || any(anchor >= size) { return 0u; }
    if any(textureLoad(gbuffer, attachment_pixel(anchor), 0) != material) { return 0u; }
    let other = textureLoad(reflected_surfaces, anchor, 0);
    if (other.w & (MIRROR_READY | MIRROR_SPATIAL_CANDIDATE)) != MIRROR_SPATIAL_CANDIDATE || other.y != g.y { return 0u; }
    let depth = bitcast<f32>(g.x & ~MIRROR_DEPTH);
    if abs(bitcast<f32>(other.x & ~MIRROR_DEPTH) - depth) > 0.001 * depth { return 0u; }
    if any(textureLoad(mirror_primitives, pixel, 0).xyz != textureLoad(mirror_primitives, anchor, 0).xyz) { return 0u; }
    return SPATIAL_MIRROR | (1u + anchor.x + anchor.y * size.x);
}

fn classify(pixel: vec2u, size: vec2u, stride: u32, phase: vec2u) -> u32 {
    if any(pixel >= size) { return NO_SCATTERING_SAMPLE; }
    let p = attachment_pixel(pixel);
    let material = textureLoad(gbuffer, p, 0);
    // The G-buffer stores base colour in the low three bytes of R and
    // reflectance and metalness in the low two bytes of B.
    let absorbing = (material.r & 0xffffffu) == 0u && (material.b & 0xffffu) == 0u;
    if raster_hidden(pixel, constants.reset) || textureLoad(depth_buffer, p, 0) == 0.0 || absorbing {
        return NO_SCATTERING_SAMPLE;
    }
    if (constants.reset & 0x08000000u) != 0u && mirror_pixel(material) { return mirror_sample(pixel, size, material); }
    // A sharp lobe owns its native sample; none of the coarse anchors can serve it.
    if (material.r >> 24u) <= 38u { return 0u; }
    if view.clip_from_view[3].w != 0.0 {
        // Parallel rays share a pair along one axis. Rotate the axis and the paid
        // sample over four frames so either side of a moving shadow gets a native ray.
        let axis = select(vec2u(1, 0), vec2u(0, 1), (constants.render_frame & 1u) != 0u);
        let anchor = min((pixel & ~axis) + axis * ((constants.render_frame >> 1u) & 1u), size - 1u);
        if compatible(pixel, anchor) { return 1u + anchor.x + anchor.y * size.x; }
        return 0u;
    }
    var address = coarse_source(pixel, stride, phase, size);
    if address == 0u && stride >= 4u {
        let fine = stride / 2u;
        let middle = min((pixel / fine) * fine + phase % fine, size - 1u);
        // Only a fine anchor that pays for its own rays may serve a neighbor.
        // Both receivers must agree directly at the smaller angular spacing.
        if any(pixel != middle) && compatible(pixel, middle) && coarse_source(middle, stride, phase, size) == 0u {
            address = 1u + middle.x + middle.y * size.x;
        }
    }
    return address;
}

// Compact the native receivers once for all five lighting dispatches. Pack
// each 8x8 workgroup contiguously within a padded 16x16 camera tile.
var<workgroup> count: atomic<u32>;
var<workgroup> receivers: array<u32,256>;
@compute @workgroup_size(16, 16)
fn classify_samples(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_id) local: vec3u,
    @builtin(local_invocation_index) lane: u32) {
    if lane == 0u { atomicStore(&count, 0u); }
    workgroupBarrier();
    let size = vec2u(view.main_pass_viewport.zw);
    let stride = max(1u, constants.reset & 7u);
    let phase = shaded_offset(constants.render_frame, stride);
    let address = classify(id.xy, size, stride, phase);
    if address == 0u {
        receivers[atomicAdd(&count, 1u)] = 1u + id.x + id.y * size.x;
    }
    workgroupBarrier();
    if lane == 0u {
        let n = (atomicLoad(&count) + 63u) / 64u;
        if n != 0u {
            let start = atomicAdd(&dispatch_args[3], n);
            let width = textureDimensions(output_blocks).x;
            for (var b = 0u; b < n; b++) {
                let base = id.xy + 8u * vec2u(b & 1u, b >> 1u);
                let index = start + b;
                textureStore(output_blocks, vec2u(index % width, index / width), vec4u(base, 0u, 0u));
            }
        }
    }
    let order = (local.x & 7u) + 8u*(local.y & 7u) + 64u*((local.x >> 3u) + 2u*(local.y >> 3u));
    var work = 0u;
    if order < atomicLoad(&count) { work = receivers[order]; }
    textureStore(sampling_output, id.xy, vec4u(address, work, 0u, 0u));
}

// The dispatch arguments and the last partially filled row are published after every tile finishes.
@compute @workgroup_size(1)
fn finish_dispatch() {
    let count = atomicLoad(&dispatch_args[3]);
    let rows = (count + BLOCKS_PER_ROW - 1u) / BLOCKS_PER_ROW;
    let columns = (count + max(rows, 1u) - 1u) / max(rows, 1u);
    atomicStore(&dispatch_args[0], columns);
    atomicStore(&dispatch_args[1], rows);
    atomicStore(&dispatch_args[2], 1u);
    let last_row = textureDimensions(output_blocks).y - 1u;
    textureStore(output_blocks, vec2u(0u, last_row), vec4u(count, columns, 0u, 0u));
}

@compute @workgroup_size(8, 8)
fn publish_samples(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= vec2u(view.main_pass_viewport.zw)) { return; }
    let address = sample_address(id.xy, constants.reset);
    if address == 0u { return; }
    if address == RESOLVED_MIRROR {
        retain_surface(id.xy, 0.0, vec4u(0u));
        return;
    }
    if address == NO_SCATTERING_SAMPLE {
        retain_surface(id.xy, 0.0, vec4u(0u));
        let p = attachment_pixel(id.xy);
        if textureLoad(depth_buffer, p, 0) > 0.0 {
            let emitted = rgb9e5_to_vec3_(textureLoad(gbuffer, p, 0).g) * view.exposure;
            let value = select(emitted, vec3f(0.0), raster_hidden(id.xy, constants.reset));
            textureStore(view_output, p, vec4f(value, 1.0));
        }
        return;
    }
    if (address & SPATIAL_MIRROR) != 0u {
        retain_surface(id.xy, 0.0, vec4u(0u));
        let source = address_pixel(address & ~SPATIAL_MIRROR);
        textureStore(view_output, attachment_pixel(id.xy), textureLoad(view_output, attachment_pixel(source)));
        return;
    }
    retain_sample_address(id.xy, address);
    // Every donor shaded itself. Only other pixels are written in this dispatch.
    let receiver = attachment_pixel(id.xy);
    let donor = attachment_pixel(address_pixel(address));
    var light = textureLoad(view_output, donor);
    let emission = textureLoad(gbuffer, receiver, 0).g;
    let donor_emission = textureLoad(gbuffer, donor, 0).g;
    if emission != donor_emission {
        let scattering = max(light.rgb - view.exposure * rgb9e5_to_vec3_(donor_emission), vec3f(0.0));
        light = vec4f(scattering + view.exposure * rgb9e5_to_vec3_(emission), light.a);
    }
    textureStore(view_output, receiver, light);
}
