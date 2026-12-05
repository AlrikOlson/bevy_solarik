import bevy_solarik::realtime::history_confidence::{HISTORY_CONFIDENCE, history_confidence};
import bevy_solarik::realtime::mirror_motion::{MIRROR_DEPTH, MIRROR_READY, MIRROR_PRIOR_DEPTH};
import bevy_solarik::realtime::opaque_sampling::{RESOLVED_MIRROR, NO_SCATTERING_SAMPLE, SPATIAL_MIRROR, shaded_offset};
import bevy_solarik::realtime::camera_visibility::{hides_raster, HAS_CAMERA_HITS};
import bevy_pbr::deferred::types::unpack_24bit_normal;
import bevy_pbr::render::rgb9e5::rgb9e5_to_vec3_;
import bevy_pbr::prepass::bindings::PreviousViewUniforms;
import bevy_render::utils::octahedral_decode;
import bevy_render::view::View;
import bevy_solarik::realtime::gbuffer_utils::{reconstruct_world_position, camera_outgoing, mirror_pixel};

@group(0) @binding(0) var hdr: texture_storage_2d<rgba16float, read_write>;
@group(0) @binding(1) var surfaces: texture_2d<u32>;
@group(0) @binding(2) var depths: texture_depth_2d;
@group(0) @binding(3) var motion: texture_2d<f32>;
@group(0) @binding(4) var previous_signal: texture_2d<f32>;
@group(0) @binding(5) var previous_guides: texture_2d<u32>;
@group(0) @binding(6) var signal: texture_storage_2d<rgba16float, read_write>;
@group(0) @binding(7) var guides: texture_storage_2d<rgba32uint, read_write>;
@group(0) @binding(8) var<uniform> view: View;
@group(0) @binding(9) var<uniform> previous: PreviousViewUniforms;
@group(0) @binding(10) var camera_hits: texture_2d<u32>;
@group(0) @binding(11) var samples: texture_2d<u32>;
@group(0) @binding(12) var<uniform> sky_revisions: vec2u;
// History confidence per 3 x 3 pixel block; valid when flags hold HISTORY_CONFIDENCE.
@group(0) @binding(13) var light_confidence: texture_2d<f32>;
struct FilterConstants { flags: u32, render_frame: u32 }
var<immediate> settings: FilterConstants;

fn donor(pixel: vec2u) -> u32 {
    if (settings.flags & 0x20000000u) == 0u { return 0u; }
    return textureLoad(samples, pixel, 0).x;
}

// Width in pixels of the cells that share one lighting sample; 1 when every
// pixel traces its own rays.
fn cell_width() -> u32 { return max(1u, (settings.flags >> 16u) & 7u); }

// Address (1 + x + y * width) of the pixel in `pixel`'s cell that traces its
// own lighting rays this frame, or 0 when cells are one pixel wide.
fn cell_sample(pixel: vec2u) -> u32 {
    let width = cell_width();
    if width < 2u { return 0u; }
    let size = textureDimensions(signal);
    let shaded = min(pixel / width * width + shaded_offset(settings.render_frame, width), size - 1u);
    return 1u + shaded.x + shaded.y * size.x;
}

fn source_pixel(address: u32, width: u32) -> vec2u {
    let i = address - 1u;
    return vec2u(i % width, i / width);
}

fn hidden(pixel: vec2u) -> bool {
    if (settings.flags & HAS_CAMERA_HITS) == 0u { return false; }
    return hides_raster(textureLoad(camera_hits, pixel, 0));
}

fn normal_of(packed: u32) -> vec3f { return octahedral_decode(unpack_24bit_normal(packed)); }
fn material_key(s: vec4u) -> u32 {
    return ((s.r ^ (s.b * 0x9e3779b9u)) * 0x85ebca6bu) ^ (s.a >> 24u);
}
fn log_luma(color: vec3f) -> f32 {
    return log2(1.0 + max(0.0, dot(color, vec3f(0.2126, 0.7152, 0.0722))));
}

struct SurfaceDerivative {
    position: vec3f,
    normal: vec3f,
}

fn local_derivative(pixel: vec2u, axis: vec2i, size: vec2u, material: vec4u,
    position: vec3f, normal: vec3f, span: f32) -> SurfaceDerivative {
    var best: SurfaceDerivative;
    var nearest = 16.0 * span;
    for (var side = -1; side <= 1; side += 2) {
        let q = vec2i(pixel) + side * axis;
        if any(q < vec2i(0)) || any(q >= vec2i(size)) || hidden(vec2u(q)) { continue; }
        let p = vec2u(view.main_pass_viewport.xy) + vec2u(q);
        let other = textureLoad(surfaces, p, 0);
        let depth = textureLoad(depths, p, 0);
        if depth == 0.0 || other.r != material.r || other.b != material.b
            || (other.a >> 24u) != (material.a >> 24u) { continue; }
        let delta = reconstruct_world_position(vec2u(q), depth, vec2f(size), view.world_from_clip) - position;
        let length_delta = length(delta);
        if length_delta < nearest {
            nearest = length_delta;
            best = SurfaceDerivative(f32(side) * delta, f32(side) * (normal_of(other.a) - normal));
        }
    }
    return best;
}

struct FilterFootprint {
    axis: vec2f,
    radii: vec2f,
    plane_normal: vec3f,
}

fn filter_footprint(pixel: vec2u, size: vec2u, material: vec4u, position: vec3f, normal: vec3f,
    slope: f32, radius: f32, spacing: f32) -> FilterFootprint {
    var footprint = FilterFootprint(vec2f(1.0, 0.0), vec2f(radius), normal);
    if spacing <= 1.0 || slope > 0.125 { return footprint; }
    let span = 2.0 * abs((view.clip_from_world * vec4f(position,1.0)).w) / (abs(view.clip_from_view[1][1]) * f32(size.y));
    let dx = local_derivative(pixel, vec2i(1,0), size, material, position, normal, span);
    let dy = local_derivative(pixel, vec2i(0,1), size, material, position, normal, span);
    let plane = cross(dx.position, dy.position);
    if dot(plane, plane) > 1e-30 { footprint.plane_normal = normalize(plane); }
    // The eigenvectors of the normal derivatives bound angular variation
    // separately across and along a curved glossy surface.
    let a = dot(dx.normal, dx.normal);
    let b = dot(dx.normal, dy.normal);
    let c = dot(dy.normal, dy.normal);
    let largest = 0.5 * (a + c + sqrt((a-c)*(a-c) + 4.0*b*b));
    if largest <= 1e-12 { return footprint; }
    let smallest = max(0.0, (a*c - b*b) / largest);
    var axis = vec2f(b, largest - a);
    if dot(axis, axis) < 1e-18 { axis = vec2f(1.0, 0.0); }
    footprint.axis = normalize(axis);
    footprint.radii = clamp(vec2f(0.45 * slope) * inverseSqrt(max(vec2f(largest,smallest),vec2f(1e-12))),
        vec2f(1.0), vec2f(radius));
    return footprint;
}

// The visibility dispatch has finished writing the native mirror guides. This
// dispatch keeps those pixels immutable, including rays with no terminal surface.
fn filter_mirror(id: vec2u, surface: vec4u, raw: vec3f) {
    let g = textureLoad(guides, id);
    // Visibility can solve a deterministic sky or emitter, or carry a verified
    // prior sample. The visibility pass has already published that signal.
    if (g.w & MIRROR_READY) != 0u { return; }
    if (g.x & MIRROR_DEPTH) == 0u || !all(raw >= vec3f(0.0)) || !all(raw < vec3f(65000.0)) {
        textureStore(signal, id, vec4f(0.0));
        return;
    }
    let size = vec2i(textureDimensions(signal));
    let offset = vec2u(view.main_pass_viewport.xy);
    let depth = bitcast<f32>(g.x & ~MIRROR_DEPTH);
    var sum = raw;
    var weight = 1.0;
    var low = raw;
    var high = raw;
    for (var y = -2; y <= 2; y++) {
        for (var x = -2; x <= 2; x++) {
            let r2 = x*x + y*y;
            if r2 == 0 || r2 > 5 { continue; }
            let q = vec2i(id) + vec2i(x,y);
            if any(q < vec2i(0)) || any(q >= size) || hidden(vec2u(q)) { continue; }
            let qp = offset + vec2u(q);
            let neighbor = textureLoad(surfaces, qp, 0);
            if !mirror_pixel(neighbor) || neighbor.r != surface.r || neighbor.g != surface.g
                || neighbor.b != surface.b || textureLoad(depths, qp, 0) == 0.0 { continue; }
            let other = textureLoad(guides, q);
            if (other.x & MIRROR_DEPTH) == 0u || (other.w & MIRROR_READY) != 0u || other.y != g.y { continue; }
            let neighbor_depth = bitcast<f32>(other.x & ~MIRROR_DEPTH);
            if abs(depth - neighbor_depth) > 0.003 * depth { continue; }
            let rgb = textureLoad(hdr, qp).rgb / view.exposure;
            if !all(rgb >= vec3f(0.0)) || !all(rgb < vec3f(65000.0)) { continue; }
            let w = 1.0 / (1.0 + f32(r2) * 0.25);
            sum += w * rgb;
            weight += w;
            low = min(low, rgb);
            high = max(high, rgb);
        }
    }
    var color = sum / weight;
    var count = 1.0;
    let q = vec2i(round(vec2f(id) - vec2f(size) * unpack2x16float(g.z)));
    if (settings.flags & 3u) != 0u && sky_revisions.x == sky_revisions.y && all(q >= vec2i(0)) && all(q < size) {
        let old = textureLoad(previous_guides, q, 0);
        let expected = bitcast<f32>(g.w & MIRROR_PRIOR_DEPTH);
        let old_depth = bitcast<f32>(old.x & ~MIRROR_DEPTH);
        if (old.x & MIRROR_DEPTH) != 0u && old.y == g.y && abs(old_depth - expected) <= 0.0025 * expected {
            let saved = textureLoad(previous_signal, q, 0);
            if saved.a >= 1.0 {
                count += min(saved.a, 7.0);
                color = mix(color, clamp(saved.rgb, low, high), 1.0 - 1.0 / count);
            }
        }
    }
    textureStore(signal, id, vec4f(color, count));
}

// The surface point whose lighting history is looked up.
struct Receiver {
    position: vec3f,
    wo: vec3f,
    normal: vec3f,
    plane_normal: vec3f,
    key: u32,
    slope: f32,
    plane_tolerance: f32,
    // Largest accepted world-space distance to the previous sample.
    reach: f32,
}

struct Prior {
    signal: vec4f,
    moments: vec2f,
}

// The filtered lighting and luminance moments that pixel `q` stored in the
// previous frame, when that pixel traced the receiver's surface within
// `reach` of the receiver. All values are zero otherwise.
fn prior_at(q: vec2u, receiver: Receiver, size: vec2f) -> Prior {
    let guide = textureLoad(previous_guides, q, 0);
    let saved = textureLoad(previous_signal, q, 0);
    if guide.x == 0u || (guide.x & MIRROR_DEPTH) != 0u || guide.y != receiver.key || saved.a < 1.0 { return Prior(); }
    let point = reconstruct_world_position(q, bitcast<f32>(guide.x), size, previous.world_from_clip);
    let wo = camera_outgoing(point, previous.view_from_world, previous.clip_from_view);
    let angle = length(wo - receiver.wo) + 2.0 * length(normal_of(guide.z) - receiver.normal);
    if abs(dot(point - receiver.position, receiver.plane_normal)) > receiver.plane_tolerance
        || length(point - receiver.position) > receiver.reach || angle >= 0.5 * receiver.slope { return Prior(); }
    return Prior(saved, unpack2x16float(guide.w));
}

@compute @workgroup_size(8, 8)
fn reconstruct(@builtin(global_invocation_id) id: vec3u) {
    let size = vec2f(textureDimensions(signal));
    if any(id.xy >= vec2u(size)) { return; }
    let address = donor(id.xy);
    if address == RESOLVED_MIRROR { return; }
    if address == NO_SCATTERING_SAMPLE || (address != 0u && address < SPATIAL_MIRROR) {
        textureStore(signal, id.xy, vec4f(0.0));
        // A pixel that copies its lighting records the address of the pixel
        // it copied and the address of the pixel traced in its own cell.
        let old = select(vec4u(0u, address, 0xffffffffu, cell_sample(id.xy)), vec4u(0u), address == NO_SCATTERING_SAMPLE);
        textureStore(guides, id.xy, old);
        return;
    }
    let offset = vec2u(view.main_pass_viewport.xy);
    let pixel = offset + id.xy;
    let depth = textureLoad(depths, pixel, 0);
    let surface = textureLoad(surfaces, pixel, 0);
    let measured = textureLoad(hdr, pixel).rgb / view.exposure;
    if (settings.flags & 0x08000000u) != 0u && depth > 0.0 && !hidden(id.xy) && mirror_pixel(surface) {
        filter_mirror(id.xy, surface, measured);
        return;
    }
    let raw = max(measured - rgb9e5_to_vec3_(surface.g), vec3f(0.0));
    let roughness = unpack4x8unorm(surface.r).a;
    let slope = roughness * roughness;
    // A new history draws over a larger part of the projected rough lobe.
    // Established histories can recover the same energy with a smaller radius.
    // After a light or bounded geometry change, history is kept in proportion
    // to the measured confidence of this pixel. A pixel below 0.5 filters with
    // the radius of a new history.
    let lighting_kept = select(1.0, history_confidence(light_confidence, id.xy),
        (settings.flags & HISTORY_CONFIDENCE) != 0u);
    let established = (settings.flags & 1u) != 0u && sky_revisions.x == sky_revisions.y;
    let settled = established && lighting_kept >= 0.5;
    let spacing = f32(cell_width());
    let radius = min(spacing * select(28.0, 14.0, settled),
        select(0.18, 0.125, settled) * slope * abs(view.clip_from_view[1][1]) * size.y);
    // No primary surface guides exist for sky. Emission and sharp reflections
    // retain their measured native texture and silhouette.
    if depth == 0.0 || hidden(id.xy) || radius < 1.5 || slope <= 0.0225
        || !all(raw >= vec3f(0.0)) || !all(raw < vec3f(65000.0)) {
        textureStore(signal, id.xy, vec4f(0.0));
        textureStore(guides, id.xy, vec4u(0u));
        return;
    }

    let position = reconstruct_world_position(id.xy, depth, size, view.world_from_clip);
    let wo = camera_outgoing(position, view.view_from_world, view.clip_from_view);
    let normal = normal_of(surface.a);
    let plane_tolerance = max(1e-6, 0.001 * distance(view.world_position, position));
    let footprint = filter_footprint(id.xy, vec2u(size), surface, position, normal, slope, radius, spacing);
    let rotation = mat2x2f(footprint.axis, vec2f(-footprint.axis.y, footprint.axis.x));
    let key = material_key(surface);
    let luminance = log_luma(raw);
    var prior: Prior;
    if established {
        let q = vec2i(round(vec2f(id.xy) - size * textureLoad(motion, pixel, 0).xy));
        if all(q >= vec2i(0)) && all(q < vec2i(size)) {
            let pixel_span = max(1e-6, 2.0 * abs((view.clip_from_world * vec4f(position,1.0)).w)
                / (size.y * abs(view.clip_from_view[1][1])));
            let receiver = Receiver(position, wo, normal, footprint.plane_normal, key, slope, plane_tolerance,
                (2.0 + spacing) * pixel_span / max(abs(dot(wo,normal)),0.1));
            let guide = textureLoad(previous_guides, q, 0);
            if guide.x == 0u && guide.y != 0u && guide.z == 0xffffffffu {
                // This pixel copied its lighting in the previous frame. Its
                // history is read from the pixel that was traced in its own
                // cell, so a pixel at rest reads the same cell every frame.
                // The copied pixel lies one pixel to the same side in every
                // frame; reading it moved the history one pixel per frame
                // and a reflection 4 to 6 pixels. It is read only where the
                // cell's traced pixel fails the surface checks.
                if guide.w != 0u { prior = prior_at(source_pixel(guide.w, u32(size.x)), receiver, size); }
                if prior.signal.a == 0.0 { prior = prior_at(source_pixel(guide.y, u32(size.x)), receiver, size); }
            } else {
                prior = prior_at(vec2u(q), receiver, size);
            }
        }
    }
    let history = prior.signal;
    let old_moments = prior.moments;
    let old_variance = max(old_moments.y - old_moments.x * old_moments.x, 0.0);
    // Split the same 32 positions across two frames only for a converged, compatible receiver.
    // A new surface or a lighting change draws the entire footprint.
    let interleaved = spacing >= 3.0 && history.a >= 4.0
        && abs(luminance - old_moments.x) <= max(0.02, 3.0 * sqrt(old_variance));
    let first = select(0u, settings.render_frame & 1u, interleaved);
    let stride = select(1u, 2u, interleaved);
    var moments = vec2f(luminance, luminance * luminance);
    var sum = raw;
    var total = 1.0;
    let phase = 6.2831853 * fract(dot(vec2f(id.xy), vec2f(0.75487767, 0.56984029))) + f32(first) * 2.3999632;
    let turn = select(vec2f(-0.7373689, 0.6754903), vec2f(0.0874257, -0.9961710), interleaved);
    var direction = vec2f(cos(phase), sin(phase));
    for (var i = first; i < 32u; i += stride) {
        let r2 = (f32(i) + 0.5) / 32.0;
        let q = vec2i(id.xy) + vec2i(round(rotation * (footprint.radii * sqrt(r2) * direction)));
        direction = vec2f(direction.x * turn.x - direction.y * turn.y, dot(direction, turn.yx));
        if any(q < vec2i(0)) || any(q >= vec2i(size)) || all(q == vec2i(id.xy)) { continue; }
        if hidden(vec2u(q)) { continue; }
        let sample_pixel = offset + vec2u(q);
        let other = textureLoad(surfaces, sample_pixel, 0);
        if other.r != surface.r || other.b != surface.b || (other.a >> 24u) != (surface.a >> 24u) { continue; }
        let d = textureLoad(depths, sample_pixel, 0);
        if d == 0.0 { continue; }
        let point = reconstruct_world_position(vec2u(q), d, size, view.world_from_clip);
        if abs(dot(point - position, footprint.plane_normal)) > plane_tolerance { continue; }
        let angle = length(camera_outgoing(point, view.view_from_world, view.clip_from_view) - wo) + 2.0 * length(normal_of(other.a) - normal);
        let weight = (1.0 - 0.75 * r2) * saturate(1.0 - angle / slope);
        let sample_rgb = max(textureLoad(hdr, sample_pixel).rgb / view.exposure - rgb9e5_to_vec3_(other.g), vec3f(0.0));
        if !all(sample_rgb >= vec3f(0.0)) || !all(sample_rgb < vec3f(65000.0)) { continue; }
        let y = log_luma(sample_rgb);
        sum += weight * sample_rgb;
        moments += weight * vec2f(y, y*y);
        total += weight;
    }
    var color = sum / total;
    moments /= total;
    var count = 1.0;
    if history.a > 0.0 {
        let variance = max(moments.y - moments.x * moments.x, 0.0) + old_variance;
        let confidence = saturate(1.0 - abs(old_moments.x - moments.x) / max(0.02, 3.0 * sqrt(variance)));
        count += min(history.a, 15.0) * confidence * lighting_kept;
        color = mix(color, history.rgb, 1.0 - 1.0 / count);
        moments = mix(moments, old_moments, 1.0 - 1.0 / count);
    }
    textureStore(signal, id.xy, vec4f(color, count));
    textureStore(guides, id.xy, vec4u(bitcast<u32>(depth),key,surface.a,pack2x16float(moments)));
}

// A new dispatch publishes the finished signal after all raw neighbors have
// been read. Optical transport resolves its own directional lighting.
@compute @workgroup_size(8, 8)
fn publish(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= textureDimensions(signal)) { return; }
    let address = donor(id.xy);
    if address == NO_SCATTERING_SAMPLE { return; }
    var source = id.xy;
    if address != 0u && address < SPATIAL_MIRROR { source = source_pixel(address, textureDimensions(signal).x); }
    let value = textureLoad(signal,source);
    if value.a == 0.0 { return; }
    let pixel = vec2u(view.main_pass_viewport.xy) + id.xy;
    let measured = textureLoad(hdr,pixel);
    let surface = textureLoad(surfaces, pixel, 0);
    let emission = select(rgb9e5_to_vec3_(surface.g), vec3f(0.0), mirror_pixel(surface));
    textureStore(hdr,pixel,vec4f((value.rgb + emission) * view.exposure,measured.a));
}
