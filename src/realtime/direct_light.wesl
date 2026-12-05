// Light of analytic lights (analytic_direct.wesl), resolved after the opaque
// denoiser. `sample_direct_light` (restir_di.wesl) stores at every camera pixel
// the unshadowed light U of all analytic lights evaluated at their centres, and
// per colour channel the ratio r of this frame's shaded sample to U. For a
// light that is small against the surface's BRDF lobe, r is the transmission
// of the pixel's shadow ray. `resolve_direct_light`:
// 1. takes the widest penumbra near the pixel: the penumbra widths that blocked
//    rays stored in the 3 x 3 pixels around it, and the width that the history
//    remembers, which shrinks to PENUMBRA_DECAY of its value each frame;
// 2. averages r over a disc of PENUMBRA_FILTER_FRACTION times that width, at
//    most MAX_FILTER_PIXELS. A light without size, such as a sun with a zero
//    disk, casts no penumbra, and its shadow edge keeps one-pixel resolution;
// 3. blends that average with the reprojected history of earlier frames.
//    Where every sample near the pixel is exact (no penumbra of 1 pixel or
//    more, and no light whose sampled direction changes its unshadowed light
//    by more than 1%), the history is first clamped to the range of r over the
//    3 x 3 pixels, so a moving hard shadow edge leaves no trail. Elsewhere one
//    ray per pixel and light gives r = 0 or 1 in a penumbra, the range of a few
//    such samples often excludes the mean, and a clamp would pull the history
//    towards full shadow or full light; scene history events and the measured
//    confidence shorten the history there instead;
// 4. adds U times the result to the HDR target.
// The opaque denoiser, which averages over 14 to 28 pixels per lighting cell,
// never sees this light, so it does not widen shadow edges.
import bevy_pbr::deferred::types::unpack_24bit_normal;
import bevy_pbr::render::rgb9e5::rgb9e5_to_vec3_;
import bevy_pbr::render::utils::rand_f;
import bevy_render::utils::octahedral_decode;
import bevy_solarik::realtime::gbuffer_utils::{camera_outgoing, reconstruct_world_position};
import bevy_solarik::realtime::history_confidence::{HISTORY_CONFIDENCE, history_confidence};
import bevy_solarik::realtime::realtime_bindings::{view, previous_view, view_output, gbuffer, depth_buffer,
    motion_vectors, attachment_pixel, constants, light_confidence, direct_light_samples,
    previous_direct_light_history, direct_light_history};

// Bits of `constants.reset` for this pass (direct_light.rs).
const DIRECT_LIGHT_HISTORY = 0x1000u;
const DIRECT_LIGHT_CHANGED = 0x2000u;

// Filter radius as a fraction of the penumbra width. A uniform disk light's
// penumbra rises from 10% to 90% over 0.687 of its width; a disc of 0.2 of
// the width, weighted 1 - 0.75 r^2, widens that rise by 3.7%.
const PENUMBRA_FILTER_FRACTION = 0.2;
const MAX_FILTER_PIXELS = 12.0;
const FILTER_TAPS = 12u;
// Remembered penumbra width kept per frame. It keeps the filter radius at
// pixels near the lit side of a penumbra, whose rays are rarely blocked.
const PENUMBRA_DECAY = 0.9;
const MAX_HISTORY_FRAMES = 16.0;
// History frames kept in a frame with a scene history event.
const CHANGED_HISTORY_FRAMES = 4.0;
const MIN_NORMAL_COSINE = 0.9;

fn packed_normal(word: u32) -> vec3f {
    return octahedral_decode(unpack_24bit_normal(word));
}

fn stored_ratio(word: vec4u) -> vec3f {
    return vec3f(unpack2x16float(word.y), unpack2x16float(word.z).x);
}

// A neighbour's stored sample when it lies on the plane of this pixel.
struct Neighbour {
    valid: bool,
    ratio: vec3f,
}

fn neighbour(q: vec2i, position: vec3f, normal: vec3f, plane_tolerance: f32) -> Neighbour {
    let size = vec2i(view.main_pass_viewport.zw);
    if any(q < vec2i(0)) || any(q >= size) { return Neighbour(); }
    let word = textureLoad(direct_light_samples, vec2u(q));
    if word.x == 0u { return Neighbour(); }
    let depth = textureLoad(depth_buffer, attachment_pixel(vec2u(q)), 0);
    let point = reconstruct_world_position(vec2u(q), depth, view.main_pass_viewport.zw, view.world_from_clip);
    if abs(dot(point - position, normal)) > plane_tolerance
        || dot(packed_normal(textureLoad(gbuffer, attachment_pixel(vec2u(q)), 0).a), normal) < MIN_NORMAL_COSINE {
        return Neighbour();
    }
    return Neighbour(true, stored_ratio(word));
}

@compute @workgroup_size(8, 8, 1)
fn resolve_direct_light(@builtin(global_invocation_id) id: vec3u) {
    let pixel = id.xy;
    let size = view.main_pass_viewport.zw;
    if any(pixel >= vec2u(size)) { return; }
    let centre = textureLoad(direct_light_samples, pixel);
    let unshadowed = rgb9e5_to_vec3_(centre.x);
    if all(unshadowed == vec3f(0.0)) {
        // Clears this pixel's history, so that a later frame never reprojects an older one.
        textureStore(direct_light_history, pixel, vec4u(0u));
        return;
    }
    let depth = textureLoad(depth_buffer, attachment_pixel(pixel), 0);
    let normal_word = textureLoad(gbuffer, attachment_pixel(pixel), 0).a;
    let normal = packed_normal(normal_word);
    let position = reconstruct_world_position(pixel, depth, size, view.world_from_clip);
    let wo = camera_outgoing(position, view.view_from_world, view.clip_from_view);
    let pixel_span = max(1e-9, 2.0 * abs((view.clip_from_world * vec4f(position, 1.0)).w)
        / (abs(view.clip_from_view[1][1]) * size.y));
    let plane_tolerance = max(0.001 * distance(view.world_position, position), pixel_span);
    // A length on the surface covers at least this many pixels per metre on screen.
    let pixels_per_metre = max(abs(dot(normal, wo)), 0.1) / pixel_span;

    // Step 1 with the 3 x 3 range of step 3. These neighbours skip the plane
    // test: one on another surface can only widen the range and the filter
    // radius, and the filter taps test the plane themselves.
    var ratio = stored_ratio(centre);
    var low = ratio;
    var high = ratio;
    var penumbra = unpack2x16float(centre.z).y;
    var direction_noise = (centre.w & 1u) != 0u;
    for (var i = 0u; i < 9u; i++) {
        let q = vec2i(pixel) + vec2i(i32(i % 3u) - 1, i32(i / 3u) - 1);
        if i == 4u || any(q < vec2i(0)) || any(q >= vec2i(size)) { continue; }
        let word = textureLoad(direct_light_samples, vec2u(q));
        if word.x == 0u { continue; }
        let other = stored_ratio(word);
        low = min(low, other);
        high = max(high, other);
        penumbra = max(penumbra, unpack2x16float(word.z).y);
        direction_noise = direction_noise || (word.w & 1u) != 0u;
    }
    var penumbra_pixels = penumbra * pixels_per_metre;

    var history = vec4f(0.0);
    if (constants.reset & DIRECT_LIGHT_HISTORY) != 0u {
        let motion = textureLoad(motion_vectors, attachment_pixel(pixel), 0).xy;
        let q = vec2i(round(vec2f(pixel) - size * motion));
        if all(q >= vec2i(0)) && all(q < vec2i(size)) {
            let saved = textureLoad(previous_direct_light_history, vec2u(q), 0);
            let ratio_count = vec4f(unpack2x16float(saved.x), unpack2x16float(saved.y));
            if ratio_count.w >= 1.0 && saved.z != 0u {
                let old_point = reconstruct_world_position(vec2u(q), bitcast<f32>(saved.z), size,
                    previous_view.world_from_clip);
                let lateral = 3.0 * pixel_span / max(abs(dot(wo, normal)), 0.1);
                if abs(dot(old_point - position, normal)) <= plane_tolerance
                    && length(old_point - position) <= lateral
                    && dot(packed_normal(saved.w), normal) >= MIN_NORMAL_COSINE {
                    history = ratio_count;
                    penumbra_pixels = max(penumbra_pixels, PENUMBRA_DECAY * f32(saved.w >> 24u));
                }
            }
        }
    }

    // Step 2.
    let radius = min(PENUMBRA_FILTER_FRACTION * penumbra_pixels, MAX_FILTER_PIXELS);
    if radius >= 1.0 {
        var sum = ratio;
        var total = 1.0;
        var rng = (pixel.x + pixel.y * u32(size.x)) * 0x9e3779b9u + constants.frame_index;
        let phase = 6.2831853 * rand_f(&rng);
        for (var i = 0u; i < FILTER_TAPS; i++) {
            let r2 = (f32(i) + 0.5) / f32(FILTER_TAPS);
            let angle = phase + f32(i) * 2.3999632;
            let q = vec2i(round(vec2f(pixel) + radius * sqrt(r2) * vec2f(cos(angle), sin(angle))));
            if all(q == vec2i(pixel)) { continue; }
            let other = neighbour(q, position, normal, plane_tolerance);
            if !other.valid { continue; }
            let weight = 1.0 - 0.75 * r2;
            sum += weight * other.ratio;
            total += weight;
        }
        ratio = sum / total;
    }

    // Step 3.
    var longest = select(MAX_HISTORY_FRAMES, CHANGED_HISTORY_FRAMES, (constants.reset & DIRECT_LIGHT_CHANGED) != 0u);
    // In the frames around a light or bounded geometry change the history
    // length also scales with the measured confidence of this pixel.
    if (constants.reset & HISTORY_CONFIDENCE) != 0u {
        longest = 1.0 + (longest - 1.0) * history_confidence(light_confidence, pixel);
    }
    let count = 1.0 + min(history.w, longest - 1.0);
    var kept = history.rgb;
    if penumbra_pixels < 1.0 && !direction_noise { kept = clamp(kept, low, high); }
    ratio = mix(ratio, kept, 1.0 - 1.0 / count);
    let remembered = u32(min(ceil(penumbra_pixels), 255.0));
    textureStore(direct_light_history, pixel, vec4u(pack2x16float(ratio.rg), pack2x16float(vec2f(ratio.b, count)),
        bitcast<u32>(depth), (normal_word & 0xffffffu) | (remembered << 24u)));

    // Step 4.
    let output_pixel = attachment_pixel(pixel);
    let previous = textureLoad(view_output, output_pixel);
    textureStore(view_output, output_pixel, vec4f(previous.rgb + unshadowed * ratio, previous.a));
}
