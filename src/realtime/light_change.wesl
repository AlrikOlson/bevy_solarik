// Storage of the lighting change measurement (light_change.rs). The per-view
// buffer `light_change` holds 32-bit words in this order:
//
// - One word per pixel: the exposed luminance of the direct light that
//   `spatial_and_shade` computed for the pixel, as a half float in the low 16
//   bits, and the low 16 bits of that render frame in the high 16 bits.
// - Four words per 3 x 3 pixel block: two filter buffers, each holding the
//   absolute luminance change and the larger luminance of the block's gradient.
// - Two words per block: the confidence of even and of odd render frames.
// - Two words per workgroup of 8 x 8 blocks: the summed change and luminance of
//   its blocks.
// - Two words: the summed change and luminance of the whole view.

import bevy_solarik::realtime::realtime_bindings::{constants, light_change, view};
import bevy_solarik::realtime::history_confidence::{BLOCK, HISTORY_CONFIDENCE};

// Step of the seed between consecutive render frames: node.rs computes the
// seed as render_frame * FRAME_SEED_STEP + view seed.
const FRAME_SEED_STEP = 5782582u;

fn block_grid() -> vec2u {
    return (vec2u(view.main_pass_viewport.zw) + BLOCK - 1u) / BLOCK;
}

fn pixel_count() -> u32 {
    let size = vec2u(view.main_pass_viewport.zw);
    return size.x * size.y;
}

fn block_count() -> u32 {
    let grid = block_grid();
    return grid.x * grid.y;
}

// `value` rounded to half precision, as the per-pixel words store it.
fn half_precision(value: f32) -> f32 {
    return unpack2x16float(pack2x16float(vec2f(value, 0.0))).x;
}

fn direct_luminance_word(pixel: vec2u) -> u32 {
    return pixel.x + pixel.y * u32(view.main_pass_viewport.z);
}

fn store_direct_luminance(pixel: vec2u, luminance: f32) {
    light_change[direct_luminance_word(pixel)] =
        (pack2x16float(vec2f(luminance, 0.0)) & 0xffffu) | (constants.render_frame << 16u);
}

// The luminance stored for `pixel` by the previous render frame, or -1 when
// that frame did not shade the pixel.
fn previous_direct_luminance(pixel: vec2u) -> f32 {
    let word = light_change[direct_luminance_word(pixel)];
    if (word >> 16u) != ((constants.render_frame - 1u) & 0xffffu) { return -1.0; }
    return unpack2x16float(word & 0xffffu).x;
}

fn gradient_word(buffer: u32, block: u32) -> u32 {
    return pixel_count() + 2u * (buffer * block_count() + block);
}

// (absolute luminance change, larger luminance) of one block.
fn store_gradient(buffer: u32, block: u32, gradient: vec2f) {
    let word = gradient_word(buffer, block);
    light_change[word] = bitcast<u32>(gradient.x);
    light_change[word + 1u] = bitcast<u32>(gradient.y);
}

fn load_gradient(buffer: u32, block: u32) -> vec2f {
    let word = gradient_word(buffer, block);
    return vec2f(bitcast<f32>(light_change[word]), bitcast<f32>(light_change[word + 1u]));
}

fn confidence_word(parity: u32, block: u32) -> u32 {
    return pixel_count() + 4u * block_count() + parity * block_count() + block;
}

fn partial_groups() -> vec2u {
    return (block_grid() + 7u) / 8u;
}

fn partial_word(group: u32) -> u32 {
    return pixel_count() + 6u * block_count() + 2u * group;
}

fn total_word() -> u32 {
    let groups = partial_groups();
    return partial_word(groups.x * groups.y);
}

// This frame's luminance change of the measured direct light divided by its
// luminance, summed over the view: 0 when nothing changed, 1 when all of the
// light changed, for example when the only light switched off or on.
fn frame_light_change() -> f32 {
    let word = total_word();
    let change = bitcast<f32>(light_change[word]);
    let luminance = bitcast<f32>(light_change[word + 1u]);
    return saturate(change / max(luminance, 1e-6));
}

// When at least this fraction of the view's direct light changed in one frame,
// for example when the only light switched off, the world cache discards the
// light of every cell and keeps the cells' points and normals. Updated cells
// would otherwise gather the old light from cells not updated this frame: in
// the sun-fence replay 3% of the lit floor luminance stayed 15 frames after the
// sun switched off.
const CACHE_RELIGHT_CHANGE = 0.5;

fn light_change_relights_cache() -> bool {
    return (constants.reset & HISTORY_CONFIDENCE) != 0u && frame_light_change() >= CACHE_RELIGHT_CHANGE;
}
