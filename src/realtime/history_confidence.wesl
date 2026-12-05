// History confidence per 3 x 3 pixel block, written by `light_confidence.wesl`
// and read by the indirect, denoising and subsurface passes. 1 means the
// measured direct lighting did not change since the previous frame; 0 means it
// changed completely. Each consumer binds the texture in its own group.

// Bit 4 of a consumer's `reset` constant or flags (light_change.rs): the
// confidence texture holds this frame's values and limits history.
const HISTORY_CONFIDENCE = 0x10u;
// Side of the square pixel block that shares one confidence value.
const BLOCK = 3u;

// Confidence at `pixel`, interpolated linearly between the centres of the four
// nearest blocks. Block b covers pixels 3b to 3b + 2; its centre is pixel 3b + 1.
fn history_confidence(confidence: texture_2d<f32>, pixel: vec2u) -> f32 {
    let last = vec2i(textureDimensions(confidence)) - 1;
    let position = (vec2f(pixel) - 1.0) / f32(BLOCK);
    let base = floor(position);
    let t = position - base;
    let b = vec2i(base);
    let c00 = textureLoad(confidence, clamp(b, vec2i(0), last), 0).r;
    let c10 = textureLoad(confidence, clamp(b + vec2i(1, 0), vec2i(0), last), 0).r;
    let c01 = textureLoad(confidence, clamp(b + vec2i(0, 1), vec2i(0), last), 0).r;
    let c11 = textureLoad(confidence, clamp(b + vec2i(1, 1), vec2i(0), last), 0).r;
    return mix(mix(c00, c10, t.x), mix(c01, c11, t.x), t.y);
}
