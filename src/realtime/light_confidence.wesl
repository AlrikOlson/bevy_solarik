// Filter the per-block gradients of `light_gradients` (restir_di.wesl) and
// convert them to a history confidence per 3 x 3 pixel block, as the RTXDI
// sample application does (FilterGradientsPass.hlsl, ConfidencePass.hlsl,
// NVIDIA 2020-2026), after Schied et al., "Gradient Estimation for Real-Time
// Adaptive Temporal Filtering", HPG 2018. Then sum the frame's change for the
// world cache.

import bevy_solarik::realtime::realtime_bindings::{
    attachment_pixel, constants, light_change, light_confidence_out, motion_vectors, view,
};
import bevy_solarik::realtime::history_confidence::BLOCK;
import bevy_solarik::realtime::light_change::{
    block_grid, confidence_word, load_gradient, partial_groups, partial_word, store_gradient, total_word,
};

// Bit 5 of `constants.reset` (light_change.rs): the previous frame measured a
// confidence, so this frame blends with it.
const PREVIOUS_CONFIDENCE = 0x20u;
// Bits 8 and 9 hold the filter pass index, 0 to 3. Pass i reads buffer i mod 2,
// writes the other buffer, and steps 2^i blocks; four passes leave the result
// in buffer 0.
const FILTERED_BUFFER = 0u;
// RTXDI defaults (LightingPasses.h). A block's exposed luminance gains
// 2^-12 so that black blocks keep their history.
const DARK_LUMINANCE = 0.000244140625;
// confidence = (1 - change / luminance)^8: a 10% change gives 0.43.
const SENSITIVITY = 8.0;
// Weight of this frame's confidence when it is higher than the previous
// frame's, 1 / (0.75 + 1). A lower confidence applies at once. After a
// confidence of 0 the next unchanged frames give 0.57, 0.82 and 0.92.
const RISE = 0.5714286;

@compute @workgroup_size(8, 8, 1)
fn filter_light_gradients(@builtin(global_invocation_id) id: vec3u) {
    let grid = block_grid();
    if any(id.xy >= grid) { return; }
    let pass_index = (constants.reset >> 8u) & 3u;
    let input = pass_index & 1u;
    let step = 1i << pass_index;
    var sum = vec2f(0.0);
    var total = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let q = vec2i(id.xy) + vec2i(x, y) * step;
            if any(q < vec2i(0)) || any(q >= vec2i(grid)) { continue; }
            // Weights 1, 0.5 and 0.25: a triangle kernel in each direction.
            let weight = select(0.5, 1.0, x == 0) * select(0.5, 1.0, y == 0);
            sum += weight * load_gradient(input, u32(q.x) + u32(q.y) * grid.x);
            total += weight;
        }
    }
    store_gradient(1u - input, id.x + id.y * grid.x, sum / total);
}

var<workgroup> partial: array<vec2f, 64>;

@compute @workgroup_size(8, 8, 1)
fn light_confidence(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) lane: u32,
    @builtin(workgroup_id) group: vec3u) {
    let grid = block_grid();
    var gradient = vec2f(0.0);
    if all(id.xy < grid) {
        let block = id.x + id.y * grid.x;
        // Change and luminance are filtered separately, so one changed pixel in
        // a bright neighbourhood lowers the confidence by little.
        gradient = load_gradient(FILTERED_BUFFER, block);
        var confidence = pow(saturate(1.0 - gradient.x / (gradient.y + DARK_LUMINANCE)), SENSITIVITY);
        let parity = constants.render_frame & 1u;
        if (constants.reset & PREVIOUS_CONFIDENCE) != 0u {
            let size = vec2u(view.main_pass_viewport.zw);
            let centre = min(id.xy * BLOCK + 1u, size - 1u);
            let motion = textureLoad(motion_vectors, attachment_pixel(centre), 0).xy;
            let source = round(vec2f(centre) - motion * view.main_pass_viewport.zw);
            if all(source >= vec2f(0.0)) && all(source < view.main_pass_viewport.zw) {
                let q = vec2u(source) / BLOCK;
                let previous = bitcast<f32>(light_change[confidence_word(1u - parity, q.x + q.y * grid.x)]);
                confidence = select(mix(previous, confidence, RISE), confidence, confidence <= previous);
            }
        }
        light_change[confidence_word(parity, block)] = bitcast<u32>(confidence);
        textureStore(light_confidence_out, id.xy, vec4f(confidence));
    }
    // Sum change and luminance over the workgroup's 64 blocks.
    partial[lane] = gradient;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if lane < stride { partial[lane] += partial[lane + stride]; }
        workgroupBarrier();
    }
    if lane == 0u {
        let word = partial_word(group.x + group.y * partial_groups().x);
        light_change[word] = bitcast<u32>(partial[0].x);
        light_change[word + 1u] = bitcast<u32>(partial[0].y);
    }
}

var<workgroup> sums: array<vec2f, 256>;

// One workgroup: the view's summed change and luminance, read by the world
// cache through `frame_light_change`.
@compute @workgroup_size(256, 1, 1)
fn light_change_total(@builtin(local_invocation_index) lane: u32) {
    let groups = partial_groups();
    let count = groups.x * groups.y;
    var sum = vec2f(0.0);
    for (var i = lane; i < count; i += 256u) {
        let word = partial_word(i);
        sum += vec2f(bitcast<f32>(light_change[word]), bitcast<f32>(light_change[word + 1u]));
    }
    sums[lane] = sum;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        if lane < stride { sums[lane] += sums[lane + stride]; }
        workgroupBarrier();
    }
    if lane == 0u {
        let word = total_word();
        light_change[word] = bitcast<u32>(sums[0].x);
        light_change[word + 1u] = bitcast<u32>(sums[0].y);
    }
}
