// Apply Russian roulette after an ordinary scattering event. A surviving
// path carries the reciprocal of its actual survival probability.
fn apply_russian_roulette(throughput: ptr<function, vec3f>, bounces: u32, random_bits: u32) -> bool {
    let weight = *throughput;
    let peak = max(weight.r, max(weight.g, weight.b));
    // Preserve short bright paths. Beyond two bounces, even a lossless
    // enclosure needs a chance of ending the unbounded reference path.
    let ceiling = select(1.0, 0.95, bounces >= 3u);
    let probability = clamp(peak, 0.0, ceiling);

    // f32 represents every integer up to 2^24. Count the accepted draws on
    // that grid so even a sub-grid probability is reweighted consistently.
    const bins = 16777216.0;
    let accepted = ceil(probability * bins);
    if (random_bits >> 8u) >= u32(accepted) { return false; }
    *throughput = weight * (bins / accepted);
    return true;
}
