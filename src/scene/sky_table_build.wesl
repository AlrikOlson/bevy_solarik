import bevy_render::maths::PI;
import bevy_core_pipeline::tonemapping::tonemapping_luminance as luminance;
import bevy_solarik::scene::raytracing_scene_bindings::{sample_sky, sky_texels};
import bevy_solarik::scene::sky_table::{cube_direction, cube_solid_angle};

// The two passes that fill the sky's sampling table from the scene's sky
// image. `sky_table.wesl` describes the table's rows and reads them.
// `sky_table.rs` runs the passes when the sky changes.
@group(1) @binding(0) var table: texture_storage_2d<r32float, read_write>;

// Taps per cell edge: 2 for each texel of the sky image that a cell covers
// along an edge. The taps lie at the quarter points of each texel, and their
// mean is the exact mean of a bilinear lookup over the cell.
fn taps_per_cell(side: u32) -> u32 {
    return 2u * ((max(sky_texels(), 1u) + side - 1u) / side);
}

// One invocation sums one row of cells. A cell's mass is the sum over
// `taps` x `taps` points of the sky's luminance times the solid angle per
// unit of face area.
@compute @workgroup_size(64)
fn build_sky_table_rows(@builtin(global_invocation_id) id: vec3<u32>) {
    let side = textureDimensions(table).x;
    let row = id.x;
    if row >= 6u * side { return; }
    let face = row / side;
    let y = row % side;
    let taps = taps_per_cell(side);
    let tap_width = 2.0 / f32(side * taps);
    var sum = 0.0;
    var squares = 0.0;
    for (var x = 0u; x < side; x++) {
        var mass = 0.0;
        var solid_angle = 0.0;
        for (var j = 0u; j < taps; j++) {
            for (var i = 0u; i < taps; i++) {
                let uv = (vec2(f32(x * taps + i), f32(y * taps + j)) + 0.5) * tap_width - 1.0;
                let value = luminance(sample_sky(cube_direction(face, uv)));
                let tap_solid_angle = cube_solid_angle(uv);
                solid_angle += tap_solid_angle;
                // A value that is not finite or not positive adds nothing.
                if value > 0.0 && value < 3.0e38 { mass += value * tap_solid_angle; }
            }
        }
        sum += mass;
        squares += mass * mass / solid_angle;
        textureStore(table, vec2u(x, row), vec4f(sum, 0.0, 0.0, 0.0));
    }
    textureStore(table, vec2u(y, 6u * side + 6u + face), vec4f(squares, 0.0, 0.0, 0.0));
}

// One invocation sums the rows and computes the variance of the luminance.
@compute @workgroup_size(1)
fn build_sky_table_marginal() {
    let side = textureDimensions(table).x;
    let rows = 6u * side;
    var total = 0.0;
    var squares = 0.0;
    for (var row = 0u; row < rows; row++) {
        let at = vec2u(row % side, row / side);
        total += textureLoad(table, vec2u(side - 1u, row)).x;
        textureStore(table, at + vec2u(0u, rows), vec4f(total, 0.0, 0.0, 0.0));
        squares += textureLoad(table, at + vec2u(0u, rows + 6u)).x;
    }
    // With a tap area of a in face coordinates, the sky's luminance summed
    // over all directions is a x total and its square summed over all
    // directions is a x squares.
    let tap_width = 2.0 / f32(side * taps_per_cell(side));
    var variance = 0.0;
    if total > 0.0 {
        variance = max(4.0 * PI * squares / (tap_width * tap_width * total * total) - 1.0, 0.0);
    }
    textureStore(table, vec2u(0u, rows + 12u), vec4f(variance, 0.0, 0.0, 0.0));
}
