import bevy_pbr::render::utils::rand_f;
import bevy_core_pipeline::tonemapping::tonemapping_luminance as luminance;
import bevy_solarik::scene::raytracing_scene_bindings::sample_sky;

// A sampling table for the sky image. A renderer uses it to draw directions
// with a probability density that follows the sky's brightness. The share of
// the drawn directions that point at a region then equals the region's share
// of the sky's light, also for a region as small as the sun.
//
// The table divides each face of the cube image into `side` x `side` cells:
// one cell per texel, and fewer for an image of more than 1,024 texels per
// face edge. A cell's mass is the mean luminance that `sample_sky` returns
// inside the cell times the cell's solid angle. `sample_sky_table` draws a
// cell with a probability proportional to its mass and a direction that is
// uniform in the cell's square of face coordinates. `sky_table_pdf` returns
// the probability density of a direction per steradian under that rule.
//
// `sky_table.rs` owns the buffer and runs the two build passes when the
// scene's sky changes.
struct SkyTable {
    // Cells per edge of a cube face.
    side: u32,
    // Taps per cell edge that the build pass averages.
    taps: u32,
    // First, for each of the 6 x side rows of cells, the sum of the masses of
    // the row's cells up to and including each cell: 6 x side x side values.
    // Then, for each row, the sum of the masses of every cell up to and
    // including that row: 6 x side values.
    sums: array<f32>,
}
@group(1) @binding(24) var<storage, read_write> sky_table: SkyTable;

// A point on a face of the cube image; `uv` runs from -1 to 1 across the face.
struct CubePoint {
    face: u32,
    uv: vec2<f32>,
}

// The world direction of a point on a cube face. The faces follow the cube
// texture convention; z is negated to world space as `sample_sky` negates it
// in the other direction.
fn cube_direction(face: u32, uv: vec2<f32>) -> vec3<f32> {
    var d: vec3<f32>;
    switch face {
        case 0u: { d = vec3(1.0, -uv.y, -uv.x); }
        case 1u: { d = vec3(-1.0, -uv.y, uv.x); }
        case 2u: { d = vec3(uv.x, 1.0, uv.y); }
        case 3u: { d = vec3(uv.x, -1.0, -uv.y); }
        case 4u: { d = vec3(uv.x, -uv.y, 1.0); }
        default: { d = vec3(-uv.x, -uv.y, -1.0); }
    }
    return normalize(vec3(d.xy, -d.z));
}

// The face and face coordinates that `cube_direction` maps to `direction`.
fn cube_point(direction: vec3<f32>) -> CubePoint {
    let d = vec3(direction.xy, -direction.z);
    let a = abs(d);
    if a.x >= a.y && a.x >= a.z {
        if d.x >= 0.0 { return CubePoint(0u, vec2(-d.z, -d.y) / a.x); }
        return CubePoint(1u, vec2(d.z, -d.y) / a.x);
    }
    if a.y >= a.z {
        if d.y >= 0.0 { return CubePoint(2u, vec2(d.x, d.z) / a.y); }
        return CubePoint(3u, vec2(d.x, -d.z) / a.y);
    }
    if d.z >= 0.0 { return CubePoint(4u, vec2(d.x, -d.y) / a.z); }
    return CubePoint(5u, vec2(-d.x, -d.y) / a.z);
}

// Solid angle per unit area of face coordinates at `uv`.
fn cube_solid_angle(uv: vec2<f32>) -> f32 {
    let r2 = 1.0 + dot(uv, uv);
    return 1.0 / (r2 * sqrt(r2));
}

// One invocation sums one row of cells. A cell's mass is the sum over
// `taps` x `taps` points of the sky's luminance times the solid angle per
// unit of face area. With one cell per texel and 2 taps per edge, the taps
// lie at the quarter points of the texel, and their mean is the exact mean
// of a bilinear lookup over the cell.
@compute @workgroup_size(64)
fn build_sky_table_rows(@builtin(global_invocation_id) id: vec3<u32>) {
    let side = sky_table.side;
    let row = id.x;
    if row >= 6u * side { return; }
    let face = row / side;
    let y = row % side;
    let taps = sky_table.taps;
    let tap_width = 2.0 / f32(side * taps);
    var sum = 0.0;
    for (var x = 0u; x < side; x++) {
        for (var j = 0u; j < taps; j++) {
            for (var i = 0u; i < taps; i++) {
                let uv = (vec2(f32(x * taps + i), f32(y * taps + j)) + 0.5) * tap_width - 1.0;
                let value = luminance(sample_sky(cube_direction(face, uv)));
                // A value that is not finite or not positive adds nothing.
                if value > 0.0 && value < 3.0e38 { sum += value * cube_solid_angle(uv); }
            }
        }
        sky_table.sums[row * side + x] = sum;
    }
}

@compute @workgroup_size(1)
fn build_sky_table_marginal() {
    let side = sky_table.side;
    let rows = 6u * side;
    let cells = rows * side;
    var total = 0.0;
    for (var row = 0u; row < rows; row++) {
        total += sky_table.sums[row * side + side - 1u];
        sky_table.sums[cells + row] = total;
    }
}

// The sum of the masses of all cells. Zero for a scene without a sky and for
// a sky without light; `sample_sky_table` must not be called then.
fn sky_table_total() -> f32 {
    let rows = 6u * sky_table.side;
    return sky_table.sums[rows * sky_table.side + rows - 1u];
}

// A direction drawn with the probability density `sky_table_pdf`.
fn sample_sky_table(rng: ptr<function, u32>) -> vec3<f32> {
    let side = sky_table.side;
    let rows = 6u * side;
    let cells = rows * side;
    // The factor keeps the target below the last sum after rounding.
    let row_target = min(rand_f(rng), 0.99999988) * sky_table.sums[cells + rows - 1u];
    var low = 0u;
    var high = rows - 1u;
    while low < high {
        let middle = (low + high) / 2u;
        if sky_table.sums[cells + middle] <= row_target { low = middle + 1u; } else { high = middle; }
    }
    let row = low;
    let first = row * side;
    let cell_target = min(rand_f(rng), 0.99999988) * sky_table.sums[first + side - 1u];
    low = 0u;
    high = side - 1u;
    while low < high {
        let middle = (low + high) / 2u;
        if sky_table.sums[first + middle] <= cell_target { low = middle + 1u; } else { high = middle; }
    }
    let uv = (vec2(f32(low), f32(row % side)) + vec2(rand_f(rng), rand_f(rng))) * (2.0 / f32(side)) - 1.0;
    return cube_direction(row / side, uv);
}

// The probability per steradian that `sample_sky_table` returns `direction`:
// the share of the direction's row among all rows, times the share of its
// cell in the row, spread evenly over the cell's 4 / side^2 of face area.
// Both shares are differences of the stored sums, which are the values that
// `sample_sky_table` searches.
fn sky_table_pdf(direction: vec3<f32>) -> f32 {
    let side = sky_table.side;
    let rows = 6u * side;
    let cells = rows * side;
    let total = sky_table.sums[cells + rows - 1u];
    if !(total > 0.0) { return 0.0; }
    let point = cube_point(direction);
    let cell = min(vec2<u32>(max((point.uv + 1.0) * (0.5 * f32(side)), vec2(0.0))), vec2(side - 1u));
    let row = point.face * side + cell.y;
    let first = row * side;
    var rows_before = 0.0;
    if row > 0u { rows_before = sky_table.sums[cells + row - 1u]; }
    let row_total = sky_table.sums[first + side - 1u];
    if !(row_total > 0.0) { return 0.0; }
    var cells_before = 0.0;
    if cell.x > 0u { cells_before = sky_table.sums[first + cell.x - 1u]; }
    let row_share = max(sky_table.sums[cells + row] - rows_before, 0.0) / total;
    let cell_share = max(sky_table.sums[first + cell.x] - cells_before, 0.0) / row_total;
    return row_share * cell_share * (0.25 * f32(side) * f32(side)) / cube_solid_angle(point.uv);
}
