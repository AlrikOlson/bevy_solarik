import bevy_pbr::render::utils::rand_f;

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
// The table is a texture of one 32-bit float per texel, `side` texels wide
// (`sky_table.rs` owns it; `sky_table_build.wesl` writes it when the texels,
// the sampler or the intensity of the scene's sky change). A texture takes no
// buffer slot of a pipeline, of which Metal offers 31. Its rows hold:
//
// - rows 0 to 6 x side - 1: for each of the 6 x side rows of cells, the sum
//   of the masses of the row's cells up to and including each cell;
// - the next 6 rows: for each row of cells, the sum of the masses of every
//   cell up to and including that row, `side` values per texture row;
// - the next 6 rows: for each row of cells, the sum over its cells of the
//   squared mass divided by the cell's solid angle per unit of tap area;
// - the last row: in its first texel, the variance of the sky's luminance
//   over all directions divided by the square of its mean, which is 0 for a
//   sky of one luminance and 4 pi / w - 1 for a sky whose light comes evenly
//   from a solid angle of w steradians.
@group(1) @binding(24) var sky_table: texture_2d<f32>;

// Cells per edge of a cube face.
fn sky_table_side() -> u32 {
    return textureDimensions(sky_table).x;
}

// The sum of the masses of the cells of row `row` up to and including cell `x`.
fn sky_row_sum(row: u32, x: u32) -> f32 {
    return textureLoad(sky_table, vec2u(x, row), 0).x;
}

// The sum of the masses of all cells of the rows up to and including `row`.
fn sky_rows_sum(row: u32) -> f32 {
    let side = sky_table_side();
    return textureLoad(sky_table, vec2u(row % side, 6u * side + row / side), 0).x;
}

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

// The sum of the masses of all cells. Zero for a scene without a sky and for
// a sky without light; `sample_sky_table` must not be called then.
fn sky_table_total() -> f32 {
    return sky_rows_sum(6u * sky_table_side() - 1u);
}

// The variance of the sky's luminance over all directions, divided by the
// square of its mean. A direction drawn uniformly from the sphere estimates
// the sky's light with this relative variance.
fn sky_luminance_variance() -> f32 {
    return textureLoad(sky_table, vec2u(0u, 6u * sky_table_side() + 12u), 0).x;
}

// A cell drawn with a probability proportional to its mass: its column in x
// and its row among the 6 x side rows of cells in y.
fn sample_sky_cell(rng: ptr<function, u32>) -> vec2<u32> {
    let side = sky_table_side();
    let rows = 6u * side;
    // The factor keeps the target below the last sum after rounding.
    let row_target = min(rand_f(rng), 0.99999988) * sky_rows_sum(rows - 1u);
    var low = 0u;
    var high = rows - 1u;
    while low < high {
        let middle = (low + high) / 2u;
        if sky_rows_sum(middle) <= row_target { low = middle + 1u; } else { high = middle; }
    }
    let row = low;
    let cell_target = min(rand_f(rng), 0.99999988) * sky_row_sum(row, side - 1u);
    low = 0u;
    high = side - 1u;
    while low < high {
        let middle = (low + high) / 2u;
        if sky_row_sum(row, middle) <= cell_target { low = middle + 1u; } else { high = middle; }
    }
    return vec2(low, row);
}

// A direction drawn with the probability density `sky_table_pdf`.
fn sample_sky_table(rng: ptr<function, u32>) -> vec3<f32> {
    let side = sky_table_side();
    let cell = sample_sky_cell(rng);
    let uv = (vec2(f32(cell.x), f32(cell.y % side)) + vec2(rand_f(rng), rand_f(rng))) * (2.0 / f32(side)) - 1.0;
    return cube_direction(cell.y / side, uv);
}

// A direction drawn as `sample_sky_table` draws it, as one word from which
// `sky_table_stored_direction` returns the direction again without a search
// of the table: the cell's column in bits 0 to 9, its row in bits 10 to 22,
// and one of 16 x 16 positions inside the cell in bits 23 to 30. A renderer
// keeps the word where it keeps a light sample across frames.
fn sample_sky_table_stored(rng: ptr<function, u32>) -> u32 {
    let cell = sample_sky_cell(rng);
    let position = min(vec2<u32>(vec2(rand_f(rng), rand_f(rng)) * 16.0), vec2(15u));
    return cell.x | (cell.y << 10u) | (position.x << 23u) | (position.y << 27u);
}

// The direction of a word of `sample_sky_table_stored`. A word of a table
// with more cells per edge names the last cell of this table's row or face.
fn sky_table_stored_direction(stored: u32) -> vec3<f32> {
    let side = sky_table_side();
    let column = min(stored & 1023u, side - 1u);
    let row = min((stored >> 10u) & 8191u, 6u * side - 1u);
    let position = vec2(f32((stored >> 23u) & 15u), f32((stored >> 27u) & 15u));
    let uv = (vec2(f32(column), f32(row % side)) + (position + 0.5) / 16.0) * (2.0 / f32(side)) - 1.0;
    return cube_direction(row / side, uv);
}

// The probability per steradian that `sample_sky_table` returns `direction`:
// the share of the direction's row among all rows, times the share of its
// cell in the row, spread evenly over the cell's 4 / side^2 of face area.
// Both shares are differences of the stored sums, which are the values that
// `sample_sky_table` searches.
fn sky_table_pdf(direction: vec3<f32>) -> f32 {
    let side = sky_table_side();
    let total = sky_rows_sum(6u * side - 1u);
    if !(total > 0.0) { return 0.0; }
    let point = cube_point(direction);
    let cell = min(vec2<u32>(max((point.uv + 1.0) * (0.5 * f32(side)), vec2(0.0))), vec2(side - 1u));
    let row = point.face * side + cell.y;
    var rows_before = 0.0;
    if row > 0u { rows_before = sky_rows_sum(row - 1u); }
    let row_total = sky_row_sum(row, side - 1u);
    if !(row_total > 0.0) { return 0.0; }
    var cells_before = 0.0;
    if cell.x > 0u { cells_before = sky_row_sum(row, cell.x - 1u); }
    let row_share = max(sky_rows_sum(row) - rows_before, 0.0) / total;
    let cell_share = max(sky_row_sum(row, cell.x) - cells_before, 0.0) / row_total;
    return row_share * cell_share * (0.25 * f32(side) * f32(side)) / cube_solid_angle(point.uv);
}
