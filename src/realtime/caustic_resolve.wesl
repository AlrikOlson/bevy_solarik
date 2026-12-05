import bevy_render::maths::orthonormalize;
import bevy_render::utils::octahedral_decode;
import bevy_solarik::realtime::caustics::{caustics, has_focused_sunlight, shade_focused, BUCKETS, CUTOFF_SQUARED, CUTOFF_MASS};
import bevy_solarik::realtime::caustic_screen::{
    pyramid, PYRAMID_LEVELS, Surface, unit_irradiance, level_size, level_start, representative, surface_at, load_texel, level_irradiance
};
import bevy_solarik::realtime::gbuffer_utils::{gpixel_resolve, camera_outgoing};
import bevy_solarik::realtime::camera_visibility::raster_hidden;
import bevy_solarik::realtime::realtime_bindings::{gbuffer, depth_buffer, view, view_output, attachment_pixel, constants};

// Every stored record adds its footprint to one level of a screen pyramid.
// Level m has one texel per 2^m x 2^m pixels and evaluates the light field at
// the surface of the texel's representative pixel. A record uses the level at
// which the standard deviation along the narrow axis of its projected
// footprint is 1 to 2 texels, and its footprint is widened by half a texel, so
// a round footprint touches 35 to 120 texels whatever its size. A footprint
// that would touch more than LARGEST_TEXEL_COUNT moves to a coarser level. The
// levels are then added from the coarsest to the finest: a texel interpolates
// the four nearest texels of the next coarser level that lie on its own
// surface. The last step stores each pixel's complete irradiance in level 0
// and shades the pixels that solid glass does not cover with their diffuse
// material.
// The layout of the pyramid is in caustic_screen.wesl.
// Largest single contribution, in units: 2048 times the sunlight. 16 such
// contributions fit in 32 bits.
const LARGEST_CONTRIBUTION: f32 = 268435456.0;
// Largest number of texels one record may touch. A longer, narrower footprint
// moves to a coarser level.
const LARGEST_TEXEL_COUNT: f32 = 2048.0;
// Threads that share the texels of one record: thread k of a record takes the
// texels whose row plus column leaves remainder k when divided by this number.
const SPLAT_SHARES: u32 = 8u;

// Clears the texels of every level whose first pixel is this thread's pixel.
@compute @workgroup_size(8, 8)
fn clear_pyramid(@builtin(global_invocation_id) id: vec3u) {
    let size = vec2u(view.main_pass_viewport.zw);
    if any(id.xy >= size) { return; }
    for (var level = 0u; level < PYRAMID_LEVELS; level++) {
        if any((id.xy & vec2u((1u << level) - 1u)) != vec2u(0u)) { break; }
        let texel = id.xy >> vec2u(level);
        let word = 3u * (level_start(size, level) + texel.x + level_size(size, level).x * texel.y);
        for (var c = 0u; c < 3u; c++) { atomicStore(&pyramid[word + c], 0u); }
    }
}

// A number in [0, 1) that depends on both arguments. Rounding a contribution
// down after adding it keeps its fraction on average, also in footprint tails
// that are smaller than one unit at every texel.
fn rounding_offset(a: u32, b: u32) -> f32 {
    var h = a * 747796405u + b * 2891336453u + 1442695041u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return f32(((h >> 22u) ^ h) >> 8u) / 16777216.0;
}

fn inverse_symmetric(m: vec3f) -> vec3f {
    return vec3f(m.z, -m.y, m.x) / (m.x * m.z - m.y * m.y);
}

fn smallest_eigenvalue(m: vec3f) -> f32 {
    let half_trace = 0.5 * (m.x + m.z);
    return half_trace - sqrt(max(0.0, half_trace * half_trace - (m.x * m.z - m.y * m.y)));
}

// Adds a share of one stored record's footprint to the level of the pyramid
// that resolves it. `id.y` selects the share.
@compute @workgroup_size(64)
fn splat_footprints(@builtin(global_invocation_id) id: vec3u) {
    if !has_focused_sunlight() || id.x >= caustics.ends[BUCKETS - 1u] { return; }
    let photon = caustics.photons[id.x];
    let size = vec2u(view.main_pass_viewport.zw);
    let face = octahedral_decode(unpack4x8unorm(photon.directions).xy);
    // The camera sees the back of the receiver.
    if dot(face, camera_outgoing(photon.position, view.view_from_world, view.clip_from_view)) <= 0.0 { return; }
    let clip = view.clip_from_world * vec4f(photon.position, 1.0);
    if clip.w <= 0.0 { return; }
    let half_size = vec2f(0.5, -0.5) * vec2f(size);
    let center = clip.xy / clip.w * half_size + 0.5 * vec2f(size);
    // Pixels per metre along the two tangent axes of the receiver.
    let basis = orthonormalize(face);
    let t0 = view.clip_from_world * vec4f(basis[0], 0.0);
    let t1 = view.clip_from_world * vec4f(basis[1], 0.0);
    let j0 = (t0.xy * clip.w - clip.xy * t0.w) / (clip.w * clip.w) * half_size;
    let j1 = (t1.xy * clip.w - clip.xy * t1.w) / (clip.w * clip.w) * half_size;
    let jacobian_determinant = j0.x * j1.y - j1.x * j0.y;
    if !(abs(jacobian_determinant) > 0.0) { return; }
    let jacobian = mat2x2f(j0, j1);
    let q = photon.inverse_covariance;
    let tangent = inverse_symmetric(q);
    let projected = jacobian * mat2x2f(tangent.x, tangent.y, tangent.y, tangent.z) * transpose(jacobian);
    let screen = vec3f(projected[0][0], projected[0][1], projected[1][1]);
    var level = u32(clamp(floor(0.5 * log2(max(smallest_eigenvalue(screen), 1e-6))), 0.0, f32(PYRAMID_LEVELS - 1u)));
    // Half a texel of standard deviation, in square pixels.
    var widening = 0.0;
    var widened = screen;
    loop {
        widening = 0.25 * f32(1u << (2u * level));
        widened = screen + vec3f(widening, 0.0, widening);
        let texels = 9.0 * 3.14159265 * sqrt(widened.x * widened.z - widened.y * widened.y) / f32(1u << (2u * level));
        if texels <= LARGEST_TEXEL_COUNT || level + 1u == PYRAMID_LEVELS { break; }
        level += 1u;
    }
    // The same widening on the receiver: widening * (J^T J)^-1.
    let normal_matrix = vec3f(dot(j0, j0), dot(j0, j1), dot(j1, j1));
    let blurred = tangent + widening * inverse_symmetric(normal_matrix);
    let inverse_blurred = inverse_symmetric(blurred);
    let density = 1.0 / (6.2831853 * sqrt(blurred.x * blurred.z - blurred.y * blurred.y) * CUTOFF_MASS);
    let inverse_screen = inverse_symmetric(widened);
    let power = photon.power * (density / unit_irradiance());
    let plane_limit = 0.0225 * CUTOFF_SQUARED / smallest_eigenvalue(q);

    let step = f32(1u << level);
    let offset = f32((1u << level) >> 1u) + 0.5;
    let texels = level_size(size, level);
    let start = level_start(size, level);
    let reach_y = sqrt(CUTOFF_SQUARED * widened.z);
    let first_row = i32(ceil((center.y - reach_y - offset) / step));
    let last_row = i32(floor((center.y + reach_y - offset) / step));
    for (var row = max(first_row, 0); row <= min(last_row, i32(texels.y) - 1); row++) {
        // The columns inside the cutoff ellipse on this row.
        let dy = f32(row) * step + offset - center.y;
        let a = inverse_screen.x;
        let discriminant = a * CUTOFF_SQUARED - (inverse_screen.x * inverse_screen.z - inverse_screen.y * inverse_screen.y) * dy * dy;
        if discriminant < 0.0 { continue; }
        let middle = center.x - inverse_screen.y * dy / a;
        let half_width = sqrt(discriminant) / a;
        let first_column = max(i32(ceil((middle - half_width - offset) / step)), 0);
        let last_column = min(i32(floor((middle + half_width - offset) / step)), i32(texels.x) - 1);
        let share = i32(SPLAT_SHARES);
        // The first column of this thread's share on this row.
        let shift = ((i32(id.y) - row - first_column) % share + share) % share;
        for (var column = first_column + shift; column <= last_column; column += share) {
            let texel = vec2u(u32(column), u32(row));
            let surface = surface_at(representative(level, texel, size), size);
            if !surface.valid || dot(surface.normal, face) < 0.5 { continue; }
            let delta = surface.position - photon.position;
            let height = dot(delta, face);
            if height * height > plane_limit { continue; }
            let d = vec2f(dot(delta, basis[0]), dot(delta, basis[1]));
            let m = inverse_blurred.x * d.x * d.x + 2.0 * inverse_blurred.y * d.x * d.y + inverse_blurred.z * d.y * d.y;
            if m >= CUTOFF_SQUARED { continue; }
            let word = 3u * (start + texel.x + texels.x * texel.y);
            let units = min(power * exp(-0.5 * m) + rounding_offset(id.x, word), vec3f(LARGEST_CONTRIBUTION));
            for (var c = 0u; c < 3u; c++) {
                if units[c] >= 1.0 { atomicAdd(&pyramid[word + c], u32(units[c])); }
            }
        }
    }
}

// Adds to each texel of the level below `constants.stable_radius` the
// interpolated irradiance of that level.
@compute @workgroup_size(8, 8)
fn collapse_level(@builtin(global_invocation_id) id: vec3u) {
    if !has_focused_sunlight() { return; }
    let level = u32(constants.stable_radius);
    let size = vec2u(view.main_pass_viewport.zw);
    let fine = level_size(size, level - 1u);
    if any(id.xy >= fine) { return; }
    let pixel = representative(level - 1u, id.xy, size);
    let surface = surface_at(pixel, size);
    if !surface.valid { return; }
    let added = max(level_irradiance(level, vec2f(pixel), surface, size, false), vec3f(0.0));
    if !any(added >= vec3f(0.5)) { return; }
    let word = 3u * (level_start(size, level - 1u) + id.x + fine.x * id.y);
    for (var c = 0u; c < 3u; c++) {
        atomicStore(&pyramid[word + c], atomicLoad(&pyramid[word + c]) + u32(added[c] + 0.5));
    }
}

// Stores each pixel's complete irradiance in level 0 and shades it with the
// pixel's diffuse material where solid glass does not cover the pixel.
@compute @workgroup_size(8, 8)
fn resolve_caustics(@builtin(global_invocation_id) id: vec3u) {
    let size = vec2u(view.main_pass_viewport.zw);
    if !has_focused_sunlight() || any(id.xy >= size) { return; }
    let pixel = id.xy;
    let surface = surface_at(pixel, size);
    if !surface.valid { return; }
    let word = 3u * (pixel.x + size.x * pixel.y);
    let added = max(level_irradiance(1u, vec2f(pixel), surface, size, false), vec3f(0.0));
    if any(added >= vec3f(0.5)) {
        for (var c = 0u; c < 3u; c++) {
            atomicStore(&pyramid[word + c], atomicLoad(&pyramid[word + c]) + u32(added[c] + 0.5));
        }
    }
    let irradiance = load_texel(word);
    if !any(irradiance > vec3f(0.0)) || raster_hidden(pixel, constants.reset) { return; }
    let texel = attachment_pixel(pixel);
    let sample = gpixel_resolve(textureLoad(gbuffer, texel, 0), textureLoad(depth_buffer, texel, 0), pixel, vec2f(size), view.world_from_clip);
    let wo = camera_outgoing(sample.world_position, view.view_from_world, view.clip_from_view);
    let radiance = shade_focused(irradiance * unit_irradiance(), wo, sample.world_normal, sample.material);
    if !any(radiance > vec3f(0.0)) { return; }
    let previous = textureLoad(view_output, texel);
    textureStore(view_output, texel, vec4f(previous.rgb + radiance * view.exposure, previous.a));
}
