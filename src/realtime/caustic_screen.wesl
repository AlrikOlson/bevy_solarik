import bevy_pbr::deferred::types::unpack_24bit_normal;
import bevy_render::utils::octahedral_decode;
import bevy_solarik::realtime::caustics::{focused_sunlight, shade_focused, has_focused_sunlight};
import bevy_solarik::realtime::gbuffer_utils::reconstruct_world_position;
import bevy_solarik::realtime::realtime_bindings::{gbuffer, depth_buffer, view, attachment_pixel};
import bevy_solarik::scene::brdf::view_facing_normal;
import bevy_solarik::scene::raytracing_scene_bindings::{ResolvedMaterial, sky_light, directional_lights};

// Screen pyramid of focused sunlight, written by caustic_resolve.wesl. Level m
// has one texel per 2^m x 2^m pixels and holds the surface irradiance at the
// rasterized surface of the texel's representative pixel, including pixels
// that solid glass covers. After the resolve, level 0 holds the complete
// irradiance of every pixel. Each texel holds red, green and blue as unsigned
// fixed-point numbers: one unit is 2^-17 of the irradiance that the brightest
// directional light delivers at normal incidence, so a texel holds up to
// 32,768 times that irradiance.
const PYRAMID_LEVELS: u32 = 12u;
const UNITS_PER_SUN: f32 = 131072.0;

@group(1) @binding(47) var<storage, read_write> pyramid: array<atomic<u32>>;

// Irradiance of one unit, in the units of the light's luminance.
fn unit_irradiance() -> f32 {
    var brightest = 0.0;
    for (var i = 0u; i < sky_light.directional_light_count; i++) {
        let sun = directional_lights[i];
        brightest = max(brightest, max(sun.luminance.x, max(sun.luminance.y, sun.luminance.z)) * sun.inverse_pdf);
    }
    return brightest / UNITS_PER_SUN;
}

fn level_size(size: vec2u, level: u32) -> vec2u {
    return (size + vec2u((1u << level) - 1u)) >> vec2u(level);
}

// Index of the first texel of `level`.
fn level_start(size: vec2u, level: u32) -> u32 {
    var start = 0u;
    for (var k = 0u; k < level; k++) {
        let s = level_size(size, k);
        start += s.x * s.y;
    }
    return start;
}

// The pixel whose surface a texel of `level` represents.
fn representative(level: u32, texel: vec2u, size: vec2u) -> vec2u {
    return min((texel << vec2u(level)) + vec2u((1u << level) >> 1u), size - 1u);
}

fn load_texel(word: u32) -> vec3f {
    return vec3f(f32(atomicLoad(&pyramid[word])), f32(atomicLoad(&pyramid[word + 1u])), f32(atomicLoad(&pyramid[word + 2u])));
}

struct Surface {
    valid: bool,
    position: vec3f,
    normal: vec3f,
}

// The rasterized surface of `pixel`, also where solid glass covers it.
fn surface_at(pixel: vec2u, size: vec2u) -> Surface {
    var surface = Surface();
    let texel = attachment_pixel(pixel);
    let depth = textureLoad(depth_buffer, texel, 0);
    if depth == 0.0 { return surface; }
    surface.valid = true;
    surface.position = reconstruct_world_position(pixel, depth, vec2f(size), view.world_from_clip);
    surface.normal = octahedral_decode(unpack_24bit_normal(textureLoad(gbuffer, texel, 0).a));
    return surface;
}

// Two points lie on one surface when their normals differ by at most 26
// degrees and the offset between them is at most 14 degrees out of the plane
// of `surface`.
fn same_surface(other: Surface, surface: Surface) -> bool {
    let delta = other.position - surface.position;
    let height = dot(delta, surface.normal);
    return other.valid && dot(other.normal, surface.normal) >= 0.9 && height * height <= 0.0625 * dot(delta, delta);
}

// A raster point shows `surface` when it faces the same side and lies within
// 14 degrees of its plane. A path hit and the raster image may use different
// normal-map detail, so their shading normals are not compared further.
fn shows_surface(other: Surface, surface: Surface) -> bool {
    let delta = other.position - surface.position;
    let height = dot(delta, surface.normal);
    return other.valid && dot(other.normal, surface.normal) > 0.0 && height * height <= 0.0625 * dot(delta, delta);
}

// Irradiance, in units, that the texels of `level` around `coordinate` hold for
// `surface`: bilinear weights over the four nearest texels, renormalized over
// those on the same surface. `seen` selects the test of `shows_surface`;
// otherwise `same_surface`. Negative if no texel qualifies.
fn level_irradiance(level: u32, coordinate: vec2f, surface: Surface, size: vec2u, seen: bool) -> vec3f {
    let texels = level_size(size, level);
    let start = level_start(size, level);
    let t = (coordinate - f32((1u << level) >> 1u)) / f32(1u << level);
    let base = vec2i(floor(t));
    let f = t - floor(t);
    var sum = vec3f(0.0);
    var weight = 0.0;
    for (var k = 0u; k < 4u; k++) {
        let side = vec2u(k & 1u, k >> 1u);
        let corner = base + vec2i(side);
        if any(corner < vec2i(0)) || any(corner >= vec2i(texels)) { continue; }
        let w = select(1.0 - f.x, f.x, side.x == 1u) * select(1.0 - f.y, f.y, side.y == 1u);
        if w <= 0.0 { continue; }
        let other = surface_at(representative(level, vec2u(corner), size), size);
        if !select(same_surface(other, surface), shows_surface(other, surface), seen) { continue; }
        sum += w * load_texel(3u * (start + u32(corner.x) + texels.x * u32(corner.y)));
        weight += w;
    }
    return select(vec3f(-1.0), sum / weight, weight > 0.0);
}

// Focused sunlight that a surface at `point` sends toward `wo`. A point that
// the camera's raster image shows reads the resolved screen pyramid; any other
// point gathers the stored records.
fn screen_focused_sunlight(point: vec3f, shading_normal: vec3f, wo: vec3f, material: ResolvedMaterial) -> vec3f {
    if material.metallic >= 1.0 || !has_focused_sunlight() { return vec3f(0.0); }
    let size = vec2u(view.main_pass_viewport.zw);
    let clip = view.clip_from_world * vec4f(point, 1.0);
    if clip.w > 0.0 {
        // Continuous pixel coordinates with pixel centres at whole numbers.
        let coordinate = (clip.xy / clip.w * vec2f(0.5, -0.5) + 0.5) * vec2f(size) - 0.5;
        if all(coordinate > vec2f(-1.0)) && all(coordinate < vec2f(size)) {
            let normal = view_facing_normal(shading_normal, wo);
            let irradiance = level_irradiance(0u, coordinate, Surface(true, point, normal), size, true);
            if irradiance.x >= 0.0 {
                return shade_focused(irradiance * unit_irradiance(), wo, shading_normal, material);
            }
        }
    }
    return focused_sunlight(point, shading_normal, wo, material);
}
