// The opaque denoiser. It lowers the frame-to-frame change of the light that
// opaque surfaces reflect towards the camera.
//
// The lighting passes store that light per pixel as a diffuse part and a
// specular part without the surface's colour factors (surface_light.wesl).
// `reconstruct` averages each part over nearby pixels of the same surface and
// over the previous frames. It decides from positions, normals and lobe shapes
// which pixels show the same surface; it does not compare base colours, so the
// light on a surface with a base colour texture is averaged over the same
// pixels as the light on a surface of one colour.
// `compose` (compose.wesl) multiplies the averaged parts by each pixel's own
// colour factors.
//
// The diffuse part is averaged over a disc 14 to 28 lighting cells in radius
// at every roughness. The specular part is averaged over the part of that
// disc that the specular lobe covers, and not at all at a perceptual
// roughness of 0.15 or less, where neighbouring pixels reflect different
// parts of the scene.
//
// Light changes over a short distance where another surface lies close to the
// pixel's surface: in a corner, under furniture, behind a table leg. Both discs
// are therefore no larger on the surface than OCCLUDER_REACH times the pixel's
// occluder distance: the harmonic mean distance to the surfaces that the point
// sees. The indirect pass supplies one occluder sample per pixel and frame
// (surface_light.wesl), and this pass averages the samples over the same
// pixels and frames as the diffuse light. The same limit applies to each
// averaged pixel: it counts only when the receiver lies inside that pixel's own
// disc. A pixel on a lit floor therefore does not average pixels of the dark
// floor under a cabinet, and a pixel under the cabinet does not average pixels
// of the lit floor. The irradiance cache of Ward, Rubinstein and Clear (1988)
// bounds the reuse of one irradiance value by the same distance, and NVIDIA's
// REBLUR denoiser shrinks its blur radius with the ray length.
import bevy_solarik::realtime::history_confidence::{HISTORY_CONFIDENCE, history_confidence};
import bevy_solarik::realtime::mirror_motion::{MIRROR_DEPTH, MIRROR_READY, MIRROR_PRIOR_DEPTH};
import bevy_solarik::realtime::opaque_sampling::{RESOLVED_MIRROR, NO_SCATTERING_SAMPLE, SPATIAL_MIRROR, shaded_offset};
import bevy_solarik::realtime::camera_visibility::{hides_raster, HAS_CAMERA_HITS};
import bevy_solarik::realtime::surface_light::{SurfaceLight, NO_RAY, unpack_light, shared_diffuse, shared_diffuse_source};
import bevy_pbr::deferred::types::unpack_24bit_normal;
import bevy_pbr::prepass::bindings::PreviousViewUniforms;
import bevy_render::utils::octahedral_decode;
import bevy_render::view::View;
import bevy_solarik::realtime::gbuffer_utils::{
    reconstruct_world_position, camera_outgoing, mirror_pixel, absorbing_pixel, diffuse_pixel, same_lobes,
    roughness_similarity, LOMMEL_SURFACE,
};

// Diffuse and specular light of this frame in exposed units, as the lighting
// passes packed it (surface_light.wesl), at view-local pixels.
@group(0) @binding(0) var light: texture_2d<u32>;
@group(0) @binding(1) var surfaces: texture_2d<u32>;
@group(0) @binding(2) var depths: texture_depth_2d;
@group(0) @binding(3) var motion: texture_2d<f32>;
// Filtered light of the previous frame and of this frame, at view-local
// pixels: rgb in scene units and, in a, the number of frames the value
// averages. a is 0 where nothing was filtered. A diffuse a of -1 names the
// pixel whose filtered diffuse light the pixel shows (`shared_diffuse`). A
// mirror pixel's specular value is the light its mirror reflects, as the
// mirror pass or `filter_mirror` stored it.
@group(0) @binding(4) var previous_diffuse: texture_2d<f32>;
@group(0) @binding(5) var previous_specular: texture_2d<f32>;
// Per pixel, the surface whose filtered light the two textures above hold:
//   x: raster depth as bits, with `occluder_code` in place of the lowest 8
//      bits; 0 where nothing was filtered;
//   y: mean log luminance of the diffuse light and of the specular light, as
//      two 16-bit floats;
//   z: the G-buffer word with the normal and the lobe flags;
//   w: standard deviation of the log luminance of the diffuse light (8 bits)
//      and of the specular light (8 bits), the perceptual roughness (8 bits)
//      and `lobe_code` of the surface (8 bits).
// A pixel that copied the lighting rays of another pixel stores x = 0, the
// address of that pixel in y, COPIED in z, and in w the address of the pixel
// that traced lighting rays in its own cell. A mirror pixel stores the layout
// of mirror_motion.wesl.
@group(0) @binding(6) var previous_guides: texture_2d<u32>;
@group(0) @binding(7) var diffuse: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var specular: texture_storage_2d<rgba16float, write>;
@group(0) @binding(9) var guides: texture_storage_2d<rgba32uint, read_write>;
@group(0) @binding(10) var<uniform> view: View;
@group(0) @binding(11) var<uniform> previous: PreviousViewUniforms;
@group(0) @binding(12) var camera_hits: texture_2d<u32>;
@group(0) @binding(13) var samples: texture_2d<u32>;
@group(0) @binding(14) var<uniform> sky_revisions: vec2u;
// History confidence per 3 x 3 pixel block; valid when flags hold HISTORY_CONFIDENCE.
@group(0) @binding(15) var light_confidence: texture_2d<f32>;
struct FilterConstants { flags: u32, render_frame: u32 }
var<immediate> settings: FilterConstants;

// Bits of `settings.flags`. Bit 0: the previous frame's textures are valid.
// Bit 1: mirror motion. Bits 16 to 18: width of a lighting cell in pixels.
const SHADING_MAP: u32 = 0x20000000u;
const MIRROR_PASS: u32 = 0x08000000u;
// Word z of the guides of a pixel that copied its lighting rays.
const COPIED: u32 = 0xffffffffu;

fn donor(pixel: vec2u) -> u32 {
    if (settings.flags & SHADING_MAP) == 0u { return 0u; }
    return textureLoad(samples, pixel, 0).x;
}

// Width in pixels of the cells that share one lighting sample; 1 when every
// pixel traces its own rays.
fn cell_width() -> u32 { return max(1u, (settings.flags >> 16u) & 7u); }

// The pixel of `pixel`'s cell that traces its own lighting rays this frame.
// It is `pixel` itself when cells are one pixel wide.
fn cell_pixel(pixel: vec2u) -> vec2u {
    let width = cell_width();
    if width < 2u { return pixel; }
    return min(pixel / width * width + shaded_offset(settings.render_frame, width), textureDimensions(diffuse) - 1u);
}

// Address (1 + x + y * width) of `cell_pixel(pixel)`, or 0 when cells are one
// pixel wide.
fn cell_sample(pixel: vec2u) -> u32 {
    if cell_width() < 2u { return 0u; }
    let shaded = cell_pixel(pixel);
    return 1u + shaded.x + shaded.y * textureDimensions(diffuse).x;
}

fn source_pixel(address: u32, width: u32) -> vec2u {
    let i = address - 1u;
    return vec2u(i % width, i / width);
}

fn hidden(pixel: vec2u) -> bool {
    if (settings.flags & HAS_CAMERA_HITS) == 0u { return false; }
    return hides_raster(textureLoad(camera_hits, pixel, 0));
}

fn normal_of(packed: u32) -> vec3f { return octahedral_decode(unpack_24bit_normal(packed)); }
fn log_luma(color: vec3f) -> f32 {
    return log2(1.0 + max(0.0, dot(color, vec3f(0.2126, 0.7152, 0.0722))));
}

// The diffuse and specular light in scene units that the lighting passes
// packed into `words`.
fn light_of(words: vec4u) -> SurfaceLight {
    let stored = unpack_light(words);
    return SurfaceLight(stored.diffuse / view.exposure, stored.specular / view.exposure);
}

// The stored diffuse and specular light of view-local `pixel` in scene units.
fn scene_light(pixel: vec2u) -> SurfaceLight {
    return light_of(textureLoad(light, pixel, 0));
}

// Bits of guide word x that hold the raster depth. The other 8 bits hold
// `occluder_code`; without them the depth is exact to 1 part in 32,768.
const GUIDE_DEPTH: u32 = 0xffffff00u;

// The diffuse and specular discs reach this share of the occluder distance
// along the surface.
const OCCLUDER_REACH = 0.5;

// A pixel's occluder closeness is the width of the pixel on its surface
// divided by its occluder distance, so a disc that reaches OCCLUDER_REACH
// times the occluder distance has a radius of OCCLUDER_REACH / closeness
// pixels. A negative closeness means that none is known. The 8-bit code is 0
// when none is known; codes 1 to 255 hold 2^-12 to 1 in steps of 3.3%.
fn occluder_code(closeness: f32) -> u32 {
    if closeness < 0.0 { return 0u; }
    return 1u + u32(round(254.0 * saturate(1.0 + log2(max(closeness, 1e-9)) / 12.0)));
}

fn occluder_closeness(code: u32) -> f32 {
    if code == 0u { return -1.0; }
    return exp2(12.0 * (f32(code - 1u) / 254.0 - 1.0));
}

// The occluder limit of one receiver.
struct OccluderLimit {
    // The previous frame's guides hold occluder closeness for this view.
    known: bool,
    // Offset in pixels from a pixel of this frame to the pixel that showed
    // the same point of the receiver's surface in the previous frame.
    shift: vec2i,
    // Screen direction in which the receiver's surface tilts away from the
    // camera. A disc on the surface is an ellipse on screen whose shorter
    // axis has this direction.
    axis: vec2f,
    // Half-axes in pixels, along `axis` and across it, of the ellipse of a
    // disc that reaches 1 pixel width on the surface.
    shape: vec2f,
    // Smallest and largest half-axis in pixels.
    bounds: vec2f,
}

// Half-axes in pixels of the ellipse that a surface point with occluder
// closeness `closeness` is averaged over. A closeness of zero or less sets no
// limit.
fn occluder_radii(limit: OccluderLimit, closeness: f32) -> vec2f {
    if closeness <= 0.0 { return vec2f(limit.bounds.y); }
    return clamp(limit.shape * (OCCLUDER_REACH / closeness), vec2f(limit.bounds.x), vec2f(limit.bounds.y));
}

// The occluder closeness in guide word `x`; negative when the word holds none.
fn guide_closeness(x: u32) -> f32 {
    if x == 0u || (x & MIRROR_DEPTH) != 0u { return -1.0; }
    return occluder_closeness(x & 255u);
}

// The occluder closeness that the previous frame stored for view-local pixel
// `q` of this frame; negative when it stored none. A pixel that stored none
// of its own takes the value of the pixel of its lighting cell that traced
// lighting rays in the previous frame, which filtered the cell's diffuse light.
fn stored_closeness_at(q: vec2i, limit: OccluderLimit, size: vec2i) -> f32 {
    let p = q + limit.shift;
    if !limit.known || any(p < vec2i(0)) || any(p >= size) { return -1.0; }
    let own = guide_closeness(textureLoad(previous_guides, p, 0).x);
    let width = cell_width();
    if own >= 0.0 || width < 2u { return own; }
    let traced = min(vec2u(p) / width * width + shaded_offset(settings.render_frame - 1u, width), vec2u(size) - 1u);
    return guide_closeness(textureLoad(previous_guides, traced, 0).x);
}

// Whether the receiver lies inside the ellipse of the pixel at `offset`
// pixels from it, when that pixel has the occluder closeness `closeness`. A
// pixel without a known closeness sets no limit. The half-axes are extended by
// 0.71 pixels, the largest distance by which rounding to a pixel centre moves
// a position.
fn reaches_receiver(offset: vec2f, limit: OccluderLimit, closeness: f32) -> bool {
    if closeness <= 0.0 { return true; }
    let radii = occluder_radii(limit, closeness) + 0.71;
    let along = vec2f(dot(offset, limit.axis), dot(offset, vec2f(-limit.axis.y, limit.axis.x))) / radii;
    return dot(along, along) <= 1.0;
}

// Whether a 16-bit float texture holds `value` exactly enough to filter it.
fn usable(value: vec3f) -> bool {
    return all(value >= vec3f(0.0)) && all(value < vec3f(65000.0));
}

// An 8-bit code of the surface properties, other than the lobe flags and the
// roughness, that the stored light depends on: the weight of the Gaussian or
// transmitted lobe and, for a Lommel surface, the base colour. A pixel's
// history is used only for a surface with the same code.
fn lobe_code(surface: vec4u) -> u32 {
    var code = surface.b >> 24u;
    if (surface.a & LOMMEL_SURFACE) != 0u { code ^= ((surface.r & 0xffffffu) * 0x9e3779b9u) >> 24u; }
    return code;
}

// The standard deviation of log luminance. `moments` holds the mean and the
// mean square.
fn deviation(moments: vec2f) -> f32 {
    return sqrt(max(moments.y - moments.x * moments.x, 0.0));
}

// That standard deviation as 8 bits. Codes 0 to 255 hold deviations of 0 to 4
// on a square scale, so the smallest step is 0.00006.
fn deviation_code(moments: vec2f) -> u32 {
    return u32(round(255.0 * sqrt(min(deviation(moments), 4.0) / 4.0)));
}

// The mean and the mean square of log luminance from a stored mean and a
// stored `deviation_code`.
fn stored_moments(mean: f32, code: u32) -> vec2f {
    let root = f32(code) / 255.0;
    let spread = 4.0 * root * root;
    return vec2f(mean, mean * mean + spread * spread);
}

struct SurfaceDerivative {
    position: vec3f,
    normal: vec3f,
}

fn local_derivative(pixel: vec2u, axis: vec2i, size: vec2u, material: vec4u,
    position: vec3f, normal: vec3f, span: f32) -> SurfaceDerivative {
    var best: SurfaceDerivative;
    var nearest = 16.0 * span;
    for (var side = -1; side <= 1; side += 2) {
        let q = vec2i(pixel) + side * axis;
        if any(q < vec2i(0)) || any(q >= vec2i(size)) || hidden(vec2u(q)) { continue; }
        let p = vec2u(view.main_pass_viewport.xy) + vec2u(q);
        let other = textureLoad(surfaces, p, 0);
        let depth = textureLoad(depths, p, 0);
        if depth == 0.0 || !same_lobes(material, other) { continue; }
        let delta = reconstruct_world_position(vec2u(q), depth, vec2f(size), view.world_from_clip) - position;
        let length_delta = length(delta);
        if length_delta < nearest {
            nearest = length_delta;
            best = SurfaceDerivative(f32(side) * delta, f32(side) * (normal_of(other.a) - normal));
        }
    }
    return best;
}

struct FilterFootprint {
    axis: vec2f,
    radii: vec2f,
    plane_normal: vec3f,
}

fn filter_footprint(pixel: vec2u, size: vec2u, material: vec4u, position: vec3f, normal: vec3f,
    slope: f32, radius: f32, spacing: f32) -> FilterFootprint {
    var footprint = FilterFootprint(vec2f(1.0, 0.0), vec2f(radius), normal);
    if spacing <= 1.0 || slope > 0.125 { return footprint; }
    let span = 2.0 * abs((view.clip_from_world * vec4f(position,1.0)).w) / (abs(view.clip_from_view[1][1]) * f32(size.y));
    let dx = local_derivative(pixel, vec2i(1,0), size, material, position, normal, span);
    let dy = local_derivative(pixel, vec2i(0,1), size, material, position, normal, span);
    let plane = cross(dx.position, dy.position);
    if dot(plane, plane) > 1e-30 { footprint.plane_normal = normalize(plane); }
    // The eigenvectors of the normal derivatives bound angular variation
    // separately across and along a curved glossy surface.
    let a = dot(dx.normal, dx.normal);
    let b = dot(dx.normal, dy.normal);
    let c = dot(dy.normal, dy.normal);
    let largest = 0.5 * (a + c + sqrt((a-c)*(a-c) + 4.0*b*b));
    if largest <= 1e-12 { return footprint; }
    let smallest = max(0.0, (a*c - b*b) / largest);
    var axis = vec2f(b, largest - a);
    if dot(axis, axis) < 1e-18 { axis = vec2f(1.0, 0.0); }
    footprint.axis = normalize(axis);
    footprint.radii = clamp(vec2f(0.45 * slope) * inverseSqrt(max(vec2f(largest,smallest),vec2f(1e-12))),
        vec2f(1.0), vec2f(radius));
    return footprint;
}

// The visibility dispatch has finished writing the native mirror guides. This
// dispatch keeps those pixels immutable, including rays with no terminal surface.
// `raw` is the light the mirror reflects at `id` in scene units.
fn filter_mirror(id: vec2u, surface: vec4u, raw: vec3f) {
    let g = textureLoad(guides, id);
    // Visibility can solve a deterministic sky or emitter, or carry a verified
    // prior sample. The visibility pass has already published that signal.
    if (g.w & MIRROR_READY) != 0u { return; }
    if (g.x & MIRROR_DEPTH) == 0u || !usable(raw) {
        textureStore(specular, id, vec4f(0.0));
        return;
    }
    let size = vec2i(textureDimensions(diffuse));
    let offset = vec2u(view.main_pass_viewport.xy);
    let depth = bitcast<f32>(g.x & ~MIRROR_DEPTH);
    var sum = raw;
    var weight = 1.0;
    var low = raw;
    var high = raw;
    for (var y = -2; y <= 2; y++) {
        for (var x = -2; x <= 2; x++) {
            let r2 = x*x + y*y;
            if r2 == 0 || r2 > 5 { continue; }
            let q = vec2i(id) + vec2i(x,y);
            if any(q < vec2i(0)) || any(q >= size) || hidden(vec2u(q)) { continue; }
            let qp = offset + vec2u(q);
            let neighbor = textureLoad(surfaces, qp, 0);
            // A mirror's stored light includes its Fresnel colour, so the
            // neighbour needs the same base colour and reflectance.
            if !mirror_pixel(neighbor) || neighbor.r != surface.r || neighbor.b != surface.b
                || textureLoad(depths, qp, 0) == 0.0 { continue; }
            let other = textureLoad(guides, q);
            if (other.x & MIRROR_DEPTH) == 0u || (other.w & MIRROR_READY) != 0u || other.y != g.y { continue; }
            let neighbor_depth = bitcast<f32>(other.x & ~MIRROR_DEPTH);
            if abs(depth - neighbor_depth) > 0.003 * depth { continue; }
            let rgb = scene_light(vec2u(q)).specular;
            if !usable(rgb) { continue; }
            let w = 1.0 / (1.0 + f32(r2) * 0.25);
            sum += w * rgb;
            weight += w;
            low = min(low, rgb);
            high = max(high, rgb);
        }
    }
    var color = sum / weight;
    var count = 1.0;
    let q = vec2i(round(vec2f(id) - vec2f(size) * unpack2x16float(g.z)));
    if (settings.flags & 3u) != 0u && sky_revisions.x == sky_revisions.y && all(q >= vec2i(0)) && all(q < size) {
        let old = textureLoad(previous_guides, q, 0);
        let expected = bitcast<f32>(g.w & MIRROR_PRIOR_DEPTH);
        let old_depth = bitcast<f32>(old.x & ~MIRROR_DEPTH);
        if (old.x & MIRROR_DEPTH) != 0u && old.y == g.y && abs(old_depth - expected) <= 0.0025 * expected {
            let saved = textureLoad(previous_specular, q, 0);
            if saved.a >= 1.0 {
                count += min(saved.a, 7.0);
                color = mix(color, clamp(saved.rgb, low, high), 1.0 - 1.0 / count);
            }
        }
    }
    textureStore(specular, id, vec4f(color, count));
}

// The surface point whose light is filtered.
struct Receiver {
    // View-local pixel.
    pixel: vec2u,
    // G-buffer words.
    surface: vec4u,
    position: vec3f,
    wo: vec3f,
    normal: vec3f,
    // Normal of the plane that other pixels of the surface must lie in.
    plane_normal: vec3f,
    // Largest accepted distance to that plane in metres.
    plane_tolerance: f32,
    // Width of the specular lobe: the square of the perceptual roughness.
    slope: f32,
    // Largest accepted world-space distance to the previous sample.
    reach: f32,
}

// Filtered light of the previous frame for a receiver. A part that the
// previous frame did not filter for the receiver's surface is zero.
struct Prior {
    // Light in scene units (rgb) and the number of frames it averages (a).
    diffuse: vec4f,
    specular: vec4f,
    // Mean and mean square of the log luminance of each part.
    diffuse_moments: vec2f,
    specular_moments: vec2f,
    // Occluder closeness stored with the diffuse part; negative when none.
    occluder: f32,
}

fn no_prior() -> Prior {
    return Prior(vec4f(0.0), vec4f(0.0), vec2f(0.0), vec2f(0.0), -1.0);
}

// The filtered light that pixel `q` stored in the previous frame, when that
// pixel showed the receiver's surface within `reach` of the receiver. The
// diffuse part needs directions and normals inside the diffuse lobe's
// tolerance, the specular part inside the specular lobe's, and the specular
// part counts fewer frames when the roughness changed. `with_diffuse` and
// `with_specular` select the parts that are read. The occluder closeness is
// read with either part, under the diffuse part's conditions.
fn prior_at(q: vec2u, receiver: Receiver, size: vec2f, with_diffuse: bool, with_specular: bool) -> Prior {
    var prior = no_prior();
    let guide = textureLoad(previous_guides, q, 0);
    if guide.x == 0u || (guide.x & MIRROR_DEPTH) != 0u || ((guide.z ^ receiver.surface.a) >> 24u) != 0u
        || (guide.w >> 24u) != lobe_code(receiver.surface) { return prior; }
    let point = reconstruct_world_position(q, bitcast<f32>(guide.x & GUIDE_DEPTH), size, previous.world_from_clip);
    if abs(dot(point - receiver.position, receiver.plane_normal)) > receiver.plane_tolerance
        || length(point - receiver.position) > receiver.reach { return prior; }
    let wo = camera_outgoing(point, previous.view_from_world, previous.clip_from_view);
    let angle = length(wo - receiver.wo) + 2.0 * length(normal_of(guide.z) - receiver.normal);
    let means = unpack2x16float(guide.y);
    if angle < 0.5 {
        var saved = textureLoad(previous_diffuse, q, 0);
        var mean = means.x;
        var code = guide.w & 255u;
        var occluder = guide.x & 255u;
        if saved.a < 0.0 {
            // The pixel showed the filtered diffuse light of another pixel of
            // its cell, which holds the light and its statistics.
            let source = shared_diffuse_source(q, saved);
            saved = textureLoad(previous_diffuse, source, 0);
            let source_guide = textureLoad(previous_guides, source, 0);
            mean = unpack2x16float(source_guide.y).x;
            code = source_guide.w & 255u;
            occluder = source_guide.x & 255u;
        }
        if saved.a >= 1.0 {
            prior.occluder = occluder_closeness(occluder);
            if with_diffuse {
                prior.diffuse = saved;
                prior.diffuse_moments = stored_moments(mean, code);
            }
        }
    }
    if with_specular && angle < 0.5 * receiver.slope {
        let saved = textureLoad(previous_specular, q, 0);
        if saved.a >= 1.0 {
            let similarity = roughness_similarity(receiver.surface.r >> 24u, (guide.w >> 16u) & 255u);
            prior.specular = vec4f(saved.rgb, saved.a * similarity);
            prior.specular_moments = stored_moments(means.y, (guide.w >> 8u) & 255u);
        }
    }
    return prior;
}

// Whether `anchor`, the pixel of the receiver's cell that traces its own
// lighting rays, filters diffuse light that the receiver can show: `anchor`
// runs the diffuse filter itself, lies in the receiver's plane and has lobes
// of the receiver's kinds, and its direction and normal are inside the
// tolerance that lets two pixels share one diffuse lighting sample
// (`compatible` in opaque_sampling.wesl).
fn filters_same_diffuse(anchor: vec2u, receiver: Receiver, size: vec2f) -> bool {
    if donor(anchor) != 0u || hidden(anchor) { return false; }
    let p = vec2u(view.main_pass_viewport.xy) + anchor;
    let other = textureLoad(surfaces, p, 0);
    if !same_lobes(receiver.surface, other) || !diffuse_pixel(other) { return false; }
    let depth = textureLoad(depths, p, 0);
    if depth == 0.0 { return false; }
    let point = reconstruct_world_position(anchor, depth, size, view.world_from_clip);
    if abs(dot(point - receiver.position, receiver.plane_normal)) > receiver.plane_tolerance { return false; }
    let angle = length(camera_outgoing(point, view.view_from_world, view.clip_from_view) - receiver.wo)
        + 2.0 * length(normal_of(other.a) - receiver.normal);
    return angle < 0.5 && usable(scene_light(anchor).diffuse);
}

// A weighted sum of light samples and of their log luminance.
struct Sum {
    light: vec3f,
    // Sum of the log luminance, sum of its square, sum of the weights.
    moments: vec3f,
}

fn first_sample(value: vec3f) -> Sum {
    let y = log_luma(value);
    return Sum(value, vec3f(y, y * y, 1.0));
}

fn add_sample(sum: Sum, value: vec3f, weight: f32) -> Sum {
    let y = log_luma(value);
    return Sum(sum.light + weight * value, sum.moments + weight * vec3f(y, y * y, 1.0));
}

struct Gathered {
    diffuse: Sum,
    specular: Sum,
    // Sum of the occluder samples (1/metres) of the pixels that added diffuse
    // light, each times its diffuse weight, and the sum of those weights.
    occluder: vec2f,
}

// Adds to `into` the light of 32 pixels around the receiver, or of 16 of them
// when `halved`: the other 16 follow in the next frame. The pixels lie in the
// ellipse with the half-axes `radii`, whose first axis has the screen
// direction `axis`. A pixel counts when it lies in the receiver's plane and
// has lobes of the receiver's kinds. Its weight falls with its distance, with
// the difference of the two outgoing directions and with the difference of
// the two normals; the difference that gives a weight of zero is 1 for the
// diffuse part and the lobe width for the specular part. `with_diffuse` and
// `with_specular` select the parts that are added. A pixel that adds diffuse
// light also adds its occluder sample. A pixel whose own occluder ellipse does
// not contain the receiver adds nothing.
fn gather(into: Gathered, receiver: Receiver, size: vec2f, axis: vec2f, radii: vec2f, halved: bool,
    with_diffuse: bool, with_specular: bool, limit: OccluderLimit) -> Gathered {
    var result = into;
    let offset = vec2u(view.main_pass_viewport.xy);
    let rotation = mat2x2f(axis, vec2f(-axis.y, axis.x));
    let first = select(0u, settings.render_frame & 1u, halved);
    let stride = select(1u, 2u, halved);
    let phase = 6.2831853 * fract(dot(vec2f(receiver.pixel), vec2f(0.75487767, 0.56984029))) + f32(first) * 2.3999632;
    let turn = select(vec2f(-0.7373689, 0.6754903), vec2f(0.0874257, -0.9961710), halved);
    var direction = vec2f(cos(phase), sin(phase));
    for (var i = first; i < 32u; i += stride) {
        let r2 = (f32(i) + 0.5) / 32.0;
        let q = vec2i(receiver.pixel) + vec2i(round(rotation * (radii * sqrt(r2) * direction)));
        direction = vec2f(direction.x * turn.x - direction.y * turn.y, dot(direction, turn.yx));
        if any(q < vec2i(0)) || any(q >= vec2i(size)) || all(q == vec2i(receiver.pixel)) { continue; }
        if hidden(vec2u(q)) { continue; }
        let sample_pixel = offset + vec2u(q);
        let other = textureLoad(surfaces, sample_pixel, 0);
        if !same_lobes(receiver.surface, other) { continue; }
        let d = textureLoad(depths, sample_pixel, 0);
        if d == 0.0 { continue; }
        let point = reconstruct_world_position(vec2u(q), d, size, view.world_from_clip);
        if abs(dot(point - receiver.position, receiver.plane_normal)) > receiver.plane_tolerance { continue; }
        if !reaches_receiver(vec2f(q - vec2i(receiver.pixel)), limit, stored_closeness_at(q, limit, vec2i(size))) { continue; }
        let angle = length(camera_outgoing(point, view.view_from_world, view.clip_from_view) - receiver.wo)
            + 2.0 * length(normal_of(other.a) - receiver.normal);
        let nearness = 1.0 - 0.75 * r2;
        let words = textureLoad(light, vec2u(q), 0);
        let tap = light_of(words);
        if with_diffuse && diffuse_pixel(other) && usable(tap.diffuse) {
            let weight = nearness * saturate(1.0 - angle);
            result.diffuse = add_sample(result.diffuse, tap.diffuse, weight);
            if words.w != NO_RAY { result.occluder += weight * vec2f(bitcast<f32>(words.w), 1.0); }
        }
        if with_specular && usable(tap.specular) {
            let weight = nearness * saturate(1.0 - angle / receiver.slope)
                * roughness_similarity(receiver.surface.r >> 24u, other.r >> 24u);
            result.specular = add_sample(result.specular, tap.specular, weight);
        }
    }
    return result;
}

struct Filtered {
    // Light in scene units (rgb) and the number of frames it averages (a).
    value: vec4f,
    // Mean and mean square of its log luminance.
    moments: vec2f,
}

// The mean of `sum`, averaged with `history` of the previous frame. The
// history counts at most 15 frames, and fewer when its mean log luminance
// `old.x` differs from this frame's by more than the two deviations explain,
// or when `kept`, the measured share of unchanged lighting, is below 1.
fn accumulate(sum: Sum, history: vec4f, old: vec2f, kept: f32) -> Filtered {
    var color = sum.light / sum.moments.z;
    var moments = sum.moments.xy / sum.moments.z;
    var count = 1.0;
    if history.a > 0.0 {
        let variance = max(moments.y - moments.x * moments.x, 0.0) + max(old.y - old.x * old.x, 0.0);
        let confidence = saturate(1.0 - abs(old.x - moments.x) / max(0.02, 3.0 * sqrt(variance)));
        count += min(history.a, 15.0) * confidence * kept;
        color = mix(color, history.rgb, 1.0 - 1.0 / count);
        moments = mix(moments, old, 1.0 - 1.0 / count);
    }
    return Filtered(vec4f(color, count), moments);
}

// Whether a part with `history` of the previous frame draws half of its 32
// pixels in each frame: only in cells 3 or more pixels wide, after 4 frames,
// and while this frame's log luminance `luma` is inside 3 deviations of the
// history's mean.
fn halves(spacing: f32, history: vec4f, old: vec2f, luma: f32) -> bool {
    return spacing >= 3.0 && history.a >= 4.0 && abs(luma - old.x) <= max(0.02, 3.0 * deviation(old));
}

@compute @workgroup_size(8, 8)
fn reconstruct(@builtin(global_invocation_id) id: vec3u) {
    let size = vec2f(textureDimensions(diffuse));
    if any(id.xy >= vec2u(size)) { return; }
    let address = donor(id.xy);
    if address == RESOLVED_MIRROR {
        // The mirror pass stored this pixel's specular light and guides.
        textureStore(diffuse, id.xy, vec4f(0.0));
        return;
    }
    if address == NO_SCATTERING_SAMPLE || (address != 0u && address < SPATIAL_MIRROR) {
        textureStore(diffuse, id.xy, vec4f(0.0));
        textureStore(specular, id.xy, vec4f(0.0));
        // A pixel that copies its lighting records the address of the pixel
        // it copied and the address of the pixel traced in its own cell.
        let marker = select(vec4u(0u, address, COPIED, cell_sample(id.xy)), vec4u(0u), address == NO_SCATTERING_SAMPLE);
        textureStore(guides, id.xy, marker);
        return;
    }
    let offset = vec2u(view.main_pass_viewport.xy);
    let pixel = offset + id.xy;
    let depth = textureLoad(depths, pixel, 0);
    let surface = textureLoad(surfaces, pixel, 0);
    let words = textureLoad(light, id.xy, 0);
    let measured = light_of(words);
    if (settings.flags & MIRROR_PASS) != 0u && depth > 0.0 && !hidden(id.xy) && mirror_pixel(surface) {
        textureStore(diffuse, id.xy, vec4f(0.0));
        filter_mirror(id.xy, surface, measured.specular);
        return;
    }
    let roughness = unpack4x8unorm(surface.r).a;
    let slope = roughness * roughness;
    // A new history draws over a larger part of the projected rough lobe.
    // Established histories can recover the same energy with a smaller radius.
    // After a light or bounded geometry change, history is kept in proportion
    // to the measured confidence of this pixel. A pixel below 0.5 filters with
    // the radius of a new history.
    let lighting_kept = select(1.0, history_confidence(light_confidence, id.xy),
        (settings.flags & HISTORY_CONFIDENCE) != 0u);
    let established = (settings.flags & 1u) != 0u && sky_revisions.x == sky_revisions.y;
    let settled = established && lighting_kept >= 0.5;
    let spacing = f32(cell_width());
    // Radius in pixels of the disc that the diffuse part is averaged over, and
    // of the part of it that the specular lobe covers.
    let wide = spacing * select(28.0, 14.0, settled);
    let narrow = min(wide, select(0.18, 0.125, settled) * slope * abs(view.clip_from_view[1][1]) * size.y);
    let has_diffuse = diffuse_pixel(surface) && usable(measured.diffuse);
    // A lobe at a perceptual roughness of 0.15 or less reflects a different
    // part of the scene at each pixel, so its light is not averaged.
    let has_specular = (surface.a & LOMMEL_SURFACE) == 0u && !absorbing_pixel(surface)
        && narrow >= 1.5 && slope > 0.0225 && usable(measured.specular);
    // No primary surface guides exist for sky.
    if depth == 0.0 || hidden(id.xy) || !(has_diffuse || has_specular) {
        textureStore(diffuse, id.xy, vec4f(0.0));
        textureStore(specular, id.xy, vec4f(0.0));
        textureStore(guides, id.xy, vec4u(0u));
        return;
    }

    let position = reconstruct_world_position(id.xy, depth, size, view.world_from_clip);
    let wo = camera_outgoing(position, view.view_from_world, view.clip_from_view);
    let normal = normal_of(surface.a);
    var footprint = FilterFootprint(vec2f(1.0, 0.0), vec2f(narrow), normal);
    if has_specular {
        footprint = filter_footprint(id.xy, vec2u(size), surface, position, normal, slope, narrow, spacing);
    }
    let pixel_span = max(1e-6, 2.0 * abs((view.clip_from_world * vec4f(position,1.0)).w)
        / (size.y * abs(view.clip_from_view[1][1])));
    let receiver = Receiver(id.xy, surface, position, wo, normal, footprint.plane_normal,
        max(1e-6, 0.001 * distance(view.world_position, position)), slope,
        (2.0 + spacing) * pixel_span / max(abs(dot(wo,normal)),0.1));

    // The filtered diffuse light changes by a small fraction over one lighting
    // cell, so one pixel per cell filters it and the other pixels of the cell
    // that show the same surface use that pixel's result.
    let anchor = cell_pixel(id.xy);
    let shares_diffuse = has_diffuse && any(anchor != id.xy) && filters_same_diffuse(anchor, receiver, size);
    let filters_diffuse = has_diffuse && !shares_diffuse;

    var prior = no_prior();
    // The pixel that showed this surface point in the previous frame.
    var previous_pixel = vec2i(id.xy);
    if established && (filters_diffuse || has_specular) {
        let q = vec2i(round(vec2f(id.xy) - size * textureLoad(motion, pixel, 0).xy));
        previous_pixel = q;
        if all(q >= vec2i(0)) && all(q < vec2i(size)) {
            let guide = textureLoad(previous_guides, q, 0);
            if guide.x == 0u && guide.y != 0u && guide.z == COPIED {
                // This pixel copied its lighting in the previous frame. Its
                // history is read from the pixel that was traced in its own
                // cell, so a pixel at rest reads the same cell every frame.
                // The copied pixel lies one pixel to the same side in every
                // frame; reading it moved the history one pixel per frame
                // and a reflection 4 to 6 pixels. It is read only for a part
                // that the cell's traced pixel does not supply.
                if guide.w != 0u {
                    prior = prior_at(source_pixel(guide.w, u32(size.x)), receiver, size, filters_diffuse, has_specular);
                }
                let lacks_diffuse = filters_diffuse && prior.diffuse.a == 0.0;
                let lacks_specular = has_specular && prior.specular.a == 0.0;
                if lacks_diffuse || lacks_specular {
                    let copied = prior_at(source_pixel(guide.y, u32(size.x)), receiver, size, lacks_diffuse, lacks_specular);
                    if lacks_diffuse {
                        prior.diffuse = copied.diffuse;
                        prior.diffuse_moments = copied.diffuse_moments;
                    }
                    if prior.occluder < 0.0 { prior.occluder = copied.occluder; }
                    if lacks_specular {
                        prior.specular = copied.specular;
                        prior.specular_moments = copied.specular_moments;
                    }
                }
            } else {
                prior = prior_at(vec2u(q), receiver, size, filters_diffuse, has_specular);
            }
        }
    }

    // The diffuse disc lies on the surface and reaches OCCLUDER_REACH times
    // the occluder distance. On screen it is an ellipse: shorter by the cosine
    // between the normal and the direction to the camera along the screen
    // direction in which the surface tilts away. A pixel that filters diffuse
    // light without a history takes the distance from its own occluder sample
    // of this frame. Every radius is at least 2 lighting cells.
    var own_occluder = vec2f(0.0);
    if filters_diffuse && words.w != NO_RAY { own_occluder = vec2f(bitcast<f32>(words.w), 1.0); }
    var closeness = prior.occluder;
    if closeness < 0.0 && own_occluder.y > 0.0 { closeness = pixel_span * own_occluder.x; }
    let facing = dot(wo, normal);
    let tilt = (view.view_from_world * vec4f(normal - facing * wo, 0.0)).xy;
    var limit = OccluderLimit(established, previous_pixel - vec2i(id.xy), vec2f(1.0, 0.0),
        vec2f(max(abs(facing), 0.1), 1.0), vec2f(min(wide, 2.0 * spacing), wide));
    if dot(tilt, tilt) > 1e-6 { limit.axis = normalize(vec2f(tilt.x, -tilt.y)); }
    let diffuse_axis = limit.axis;
    let diffuse_radii = occluder_radii(limit, closeness);
    // A specular lobe that covers the whole diffuse disc is averaged over that
    // disc, and one loop then serves both parts. A narrower lobe keeps its own
    // ellipse, with no radius longer than the diffuse disc's longer radius.
    if has_specular {
        if all(footprint.radii >= vec2f(diffuse_radii.y)) {
            footprint.axis = diffuse_axis;
            footprint.radii = diffuse_radii;
        } else {
            footprint.radii = min(footprint.radii, vec2f(diffuse_radii.y));
        }
    }
    let merged = filters_diffuse && has_specular && all(footprint.radii == diffuse_radii)
        && all(footprint.axis == diffuse_axis);

    // A converged part splits its 32 positions across two frames. A new
    // surface or a lighting change draws all of them.
    let halves_diffuse = halves(spacing, prior.diffuse, prior.diffuse_moments, log_luma(measured.diffuse));
    let halves_specular = halves(spacing, prior.specular, prior.specular_moments, log_luma(measured.specular));
    var gathered = Gathered(first_sample(measured.diffuse), first_sample(measured.specular), own_occluder);
    if filters_diffuse {
        gathered = gather(gathered, receiver, size, diffuse_axis, diffuse_radii,
            halves_diffuse && (halves_specular || !merged), true, merged, limit);
    }
    if has_specular && !merged {
        gathered = gather(gathered, receiver, size, footprint.axis, footprint.radii, halves_specular, false, true, limit);
    }

    var diffuse_value = vec4f(0.0);
    var diffuse_moments = vec2f(0.0);
    // Occluder closeness stored with the filtered diffuse light: this frame's
    // weighted mean, averaged with the history over the same frames.
    var stored_closeness = -1.0;
    if shares_diffuse {
        diffuse_value = shared_diffuse(vec2i(anchor) - vec2i(id.xy));
    } else if has_diffuse {
        let filtered = accumulate(gathered.diffuse, prior.diffuse, prior.diffuse_moments, lighting_kept);
        diffuse_value = filtered.value;
        diffuse_moments = filtered.moments;
        if gathered.occluder.y > 0.0 { stored_closeness = pixel_span * gathered.occluder.x / gathered.occluder.y; }
        if prior.occluder >= 0.0 {
            stored_closeness = select(mix(stored_closeness, prior.occluder, 1.0 - 1.0 / filtered.value.a),
                prior.occluder, stored_closeness < 0.0);
        }
    }
    var specular_value = vec4f(0.0);
    var specular_moments = vec2f(0.0);
    if has_specular {
        let filtered = accumulate(gathered.specular, prior.specular, prior.specular_moments, lighting_kept);
        specular_value = filtered.value;
        specular_moments = filtered.moments;
    }
    textureStore(diffuse, id.xy, diffuse_value);
    textureStore(specular, id.xy, specular_value);
    textureStore(guides, id.xy, vec4u((bitcast<u32>(depth) & GUIDE_DEPTH) | occluder_code(stored_closeness),
        pack2x16float(vec2f(diffuse_moments.x, specular_moments.x)), surface.a,
        deviation_code(diffuse_moments) | (deviation_code(specular_moments) << 8u)
            | ((surface.r >> 24u) << 16u) | (lobe_code(surface) << 24u)));
}
