import bevy_solarik::realtime::opaque_sampling::NO_SCATTERING_SAMPLE;
import bevy_solarik::realtime::camera_visibility::{hides_raster, HAS_CAMERA_HITS};
import bevy_pbr::deferred::types::unpack_24bit_normal;
import bevy_pbr::prepass::bindings::PreviousViewUniforms;
import bevy_render::utils::octahedral_decode;
import bevy_render::view::View;
import bevy_solarik::realtime::gbuffer_utils::{reconstruct_world_position, camera_outgoing};

@group(0) @binding(0) var hdr: texture_storage_2d<rgba16float, read_write>;
@group(0) @binding(1) var surfaces: texture_2d<u32>;
@group(0) @binding(2) var depths: texture_depth_2d;
@group(0) @binding(3) var motion: texture_2d<f32>;
@group(0) @binding(4) var previous_signal: texture_2d<f32>;
@group(0) @binding(5) var previous_guides: texture_2d<u32>;
@group(0) @binding(6) var signal: texture_storage_2d<rgba16float, read_write>;
@group(0) @binding(7) var guides: texture_storage_2d<rgba32uint, write>;
@group(0) @binding(8) var<uniform> view: View;
@group(0) @binding(9) var<uniform> previous: PreviousViewUniforms;
@group(0) @binding(10) var camera_hits: texture_2d<u32>;
@group(0) @binding(11) var samples: texture_2d<u32>;
@group(0) @binding(12) var<uniform> sky_revisions: vec2u;
var<immediate> flags: u32;

fn donor(pixel: vec2u) -> u32 {
    if (flags & 0x20000000u) == 0u { return 0u; }
    return textureLoad(samples, pixel, 0).x;
}

fn source_pixel(address: u32, width: u32) -> vec2u {
    let i = address - 1u;
    return vec2u(i % width, i / width);
}

fn hidden(pixel: vec2u) -> bool {
    if (flags & HAS_CAMERA_HITS) == 0u { return false; }
    return hides_raster(textureLoad(camera_hits, pixel, 0));
}

fn normal_of(packed: u32) -> vec3f { return octahedral_decode(unpack_24bit_normal(packed)); }
fn material_key(s: vec4u) -> u32 {
    return ((s.r ^ (s.b * 0x9e3779b9u)) * 0x85ebca6bu) ^ (s.a >> 24u);
}
fn log_luma(color: vec3f) -> f32 {
    return log2(1.0 + max(0.0, dot(color, vec3f(0.2126, 0.7152, 0.0722))));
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
        if depth == 0.0 || other.r != material.r || other.b != material.b || other.g != material.g
            || (other.a >> 24u) != (material.a >> 24u) { continue; }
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

@compute @workgroup_size(8, 8)
fn reconstruct(@builtin(global_invocation_id) id: vec3u) {
    let size = vec2f(textureDimensions(signal));
    if any(id.xy >= vec2u(size)) { return; }
    let address = donor(id.xy);
    if address != 0u {
        textureStore(signal, id.xy, vec4f(0.0));
        let old = select(vec4u(0u, address, 0xffffffffu, 0u), vec4u(0u), address == NO_SCATTERING_SAMPLE);
        textureStore(guides, id.xy, old);
        return;
    }
    let offset = vec2u(view.main_pass_viewport.xy);
    let pixel = offset + id.xy;
    let depth = textureLoad(depths, pixel, 0);
    let surface = textureLoad(surfaces, pixel, 0);
    let raw = textureLoad(hdr, pixel).rgb / view.exposure;
    let roughness = unpack4x8unorm(surface.r).a;
    let slope = roughness * roughness;
    // A new history draws over a larger part of the projected rough lobe.
    // Established histories can recover the same energy with a smaller radius.
    let established = (flags & 1u) != 0u && sky_revisions.x == sky_revisions.y;
    let spacing = f32(max(1u, (flags >> 16u) & 7u));
    let radius = min(spacing * select(28.0, 14.0, established),
        select(0.18, 0.125, established) * slope * abs(view.clip_from_view[1][1]) * size.y);
    // No primary surface guides exist for sky. Emission and sharp reflections
    // retain their measured native texture and silhouette.
    if depth == 0.0 || hidden(id.xy) || surface.g != 0u || radius < 1.5 || slope <= 0.0225
        || !all(raw >= vec3f(0.0)) || !all(raw < vec3f(65000.0)) {
        textureStore(signal, id.xy, vec4f(0.0));
        textureStore(guides, id.xy, vec4u(0u));
        return;
    }

    let position = reconstruct_world_position(id.xy, depth, size, view.world_from_clip);
    let wo = camera_outgoing(position, view.view_from_world, view.clip_from_view);
    let normal = normal_of(surface.a);
    let plane_tolerance = max(1e-6, 0.001 * distance(view.world_position, position));
    let footprint = filter_footprint(id.xy, vec2u(size), surface, position, normal, slope, radius, spacing);
    let rotation = mat2x2f(footprint.axis, vec2f(-footprint.axis.y, footprint.axis.x));
    let key = material_key(surface);
    let luminance = log_luma(raw);
    var moments = vec2f(luminance, luminance * luminance);
    var sum = raw;
    var total = 1.0;
    let phase = 6.2831853 * fract(dot(vec2f(id.xy), vec2f(0.75487767, 0.56984029)));
    var direction = vec2f(cos(phase), sin(phase));
    for (var i = 0u; i < 32u; i++) {
        let r2 = (f32(i) + 0.5) / 32.0;
        let q = vec2i(id.xy) + vec2i(round(rotation * (footprint.radii * sqrt(r2) * direction)));
        direction = vec2f(dot(direction, vec2f(-0.7373689,-0.6754903)),
                          dot(direction, vec2f(0.6754903,-0.7373689)));
        if any(q < vec2i(0)) || any(q >= vec2i(size)) || all(q == vec2i(id.xy)) { continue; }
        if hidden(vec2u(q)) { continue; }
        let sample_pixel = offset + vec2u(q);
        let other = textureLoad(surfaces, sample_pixel, 0);
        if other.r != surface.r || other.b != surface.b || other.g != 0u || (other.a >> 24u) != (surface.a >> 24u) { continue; }
        let d = textureLoad(depths, sample_pixel, 0);
        if d == 0.0 { continue; }
        let point = reconstruct_world_position(vec2u(q), d, size, view.world_from_clip);
        if abs(dot(point - position, footprint.plane_normal)) > plane_tolerance { continue; }
        let angle = length(camera_outgoing(point, view.view_from_world, view.clip_from_view) - wo) + 2.0 * length(normal_of(other.a) - normal);
        let weight = (1.0 - 0.75 * r2) * saturate(1.0 - angle / slope);
        let sample_rgb = textureLoad(hdr, sample_pixel).rgb / view.exposure;
        if !all(sample_rgb >= vec3f(0.0)) || !all(sample_rgb < vec3f(65000.0)) { continue; }
        let y = log_luma(sample_rgb);
        sum += weight * sample_rgb;
        moments += weight * vec2f(y, y*y);
        total += weight;
    }
    var color = sum / total;
    moments /= total;
    var count = 1.0;
    if established {
        var q = vec2i(round(vec2f(id.xy) - size * textureLoad(motion, pixel, 0).xy));
        if all(q >= vec2i(0)) && all(q < vec2i(size)) {
            var guide = textureLoad(previous_guides, q, 0);
            if guide.x == 0u && guide.y != 0u && guide.z == 0xffffffffu {
                q = vec2i(source_pixel(guide.y, u32(size.x)));
                guide = textureLoad(previous_guides, q, 0);
            }
            let saved = textureLoad(previous_signal, q, 0);
            if guide.x != 0u && guide.y == key && saved.a >= 1.0 {
                let old_point = reconstruct_world_position(vec2u(q), bitcast<f32>(guide.x), size, previous.world_from_clip);
                let old_wo = camera_outgoing(old_point, previous.view_from_world, previous.clip_from_view);
                let angle = length(old_wo - wo) + 2.0 * length(normal_of(guide.z) - normal);
                let pixel_span = max(1e-6, 2.0 * abs((view.clip_from_world * vec4f(position,1.0)).w)
                    / (size.y * abs(view.clip_from_view[1][1])));
                if abs(dot(old_point - position, footprint.plane_normal)) <= plane_tolerance
                    && length(old_point-position) <= (2.0 + spacing) * pixel_span / max(abs(dot(wo,normal)),0.1) && angle < 0.5 * slope {
                    let old = unpack2x16float(guide.w);
                    let variance = max(moments.y - moments.x*moments.x,0.0)
                        + max(old.y - old.x*old.x,0.0);
                    // An abrupt local radiance change shortens history even
                    // when the screen-space depth and surface still agree.
                    let confidence = saturate(1.0 - abs(old.x-moments.x) / max(0.02,3.0*sqrt(variance)));
                    count += min(saved.a,15.0) * confidence;
                    color = mix(color, saved.rgb, 1.0 - 1.0/count);
                    moments = mix(moments,old,1.0 - 1.0/count);
                }
            }
        }
    }
    textureStore(signal, id.xy, vec4f(color, count));
    textureStore(guides, id.xy, vec4u(bitcast<u32>(depth),key,surface.a,pack2x16float(moments)));
}

// A new dispatch publishes the finished signal after all raw neighbors have
// been read. Optical transport resolves its own directional lighting.
@compute @workgroup_size(8, 8)
fn publish(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= textureDimensions(signal)) { return; }
    let address = donor(id.xy);
    if address == NO_SCATTERING_SAMPLE { return; }
    var source = id.xy;
    if address != 0u { source = source_pixel(address, textureDimensions(signal).x); }
    let value = textureLoad(signal,source);
    if value.a == 0.0 { return; }
    let pixel = vec2u(view.main_pass_viewport.xy) + id.xy;
    let measured = textureLoad(hdr,pixel);
    textureStore(hdr,pixel,vec4f(value.rgb * view.exposure,measured.a));
}
