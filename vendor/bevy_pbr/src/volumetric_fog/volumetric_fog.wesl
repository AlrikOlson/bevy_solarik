//! Integrate a finite medium up to the opaque scene depth.
import package::render::mesh_view_bindings::{globals, view};
import package::render::utils::interleaved_gradient_noise;
import package::render::view_transformations::{frag_coord_to_ndc, position_ndc_to_view, position_view_to_world};
import package::volumetric_fog::transmission::{unit_box_interval, mean_density};
import package::volumetric_fog::lighting::{volumetric_fog, density_texture, density_sampler, density_at, albedo, direct_source};
import package::volumetric_fog::light_grid::{Injection, inject_light, scatter_light, sample_grid, light_grid};

@if(MULTISAMPLED)
@group(1) @binding(1) var depth_texture: texture_depth_multisampled_2d;
@else
@group(1) @binding(1) var depth_texture: texture_depth_2d;

struct Vertex {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
}

@if(FOG_EYE) @vertex
fn vertex(vertex: Vertex) -> @builtin(position) vec4<f32> {
    return volumetric_fog.clip_from_local * vec4<f32>(vertex.position, 1.0);
}

@if(!FOG_EYE) @vertex
fn grid_vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}

@if(FOG_INJECTION) @fragment
fn inject(@builtin(position) position: vec4f) -> Injection {
    return inject_light(vec2u(position.xy));
}

@if(FOG_SCATTER) @fragment
fn scatter(@builtin(position) position: vec4f) -> @location(0) vec4f {
    return scatter_light(vec2u(position.xy));
}

@if(FOG_EYE) @fragment
fn fragment(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let uvw_from_world = volumetric_fog.uvw_from_world;
    let density_factor = volumetric_fog.density_factor;
    let absorption = volumetric_fog.absorption;
    let scattering = volumetric_fog.scattering;
    let step_count = max(volumetric_fog.step_count, 1u);
    // Unpack the view.

    // Reconstruct the finite world ray from the projection. Start an inside ray at
    // the eye, and stop at the opaque surface even when the near plane cuts the box.
    let xy = frag_coord_to_ndc(position).xy;
    let near = position_ndc_to_view(vec3f(xy, 1.0));
    let Rd_view = normalize(position_ndc_to_view(vec3f(xy, 0.5)) - near);
    let is_orthographic = view.clip_from_view[3].w == 1.0;
    let origin_view = select(vec3f(0.0), near - Rd_view * (near.z / Rd_view.z), is_orthographic);
    let origin = position_view_to_world(origin_view);
    let Rd_world = normalize((view.world_from_view * vec4f(Rd_view, 0.0)).xyz);
    let depth = textureLoad(depth_texture, vec2i(position.xy), 0);
    var limit = 3.4e38;
    if depth > 0.0 {
        let surface = position_view_to_world(position_ndc_to_view(vec3f(xy, depth)));
        limit = dot(surface - origin, Rd_world);
    }
    let p = (uvw_from_world * vec4f(origin, 1.0)).xyz;
    let d = (uvw_from_world * vec4f(Rd_world, 0.0)).xyz;
    let interval = unit_box_interval(p, d, limit);
    let metres = interval.y - interval.x;
    if !(metres > 0.0) || !(density_factor > 0.0) { return vec4f(0.0); }
    let sigma = max(absorption + scattering, 0.0) * density_factor;
    if sigma == 0.0 { return vec4f(0.0); }
    let entry_uvw = p + interval.x * d;
    // Pure absorption has no light source term. Evaluate the same column used by
    // a mirror or shadow ray, independently of the camera's scattering-step budget.
    if scattering == 0.0 {
        var mean = 1.0;
        @if(DENSITY_TEXTURE) {
            mean = mean_density(density_texture, density_sampler, volumetric_fog.filter_mode,
                entry_uvw + volumetric_fog.density_texture_offset, d * metres);
        }
        return vec4f(vec3f(0.0), 1.0 - exp(-sigma * metres * mean));
    }

    let step_size = metres / f32(step_count);
    let jitter = (interleaved_gradient_noise(position.xy, globals.frame_count) - 0.5) *
        clamp(volumetric_fog.jitter_strength, 0.0, step_size);
    let start = interval.x + 0.5 * step_size + jitter;
    var radiance = vec3f(0.0);
    var beam = 1.0;
    for (var i = 0u; i < step_count; i++) {
        let t = start + f32(i) * step_size;
        let uvw = p + t * d;
        let density = density_at(uvw);
        @if(SPARSE_FOG)
        if density == 0.0 { continue; }
        let segment = exp(-step_size * density * (absorption + scattering));
        @if(CACHED_FOG)
        let source = sample_grid(light_grid, uvw).rgb;
        @else
        let source = direct_source(uvw, origin + t * Rd_world, Rd_world,
            origin_view.z + t * Rd_view.z, position.xy, true).toward_eye;
        radiance += beam * (1.0 - segment) * source;
        beam *= segment;
        if beam < 0.0001 { break; }
    }
    let opacity = 1.0 - beam;
    let ambient = volumetric_fog.ambient_color * volumetric_fog.ambient_intensity * albedo();
    return vec4f(radiance + ambient * opacity, opacity);
}
