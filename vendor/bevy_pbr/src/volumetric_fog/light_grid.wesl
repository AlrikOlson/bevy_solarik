//! Spatially reusable light sources for a finite medium.
import package::volumetric_fog::lighting::{volumetric_fog, density_at, albedo, direct_source};
import package::volumetric_fog::transmission::unit_box_interval;
import package::render::mesh_view_bindings::view;

@group(2) @binding(0) var light_grid: texture_2d<f32>;
@group(2) @binding(1) var grid_sampler: sampler;
@group(2) @binding(2) var angular_grid: texture_2d<f32>;

const SLICES_PER_ROW = 8u;

fn lattice_point(pixel: vec2u) -> vec3f {
    let n = volumetric_fog.grid_side;
    let z = pixel.x / n + SLICES_PER_ROW * (pixel.y / n);
    return vec3f(vec3u(pixel % vec2u(n), z)) / f32(n - 1u);
}

fn slice_uv(z: u32, xy: vec2f, inverse_dims: vec2f) -> vec2f {
    let tile = vec2u(z % SLICES_PER_ROW, z / SLICES_PER_ROW);
    return (vec2f(tile * volumetric_fog.grid_side) + xy + 0.5) * inverse_dims;
}

fn sample_grid(image: texture_2d<f32>, uvw: vec3f) -> vec4f {
    let n = volumetric_fog.grid_side;
    let p = clamp(uvw, vec3f(0.0), vec3f(1.0)) * f32(n - 1u);
    let z = u32(p.z);
    let inverse_dims = 1.0 / vec2f(textureDimensions(image, 0));
    let a = textureSampleLevel(image, grid_sampler, slice_uv(z, p.xy, inverse_dims), 0.0);
    let b = textureSampleLevel(image, grid_sampler, slice_uv(min(z + 1u, n - 1u), p.xy, inverse_dims), 0.0);
    return mix(a, b, fract(p.z));
}

struct Injection {
    @location(0) direct: vec4f,
    @if(SECOND_ORDER) @location(1) angular: vec4f,
}

fn inject_light(pixel: vec2u) -> Injection {
    let uvw = lattice_point(pixel);
    let world = volumetric_fog.world_from_uvw * vec4f(uvw, 1.0);
    let pos = view.view_from_world * world;
    let clip = view.clip_from_view * pos;
    let ndc = clip.xy / max(1e-5, clip.w);
    let uv = ndc * vec2f(0.5, -0.5) + 0.5;
    let frag_xy = view.viewport.xy + clamp(uv * view.viewport.zw, vec2f(0.5), view.viewport.zw - 0.5);
    let ray = select(normalize(pos.xyz + vec3f(0.0, 0.0, -1e-12)),
                     vec3f(0.0, 0.0, -1.0), view.clip_from_view[3].w == 1.0);
    let eye_ray = normalize((view.world_from_view * vec4f(ray, 0.0)).xyz);
    let in_frustum = clip.w > 0.0 && all(abs(clip.xy) <= vec2f(clip.w)) && clip.z >= 0.0 && clip.z <= clip.w;
    let source = direct_source(uvw, world.xyz, eye_ray, pos.z, frag_xy, in_frustum);
    var result: Injection;
    result.direct = vec4f(source.toward_eye, 0.0);
    @if(SECOND_ORDER) {
        result.angular = vec4f(source.angular_mean, density_at(uvw) *
            (volumetric_fog.absorption + volumetric_fog.scattering));
    }
    return result;
}

// Transport first-scattered radiance from other locations to this collision.
// Each interval integrates a constant source against exponential extinction.
fn incident_from(uvw: vec3f, direction: vec3f) -> vec3f {
    let d = (volumetric_fog.uvw_from_world * vec4f(direction, 0.0)).xyz;
    let metres = max(0.0, unit_box_interval(uvw, d, 3.4e38).y);
    const STEPS = 8u;
    let ds = metres / f32(STEPS);
    var beam = 1.0;
    var radiance = vec3f(0.0);
    for (var j = 0u; j < STEPS; j++) {
        let sample = sample_grid(angular_grid, uvw + d * ((f32(j) + 0.5) * ds));
        let segment = exp(-sample.a * ds);
        radiance += beam * (1.0 - segment) * sample.rgb;
        beam *= segment;
    }
    return radiance;
}

fn scatter_light(pixel: vec2u) -> vec4f {
    let uvw = lattice_point(pixel);
    // Fourteen-point Lebedev quadrature, normalized to unit solid-angle average.
    const DIRS = array<vec3f, 14>(
        vec3f(1,0,0), vec3f(-1,0,0), vec3f(0,1,0), vec3f(0,-1,0), vec3f(0,0,1), vec3f(0,0,-1),
        vec3f(1,1,1), vec3f(-1,1,1), vec3f(1,-1,1), vec3f(-1,-1,1),
        vec3f(1,1,-1), vec3f(-1,1,-1), vec3f(1,-1,-1), vec3f(-1,-1,-1),
    );
    var incoming = vec3f(0.0);
    for (var i = 0u; i < 14u; i++) {
        let weight = select(0.075, 1.0 / 15.0, i < 6u);
        incoming += weight * incident_from(uvw, normalize(DIRS[i]));
    }
    return vec4f(textureLoad(light_grid, vec2i(pixel), 0).rgb + albedo() * incoming, 0.0);
}
