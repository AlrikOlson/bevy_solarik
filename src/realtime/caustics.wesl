import bevy_render::utils::octahedral_decode;
import bevy_solarik::scene::brdf::{evaluate_diffuse_brdf, view_facing_normal};
import bevy_solarik::scene::raytracing_scene_bindings::{ResolvedMaterial, sky_light, MATERIAL_FLAG_SOLID_DIELECTRIC};

// One packet carries power. Its density on the hit surface already includes projected area.
const PHOTON_SIDE: u32 = 256u;
const BUCKETS: u32 = 32768u;
struct Photon {
    position: vec3f,
    link_and_width: u32,
    power: vec3f,
    directions: u32,
}
struct PhotonMap {
    support_mask: u32,
    heads: array<u32, BUCKETS>,
    photons: array<Photon>,
}
@group(1) @binding(40) var<storage, read> caustics: PhotonMap;

fn kernel_radius() -> f32 {
    return max(1e-6, length(sky_light.solid_max.xyz - sky_light.solid_min.xyz) / 64.0);
}
fn grid_position(point: vec3f, radius: f32) -> vec3f {
    return (point - sky_light.solid_min.xyz) / (2.0 * radius);
}
// The upper byte encodes the kernel radius in [1, 3] base radii. The lower
// 24 bits address a packet. Each hash level covers its largest disk in eight cells.
const LINK_MASK: u32 = 0x00ffffffu;
fn width_level(width: u32) -> u32 {
    return select(0u, 1u, width > 63u);
}
fn level_radius(radius: f32, level: u32) -> f32 {
    return radius * select(1.5, 3.0, level != 0u);
}
fn bucket(cell: vec3i, level: u32) -> u32 {
    let p = bitcast<vec3u>(cell);
    return ((p.x * 73856093u) ^ (p.y * 19349663u) ^ (p.z * 83492791u) ^ (level * 2654435761u)) & (BUCKETS - 1u);
}

fn has_focused_sunlight() -> bool {
    return sky_light.directional_light_count != 0u && (sky_light.material_transport_flags & MATERIAL_FLAG_SOLID_DIELECTRIC) != 0u
        && caustics.support_mask != 0u;
}

fn focused_sunlight(point: vec3f, shading_normal: vec3f, wo: vec3f, material: ResolvedMaterial) -> vec3f {
    if material.metallic >= 1.0 || !has_focused_sunlight() { return vec3f(0.0); }
    let normal = view_facing_normal(shading_normal, wo);
    let radius = kernel_radius();
    var color = vec3f(0.0);
    for (var level = 0u; level < 2u; level++) {
        if (caustics.support_mask & (1u << level)) == 0u { continue; }
        let cell_radius = level_radius(radius, level);
        let bottom = vec3i(floor(grid_position(point, cell_radius) - 0.5));
        for (var corner = 0u; corner < 8u; corner++) {
            let cell = bottom + vec3i(vec3u(corner, corner >> 1u, corner >> 2u) & vec3u(1u));
            var link = caustics.heads[bucket(cell, level)];
            while link != 0u {
                let photon = caustics.photons[link - 1u];
                link = photon.link_and_width & LINK_MASK;
                let width = photon.link_and_width >> 24u;
                if width_level(width) != level { continue; }
                let inverse_scale = 1.0 / (1.0 + f32(width) * (2.0 / 255.0));
                let delta = (photon.position - point) * (inverse_scale / radius);
                let r2 = dot(delta, delta);
                if r2 >= 1.0 { continue; }
                // Two cells in the neighborhood may collide in the hash table.
                if any(vec3i(floor(grid_position(photon.position, cell_radius))) != cell) { continue; }
                let dirs = unpack4x8unorm(photon.directions);
                let face = octahedral_decode(dirs.xy);
                if dot(normal, face) < 0.5 || abs(dot(delta, face)) > 0.15 { continue; }
                let wi = octahedral_decode(dirs.zw);
                let cosine = dot(face, wi);
                if cosine <= 0.0 { continue; }
                // Packet density already includes the incident geometric cosine.
                let weight = (1.0 - r2) * inverse_scale * inverse_scale / cosine;
                color += photon.power * weight * evaluate_diffuse_brdf(wo, wi, shading_normal, material);
            }
        }
    }
    // The quadratic disk kernel integrates to one over its surface area.
    return color * (2.0 / (3.14159265 * radius * radius));
}
