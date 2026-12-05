import bevy_render::maths::orthonormalize;
import bevy_render::utils::octahedral_decode;
import bevy_solarik::scene::brdf::{evaluate_diffuse_brdf, view_facing_normal};
import bevy_solarik::scene::raytracing_scene_bindings::{ResolvedMaterial, sky_light, MATERIAL_FLAG_SOLID_DIELECTRIC};

// The sun sends a 256 x 256 grid of paths. A partial reflection splits a path
// into two branches, so one launched path stores up to three records.
const PHOTON_SIDE: u32 = 256u;
const PATHS_PER_PHOTON: u32 = 3u;
const RECORDS: u32 = PHOTON_SIDE * PHOTON_SIDE * PATHS_PER_PHOTON;
const BUCKETS: u32 = 65536u;
// Hash level l holds records whose footprint support radius is at most
// BASE_SUPPORT * 2^l metres: 0.25 mm at level 0, 8.2 m at level 15.
const LEVELS: u32 = 16u;
const BASE_SUPPORT: f32 = 0.00025;
// The footprint is a Gaussian cut off at 3 standard deviations, which holds
// 1 - exp(-4.5) of its mass.
const CUTOFF_SQUARED: f32 = 9.0;
const CUTOFF_MASS: f32 = 0.98889;

// A record carries power, not irradiance. Its footprint on the receiver plane
// is the Gaussian with the inverse covariance `inverse_covariance` (xx, xy, yy)
// in the tangent basis of `orthonormalize(face)`; `density` is that Gaussian's
// normalization, 1 / (2 pi sqrt(det covariance) CUTOFF_MASS).
struct Photon {
    position: vec3f,
    // Hash level in the high 8 bits, bucket in the low 16 bits.
    level_and_bucket: u32,
    power: vec3f,
    directions: u32,
    inverse_covariance: vec3f,
    density: f32,
}
struct PhotonMap {
    support_mask: u32,
    // Per bucket: the number of its records, and the index in `photons` that
    // follows its last record. A bucket's records are consecutive.
    counts: array<u32, BUCKETS>,
    ends: array<u32, BUCKETS>,
    photons: array<Photon, RECORDS>,
}
@group(1) @binding(40) var<storage, read> caustics: PhotonMap;

fn level_support(level: u32) -> f32 {
    return BASE_SUPPORT * f32(1u << level);
}
// Cells are twice the level's support radius wide, so the 2 x 2 x 2 cells
// nearest a point hold every record whose footprint reaches the point.
fn level_cell(point: vec3f, level: u32) -> vec3f {
    return point / (2.0 * level_support(level));
}
fn bucket(cell: vec3i, level: u32) -> u32 {
    let p = bitcast<vec3u>(cell);
    return ((p.x * 73856093u) ^ (p.y * 19349663u) ^ (p.z * 83492791u) ^ (level * 2654435761u)) & (BUCKETS - 1u);
}
fn has_focused_sunlight() -> bool {
    return sky_light.directional_light_count != 0u && (sky_light.material_transport_flags & MATERIAL_FLAG_SOLID_DIELECTRIC) != 0u
        && caustics.support_mask != 0u;
}

// Irradiance that focused sunlight delivers to a surface at `point` facing
// `normal`: the sum of the footprints that reach the point. The footprint of a
// record already spreads its power over the receiver plane, so the sum needs
// no incident directions.
fn focused_irradiance(point: vec3f, normal: vec3f) -> vec3f {
    var irradiance = vec3f(0.0);
    if !has_focused_sunlight() { return irradiance; }
    var levels = caustics.support_mask;
    while levels != 0u {
        let level = firstTrailingBit(levels);
        levels &= levels - 1u;
        let bottom = vec3i(floor(level_cell(point, level) - 0.5));
        let support = level_support(level);
        for (var corner = 0u; corner < 8u; corner++) {
            let cell = bottom + vec3i(vec3u(corner, corner >> 1u, corner >> 2u) & vec3u(1u));
            let slot = bucket(cell, level);
            let end = caustics.ends[slot];
            for (var index = end - caustics.counts[slot]; index < end; index++) {
                // Read the rest of a record only if its position is within the
                // largest support of its level, widened by the largest height
                // above the receiver plane that the plane test below accepts.
                let position = caustics.photons[index].position;
                let delta = point - position;
                if dot(delta, delta) >= 1.0225 * support * support { continue; }
                if (caustics.photons[index].level_and_bucket >> 24u) != level { continue; }
                // Two cells may share a bucket.
                if any(vec3i(floor(level_cell(position, level))) != cell) { continue; }
                let face = octahedral_decode(unpack4x8unorm(caustics.photons[index].directions).xy);
                if dot(normal, face) < 0.5 { continue; }
                let basis = orthonormalize(face);
                let d = vec2f(dot(delta, basis[0]), dot(delta, basis[1]));
                let q = caustics.photons[index].inverse_covariance;
                let mahalanobis = q.x * d.x * d.x + 2.0 * q.y * d.x * d.y + q.z * d.y * d.y;
                if mahalanobis >= CUTOFF_SQUARED { continue; }
                // Off the receiver plane by more than 15% of the support radius:
                // the point lies on another surface.
                let half_trace = 0.5 * (q.x + q.z);
                let smallest_eigenvalue = half_trace - sqrt(max(0.0, half_trace * half_trace - (q.x * q.z - q.y * q.y)));
                let height = dot(delta, face);
                if height * height * smallest_eigenvalue > 0.0225 * CUTOFF_SQUARED { continue; }
                irradiance += caustics.photons[index].power * (caustics.photons[index].density * exp(-0.5 * mahalanobis));
            }
        }
    }
    return irradiance;
}

// Radiance that a surface sends toward `wo` from the focused sunlight
// `irradiance`. The field keeps no incident directions; the diffuse response
// uses normal incidence.
fn shade_focused(irradiance: vec3f, wo: vec3f, shading_normal: vec3f, material: ResolvedMaterial) -> vec3f {
    if material.metallic >= 1.0 || !any(irradiance > vec3f(0.0)) { return vec3f(0.0); }
    let normal = view_facing_normal(shading_normal, wo);
    return irradiance * evaluate_diffuse_brdf(wo, normal, shading_normal, material);
}

fn focused_sunlight(point: vec3f, shading_normal: vec3f, wo: vec3f, material: ResolvedMaterial) -> vec3f {
    if material.metallic >= 1.0 || !has_focused_sunlight() { return vec3f(0.0); }
    return shade_focused(focused_irradiance(point, view_facing_normal(shading_normal, wo)), wo, shading_normal, material);
}
