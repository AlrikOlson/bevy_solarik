// Subsurface scattering inside a closed opaque mesh, as a volumetric random
// walk between the point where light enters and the point where it leaves
// (Chiang, Kutz and Burley 2016). The walk is a port of Blender Cycles'
// "Random Walk" method (kernel/integrator/subsurface_random_walk.h), so its
// renders are a direct reference:
// - The surface colour C is the half-space multiple-scattering colour. The
//   material's medium holds the extinction per metre (1/radius per channel)
//   and the entry IOR. Its anisotropy is the Henyey–Greenstein g.
// - After the first segment, the walk picks between ordinary phase-function
//   sampling and directions and distances that favour the entry surface or the
//   opposite surface (Dwivedi sampling; Křivánek and d'Eon 2014, Meng, Hanika
//   and Dachsbacher 2016). Multiple importance sampling (MIS) with the balance
//   heuristic combines the three strategies and the three colour channels.
import bevy_solarik::scene::raytracing_scene_bindings::{
    tlas, materials, material_ids, ResolvedMaterial, ResolvedRayHitFull, resolve_triangle_data_full
};
import bevy_pbr::render::utils::{rand_f, rand_vec2f};
import bevy_render::maths::{PI, PI_2, orthonormalize};

enable wgpu_ray_query;

// Bounces before the walk uses an isotropic medium with the same reduced
// scattering coefficient σs(1 − g) (the similarity relation), as in Cycles.
const SUBSURFACE_SIMILARITY_BOUNCES = 9u;
const SUBSURFACE_MAX_BOUNCES = 256u;
// An albedo below 0.2 is raised to 0.2 and the walk's weight is multiplied by
// albedo / 0.2. This keeps the Dwivedi distance finite, as in Cycles.
const SUBSURFACE_MIN_ALBEDO = 0.2;
const SUBSURFACE_MIN_THROUGHPUT = 1e-6;
const SUBSURFACE_NO_PRIMITIVE = 0xffffffffu;

// Single-scattering albedo for colour C and Henyey–Greenstein anisotropy g:
// the inverse of van de Hulst's half-space relation (d'Eon, "A Hitchhiker's
// Guide to Multiple Scattering", eq. 53.7), as in OpenPBR 1.1 and Cycles.
// Mirrored in subsurface.rs.
fn single_scattering_albedo(colour: vec3f, anisotropy: f32) -> vec3f {
    let c = clamp(colour, vec3f(0.0), vec3f(1.0));
    let s = 4.09712 + 4.20863 * c - sqrt(9.59217 + 41.6808 * c + 17.7126 * c * c);
    let s2 = s * s;
    return clamp((1.0 - s2) / (1.0 - anisotropy * s2), vec3f(0.0), vec3f(0.999999));
}

// Henyey–Greenstein density per steradian of the cosine between the old and
// the new propagation direction.
fn henyey_greenstein(cosine: f32, g: f32) -> f32 {
    if abs(g) < 1e-3 { return 1.0 / (4.0 * PI); }
    let f = 1.0 + g * (g - 2.0 * cosine);
    return (1.0 - g * g) / (4.0 * PI * f * sqrt(max(f, 0.0)));
}

// The unit vector at `cosine` from `axis` and azimuth 2π·u.
fn direction_about(axis: vec3f, cosine: f32, u: f32) -> vec3f {
    let c = clamp(cosine, -1.0, 1.0);
    let s = sqrt(max(1.0 - c * c, 0.0));
    let phi = PI_2 * u;
    return orthonormalize(axis) * vec3f(s * cos(phi), s * sin(phi), c);
}

fn sample_henyey_greenstein(direction: vec3f, g: f32, u: vec2f) -> vec3f {
    var cosine = 1.0 - 2.0 * u.x;
    if abs(g) >= 1e-3 {
        let k = (1.0 - g * g) / (1.0 - g * cosine);
        cosine = (1.0 + g * g - k * k) / (2.0 * g);
    }
    return direction_about(direction, cosine, u.y);
}

// GGX microfacet normal with the density of the normals visible from `wo`
// (tangent frame, z along the surface normal), for GGX alpha `roughness`.
// Spherical-cap method of Dupuy and Benyoub 2023. Unlike `sample_ggx_vndf`,
// this keeps microfacets whose reflection would point below the surface,
// because the entry refracts.
fn sample_visible_normal(wo: vec3f, roughness: f32, u: vec2f) -> vec3f {
    let stretched = normalize(vec3f(wo.xy * roughness, wo.z));
    let z = fma(1.0 - u.y, 1.0 + stretched.z, -stretched.z);
    let s = sqrt(max(1.0 - z * z, 0.0));
    let phi = PI_2 * u.x;
    let h = vec3f(s * cos(phi), s * sin(phi), z) + stretched;
    return normalize(vec3f(h.xy * roughness, max(h.z, 1e-7)));
}

// Direction into the material after refraction through one GGX microfacet of
// the surface seen from `wo`. Zero when it does not cross the geometric
// surface. As in Cycles, the interface's transmittance is not applied here:
// `subsurface_entry_weight` applies it.
fn subsurface_entry_direction(wo: vec3f, normal: vec3f, geometric_normal: vec3f, roughness: f32, ior: f32, u: vec2f) -> vec3f {
    if dot(normal, wo) <= 0.0 { return vec3f(0.0); }
    let basis = orthonormalize(normal);
    let h = basis * sample_visible_normal(transpose(basis) * wo, roughness, u);
    let cosine = dot(h, wo);
    let eta = 1.0 / clamp(ior, 1.01, 3.8);
    let root = max(sqrt(max(1.0 - eta * eta * (1.0 - cosine * cosine), 0.0)), 1e-7);
    let direction = (eta * cosine - root) * h - eta * wo;
    if dot(geometric_normal, direction) >= 0.0 { return vec3f(0.0); }
    return normalize(direction);
}

struct WalkHit {
    found: bool,
    t: f32,
    primitive: u32,
    barycentrics: vec2f,
}

// Closest triangle of instance `slot` along the ray, other than `excluded`.
// Every other instance is transparent to the walk.
fn walk_intersection(slot: u32, excluded: u32, origin: vec3f, direction: vec3f, maximum: f32) -> WalkHit {
    var query: ray_query;
    rayQueryInitialize(&query, tlas, RayDesc(RAY_FLAG_FORCE_NO_OPAQUE, 1u, 0.0, maximum, origin, direction));
    while rayQueryProceed(&query) {
        let candidate = rayQueryGetCandidateIntersection(&query);
        if candidate.kind == RAY_QUERY_INTERSECTION_TRIANGLE && candidate.instance_custom_data == slot
            && candidate.primitive_index != excluded {
            rayQueryConfirmIntersection(&query);
        }
    }
    let hit = rayQueryGetCommittedIntersection(&query);
    return WalkHit(hit.kind == RAY_QUERY_INTERSECTION_TRIANGLE, hit.t, hit.primitive_index, hit.barycentrics);
}

struct SubsurfaceWalk {
    // Weight of the exit relative to the entry, per channel. Zero when the
    // walk was absorbed or reached the bounce limit.
    throughput: vec3f,
    position: vec3f,
    // Direction of the last segment, which crosses the exit surface outwards.
    direction: vec3f,
    exit: WalkHit,
}

// Free-flight density at distance t, or the probability of flying past t when
// the segment ends on the surface.
fn flight_density(extinction: vec3f, t: f32, surface: bool) -> vec3f {
    let transmittance = exp(-extinction * t);
    return select(extinction * transmittance, transmittance, surface);
}

fn max_component(v: vec3f) -> f32 { return max(v.x, max(v.y, v.z)); }

// Walk from `entry` along `direction` until the path crosses a triangle of
// instance `slot`. `normal` is the shading normal at the entry, facing out.
fn random_walk(slot: u32, primitive: u32, entry: vec3f, normal: vec3f, direction: vec3f, colour: vec3f,
        extinction: vec3f, anisotropy: f32, rng: ptr<function, u32>) -> SubsurfaceWalk {
    var walk = SubsurfaceWalk(vec3f(0.0), entry, direction, WalkHit(false, 0.0, 0u, vec2f(0.0)));
    var albedo = single_scattering_albedo(colour, anisotropy);
    var throughput = select(vec3f(1.0), albedo / SUBSURFACE_MIN_ALBEDO, albedo < vec3f(SUBSURFACE_MIN_ALBEDO));
    albedo = max(albedo, vec3f(SUBSURFACE_MIN_ALBEDO));

    // Diffusion length of the highest albedo, in mean free paths (d'Eon and
    // Křivánek 2020, eq. 67). Cycles uses the highest channel for all three.
    let peak = max_component(albedo);
    let diffusion = 1.0 / sqrt(1.0 - pow(peak, 2.44294 - 0.0215813 * peak + 0.578637 / peak));
    if !(diffusion > 1.0) { return walk; }
    let phase_log = log((diffusion + 1.0) / (diffusion - 1.0));
    let initial_guided_fraction = 1.0 - max(0.5, pow(abs(anisotropy), 0.125));
    let initial_scattering = extinction * albedo;
    let similar_scattering = initial_scattering * (1.0 - anisotropy);
    let similar_extinction = extinction - initial_scattering + similar_scattering;

    var position = entry;
    var d = direction;
    var have_opposite = false;
    var opposite_distance = 0.0;
    for (var bounce = 0u; bounce < SUBSURFACE_MAX_BOUNCES; bounce++) {
        let similar = bounce > SUBSURFACE_SIMILARITY_BOUNCES;
        let g = select(anisotropy, 0.0, similar);
        let guided_fraction = select(initial_guided_fraction, 0.75, similar);
        let sigma_t = select(extinction, similar_extinction, similar);
        let sigma_s = select(initial_scattering, similar_scattering, similar);

        // The channel that sets the distance is chosen in proportion to its
        // weight times its albedo.
        let weights = abs(throughput * albedo);
        let total = weights.x + weights.y + weights.z;
        let channel_pdf = select(vec3f(1.0 / 3.0), weights / total, total > 1e-30);
        let u_channel = rand_f(rng);
        var sample_extinction = sigma_t.z;
        if u_channel < channel_pdf.x { sample_extinction = sigma_t.x; }
        else if u_channel < channel_pdf.x + channel_pdf.y { sample_extinction = sigma_t.y; }
        let u_distance = min(rand_f(rng), 0.99999994);

        var backward_fraction = 0.0;
        var forward_pdf_factor = 0.0;
        var forward_stretching = 1.0;
        var backward_pdf_factor = 0.0;
        var backward_stretching = 1.0;
        // The first segment keeps the refracted direction.
        if bounce > 0u {
            let guided = rand_f(rng) < guided_fraction;
            var guide_backward = false;
            if have_opposite {
                // Depth below the entry's tangent plane, within the distance
                // to the parallel plane through the opposite surface point.
                let x = clamp(dot(position - entry, -normal), 0.0, opposite_distance);
                backward_fraction = 1.0 / (1.0 + exp((opposite_distance - 2.0 * x) / diffusion));
                guide_backward = rand_f(rng) < backward_fraction;
            }
            let u = rand_vec2f(rng);
            var cosine: f32;
            var phase_pdf: f32;
            if guided {
                // Cosine to the entry normal: towards the entry surface, or
                // away from it towards the opposite surface.
                cosine = diffusion - (diffusion + 1.0) * exp(-u.x * phase_log);
                if guide_backward { cosine = -cosine; }
                let next = direction_about(normal, cosine, u.y);
                phase_pdf = henyey_greenstein(dot(d, next), g);
                d = next;
            } else {
                let next = sample_henyey_greenstein(d, g, u);
                phase_pdf = henyey_greenstein(dot(d, next), g);
                cosine = dot(next, normal);
                d = next;
            }
            // Ratio of the guided to the phase-function direction density.
            forward_pdf_factor = 1.0 / (PI_2 * (diffusion - cosine) * phase_log * phase_pdf);
            backward_pdf_factor = 1.0 / (PI_2 * (diffusion + cosine) * phase_log * phase_pdf);
            forward_stretching = 1.0 - cosine / diffusion;
            backward_stretching = 1.0 + cosine / diffusion;
            if guided { sample_extinction *= select(forward_stretching, backward_stretching, guide_backward); }
        }

        var t = -log(1.0 - u_distance) / sample_extinction;
        // The first ray looks 10 mean free paths ahead for an opposite surface.
        var maximum = t;
        if bounce == 0u { maximum = max(t, 10.0 / min(sigma_t.x, min(sigma_t.y, sigma_t.z))); }
        let hit = walk_intersection(slot, select(SUBSURFACE_NO_PRIMITIVE, primitive, bounce == 0u), position, d, maximum);
        var exits = hit.found;
        if bounce == 0u {
            if hit.found {
                have_opposite = true;
                opposite_distance = dot(position + hit.t * d - entry, -normal);
            }
            exits = hit.found && hit.t < t;
        }
        if exits { t = hit.t; }
        position += t * d;

        var pdf = flight_density(sigma_t, t, exits);
        if bounce > 0u {
            var guided_pdf = flight_density(forward_stretching * sigma_t, t, exits);
            if have_opposite {
                let backward_pdf = flight_density(backward_stretching * sigma_t, t, exits);
                guided_pdf = mix(guided_pdf * forward_pdf_factor, backward_pdf * backward_pdf_factor, backward_fraction);
            } else {
                guided_pdf *= forward_pdf_factor;
            }
            pdf = mix(pdf, guided_pdf, guided_fraction);
        }
        let density = dot(channel_pdf, pdf);
        if !(density > 0.0) { break; }
        let transmittance = exp(-sigma_t * t);
        throughput *= select(sigma_s * transmittance, transmittance, exits) / density;
        if exits {
            walk.throughput = throughput;
            walk.position = position;
            walk.direction = d;
            walk.exit = hit;
            return walk;
        }
        if max_component(throughput) < SUBSURFACE_MIN_THROUGHPUT { break; }
    }
    return walk;
}

struct SubsurfaceExit {
    // Weight of the exit relative to the entry. Zero when no light leaves.
    throughput: vec3f,
    // The exit point. Its normals face the side the walk left towards.
    surface: ResolvedRayHitFull,
}

// Carry the diffuse share of light that reached `position` on instance
// `slot` from `wo` to the point where it leaves the material. `normal` is the
// shading normal facing `wo`, and `geometric_normal` the triangle's normal on
// the same side.
fn subsurface_walk(slot: u32, primitive: u32, position: vec3f, normal: vec3f, geometric_normal: vec3f,
        wo: vec3f, material: ResolvedMaterial, rng: ptr<function, u32>) -> SubsurfaceExit {
    var exit: SubsurfaceExit;
    let medium = materials[material_ids[slot]];
    let direction = subsurface_entry_direction(wo, normal, geometric_normal, material.roughness, medium.medium.w, rand_vec2f(rng));
    if all(direction == vec3f(0.0)) { return exit; }
    let walk = random_walk(slot, primitive, position, normal, direction, material.base_color,
        medium.medium.xyz, medium.anisotropy, rng);
    if !walk.exit.found { return exit; }
    let b = walk.exit.barycentrics;
    var surface = resolve_triangle_data_full(slot, walk.exit.primitive, vec3f(1.0 - b.x - b.y, b));
    let side = select(-1.0, 1.0, dot(surface.triangle_world_normal, walk.direction) >= 0.0);
    surface.world_normal *= side;
    surface.geometric_world_normal *= side;
    surface.triangle_world_normal *= side;
    exit.throughput = walk.throughput;
    exit.surface = surface;
    return exit;
}
