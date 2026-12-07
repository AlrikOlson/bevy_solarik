import bevy_pbr::render::utils::{rand_f, rand_u, rand_vec2f};
import bevy_render::maths::{PI_2, orthonormalize};
import bevy_solarik::realtime::direct_receiver::{DirectReceiver, light_target};
import bevy_solarik::scene::raytracing_scene_bindings::{light_sources, local_lights, directional_lights,
    sky_light, LocalLight, LIGHT_SOURCE_KIND_DIRECTIONAL};
import bevy_solarik::scene::sampling::{LightSample, ResolvedLightSample, resolve_light_sample,
    local_light_attenuation, LIGHT_SAMPLE_LOCAL, LIGHT_SAMPLE_DIRECTIONAL};

// Each candidate carries incident radiance times the inverse density in solid angle.
struct DirectSample {
    endpoint: vec4f,
    wi: vec3f,
    energy: vec3f,
    mesh_pdf: f32,
}

// The number of lights when every listed light of the scene gets its own
// shadow ray at each camera pixel: a light list of at most 3 directional,
// point and spot lights and nothing else. 0 for a scene with an emitting mesh
// or with more lights, whose listed lights reach a camera pixel through the
// light tiles and the reservoirs. A sky image that is sampled as a light
// (`scene/sky_light.wesl`) does not count: its light reaches a camera pixel
// through the reservoirs in either kind of scene.
fn analytic_light_count() -> u32 {
    let count = sky_light.local_light_count + sky_light.directional_light_count;
    return select(0u, count, count <= 3u && count == arrayLength(&light_sources));
}

// Uniform directions over the sphere's visible disk. Rationalized expressions
// retain the solid angle of distant lamps and the near hit of an adjacent lamp.
fn sample_sphere(light: LocalLight, position: vec3f, u: vec2f) -> DirectSample {
    let axis = light.position - position;
    let distance2 = dot(axis, axis);
    let radius2 = light.radius * light.radius;
    // An outward-emitting sphere illuminates only exterior receivers.
    if distance2 <= radius2 { return DirectSample(); }
    let distance = sqrt(distance2);
    let sin2_max = radius2 / distance2;
    let one_minus_cos_max = sin2_max / (1.0 + sqrt(1.0 - sin2_max));
    let delta = u.x * one_minus_cos_max;
    let sin2 = delta * (2.0 - delta);
    let phi = PI_2 * u.y;
    let wi = orthonormalize(axis / distance) * vec3f(sqrt(sin2) * vec2f(cos(phi), sin(phi)), 1.0 - delta);
    let t = (distance2 - radius2) /
        (distance * (1.0 - delta) + sqrt(max(0.0, radius2 - distance2 * sin2)));
    let endpoint = vec4f(position + t * wi, LIGHT_SAMPLE_LOCAL);
    var shape: ResolvedLightSample;
    shape.spot_direction = light.direction;
    shape.spot_cos = vec2f(light.cos_outer, light.cos_inner);
    shape.range = light.range;
    let energy = light.radiance * (PI_2 * one_minus_cos_max * local_light_attenuation(shape, wi, t * t));
    return DirectSample(endpoint, wi, energy, 0.0);
}

// One direction towards analytic light `i`: uniform over a directional
// light's disk, or over the part of a sphere visible from `position`.
fn sample_analytic_light(i: u32, position: vec3f, rng: ptr<function, u32>) -> DirectSample {
    let light = light_sources[i];
    if light.kind == LIGHT_SOURCE_KIND_DIRECTIONAL {
        let disk = resolve_light_sample(LightSample(i << 16u, rand_u(rng)), light);
        if !(disk.inverse_pdf > 0.0) { return DirectSample(); }
        return DirectSample(disk.world_position, disk.world_position.xyz, disk.radiance * disk.inverse_pdf, 0.0);
    }
    return sample_sphere(local_lights[light.id], position, rand_vec2f(rng));
}

fn sample_analytic_lights(receiver: DirectReceiver, count: u32, rng: ptr<function, u32>) -> DirectSample {
    var chosen: DirectSample;
    var total = 0.0;
    var selected_weight = 0.0;
    for (var i = 0u; i < count; i++) {
        let candidate = sample_analytic_light(i, receiver.position, rng);
        if count == 1u { return candidate; }
        let weight = light_target(receiver, candidate.energy, candidate.wi);
        if !(weight > 0.0) { continue; }
        total += weight;
        let draw = rand_f(rng);
        if selected_weight == 0.0 || draw * total < weight {
            chosen = candidate;
            selected_weight = weight;
        }
    }
    // One visibility ray estimates the sum over all the sampled disks.
    if selected_weight > 0.0 { chosen.energy *= total / selected_weight; }
    return chosen;
}

// Light `i` arriving from the centre of its disk or sphere, carrying the
// light's radiance times the whole solid angle it covers at `position`.
// Angular radius in radians of light i seen from `position`.
fn analytic_light_radius(i: u32, position: vec3f) -> f32 {
    let light = light_sources[i];
    if light.kind == LIGHT_SOURCE_KIND_DIRECTIONAL {
        return acos(clamp(directional_lights[light.id].cos_theta_max, -1.0, 1.0));
    }
    let sphere = local_lights[light.id];
    return asin(sphere.radius / max(distance(position, sphere.position), sphere.radius));
}
fn analytic_light_centre(i: u32, position: vec3f) -> DirectSample {
    let light = light_sources[i];
    if light.kind == LIGHT_SOURCE_KIND_DIRECTIONAL {
        let sun = directional_lights[light.id];
        return DirectSample(vec4f(sun.direction_to_light, LIGHT_SAMPLE_DIRECTIONAL), sun.direction_to_light,
            sun.luminance * sun.inverse_pdf, 0.0);
    }
    return sample_sphere(local_lights[light.id], position, vec2f(0.0));
}

// Width in metres of the penumbra at `position` behind a blocker `blocker`
// metres along a shadow ray towards analytic light `i`: the blocker distance
// times the light's angular diameter seen from the blocker, the PCSS estimate
// (Fernando 2005). Zero for a light without size.
fn analytic_penumbra_width(i: u32, position: vec3f, blocker: f32) -> f32 {
    let light = light_sources[i];
    if light.kind == LIGHT_SOURCE_KIND_DIRECTIONAL {
        let cosine = max(directional_lights[light.id].cos_theta_max, 1e-4);
        return 2.0 * blocker * sqrt(max(0.0, 1.0 - cosine * cosine)) / cosine;
    }
    let sphere = local_lights[light.id];
    let to_light = distance(position, sphere.position);
    return 2.0 * blocker * sphere.radius / max(to_light - blocker, sphere.radius);
}
