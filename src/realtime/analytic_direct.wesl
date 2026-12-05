import bevy_pbr::render::utils::{rand_f, rand_u, rand_vec2f};
import bevy_render::maths::{PI_2, orthonormalize};
import bevy_solarik::realtime::direct_receiver::{DirectReceiver, light_target};
import bevy_solarik::scene::raytracing_scene_bindings::{light_sources, local_lights, sky_light,
    LocalLight, LIGHT_SOURCE_KIND_DIRECTIONAL};
import bevy_solarik::scene::sampling::{LightSample, ResolvedLightSample, resolve_light_sample,
    local_light_attenuation, LIGHT_SAMPLE_LOCAL};

// Each candidate carries incident radiance times the inverse density in solid angle.
struct DirectSample {
    endpoint: vec4f,
    wi: vec3f,
    energy: vec3f,
    mesh_pdf: f32,
}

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

fn sample_analytic_lights(receiver: DirectReceiver, count: u32, rng: ptr<function, u32>) -> DirectSample {
    var chosen: DirectSample;
    var total = 0.0;
    var selected_weight = 0.0;
    for (var i = 0u; i < count; i++) {
        let light = light_sources[i];
        var candidate: DirectSample;
        if light.kind == LIGHT_SOURCE_KIND_DIRECTIONAL {
            let disk = resolve_light_sample(LightSample(i << 16u, rand_u(rng)), light);
            if !(disk.inverse_pdf > 0.0) { continue; }
            candidate = DirectSample(disk.world_position, disk.world_position.xyz, disk.radiance * disk.inverse_pdf, 0.0);
        } else {
            candidate = sample_sphere(local_lights[light.id], receiver.position, rand_vec2f(rng));
        }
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
