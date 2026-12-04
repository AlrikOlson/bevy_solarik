import bevy_pbr::volumetric_fog::transmission::{unit_box_interval, mean_density};
import bevy_solarik::scene::dielectric::medium_transmission;
import bevy_solarik::scene::raytracing_scene_bindings::{sky_light, sample_sky, ray_max_distance};

import bevy_solarik::scene::texture_bindings::{density_images, samplers};

@if(NO_FOG_VOLUMES)
fn fog_transmission(origin: vec3f, direction: vec3f, limit: f32) -> f32 { return 1.0; }

// World-space beam transmission, shared by the reference and realtime transport paths.
@if(!NO_FOG_VOLUMES)
fn fog_transmission(origin: vec3f, direction: vec3f, limit: f32) -> f32 {
    if sky_light.fog_count == 0u || !(limit > 0.0) { return 1.0; }
    var optical_depth = 0.0;
    for (var i = 0u; i < sky_light.fog_count; i++) {
        let field = sky_light.fog[i];
        let p = (field.uvw_from_world * vec4f(origin, 1.0)).xyz;
        let d = (field.uvw_from_world * vec4f(direction, 0.0)).xyz;
        let interval = unit_box_interval(p, d, limit);
        let metres = interval.y - interval.x;
        if !(metres > 0.0) { continue; }
        var mean = 1.0;
        if field.texture_index != 0xffffffffu {
            let index = field.texture_index;
            mean = mean_density(density_images[index], samplers[sky_light.fog_sampler_base + index], field.filter_mode,
                p + interval.x * d + field.offset, metres * d);
        }
        optical_depth += field.extinction * metres * mean;
    }
    return exp(-optical_depth);
}

fn segment_transmission(medium: vec4f, origin: vec3f, direction: vec3f, metres: f32) -> vec3f {
    return medium_transmission(medium, metres) * fog_transmission(origin, direction, metres);
}

// An escaped ray carries only its environment radiance. A black sky needs no
// traversal of the intervening density field or solid medium.
fn sky_through_segment(medium: vec4f, origin: vec3f, direction: vec3f) -> vec3f {
    let sky = sample_sky(direction);
    if all(sky == vec3f(0.0)) { return sky; }
    return segment_transmission(medium, origin, direction, ray_max_distance()) * sky;
}
