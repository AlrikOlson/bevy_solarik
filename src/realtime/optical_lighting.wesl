import bevy_pbr::render::utils::{rand_f, rand_range_u};
import bevy_solarik::realtime::direct_receiver::{direct_receiver, light_target};
import bevy_solarik::realtime::presample_light_tiles::unpack_resolved_light_sample;
import bevy_solarik::realtime::realtime_bindings::{light_tile_resolved_samples, view};
import bevy_solarik::scene::brdf::{evaluate_brdf, evaluate_brdf_pdf, has_continuous_scattering};
import bevy_solarik::scene::sampling::{calculate_resolved_light_contribution, power_heuristic, trace_light_transmission, LightContribution};
import bevy_solarik::scene::raytracing_scene_bindings::{RAY_T_MIN, ResolvedRayHitFull};
import bevy_solarik::realtime::surface_path::scatter_in_medium;

var<private> first_proposal: u32;

// The base pass already drew the camera's emitter tiles from the scene distribution.
// A workgroup shares the tile. Each path picks and resamples its own candidates.
fn select_proposal_tile(group: vec2u) {
    var tile_rng = group.x * 5782582u + group.y;
    first_proposal = rand_range_u(arrayLength(&light_tile_resolved_samples) / 1024u, &tile_rng) * 1024u;
}

// The light proposal owns direct scattering at the first hidden surface.
// Resample unoccluded candidates before spending one shadow connection, then
// continue ordinary transport with the matching BSDF-hit MIS density.
fn shade_optical_endpoint(hit: ResolvedRayHitFull, wo: vec3f, medium: vec4f, rng: ptr<function, u32>) -> vec3f {
    var direct = vec3f(0.0);
    if has_continuous_scattering(hit.material) {
        direct = resample_direct(hit, wo, 8u, rng);
    }
    return direct + scatter_in_medium(hit, wo, medium, true, rng);
}

// The reservoir combines candidate sets at the same receiving point before
// one visibility query. The independently sampled BSDF still owns its MIS term.
fn shade_shared_endpoint(hit: ResolvedRayHitFull, wo: vec3f, medium: vec4f, count: u32, rng: ptr<function, u32>) -> vec3f {
    var direct = vec3f(0.0);
    if has_continuous_scattering(hit.material) {
        direct = resample_direct(hit, wo, count * 8u, rng);
    }
    return direct + scatter_in_medium(hit, wo, medium, true, rng);
}

fn resample_direct(hit: ResolvedRayHitFull, wo: vec3f, candidates: u32, rng: ptr<function, u32>) -> vec3f {
    var total = 0.0;
    var selected_target = 0.0;
    var selected: LightContribution;
    var selected_position: vec4f;
    let receiver = direct_receiver(hit.world_position, hit.world_normal, hit.material, wo);
    for (var i = 0u; i < candidates; i++) {
        let entry = first_proposal + rand_range_u(1024u, rng);
        let proposal = unpack_resolved_light_sample(light_tile_resolved_samples[entry], view.exposure);
        let light = calculate_resolved_light_contribution(proposal, hit.world_position, hit.world_normal);
        let importance = light_target(receiver, light.radiance, light.wi) * light.inverse_pdf;
        if importance > 0.0 {
            total += importance;
            if selected_target == 0.0 || rand_f(rng) * total < importance {
                selected = light;
                selected_position = proposal.world_position;
                selected_target = importance;
            }
        }
    }
    if selected_target == 0.0 { return vec3f(0.0); }
    let side = select(-1.0, 1.0, dot(hit.geometric_world_normal, selected.wi) >= 0.0);
    let visibility = trace_light_transmission(hit.world_position + side * RAY_T_MIN * hit.geometric_world_normal,
        selected_position);
    var mis = 1.0;
    if selected.brdf_rays_can_hit {
        mis = power_heuristic(selected.solid_angle_pdf, evaluate_brdf_pdf(wo, selected.wi, hit.world_normal, hit.material) * visibility.a);
    }
    let selected_rgb = evaluate_brdf(wo, selected.wi, hit.world_normal, hit.material) * selected.radiance * selected.inverse_pdf;
    return selected_rgb * visibility.rgb * (mis * total / (f32(candidates) * selected_target));
}
