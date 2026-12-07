import bevy_pbr::render::utils::rand_range_u;
import bevy_render::utils::{octahedral_encode, octahedral_decode};
import bevy_solarik::realtime::realtime_bindings::{constants, light_tile_samples, light_tile_resolved_samples};
import bevy_solarik::scene::sampling::{connect_light_sample, light_sample_is_direction, ResolvedLightSample, TransmittedLightContribution,
    LIGHT_SAMPLE_DIRECTIONAL, LIGHT_SAMPLE_EMISSIVE_MESH, LIGHT_SAMPLE_LOCAL, LIGHT_SAMPLE_SKY, LIGHT_SAMPLE_TWO_SIDED_MESH};
import bevy_solarik::scene::sky_light::generate_light_sample;

enable wgpu_ray_query;

@group(1) @binding(39) var proposal_output: texture_storage_2d<rgba32uint, write>;

// Each camera draws fresh light proposals before any receiver uses them: of
// the listed lights and, when the sky image is sampled as a light
// (`scene/sky_light.wesl`), of the sky image.
// Direct-light reservoirs retain their source IDs for reevaluation after motion.
const TILE_WIDTH: u32 = 1024u;
const PROPOSAL_ROWS: u32 = 3u;

@compute @workgroup_size(1024, 1, 1)
fn presample_light_tiles(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    var rng = group.x * 5782582u + lane + constants.frame_index;
    let sample = generate_light_sample(&rng);
    light_tile_samples[group.x * TILE_WIDTH + lane] = sample.light_sample;

    let proposal = sample.resolved_light_sample;
    let at = vec2u(lane, group.x * PROPOSAL_ROWS);
    let directional = light_sample_is_direction(proposal.world_position.w);
    // A sample that is a direction carries its own normal. Reserve one octahedral code for it;
    // an emitter at that exact pole moves at most one 16-bit quantization step.
    var normal = 0xffffffffu;
    if !directional {
        normal = min(pack2x16unorm(octahedral_encode(proposal.world_normal)), 0xfffffffeu);
    }
    // The third row holds what a plain triangle sample and a directional
    // light's sample do not have: a cone, a range, or another kind.
    let shaped = proposal.world_position.w == LIGHT_SAMPLE_LOCAL || proposal.world_position.w == LIGHT_SAMPLE_SKY
        || proposal.world_position.w == LIGHT_SAMPLE_TWO_SIDED_MESH || proposal.range == -2.0;
    let density = select(proposal.inverse_pdf, -proposal.inverse_pdf, shaped);
    textureStore(proposal_output, at, vec4u(bitcast<vec3u>(proposal.world_position.xyz), normal));
    textureStore(proposal_output, at + vec2u(0u, 1u), bitcast<vec4u>(vec4f(proposal.radiance, density)));
    if shaped {
        let axis = select(vec3f(0.0, 0.0, 1.0), proposal.spot_direction, any(proposal.spot_direction != vec3f(0.0)));
        textureStore(proposal_output, at + vec2u(0u, 2u), vec4u(pack2x16unorm(octahedral_encode(axis)),
            pack2x16float(proposal.spot_cos), bitcast<u32>(proposal.range), bitcast<u32>(proposal.world_position.w)));
    }
}

fn light_tile_count() -> u32 {
    return textureDimensions(light_tile_resolved_samples).y / PROPOSAL_ROWS;
}

fn resolved_light_proposal(index: u32) -> ResolvedLightSample {
    let at = vec2u(index % TILE_WIDTH, (index / TILE_WIDTH) * PROPOSAL_ROWS);
    let location = textureLoad(light_tile_resolved_samples, at, 0);
    let position = bitcast<vec3f>(location.xyz);
    let energy = bitcast<vec4f>(textureLoad(light_tile_resolved_samples, at + vec2u(0u, 1u), 0));
    var sample: ResolvedLightSample;
    sample.radiance = energy.xyz;
    sample.inverse_pdf = abs(energy.w);
    if location.w == 0xffffffffu {
        sample.world_position = vec4f(position, LIGHT_SAMPLE_DIRECTIONAL);
        sample.world_normal = -position;
        // A direction with a third row is a sample of the sky image.
        if energy.w < 0.0 { sample.world_position.w = LIGHT_SAMPLE_SKY; }
    } else {
        sample.world_normal = octahedral_decode(unpack2x16unorm(location.w));
        sample.world_position = vec4f(position, LIGHT_SAMPLE_EMISSIVE_MESH);
        if energy.w < 0.0 {
            let shape = textureLoad(light_tile_resolved_samples, at + vec2u(0u, 2u), 0);
            sample.spot_direction = octahedral_decode(unpack2x16unorm(shape.x));
            sample.spot_cos = unpack2x16float(shape.y);
            sample.range = bitcast<f32>(shape.z);
            sample.world_position.w = bitcast<f32>(shape.w);
        }
    }
    return sample;
}

fn sample_view_light(position: vec3f, normal: vec3f, geometric: vec3f, diameter: f32,
    hemisphere: vec3f, rng: ptr<function, u32>) -> TransmittedLightContribution {
    let index = rand_range_u(light_tile_count() * TILE_WIDTH, rng);
    return connect_light_sample(resolved_light_proposal(index), position, normal, geometric, diameter, hemisphere);
}
