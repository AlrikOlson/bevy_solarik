import bevy_solarik::realtime::realtime_bindings::sky_changed;
import bevy_solarik::realtime::realtime_bindings::world_cache;
import bevy_solarik::realtime::world_cache_query::WORLD_CACHE_EMPTY_CELL;
import bevy_solarik::scene::raytracing_scene_bindings::scene_support_is_valid;
import bevy_solarik::realtime::realtime_bindings::constants;
import bevy_solarik::realtime::realtime_bindings::world_cache_b;
import bevy_solarik::realtime::realtime_bindings::world_cache_active_cells_count;

enable wgpu_ray_query;


@group(2) @binding(0) var<storage, read_write> world_cache_active_cells_dispatch: vec3<u32>;

var<workgroup> w1: array<u32, 1024u>;
var<workgroup> w2: array<u32, 1024u>;

@if(WORLD_CACHE_NON_ATOMIC_LIFE_BUFFER)
@compute @workgroup_size(1024, 1, 1)
fn decay_world_cache(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let cell = global_id.x;
    var reset = sky_changed() || (constants.reset & 1u) != 0u;
    if reset && cell == 0u {
        world_cache_active_cells_count = 0u;
        world_cache_active_cells_dispatch = vec3u(0u, 1u, 1u);
    }
    if world_cache.life[cell] == 0u { return; }
    if !reset && (constants.reset & 2u) != 0u {
        let geometry = world_cache.geometry_data[cell];
        if (constants.reset & 4u) != 0u {
            reset = !scene_support_is_valid(geometry.world_position, geometry.support_radius);
        } else {
            reset = !cache_support_is_valid(geometry.world_position, geometry.support_radius, constants.stable_radius);
        }
    }
    decay_world_cache_cell(cell, reset);
}

// Strict containment rejects nonfinite/unknown support and boundary contact.
// The host publishes a lower bound to every old and new changed occluder.
fn cache_support_is_valid(position: vec3<f32>, support_radius: f32, stable_radius: f32) -> bool {
    return support_radius >= 0.0 && length(position) + support_radius < stable_radius;
}

// A reset discards world-space history too, including after coordinate rebasing.
// An expired cell has no checksum, accumulated radiance or luminance history.
@if(WORLD_CACHE_NON_ATOMIC_LIFE_BUFFER)
fn decay_world_cache_cell(index: u32, reset: bool) {
    var life = select(world_cache.life[index], 1u, reset);
    if life > 0u {
        life -= 1u;
        world_cache.life[index] = life;

        if life == 0u {
            world_cache.checksums[index] = WORLD_CACHE_EMPTY_CELL;
            world_cache.radiance[index] = vec4(0.0);
            world_cache.luminance_deltas[index] = 0.0;
        }
    }
}

@if(WORLD_CACHE_NON_ATOMIC_LIFE_BUFFER)
@compute @workgroup_size(1024, 1, 1)
fn compact_world_cache_single_block(
    @builtin(global_invocation_id) cell_id: vec3<u32>,
    @builtin(local_invocation_index) t: u32,
) {
    if t == 0u { w1[0u] = 0u; } else { w1[t] = u32(world_cache.life[cell_id.x - 1u] != 0u); }; workgroupBarrier();
    if t < 1u { w2[t] = w1[t]; } else { w2[t] = w1[t] + w1[t - 1u]; } workgroupBarrier();
    if t < 2u { w1[t] = w2[t]; } else { w1[t] = w2[t] + w2[t - 2u]; } workgroupBarrier();
    if t < 4u { w2[t] = w1[t]; } else { w2[t] = w1[t] + w1[t - 4u]; } workgroupBarrier();
    if t < 8u { w1[t] = w2[t]; } else { w1[t] = w2[t] + w2[t - 8u]; } workgroupBarrier();
    if t < 16u { w2[t] = w1[t]; } else { w2[t] = w1[t] + w1[t - 16u]; } workgroupBarrier();
    if t < 32u { w1[t] = w2[t]; } else { w1[t] = w2[t] + w2[t - 32u]; } workgroupBarrier();
    if t < 64u { w2[t] = w1[t]; } else { w2[t] = w1[t] + w1[t - 64u]; } workgroupBarrier();
    if t < 128u { w1[t] = w2[t]; } else { w1[t] = w2[t] + w2[t - 128u]; } workgroupBarrier();
    if t < 256u { w2[t] = w1[t]; } else { w2[t] = w1[t] + w1[t - 256u]; } workgroupBarrier();
    if t < 512u { world_cache.work_indices[cell_id.x] = w2[t]; } else { world_cache.work_indices[cell_id.x] = w2[t] + w2[t - 512u]; }
}

@if(WORLD_CACHE_NON_ATOMIC_LIFE_BUFFER)
@compute @workgroup_size(1024, 1, 1)
fn compact_world_cache_blocks(@builtin(local_invocation_index) t: u32) {
    w1[t] = 0u;
    if t != 0u {
        // Each cell holds an exclusive prefix. Include the previous block's
        // final cell when it is live or the two blocks would overlap.
        let last = t * 1024u - 1u;
        w1[t] = world_cache.work_indices[last] + u32(world_cache.life[last] != 0u);
    }
    workgroupBarrier();
    if t < 1u { w2[t] = w1[t]; } else { w2[t] = w1[t] + w1[t - 1u]; } workgroupBarrier();
    if t < 2u { w1[t] = w2[t]; } else { w1[t] = w2[t] + w2[t - 2u]; } workgroupBarrier();
    if t < 4u { w2[t] = w1[t]; } else { w2[t] = w1[t] + w1[t - 4u]; } workgroupBarrier();
    if t < 8u { w1[t] = w2[t]; } else { w1[t] = w2[t] + w2[t - 8u]; } workgroupBarrier();
    if t < 16u { w2[t] = w1[t]; } else { w2[t] = w1[t] + w1[t - 16u]; } workgroupBarrier();
    if t < 32u { w1[t] = w2[t]; } else { w1[t] = w2[t] + w2[t - 32u]; } workgroupBarrier();
    if t < 64u { w2[t] = w1[t]; } else { w2[t] = w1[t] + w1[t - 64u]; } workgroupBarrier();
    if t < 128u { w1[t] = w2[t]; } else { w1[t] = w2[t] + w2[t - 128u]; } workgroupBarrier();
    if t < 256u { w2[t] = w1[t]; } else { w2[t] = w1[t] + w1[t - 256u]; } workgroupBarrier();
    if t < 512u { world_cache_b[t] = w2[t]; } else { world_cache_b[t] = w2[t] + w2[t - 512u]; }
}

@if(WORLD_CACHE_NON_ATOMIC_LIFE_BUFFER)
@compute @workgroup_size(1024, 1, 1)
fn compact_world_cache_write_active_cells(
    @builtin(global_invocation_id) cell_id: vec3<u32>,
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) thread_index: u32,
) {
    let compacted_index = world_cache.work_indices[cell_id.x] + world_cache_b[workgroup_id.x];
    let cell_active = world_cache.life[cell_id.x] != 0u;

    if cell_active {
        world_cache.active_cell_indices[compacted_index] = cell_id.x;
    }

    if thread_index == 1023u && workgroup_id.x == 1023u {
        let active_cell_count = compacted_index + u32(cell_active);
        world_cache_active_cells_count = active_cell_count;
        world_cache_active_cells_dispatch = vec3((active_cell_count + 255u) / 256u, 1u, 1u);
    }
}
