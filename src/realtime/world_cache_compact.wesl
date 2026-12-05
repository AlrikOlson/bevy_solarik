import bevy_solarik::realtime::light_change::light_change_relights_cache;
import bevy_solarik::realtime::realtime_bindings::sky_changed;
import bevy_solarik::realtime::realtime_bindings::{world_cache, CACHE_RECORD_PENDING};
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
    let relit = light_change_relights_cache();
    var reset = sky_changed() || (constants.reset & 1u) != 0u || relit;
    if reset && cell == 0u {
        world_cache_active_cells_count = 0u;
        world_cache_active_cells_dispatch = vec3u(0u, 1u, 1u);
    }
    let state = world_cache.life[cell];
    if state == 0u { return; }
    if state == CACHE_RECORD_PENDING {
        // A query can try the freed or expanded pool again this frame.
        world_cache.life[cell] = 0u;
        atomicStore(&world_cache.checksums[cell], WORLD_CACHE_EMPTY_CELL);
        atomicSub(&world_cache.pending_records, 1u);
        return;
    }
    if !reset && (constants.reset & 2u) != 0u {
        let geometry = world_cache.records[state >> 8u].geometry;
        if (constants.reset & 4u) != 0u {
            reset = !scene_support_is_valid(geometry.world_position, geometry.support_radius);
        } else {
            reset = !cache_support_is_valid(geometry.world_position, geometry.support_radius, constants.stable_radius);
        }
    }
    let relight = ((constants.reset & 8u) != 0u || relit) && !sky_changed();
    decay_world_cache_cell(cell, reset, relight);
}

// Strict containment rejects nonfinite/unknown support and boundary contact.
// The host publishes a lower bound to every old and new changed occluder.
fn cache_support_is_valid(position: vec3<f32>, support_radius: f32, stable_radius: f32) -> bool {
    return support_radius >= 0.0 && length(position) + support_radius < stable_radius;
}

// A material-only edit keeps occupied points and normals for fresh irradiance
// sampling. A geometric reset or natural expiry releases the hash slot.
@if(WORLD_CACHE_NON_ATOMIC_LIFE_BUFFER)
fn decay_world_cache_cell(index: u32, reset: bool, relight: bool) {
    let state = world_cache.life[index];
    if state == 0u { return; }
    let record = state >> 8u;
    let life = select((state & 255u) - 1u, 0u, reset && !relight);
    world_cache.life[index] = select((record << 8u) | life, 0u, life == 0u);
    if life == 0u || relight {
        world_cache.records[record].radiance = vec4f(0.0);
        world_cache.records[record].luminance_delta = 0.0;
        world_cache.records[record].geometry.last_traced_frame = 0u;
        world_cache.records[record].geometry.support_radius = 0.0;
        if life == 0u {
            atomicStore(&world_cache.checksums[index], WORLD_CACHE_EMPTY_CELL);
            let ticket = atomicSub(&world_cache.occupied, 1u) - 1u;
            world_cache.records[ticket].free_record = record + 1u;
        }
    }
}

// One word describes eight consecutive cells: low bits mark live cells and
// the high bits hold their inclusive block prefix. Writers keep ascending cell order.
@if(WORLD_CACHE_NON_ATOMIC_LIFE_BUFFER)
@compute @workgroup_size(128, 1, 1)
fn compact_world_cache_single_block(
    @builtin(global_invocation_id) group: vec3<u32>,
    @builtin(local_invocation_index) t: u32,
) {
    var mask = 0u;
    for (var bit = 0u; bit < 8u; bit++) {
        mask |= u32(world_cache.life[group.x * 8u + bit] != 0u) << bit;
    }
    w1[t] = countOneBits(mask);
    workgroupBarrier();
    for (var stride = 1u; stride < 128u; stride *= 2u) {
        var extra = 0u;
        if t >= stride { extra = w1[t - stride]; }
        workgroupBarrier();
        w1[t] += extra;
        workgroupBarrier();
    }
    world_cache.work_indices[group.x] = (w1[t] << 8u) | mask;
}

@if(WORLD_CACHE_NON_ATOMIC_LIFE_BUFFER)
@compute @workgroup_size(1024, 1, 1)
fn compact_world_cache_blocks(@builtin(local_invocation_index) t: u32) {
    w1[t] = 0u;
    if t != 0u {
        // The last eight-cell group includes the population of the entire block.
        w1[t] = world_cache.work_indices[t * 128u - 1u] >> 8u;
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
@compute @workgroup_size(128, 1, 1)
fn compact_world_cache_write_active_cells(
    @builtin(global_invocation_id) group: vec3<u32>,
    @builtin(workgroup_id) block: vec3<u32>,
) {
    let packed = world_cache.work_indices[group.x];
    let end = world_cache_b[block.x] + (packed >> 8u);
    var mask = packed & 255u;
    var offset = end - countOneBits(mask);
    while mask != 0u {
        let cell = group.x * 8u + firstTrailingBit(mask);
        world_cache.records[offset].active_record = world_cache.life[cell] >> 8u;
        mask &= mask - 1u;
        offset++;
    }
    if group.x == 1024u * 128u - 1u {
        world_cache_active_cells_count = end;
        world_cache_active_cells_dispatch = vec3u((end + 255u) / 256u, 1u, 1u);
    }
}
