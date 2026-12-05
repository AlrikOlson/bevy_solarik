import bevy_solarik::realtime::realtime_bindings::{world_cache, CACHE_RECORD_PENDING};
import bevy_pbr::render::utils::rand_f;
import bevy_pbr::render::utils::rand_vec2f;
import bevy_render::maths::orthonormalize;
import bevy_solarik::realtime::realtime_bindings::world_cache_b;
import bevy_solarik::realtime::realtime_bindings::world_cache_active_cells_count;
import bevy_solarik::realtime::realtime_bindings::WorldCacheGeometryData;

@if(CAMERA_CACHE_SOURCE) import bevy_solarik::realtime::realtime_bindings::{WorldCacheStorage, sky_changed};

enable wgpu_ray_query;

// On the first diffuse pass this slot holds a completed view's world cache.
// The regular temporal pass uses the same slot for its private screen history.
@if(CAMERA_CACHE_SOURCE)
@group(1) @binding(5) var<storage, read_write> camera_cache_source: WorldCacheStorage;



/// How responsive the world cache is to changes in lighting (higher is less responsive but more stable, lower is more responsive but less stable)
const WORLD_CACHE_MAX_TEMPORAL_SAMPLES: f32 = 32.0;
/// How many direct light samples each cell takes when updating each frame
const WORLD_CACHE_DIRECT_LIGHT_SAMPLE_COUNT: u32 = 32u;
/// Maximum amount of distance to trace GI rays between two cache cells
const WORLD_CACHE_MAX_GI_RAY_DISTANCE: f32 = 50.0;

/// Maximum amount of frames a cell can live for without being queried
const WORLD_CACHE_CELL_LIFETIME: u32 = 10u;
/// Maximum amount of attempts to find a cache entry after a hash collision
const WORLD_CACHE_MAX_SEARCH_STEPS: u32 = 3u;

/// Size of a cache cell at the lowest LOD in meters
const WORLD_CACHE_POSITION_BASE_CELL_SIZE: f32 = 0.15;
/// How fast the world cache transitions between LODs as a function of distance to the camera
const WORLD_CACHE_POSITION_LOD_SCALE: f32 = 15.0;

/// Marker value for an empty cell
const WORLD_CACHE_EMPTY_CELL: u32 = 0u;

// Cache entries remain incident irradiance for one oriented hemisphere.
// Apply the authored thin-leaf split only at consumption, never to stored
// entries. Opposite normals select independent geometry, visibility and history.
// The coefficient is already clamped/quantized by material resolution.
@if((!WORLD_CACHE_NON_ATOMIC_LIFE_BUFFER))
fn query_two_sided_world_cache(world_position: vec3<f32>, world_normal: vec3<f32>, diffuse_transmission: f32, view_position: vec3<f32>, ray_t: f32, cell_lifetime: u32, rng: ptr<function, u32>) -> vec3<f32> {
    // Preserve both the opaque result and its random-number consumption.
    if diffuse_transmission == 0.0 {
        return query_world_cache(world_position, world_normal, view_position, ray_t, cell_lifetime, rng);
    }
    var irradiance = vec3(0.0);
    if diffuse_transmission < 1.0 {
        irradiance = (1.0 - diffuse_transmission) * query_world_cache(world_position, world_normal, view_position, ray_t, cell_lifetime, rng);
    }
    return irradiance + diffuse_transmission * query_world_cache(world_position, -world_normal, view_position, ray_t, cell_lifetime, rng);
}

// Radius is relative to the requested endpoint, including cache quantization
// and jitter. Transitive irradiance carries its complete previous support.
@if((!WORLD_CACHE_NON_ATOMIC_LIFE_BUFFER))
fn query_two_sided_world_cache_with_support(world_position: vec3<f32>, world_normal: vec3<f32>, diffuse_transmission: f32, view_position: vec3<f32>, ray_t: f32, cell_lifetime: u32, rng: ptr<function, u32>) -> vec4<f32> {
    if diffuse_transmission == 0.0 {
        return query_world_cache_with_support(world_position, world_normal, view_position, ray_t, cell_lifetime, rng);
    }
    var front = vec4(0.0);
    if diffuse_transmission < 1.0 {
        front = query_world_cache_with_support(world_position, world_normal, view_position, ray_t, cell_lifetime, rng);
        front = vec4((1.0 - diffuse_transmission) * front.rgb, front.w);
    }
    let back = query_world_cache_with_support(world_position, -world_normal, view_position, ray_t, cell_lifetime, rng);
    return vec4(front.rgb + diffuse_transmission * back.rgb,
        select(max(front.w, back.w), min(front.w, back.w), front.w < 0.0 || back.w < 0.0));
}

@if((!WORLD_CACHE_NON_ATOMIC_LIFE_BUFFER))
fn query_world_cache(world_position_in: vec3<f32>, world_normal: vec3<f32>, view_position: vec3<f32>, ray_t: f32, cell_lifetime: u32, rng: ptr<function, u32>) -> vec3<f32> {
    return query_world_cache_with_support(world_position_in, world_normal, view_position, ray_t, cell_lifetime, rng).rgb;
}

@if((!WORLD_CACHE_NON_ATOMIC_LIFE_BUFFER))
fn query_world_cache_with_support(world_position_in: vec3<f32>, world_normal: vec3<f32>, view_position: vec3<f32>, ray_t: f32, cell_lifetime: u32, rng: ptr<function, u32>) -> vec4<f32> {
    var world_position = world_position_in;
    var cell_size = get_cell_size(world_position, view_position, rng);

@if(WORLD_CACHE_FIRST_BOUNCE_LIGHT_LEAK_PREVENTION) {
    if ray_t < cell_size {
        // Prevent light leaks
        cell_size = WORLD_CACHE_POSITION_BASE_CELL_SIZE;
    }
}

@if(!NO_JITTER_WORLD_CACHE) {
    // Jitter query point, which essentially blurs the cache a bit so it's not so grid-like
    // https://tomclabault.github.io/blog/2025/regir, jitter_world_position_tangent_plane
    let TBN = orthonormalize(world_normal);
    let offset = (rand_vec2f(rng) * 2.0 - 1.0) * cell_size * 0.5;
    world_position += offset.x * TBN[0] + offset.y * TBN[1];
    cell_size = get_cell_size(world_position, view_position, rng);
}

    let world_position_quantized = bitcast<vec3<u32>>(quantize_position(world_position, cell_size));
    // Quantized coordinates at two cell widths can name physically disjoint surfaces.
    // The integral normal bins have zero low mantissa bits. Pack the grid exponent
    // there so the oriented hemisphere and physical width both survive hashing.
    let level = (bitcast<u32>(cell_size) - bitcast<u32>(WORLD_CACHE_POSITION_BASE_CELL_SIZE)) >> 23u;
    let world_normal_quantized = bitcast<vec3<u32>>(quantize_normal(world_normal)) | vec3u(0u, 0u, level);
    let first_key = compute_key(world_position_quantized, world_normal_quantized);
    let checksum = compute_checksum(world_position_quantized, world_normal_quantized);

    let local = query_private_cell(first_key, checksum, world_position_in, world_position, world_normal, cell_lifetime);
@if(CAMERA_CACHE_SOURCE) {
    if local.w < 0.0 && !sky_changed() {
        var source_key = first_key;
        for (var i = 0u; i < WORLD_CACHE_MAX_SEARCH_STEPS; i++) {
            if atomicLoad(&camera_cache_source.checksums[source_key]) == checksum {
                let state = atomicLoad(&camera_cache_source.life[source_key]);
                if state != 0u && state != CACHE_RECORD_PENDING {
                    let record = state >> 8u;
                    let geometry = camera_cache_source.records[record].geometry;
                    if geometry.last_traced_frame != 0u {
                        return vec4f(camera_cache_source.records[record].radiance.rgb,
                            geometry.support_radius + distance(world_position_in, geometry.world_position));
                    }
                }
            }
            source_key = wrap_key(source_key + 1u);
        }
    }
}
    return local;
}

@if(!WORLD_CACHE_NON_ATOMIC_LIFE_BUFFER)
fn query_private_cell(first_key: u32, checksum: u32, world_position_in: vec3f, world_position: vec3f,
    world_normal: vec3f, cell_lifetime: u32) -> vec4f {
    var key = first_key;
    for (var i = 0u; i < WORLD_CACHE_MAX_SEARCH_STEPS; i++) {
        var existing = atomicLoad(&world_cache.checksums[key]);
        if existing == WORLD_CACHE_EMPTY_CELL {
            let claim = atomicCompareExchangeWeak(&world_cache.checksums[key], WORLD_CACHE_EMPTY_CELL, checksum);
            if claim.exchanged {
                let record = allocate_cache_record();
                if record == CACHE_RECORD_PENDING {
                    atomicStore(&world_cache.life[key], CACHE_RECORD_PENDING);
                    atomicAdd(&world_cache.pending_records, 1u);
                    return vec4f(0.0, 0.0, 0.0, -2.0);
                }
                world_cache.records[record].hash_slot = key;
                world_cache.records[record].geometry.world_position = world_position;
                world_cache.records[record].geometry.world_normal = world_normal;
                // New and recycled records have no completed trace yet.
                atomicStore(&world_cache.life[key], (record << 8u) | cell_lifetime);
                return vec4f(0.0, 0.0, 0.0, -1.0);
            }
            existing = claim.old_value;
            if existing == WORLD_CACHE_EMPTY_CELL { continue; }
        }
        if existing == checksum {
            let state = atomicLoad(&world_cache.life[key]);
            if state == 0u { return vec4f(0.0, 0.0, 0.0, -1.0); }
            if state == CACHE_RECORD_PENDING { return vec4f(0.0, 0.0, 0.0, -2.0); }
            let record = state >> 8u;
            let refreshed = (record << 8u) | cell_lifetime;
@if(!WORLD_CACHE_QUERY_ATOMIC_MAX_LIFETIME) {
            if state != refreshed { atomicStore(&world_cache.life[key], refreshed); }
}
@if(WORLD_CACHE_QUERY_ATOMIC_MAX_LIFETIME) {
            if state < refreshed { atomicMax(&world_cache.life[key], refreshed); }
}
            if world_cache.records[record].geometry.last_traced_frame == 0u {
                return vec4f(0.0, 0.0, 0.0, -1.0);
            }
            let geometry = world_cache.records[record].geometry;
            return vec4f(world_cache.records[record].radiance.rgb,
                geometry.support_radius + distance(world_position_in, geometry.world_position));
        }
        key = wrap_key(key + 1u);
    }

    atomicAdd(&world_cache.probe_misses, 1u);
    return vec4f(0.0, 0.0, 0.0, -2.0);
}

// Decay returns records before any query dispatch. Zero represents the initial
// identity permutation, so growing the buffer appends immediately usable records.
fn allocate_cache_record() -> u32 {
    let ticket = atomicAdd(&world_cache.occupied, 1u);
    if ticket >= arrayLength(&world_cache.records) {
        atomicSub(&world_cache.occupied, 1u);
        return CACHE_RECORD_PENDING;
    }
    let returned = world_cache.records[ticket].free_record;
    return select(returned - 1u, ticket, returned == 0u);
}

fn get_cell_size(world_position: vec3<f32>, view_position: vec3<f32>, rng: ptr<function, u32>) -> f32 {
    let camera_distance = distance(view_position, world_position) / WORLD_CACHE_POSITION_LOD_SCALE;
    let lod_f = log2(1.0 + camera_distance);
    let lod_fract = fract(lod_f);
    let lod = floor(lod_f) + select(0.0, 1.0, rand_f(rng) < lod_fract * lod_fract * lod_fract);
    return WORLD_CACHE_POSITION_BASE_CELL_SIZE * exp2(lod);
}

fn quantize_position(world_position: vec3<f32>, quantization_factor: f32) -> vec3<f32> {
    return floor(world_position / quantization_factor + 0.0001);
}

fn quantize_normal(world_normal: vec3<f32>) -> vec3<f32> {
    return floor(world_normal * 2.0 + 0.0001);
}

// TODO: Clustering
fn compute_key(world_position: vec3<u32>, world_normal: vec3<u32>) -> u32 {
    var key = pcg_hash(world_position.x);
    key = pcg_hash(key + world_position.y);
    key = pcg_hash(key + world_position.z);
    key = pcg_hash(key + world_normal.x);
    key = pcg_hash(key + world_normal.y);
    key = pcg_hash(key + world_normal.z);
    return wrap_key(key);
}

fn compute_checksum(world_position: vec3<u32>, world_normal: vec3<u32>) -> u32 {
    // Domain-separated PCG preserves all input bits. The former odd-polynomial
    // chain erased the sign bit of subsequent float coordinates/normals, so
    // opposite leaf hemispheres could alias when their table probes collided.
    var key = pcg_hash(world_position.x ^ 0x9E3779B9u);
    key = pcg_hash(key + world_position.y);
    key = pcg_hash(key + world_position.z);
    key = pcg_hash(key + world_normal.x);
    key = pcg_hash(key + world_normal.y);
    key = pcg_hash(key + world_normal.z);
    return max(key, 1u); // 0u is reserved for WORLD_CACHE_EMPTY_CELL
}

fn pcg_hash(input: u32) -> u32 {
    let state = input * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn wrap_key(key: u32) -> u32 {
    return key & (constants::WORLD_CACHE_SIZE - 1u);
}
