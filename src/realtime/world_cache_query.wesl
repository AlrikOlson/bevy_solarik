import bevy_solarik::realtime::realtime_bindings::{world_cache, CACHE_RECORD_PENDING};
import bevy_pbr::render::utils::rand_f;
import bevy_pbr::render::utils::rand_u;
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
/// Marker for a cell that none of the searched slots holds
const WORLD_CACHE_CELL_NOT_FOUND: u32 = 0xFFFFFFFFu;
/// Bit of a record's offer word that is set while a lookup writes its offer
const OFFER_BUSY: u32 = 0x80000000u;
/// Diagonal of a cell's cube in edge lengths: no two points of a cell are further apart
const CELL_DIAGONAL_EDGES: f32 = 1.7320508;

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

// The lookup of `point` on a surface with unit normal `normal`: the stored irradiance of one
// cell (rgb) and the radius around `point` of everything that this irradiance depends on (w).
// w is -1 when the cell has no completed update, and -2 when no record or no slot is free for it.
//
// The cache is a grid of cells. `moved_point` is `point` moved in the surface's plane by up to
// half a cell in each of two directions, so that neighbouring pixels read neighbouring cells in
// proportion to their distance from them. The lookup reads the cell of `moved_point` when that
// cell holds irradiance. Otherwise it reads the cell of `point`, and creates it when it does
// not exist.
//
// Every lookup also offers `point` and `normal` to the cell of `point` (`offer_point`). A cell's
// update traces its rays from the point of one of the lookups that reached the cell since its
// last update, each with the same chance (`take_offered_point` in world_cache_update.wesl). So
// every stored point lies on a surface and inside its own cell, and a cell's irradiance is the
// mean over the surface points that lookups reach inside the cell.
@if((!WORLD_CACHE_NON_ATOMIC_LIFE_BUFFER))
fn query_world_cache_with_support(point: vec3<f32>, normal: vec3<f32>, view_position: vec3<f32>, ray_t: f32, cell_lifetime: u32, rng: ptr<function, u32>) -> vec4<f32> {
    let own_size = get_cell_size(point, view_position, rng);
    let normal_bin = bitcast<vec3<u32>>(quantize_normal(normal));
    let own = cell_address(point, own_size, normal_bin);
    var reach = own_size;
@if(WORLD_CACHE_FIRST_BOUNCE_LIGHT_LEAK_PREVENTION) {
    // A ray shorter than the cell ends near a second surface: move by at most half a base cell.
    if ray_t < own_size { reach = WORLD_CACHE_POSITION_BASE_CELL_SIZE; }
}
@if(!NO_JITTER_WORLD_CACHE) {
    // https://tomclabault.github.io/blog/2025/regir, jitter_world_position_tangent_plane
    let TBN = orthonormalize(normal);
    let offset = (rand_vec2f(rng) * 2.0 - 1.0) * reach * 0.5;
    let moved_point = point + offset.x * TBN[0] + offset.y * TBN[1];
    let moved_size = get_cell_size(moved_point, view_position, rng);
    let moved = cell_address(moved_point, moved_size, normal_bin);
    if moved.first_slot != own.first_slot || moved.checksum != own.checksum {
        let slot = find_cell(moved);
        if slot != WORLD_CACHE_CELL_NOT_FOUND {
            let value = read_cell(slot, point, cell_lifetime, false);
            if value.w >= 0.0 {
                offer_point(find_cell(own), point, normal, rng);
                return value;
            }
        }
    }
}
    let local = read_or_create_cell(own, point, normal, own_size, cell_lifetime, rng);
@if(CAMERA_CACHE_SOURCE) {
    if local.w < 0.0 && !sky_changed() {
        var source_slot = own.first_slot;
        for (var i = 0u; i < WORLD_CACHE_MAX_SEARCH_STEPS; i++) {
            if atomicLoad(&camera_cache_source.checksums[source_slot]) == own.checksum {
                let state = atomicLoad(&camera_cache_source.life[source_slot]);
                if state != 0u && state != CACHE_RECORD_PENDING {
                    let record = state >> 8u;
                    let geometry = camera_cache_source.records[record].geometry;
                    if geometry.last_traced_frame != 0u {
                        return vec4f(camera_cache_source.records[record].radiance.rgb,
                            geometry.support_radius + distance(point, geometry.world_position));
                    }
                }
            }
            source_slot = wrap_key(source_slot + 1u);
        }
    }
}
    return local;
}

// The first of the 3 slots that a cell's record can occupy, and the checksum that names the cell.
struct CellAddress {
    first_slot: u32,
    checksum: u32,
}

// The cell that holds `point` in the grid of cells of `cell_size`, for a surface whose normal
// has the bin `normal_bin`. Quantized coordinates at two cell widths can name physically
// disjoint surfaces. The integral normal bins have zero low mantissa bits; the grid's level is
// packed there, so the oriented hemisphere and the cell width both survive hashing.
fn cell_address(point: vec3f, cell_size: f32, normal_bin: vec3u) -> CellAddress {
    let cube = bitcast<vec3<u32>>(quantize_position(point, cell_size));
    let level = (bitcast<u32>(cell_size) - bitcast<u32>(WORLD_CACHE_POSITION_BASE_CELL_SIZE)) >> 23u;
    let bin = normal_bin | vec3u(0u, 0u, level);
    return CellAddress(compute_key(cube, bin), compute_checksum(cube, bin));
}

// The slot that holds `cell`, or WORLD_CACHE_CELL_NOT_FOUND.
@if(!WORLD_CACHE_NON_ATOMIC_LIFE_BUFFER)
fn find_cell(cell: CellAddress) -> u32 {
    var slot = cell.first_slot;
    for (var i = 0u; i < WORLD_CACHE_MAX_SEARCH_STEPS; i++) {
        if atomicLoad(&world_cache.checksums[slot]) == cell.checksum { return slot; }
        slot = wrap_key(slot + 1u);
    }
    return WORLD_CACHE_CELL_NOT_FOUND;
}

// The stored irradiance of the cell in `slot` (rgb) and the radius around `point` of everything
// that it depends on (w). w is -1 for a cell without a completed update and -2 for a cell that
// waits for a record. A cell with irradiance lives `cell_lifetime` more frames, and so does a
// cell without irradiance when `keeps_alive` is set.
@if(!WORLD_CACHE_NON_ATOMIC_LIFE_BUFFER)
fn read_cell(slot: u32, point: vec3f, cell_lifetime: u32, keeps_alive: bool) -> vec4f {
    let state = atomicLoad(&world_cache.life[slot]);
    // The lookup that claimed the slot has not stored its record yet.
    if state == 0u { return vec4f(0.0, 0.0, 0.0, -1.0); }
    if state == CACHE_RECORD_PENDING { return vec4f(0.0, 0.0, 0.0, -2.0); }
    let record = state >> 8u;
    let geometry = world_cache.records[record].geometry;
    let traced = geometry.last_traced_frame != 0u;
    if traced || keeps_alive {
        let refreshed = (record << 8u) | cell_lifetime;
@if(!WORLD_CACHE_QUERY_ATOMIC_MAX_LIFETIME) {
        if state != refreshed { atomicStore(&world_cache.life[slot], refreshed); }
}
@if(WORLD_CACHE_QUERY_ATOMIC_MAX_LIFETIME) {
        if state < refreshed { atomicMax(&world_cache.life[slot], refreshed); }
}
    }
    if !traced { return vec4f(0.0, 0.0, 0.0, -1.0); }
    return vec4f(world_cache.records[record].radiance.rgb,
        geometry.support_radius + distance(point, geometry.world_position));
}

// Offers `point` and `normal` as the stored point and normal of the cell in `slot`, which is the
// cell of `point`. Does nothing for WORLD_CACHE_CELL_NOT_FOUND and for a cell without a record.
//
// Each offer draws a random 31-bit number. The record keeps the offer with the largest number
// since the cell's last update, so every lookup of the cell has the same chance. Of N offers,
// about ln(N) are written. The record's offer word is 0 without an offer. While a lookup writes
// its point and normal the word has OFFER_BUSY set, which is above every number, so no second
// lookup writes at the same time.
@if(!WORLD_CACHE_NON_ATOMIC_LIFE_BUFFER)
fn offer_point(slot: u32, point: vec3f, normal: vec3f, rng: ptr<function, u32>) {
    if slot == WORLD_CACHE_CELL_NOT_FOUND { return; }
    let state = atomicLoad(&world_cache.life[slot]);
    if state == 0u || state == CACHE_RECORD_PENDING { return; }
    let record = state >> 8u;
    let number = (rand_u(rng) >> 1u) | 1u;
    let held = atomicLoad(&world_cache.records[record].offer);
    if number <= held { return; }
    let claim = atomicCompareExchangeWeak(&world_cache.records[record].offer, held, number | OFFER_BUSY);
    if !claim.exchanged { return; }
    world_cache.records[record].offered_position = point;
    world_cache.records[record].offered_normal = normal;
    atomicStore(&world_cache.records[record].offer, number);
}

// Reads `cell`, which is the cell of `point`, and offers `point` to it. When none of the 3 slots
// holds the cell, the lookup creates it: the new record stores `point` and `normal`. All 3 slots
// are compared with the checksum before an empty slot is claimed, so a cell whose record stands
// behind a slot that another cell has left does not get a second record.
@if(!WORLD_CACHE_NON_ATOMIC_LIFE_BUFFER)
fn read_or_create_cell(cell: CellAddress, point: vec3f, normal: vec3f, cell_size: f32, cell_lifetime: u32, rng: ptr<function, u32>) -> vec4f {
    let found = find_cell(cell);
    if found != WORLD_CACHE_CELL_NOT_FOUND {
        offer_point(found, point, normal, rng);
        return read_cell(found, point, cell_lifetime, true);
    }
    var slot = cell.first_slot;
    for (var i = 0u; i < WORLD_CACHE_MAX_SEARCH_STEPS; i++) {
        var existing = atomicLoad(&world_cache.checksums[slot]);
        if existing == WORLD_CACHE_EMPTY_CELL {
            let claim = atomicCompareExchangeWeak(&world_cache.checksums[slot], WORLD_CACHE_EMPTY_CELL, cell.checksum);
            if claim.exchanged {
                let record = allocate_cache_record();
                if record == CACHE_RECORD_PENDING {
                    atomicStore(&world_cache.life[slot], CACHE_RECORD_PENDING);
                    atomicAdd(&world_cache.pending_records, 1u);
                    return vec4f(0.0, 0.0, 0.0, -2.0);
                }
                world_cache.records[record].hash_slot = slot;
                world_cache.records[record].geometry.world_position = point;
                world_cache.records[record].geometry.world_normal = normal;
                world_cache.records[record].cell_size = cell_size;
                // A recycled record does not keep an offer that its former cell received.
                atomicStore(&world_cache.records[record].offer, 0u);
                // New and recycled records have no completed trace yet.
                atomicStore(&world_cache.life[slot], (record << 8u) | cell_lifetime);
                return vec4f(0.0, 0.0, 0.0, -1.0);
            }
            existing = claim.old_value;
            if existing == WORLD_CACHE_EMPTY_CELL { continue; }
        }
        // Another lookup created the cell after the search above.
        if existing == cell.checksum {
            offer_point(slot, point, normal, rng);
            return read_cell(slot, point, cell_lifetime, true);
        }
        slot = wrap_key(slot + 1u);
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
