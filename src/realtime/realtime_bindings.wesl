import bevy_render::view::View;
import bevy_pbr::prepass::bindings::PreviousViewUniforms;
import bevy_solarik::scene::sampling::LightSample;

enable wgpu_ray_query;



@group(1) @binding(0) var view_output: texture_storage_2d<rgba16float, read_write>;
@group(1) @binding(1) var<storage, read_write> light_tile_samples: array<LightSample>;
@group(1) @binding(2) var light_tile_resolved_samples: texture_2d<u32>;
@group(1) @binding(3) var di_reservoirs_a: texture_storage_2d<rgba32uint, read_write>;
@group(1) @binding(4) var<storage, read_write> di_reservoirs_b: array<vec4u>;
@group(1) @binding(5) var<storage, read_write> gi_reservoirs_a: array<PackedReservoir>;
@group(1) @binding(6) var<storage, read_write> gi_reservoirs_b: array<PackedReservoir>;
@group(1) @binding(7) var gbuffer: texture_2d<u32>;
@group(1) @binding(8) var depth_buffer: texture_depth_2d;
@group(1) @binding(9) var motion_vectors: texture_2d<f32>;
// Camera-local reverse-Z, packed base color and packed normal for temporal reuse.
@group(1) @binding(10) var previous_surface: texture_storage_2d<rgba32uint, read_write>;
@group(1) @binding(12) var<uniform> view: View;
@group(1) @binding(13) var<uniform> previous_view: PreviousViewUniforms;

// Dispatch, projection, reservoirs and guide textures all use view-local pixels.
// Bevy’s current color, deferred, depth and motion attachments span the shared target.
fn attachment_pixel(local_pixel: vec2u) -> vec2u {
    return vec2u(view.main_pass_viewport.xy) + local_pixel;
}

// The update scheduler admits at most this many live cells per view and frame.
const WORLD_CACHE_CELL_UPDATES_SOFT_CAP = 40000u;

// A directory slot can remember a unique request while its physical pool is full.
const CACHE_RECORD_PENDING = 0xffffffffu;

// The hash directory stays stable when the view grows its physical record pool.
struct WorldCacheRecord {
    geometry: WorldCacheGeometryData,
    radiance: vec4f,
    luminance_delta: f32,
    // Stack and compacted-list entries have independent lifetimes from this record.
    free_record: u32,
    active_record: u32,
    hash_slot: u32,
    // The surface point and normal of one lookup that reached this cell since
    // the cell's last update (`offer_point`). The next update moves `geometry`
    // to them (`take_offered_point`).
    offered_position: vec3f,
    // 0: no offer. Bit 31: a lookup is writing its offer. Bits 0 to 30: the
    // random number of the lookup whose point and normal the two fields hold.
    offer: atomic<u32>,
    offered_normal: vec3f,
    // Edge length in metres of the cell's cube.
    cell_size: f32,
}

struct WorldCacheStorage {
    checksums: array<atomic<u32>, constants::WORLD_CACHE_SIZE>,
    // Low eight bits are the lifetime. The rest select the resident record.
    @if(WORLD_CACHE_NON_ATOMIC_LIFE_BUFFER) life: array<u32, constants::WORLD_CACHE_SIZE>,
    @if(!(WORLD_CACHE_NON_ATOMIC_LIFE_BUFFER)) life: array<atomic<u32>, constants::WORLD_CACHE_SIZE>,
    active_cells_new_radiance: array<vec4f, WORLD_CACHE_CELL_UPDATES_SOFT_CAP>,
    work_indices: array<u32, max(constants::WORLD_CACHE_SIZE / 8u, WORLD_CACHE_CELL_UPDATES_SOFT_CAP)>,
    sky_revisions: vec2u,
    occupied: atomic<u32>,
    pending_records: atomic<u32>,
    probe_misses: atomic<u32>,
    records: array<WorldCacheRecord>,
}
@group(1) @binding(14) var<storage, read_write> world_cache: WorldCacheStorage;
// Compare the environment this view last shaded with the current scene publication.
fn sky_changed() -> bool { return world_cache.sky_revisions.x != world_cache.sky_revisions.y; }
@if((WORLD_CACHE_PRIORITY_ATOMIC_BUFFER))
@group(1) @binding(21) var<storage, read_write> world_cache_b: array<atomic<u32>, 1024u>;
@if((!(WORLD_CACHE_PRIORITY_ATOMIC_BUFFER)))
@group(1) @binding(21) var<storage, read_write> world_cache_b: array<u32, 1024u>;

@group(1) @binding(23) var<storage, read_write> world_cache_active_cells_count: u32;

// Subsurface passes (`subsurface_light.wesl`). Walk estimates of this frame:
// light in exposed units divided by base colour (rgb), shortest mean free path in metres (a).
@group(1) @binding(41) var subsurface_samples: texture_storage_2d<rgba16float, read_write>;
// Subsurface history of the previous frame and of this frame: half-float red and
// green; half-float blue and frame count; raster depth; G-buffer word with the packed normal.
@group(1) @binding(42) var previous_subsurface_history: texture_2d<u32>;
@group(1) @binding(43) var subsurface_history: texture_storage_2d<rgba32uint, write>;

// Light of analytic lights at every camera pixel (`sample_direct_light` in
// `restir_di.wesl`, `direct_light.wesl`): the unshadowed light in exposed units
// as RGB9E5; the half-float ratio of the shaded sample to it, red and green;
// blue and the penumbra width in metres; unused.
@group(1) @binding(48) var direct_light_samples: texture_storage_2d<rgba32uint, read_write>;
// Direct light history of the previous frame and of this frame: half-float ratio
// red and green; blue and frame count; raster depth; the G-buffer normal word
// with the remembered penumbra width in pixels in its top 8 bits.
@group(1) @binding(49) var previous_direct_light_history: texture_2d<u32>;
@group(1) @binding(50) var direct_light_history: texture_storage_2d<rgba32uint, write>;

// Diffuse and specular light of each camera pixel's opaque surface, divided by
// the surface's colour factors. The word layout is in `surface_light.wesl`.
@group(1) @binding(51) var surface_light: texture_storage_2d<rgba32uint, read_write>;

// Lighting change measurement: the word layout is in `light_change.wesl`.
@group(1) @binding(44) var<storage, read_write> light_change: array<u32>;
// History confidence per 3 x 3 pixel block. The confidence pass writes it
// through binding 45; later passes of the same frame read it through binding 46.
@group(1) @binding(45) var light_confidence_out: texture_storage_2d<r32float, write>;
@group(1) @binding(46) var light_confidence: texture_2d<f32>;

@if((DLSS_RR_GUIDE_BUFFERS))
@group(2) @binding(0) var diffuse_albedo: texture_storage_2d<rgba8unorm, write>;
@if((DLSS_RR_GUIDE_BUFFERS))
@group(2) @binding(1) var specular_albedo: texture_storage_2d<rgba8unorm, write>;
@if((DLSS_RR_GUIDE_BUFFERS))
@group(2) @binding(2) var normal_roughness: texture_storage_2d<rgba16float, write>;
@if((DLSS_RR_GUIDE_BUFFERS))
@group(2) @binding(3) var dlss_rr_depth: texture_storage_2d<r32float, write>;
@if((DLSS_RR_GUIDE_BUFFERS))
@group(2) @binding(4) var specular_motion_vectors: texture_storage_2d<rg16float, write>;

// frame_index retains the renderer's scrambled RNG seed. It is not a clock.
// reset bit 0: all history; bit 1: geometry changed; bit 2: regional support available;
// bit 4: a history confidence was measured (history_confidence.wesl).
// The primary glass pass uses bit 31 for camera-owned optical reconstruction.
// A finite stable_radius bounds the region untouched by changed occluders.
struct PushConstants {
    frame_index: u32, reset: u32, render_frame: u32, stable_radius: f32,
    @if(DEFER_OPTICAL_LIGHTING) band_y: u32,
    @if(DEFER_OPTICAL_LIGHTING) geometry_width: u32,
    @if(DEFER_OPTICAL_LIGHTING) shading_width: u32,
}
var<immediate> constants: PushConstants;

// Matches prepare::gi_reservoir_size. Position, radiance, weight and optional
// support retain their full precision across both reuse passes.
struct PackedReservoir {
    position: vec3f,
    normal_age_count: u32,
    radiance: vec3f,
    weight: f32,
    @if(REGIONAL_HISTORY) support_radius: f32,
}

struct Reservoir {
    sample_point_world_position: vec3<f32>,
    // Frames since this endpoint radiance was sampled; preserved by spatial reuse.
    sample_age: f32,
    radiance: vec3<f32>,
    confidence_weight: f32,
    sample_point_world_normal: vec3<f32>,
    unbiased_contribution_weight: f32,
    // Sphere about sample_point_world_position enclosing retained dependencies.
    @if((REGIONAL_HISTORY)) support_radius: f32, 
}

struct WorldCacheGeometryData {
    world_position: vec3<f32>,
    last_traced_frame: u32,
    world_normal: vec3<f32>,
    // Conservative support of every contribution retained in radiance.
    support_radius: f32
}
