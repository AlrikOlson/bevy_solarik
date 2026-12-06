//! Bounded lighting counter handles for opt-in native capture readbacks.
use alloc::vec::Vec;
use bevy_ecs::world::World;
use bevy_render::render_resource::Buffer;

/// Reference ablation that empties the light-side estimate in an otherwise identical game frame.
/// The field stays marked as present, so camera paths still leave sunlight that
/// glass reflected or refracted to the field and the frame holds direct light only.
#[derive(bevy_ecs::resource::Resource)]
pub struct EmptyCausticField;

/// The published light-side spatial index and power packets for reference captures.
pub fn caustic_photons(world: &World) -> Option<&Buffer> {
    world
        .get_resource::<super::caustics::Caustics>()
        .map(|field| &field.map)
}

/// Number of base lighting passes recorded since this render-world view was prepared.
pub fn completed_frames(world: &World, view: bevy_ecs::entity::Entity) -> Option<u32> {
    let resources = world.get::<super::prepare::SolarikLightingResources>(view)?;
    Some(
        resources
            .completed_frames
            .load(core::sync::atomic::Ordering::Relaxed),
    )
}

/// Whether the realtime compositor can render every admitted glass material for this view.
pub fn primary_glass_ready(world: &World, view: bevy_ecs::entity::Entity) -> bool {
    let Some(scene) = world.get_resource::<crate::scene::RaytracingSceneBindings>() else {
        return false;
    };
    if scene.glass_entities.is_empty() {
        return true;
    }
    world
        .get::<bevy_render::view::ExtractedView>(view)
        .is_some_and(|v| {
            world
                .get_resource::<super::node::PrimaryGlassViews>()
                .is_some_and(|p| p.ready.contains_key(&v.retained_view_entity))
        })
}

/// The opaque denoiser's diffuse light of the last frame in scene units,
/// without the surfaces' diffuse colour factors. Alpha is the number of frames
/// the value averages; 0 where the denoiser filtered no diffuse light; -1
/// where the pixel shows the value of the pixel at the offset in red and green.
pub fn denoised_diffuse(
    world: &World,
    view: bevy_ecs::entity::Entity,
) -> Option<&bevy_render::render_resource::TextureView> {
    let history = world.get::<super::denoise::History>(view)?;
    history.last.map(|_| &history.previous.diffuse)
}

/// The opaque denoiser's specular light of the last frame in scene units,
/// without the surfaces' specular factors. Alpha is the number of frames the
/// value averages; 0 where the denoiser filtered no specular light. A mirror
/// pixel holds the light that its mirror reflects.
pub fn denoised_specular(
    world: &World,
    view: bevy_ecs::entity::Entity,
) -> Option<&bevy_render::render_resource::TextureView> {
    let history = world.get::<super::denoise::History>(view)?;
    history.last.map(|_| &history.previous.specular)
}

/// Current camera guides. A mirror stores tagged virtual depth, path identity,
/// packed current-to-prior grid displacement and expected previous virtual depth.
pub fn denoising_guides(
    world: &World,
    view: bevy_ecs::entity::Entity,
) -> Option<&bevy_render::render_resource::TextureView> {
    let history = world.get::<super::denoise::History>(view)?;
    history.last.map(|_| &history.previous.guides)
}

/// Resident scene sampling table and change counter. The counter is the second u32.
pub fn sky_distribution(world: &World) -> Option<(&Buffer, &Buffer)> {
    let sky = world.get_resource::<super::sky::SkyDistribution>()?;
    Some((&sky.table, sky.revision()))
}

/// Opt-in GPU timestamp pair for the environment sampling pass.
#[derive(bevy_ecs::resource::Resource)]
pub struct SkyPassTimer {
    queries: crate::SolarikPassTimestamps,
    frame: core::sync::atomic::AtomicU64,
}

impl SkyPassTimer {
    pub fn new(queries: wgpu::QuerySet) -> Self {
        Self {
            queries: crate::SolarikPassTimestamps(queries),
            frame: u64::MAX.into(),
        }
    }

    pub fn recorded(&self, frame: u32) -> bool {
        self.frame.load(core::sync::atomic::Ordering::Relaxed) == u64::from(frame)
    }

    pub(super) fn begin(&self, frame: u32) -> wgpu::ComputePassTimestampWrites<'_> {
        self.frame
            .store(u64::from(frame), core::sync::atomic::Ordering::Relaxed);
        self.queries.writes()
    }
}

/// Width of the dispatched shading cell in native pixels, and whether optical lighting used separate passes.
pub fn optical_shading(world: &World, view: bevy_ecs::entity::Entity) -> Option<(u32, bool)> {
    let resources = world.get::<super::prepare::SolarikLightingResources>(view)?;
    resources
        .optical_shading
        .shading(world.get_resource::<bevy_diagnostic::FrameCount>()?.0)
}

/// Number of samples per sharp reflection pixel submitted in the latest base pass.
pub fn reflection_samples(world: &World, view: bevy_ecs::entity::Entity) -> Option<u32> {
    let resources = world.get::<super::prepare::SolarikLightingResources>(view)?;
    Some(
        resources
            .reflection_samples
            .load(core::sync::atomic::Ordering::Relaxed),
    )
}

/// Dispatch arguments from the last classified view sharing this extent. The fourth
/// word counts 8×8 blocks and includes unused lanes in partially populated blocks.
pub fn last_shading_dispatch(world: &World, view: bevy_ecs::entity::Entity) -> Option<&Buffer> {
    world
        .get::<super::denoise::History>(view)?
        .scratch
        .last_shading_dispatch()
}

/// Byte layout of the buffer that [`cache_pool`] returns.
///
/// The buffer starts with `slots` checksum words (u32, 0 marks an empty slot),
/// followed at `life_offset` by `slots` life words: the low 8 bits count the
/// frames that the cell lives without another lookup, the other 24 bits are
/// the index of the cell's record, 0 marks a slot without a record and
/// `u32::MAX` a slot that waits for one. Three u32 counters stand at
/// `counters_offset`: records in use, slots that wait for a record, and
/// lookups since the cache was created whose searched slots all held other
/// cells. Records of `record_bytes` start at `records_offset`. A record holds,
/// in order: the stored point (3 f32), the render frame of its last update
/// (u32, 0 before the first), the stored normal (3 f32), the support radius
/// (f32), the irradiance (3 f32), the number of averaged updates (f32), the
/// luminance change (f32), two u32 of the record lists, the record's slot
/// (u32), the surface point of one lookup that reached the cell since its last
/// update (3 f32), the random number of that lookup (u32, 0 without one), the
/// normal of that lookup (3 f32), and the edge length of the cell's cube in
/// metres (f32).
#[derive(Debug, Clone, Copy)]
pub struct CacheLayout {
    pub slots: u64,
    pub life_offset: u64,
    pub counters_offset: u64,
    pub records_offset: u64,
    pub record_bytes: u64,
}

pub const CACHE_LAYOUT: CacheLayout = CacheLayout {
    slots: super::world_cache::WORLD_CACHE_SIZE,
    life_offset: super::world_cache::WORLD_CACHE_SIZE * 4,
    counters_offset: super::world_cache::PRESSURE_OFFSET,
    records_offset: super::world_cache::RECORDS_OFFSET,
    record_bytes: super::world_cache::RECORD_BYTES,
};

/// The view's hash pool, byte offset of its three u32 counters, and resident record capacity.
pub fn cache_pool(world: &World, view: bevy_ecs::entity::Entity) -> Option<(Buffer, u64, u32)> {
    let view = world.get::<super::prepare::SolarikLightingResources>(view)?;
    Some((
        view.world_cache.buffer.clone(),
        super::world_cache::PRESSURE_OFFSET,
        view.world_cache.capacity(),
    ))
}

/// Return production cache counters and indirect dispatches, without changing lighting.
pub fn buffers(world: &mut World) -> Vec<(&'static str, Buffer)> {
    let mut result = Vec::new();
    for resources in world
        .query::<&super::prepare::SolarikLightingResources>()
        .iter(world)
    {
        result.extend([
            (
                "cache_active_count",
                resources.world_cache_active_cells_count.clone(),
            ),
            ("cache_work_statistics", resources.world_cache_b.clone()),
            (
                "cache_dispatch",
                resources.world_cache_active_cells_dispatch.clone(),
            ),
        ]);
    }
    result
}
