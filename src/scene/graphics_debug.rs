//! Capture-only scene ownership and native buffer handles. No added default systems.
use alloc::vec::Vec;
use bevy_render::render_resource::Buffer;

/// Exact prepared scene receipt retained on settled frames.
#[derive(Default)]
pub struct SceneSnapshot {
    /// Roles and handles for bounded readback of actual GPU data, not CPU shadows.
    pub buffers: Vec<(&'static str, Buffer)>,
    /// Extracted ray instances, including unavailable BLAS candidates.
    pub instances: usize,
    /// Actual BLAS readiness/opacity/compaction generation.
    pub blas_generation: u64,
    /// Change tick of the extracted material dependency.
    pub material_change_tick: u32,
    /// Retained TLAS allocation slots.
    pub tlas_capacity: usize,
    /// Nonempty current TLAS slots, excluding cleared tail and unavailable BLAS.
    pub tlas_active: usize,
    /// Exact compact slot order, populated only with `super::CaptureSceneIndices`.
    pub active_indices: Vec<u32>,
}
/// Commands submitted for the current game pose, independent of camera count.
#[derive(Default, bevy_ecs::resource::Resource)]
pub struct PoseBuildStats {
    /// Actual native refits.
    pub refits: u32,
    /// Full builds for changed posed meshes.
    pub rebuilds: u32,
    /// Queue submissions containing one or more updated pose structures.
    pub submissions: u32,
    /// Bytes uploaded to the shared raster and ray vertex range.
    pub uploaded_bytes: u64,
}

/// The sampling table of the scene's sky image.
pub struct SkyTableSnapshot<'a> {
    /// One 32-bit float per texel, `side` texels wide, with the rows that
    /// `sky_table.wesl` lists.
    pub table: &'a bevy_render::render_resource::Texture,
    /// Cells per edge of a cube face.
    pub side: u32,
    /// Two words; the second is the number of frames in which the table was built.
    pub changes: &'a Buffer,
}

/// The scene's sky sampling table, when the ray tracing scene exists.
pub fn sky_table(world: &bevy_ecs::world::World) -> Option<SkyTableSnapshot<'_>> {
    let table = world.get_resource::<super::SkyTable>()?;
    Some(SkyTableSnapshot {
        table: table.texture(),
        side: table.side(),
        changes: table.changes(),
    })
}

/// Opt-in GPU timestamp pair for the pass that compares the sky image's
/// texels and builds the sampling table.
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

    /// The pass ran in render frame `frame`.
    pub fn recorded(&self, frame: u32) -> bool {
        self.frame.load(core::sync::atomic::Ordering::Relaxed) == u64::from(frame)
    }

    pub(super) fn begin(&self, frame: u32) -> wgpu::ComputePassTimestampWrites<'_> {
        self.frame
            .store(u64::from(frame), core::sync::atomic::Ordering::Relaxed);
        self.queries.writes()
    }
}
