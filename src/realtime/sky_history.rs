//! Which revision of the scene's sky sampling table a camera's lighting
//! history was built from.
//!
//! The scene's table (`crate::scene::SkyTable`) counts the frames in which it
//! was built. Each camera stores two revisions in its world cache buffer: the
//! one of its latest lighting pass and the one before. The lighting shaders
//! discard the camera's history in a frame in which the two differ
//! (`sky_changed` in `realtime_bindings.wesl`).
use crate::scene::SkyTable;
use bevy_render::render_resource::Buffer;

// Each successful base pass writes one slot. The other still names the scene
// that produced this camera's history, including after skipped camera frames.
// The shader tests equality, so the order of the slots is immaterial.
#[derive(Default)]
pub(super) struct ViewSkyHistory(core::sync::atomic::AtomicU8);

impl ViewSkyHistory {
    fn checkpoint(&self) -> u8 {
        self.0.load(core::sync::atomic::Ordering::Relaxed)
    }

    pub(super) fn copy_last_revision(
        &self,
        source: &Buffer,
        new_cache: &Buffer,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        let slot = self.checkpoint();
        if slot != 0 {
            let offset = super::world_cache::SKY_REVISIONS_OFFSET;
            // The new view's first observe writes slot zero. Compare both words on the GPU.
            encoder.copy_buffer_to_buffer(
                source,
                offset + 4 * u64::from(slot - 1),
                new_cache,
                offset + 4,
                4,
            );
        }
    }

    pub(super) fn matches_source_presence(&self, sky: &SkyTable) -> bool {
        (self.checkpoint() != 0) == sky.has_sky()
    }

    pub(super) fn observe(
        &self,
        sky: &SkyTable,
        cache: &Buffer,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        use core::sync::atomic::Ordering::Relaxed;
        let previous = self.0.load(Relaxed);
        let offset = super::world_cache::SKY_REVISIONS_OFFSET;
        if sky.has_sky() {
            let next = if previous == 1 { 2 } else { 1 };
            encoder.copy_buffer_to_buffer(
                sky.changes(),
                SkyTable::REVISION_OFFSET,
                cache,
                offset + 4 * u64::from(next - 1),
                4,
            );
            self.0.store(next, Relaxed);
        } else if previous != 0 {
            encoder.clear_buffer(cache, offset, Some(8));
            self.0.store(0, Relaxed);
        }
    }
}
