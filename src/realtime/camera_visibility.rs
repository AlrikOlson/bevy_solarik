//! A view's first optical boundary, valid only between the two lighting passes of one frame.
use bevy_ecs::entity::Entity;
use bevy_image::ToExtents;
use bevy_math::UVec2;
use bevy_render::{
    render_resource::{
        TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, TextureView,
    },
    renderer::RenderDevice,
};
use std::sync::{Mutex, OnceLock};

pub(super) const HAS_CAMERA_HITS: u32 = 1 << 30;

pub(super) fn texture(device: &RenderDevice, size: UVec2) -> TextureView {
    device
        .create_texture(&TextureDescriptor {
            label: Some("solarik_camera_visibility"),
            size: size.to_extents(),
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba32Uint,
            usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

#[derive(Default)]
pub(super) struct CameraHits {
    image: OnceLock<TextureView>,
    medium: OnceLock<TextureView>,
    owner: Mutex<Option<(Entity, u32)>>,
}

impl CameraHits {
    pub fn image(&self, device: &RenderDevice, size: UVec2) -> &TextureView {
        self.image.get_or_init(|| texture(device, size))
    }

    pub fn medium(&self, device: &RenderDevice) -> &TextureView {
        self.medium.get_or_init(|| texture(device, UVec2::ONE))
    }

    pub fn published(&self, entity: Entity, frame: u32) -> bool {
        *self
            .owner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            == Some((entity, frame))
    }

    pub fn publish(&self, entity: Entity, frame: u32) {
        *self
            .owner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some((entity, frame));
    }
}

#[cfg(feature = "graphics_debug")]
use core::sync::atomic::{AtomicU64, Ordering};

#[cfg(feature = "graphics_debug")]
#[derive(Default)]
pub(super) struct OpticalShading(AtomicU64);

#[cfg(feature = "graphics_debug")]
impl OpticalShading {
    pub fn record_shading(&self, frame: u32, width: u32, deferred: bool) {
        self.0.store(
            ((u64::from(frame) + 1) << 5) | (u64::from(deferred) << 4) | u64::from(width),
            Ordering::Relaxed,
        );
    }

    pub fn shading(&self, frame: u32) -> Option<(u32, bool)> {
        let last = self.0.load(Ordering::Relaxed);
        (last >> 5 == u64::from(frame) + 1).then_some(((last & 15) as u32, last & 16 != 0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_ecs::world::World;

    #[test]
    fn only_the_last_view_to_record_can_consume_visibility() {
        let mut world = World::new();
        let first = world.spawn_empty().id();
        let second = world.spawn_empty().id();
        let hits = CameraHits::default();

        assert!(!hits.published(first, 0));
        hits.publish(first, 0);
        assert!(hits.published(first, 0));
        assert!(!hits.published(second, 0));
        hits.publish(second, 0);
        assert!(!hits.published(first, 0));
        assert!(hits.published(second, 0));
        assert!(!hits.published(second, 1));
    }
}
