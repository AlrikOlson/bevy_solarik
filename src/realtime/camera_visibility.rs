//! A view's first optical boundary, valid only between the two lighting passes of one frame.
use bevy_image::ToExtents;
use bevy_math::UVec2;
use bevy_render::{
    render_resource::{
        TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, TextureView,
    },
    renderer::RenderDevice,
};
use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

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
    frame: AtomicU64,
    #[cfg(feature = "graphics_debug")]
    shading: AtomicU64,
}

impl CameraHits {
    pub fn image(&self, device: &RenderDevice, size: UVec2) -> &TextureView {
        self.image.get_or_init(|| texture(device, size))
    }

    pub fn medium(&self, device: &RenderDevice) -> &TextureView {
        self.medium.get_or_init(|| texture(device, UVec2::ONE))
    }

    pub fn published(&self, frame: u32) -> bool {
        self.frame.load(Ordering::Relaxed) == u64::from(frame) + 1
    }

    #[cfg(feature = "graphics_debug")]
    pub fn record_shading(&self, frame: u32, width: u32, deferred: bool) {
        self.shading.store(
            ((u64::from(frame) + 1) << 5) | (u64::from(deferred) << 4) | u64::from(width),
            Ordering::Relaxed,
        );
    }

    #[cfg(feature = "graphics_debug")]
    pub fn shading(&self, frame: u32) -> Option<(u32, bool)> {
        let last = self.shading.load(Ordering::Relaxed);
        (last >> 5 == u64::from(frame) + 1).then_some(((last & 15) as u32, last & 16 != 0))
    }

    pub fn publish(&self, frame: u32) {
        self.frame.store(u64::from(frame) + 1, Ordering::Relaxed);
    }
}
