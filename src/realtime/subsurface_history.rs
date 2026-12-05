//! Per-view textures of the realtime subsurface passes in `subsurface_light.wesl`.
//! A view creates them the first time it renders a scene that holds a
//! subsurface material: 40 bytes per pixel, 83 MB at 1920 × 1080.

use core::sync::atomic::{AtomicU32, Ordering};

use bevy_image::ToExtents;
use bevy_math::UVec2;
use bevy_render::{
    render_resource::{
        TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, TextureView,
    },
    renderer::RenderDevice,
};

/// Bit of the passes' `reset` constant: the view runs the denoiser, so the
/// resolve pass filters and accumulates the walk estimates. Without it, the
/// resolve pass adds each frame's estimate unchanged.
pub(super) const SUBSURFACE_FILTERED: u32 = 1 << 8;
/// Bit of the passes' `reset` constant: the history read in this frame was
/// written by this view's previous frame, and the view requested no reset.
pub(super) const SUBSURFACE_HISTORY: u32 = 1 << 9;
/// Bit of the passes' `reset` constant: the scene reported a history event
/// (a light, object, material or environment change) for this frame. The
/// resolve pass then keeps at most 8 frames of history.
pub(super) const SUBSURFACE_LIGHTING_CHANGED: u32 = 1 << 10;

pub(super) struct SubsurfaceTargets {
    /// One walk estimate per pixel and frame (`Rgba16Float`, 8 bytes per pixel):
    /// light in exposed units divided by the base colour in RGB, and the
    /// material's shortest mean free path in metres in A.
    pub samples: TextureView,
    /// Two alternating histories (`Rgba32Uint`, 16 bytes per pixel each):
    /// half-float red and green; half-float blue and frame count; raster
    /// depth; the G-buffer word that holds the packed normal.
    histories: [TextureView; 2],
    /// Index of the history written last.
    written: AtomicU32,
    /// Frame count + 1 of the frame that wrote it; 0 before the first frame.
    written_frame: AtomicU32,
}

/// The histories one frame reads and writes.
pub(super) struct SubsurfaceFrame<'a> {
    pub previous: &'a TextureView,
    pub current: &'a TextureView,
    /// The previous history was written by the frame before `frame`.
    pub consecutive: bool,
    index: u32,
    frame: u32,
}

impl SubsurfaceTargets {
    pub fn new(device: &RenderDevice, size: UVec2) -> Self {
        let texture = |label, format, usage| {
            device
                .create_texture(&TextureDescriptor {
                    label: Some(label),
                    size: size.to_extents(),
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let history = |label| {
            texture(
                label,
                TextureFormat::Rgba32Uint,
                TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
            )
        };
        Self {
            samples: texture(
                "solarik_subsurface_samples",
                TextureFormat::Rgba16Float,
                TextureUsages::STORAGE_BINDING,
            ),
            histories: [
                history("solarik_subsurface_history_a"),
                history("solarik_subsurface_history_b"),
            ],
            written: AtomicU32::new(0),
            written_frame: AtomicU32::new(0),
        }
    }

    /// The histories that `frame` (the app's frame count) reads and writes.
    pub fn frame(&self, frame: u32) -> SubsurfaceFrame<'_> {
        let written = self.written.load(Ordering::Relaxed) & 1;
        let index = written ^ 1;
        let last = self.written_frame.load(Ordering::Relaxed);
        SubsurfaceFrame {
            previous: &self.histories[written as usize],
            current: &self.histories[index as usize],
            consecutive: last != 0 && last == frame,
            index,
            frame,
        }
    }

    /// Records that the resolve pass of `frame` wrote its history.
    pub fn finish(&self, frame: &SubsurfaceFrame<'_>) {
        self.written.store(frame.index, Ordering::Relaxed);
        self.written_frame
            .store(frame.frame.wrapping_add(1), Ordering::Relaxed);
    }
}
