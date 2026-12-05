//! Two history textures that a resolve pass reads and writes in alternate
//! frames: each frame reads the one the previous frame wrote and writes the other.

use core::sync::atomic::{AtomicU32, Ordering};

use bevy_image::ToExtents;
use bevy_math::UVec2;
use bevy_render::{
    render_resource::{
        TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, TextureView,
    },
    renderer::RenderDevice,
};

pub(super) struct AlternatingHistory {
    histories: [TextureView; 2],
    /// Index of the history written last.
    written: AtomicU32,
    /// Frame count + 1 of the frame that wrote it; 0 before the first frame.
    written_frame: AtomicU32,
}

/// The histories one frame reads and writes.
pub(super) struct AlternatingFrame<'a> {
    pub previous: &'a TextureView,
    pub current: &'a TextureView,
    /// The previous history was written by the frame before `frame`.
    pub consecutive: bool,
    index: u32,
    frame: u32,
}

impl AlternatingHistory {
    /// Two `Rgba32Uint` textures of `size` that shaders read and store.
    pub fn new(device: &RenderDevice, size: UVec2, labels: [&'static str; 2]) -> Self {
        Self {
            histories: labels.map(|label| {
                device
                    .create_texture(&TextureDescriptor {
                        label: Some(label),
                        size: size.to_extents(),
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: TextureDimension::D2,
                        format: TextureFormat::Rgba32Uint,
                        usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    })
                    .create_view(&Default::default())
            }),
            written: AtomicU32::new(0),
            written_frame: AtomicU32::new(0),
        }
    }

    /// The histories that `frame` (the app's frame count) reads and writes.
    pub fn frame(&self, frame: u32) -> AlternatingFrame<'_> {
        let written = self.written.load(Ordering::Relaxed) & 1;
        let index = written ^ 1;
        let last = self.written_frame.load(Ordering::Relaxed);
        AlternatingFrame {
            previous: &self.histories[written as usize],
            current: &self.histories[index as usize],
            consecutive: last != 0 && last == frame,
            index,
            frame,
        }
    }

    /// Records that the resolve pass of `frame` wrote its history.
    pub fn finish(&self, frame: &AlternatingFrame<'_>) {
        self.written.store(frame.index, Ordering::Relaxed);
        self.written_frame
            .store(frame.frame.wrapping_add(1), Ordering::Relaxed);
    }
}
