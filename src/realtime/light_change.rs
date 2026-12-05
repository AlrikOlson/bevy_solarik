//! Per-view storage of the lighting change measurement in `light_change.wesl`
//! and the gradient pass in `restir_di.wesl`.
//!
//! A light change or a bounded geometry change no longer discards the history
//! of the indirect, denoising and subsurface passes and the world cache in the
//! whole image. For one pixel in each 3 × 3 pixel block, the gradient pass
//! shades the previous frame's direct light sample again with this frame's
//! lights and ray-tracing scene and compares the result with the luminance that
//! pixel had in the previous frame. The passes then filter these differences
//! over neighbouring blocks and convert them to a history confidence from 0
//! (the lighting changed) to 1 (it did not), one value per block. They also sum
//! the change and the luminance over the view; the world cache blends new
//! samples by at least that fraction.

use std::sync::Mutex;

use bevy_image::ToExtents;
use bevy_math::UVec2;
use bevy_render::{
    render_resource::{
        Buffer, BufferDescriptor, BufferUsages, TextureDescriptor, TextureDimension, TextureFormat,
        TextureUsages, TextureView,
    },
    renderer::RenderDevice,
};

/// Bit 4 of the `reset` constant of the indirect, subsurface and confidence
/// passes and of the denoiser flags: this frame measured a history confidence
/// per 3 × 3 pixel block, and history is limited by it instead of a reset.
pub(super) const HISTORY_CONFIDENCE: u32 = 1 << 4;
/// Bit 5 of the confidence pass's `reset` constant: the previous frame also
/// measured a confidence, so this frame blends with it.
pub(super) const PREVIOUS_CONFIDENCE: u32 = 1 << 5;
/// Side of the square pixel block that shares one gradient.
pub(super) const BLOCK: u32 = 3;
/// Passes of the filter over neighbouring blocks, with steps of 1, 2, 4 and 8
/// blocks: a footprint of 31 × 31 blocks.
pub(super) const FILTER_PASSES: u32 = 4;
/// Frames after the last light or bounded geometry change during which the
/// passes keep running. After a single change the temporal blend of the
/// confidence returns from 0 to 0.985 in 5 frames.
const WINDOW_FRAMES: u32 = 8;

/// What the scene publication reported for one frame of one view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HistoryEvent {
    /// No change that touches lighting history.
    None,
    /// Lights changed or bounded geometry changed: history is kept where the
    /// measured lighting did not change.
    Measured,
    /// All history is discarded in this frame.
    Reset,
}

/// Decides in which frames the measurement passes run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ConfidenceWindow {
    last_event: Option<u32>,
    last_run: Option<u32>,
}

/// One frame of measurement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ConfidenceRun {
    /// The previous frame also ran the passes; its confidence is valid.
    pub previous: bool,
}

impl ConfidenceWindow {
    /// Advance to `frame` and return whether the passes run in it.
    #[must_use]
    pub fn advance(&mut self, frame: u32, event: HistoryEvent) -> Option<ConfidenceRun> {
        match event {
            HistoryEvent::Reset => {
                self.last_event = None;
                self.last_run = None;
                return None;
            }
            HistoryEvent::Measured => self.last_event = Some(frame),
            HistoryEvent::None => {}
        }
        let open = self
            .last_event
            .is_some_and(|event| frame.wrapping_sub(event) < WINDOW_FRAMES);
        if !open {
            self.last_run = None;
            return None;
        }
        let previous = self.last_run == Some(frame.wrapping_sub(1));
        self.last_run = Some(frame);
        Some(ConfidenceRun { previous })
    }
}

/// Blocks across and down a view of `size` pixels.
#[must_use]
pub(super) fn block_grid(size: UVec2) -> UVec2 {
    UVec2::new(size.x.div_ceil(BLOCK), size.y.div_ceil(BLOCK))
}

/// 32-bit words of the per-view buffer: one per pixel for the previous direct
/// luminance, four per block for two filter buffers of (change, luminance), two
/// per block for the confidence of even and odd frames, two per workgroup of
/// 8 × 8 blocks for its summed (change, luminance), and two for the view's sum.
#[must_use]
pub(super) fn buffer_words(size: UVec2) -> u64 {
    let grid = block_grid(size);
    let pixels = u64::from(size.x) * u64::from(size.y);
    let blocks = u64::from(grid.x) * u64::from(grid.y);
    let groups = u64::from(grid.x.div_ceil(8)) * u64::from(grid.y.div_ceil(8));
    pixels + 6 * blocks + 2 * groups + 2
}

pub(super) struct ViewLightChange {
    /// Words in the order of `buffer_words`.
    pub buffer: Buffer,
    /// This frame's confidence per block (`R32Float`), written by the
    /// confidence pass and read by the indirect, denoising and subsurface passes.
    pub confidence: TextureView,
    window: Mutex<ConfidenceWindow>,
}

impl ViewLightChange {
    pub fn new(device: &RenderDevice, size: UVec2) -> Self {
        let buffer = device.create_buffer(&BufferDescriptor {
            label: Some("solarik_light_change"),
            size: buffer_words(size) * 4,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let confidence = device
            .create_texture(&TextureDescriptor {
                label: Some("solarik_light_confidence"),
                size: block_grid(size).to_extents(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::R32Float,
                usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        Self {
            buffer,
            confidence,
            window: Mutex::default(),
        }
    }

    pub fn advance(&self, frame: u32, event: HistoryEvent) -> Option<ConfidenceRun> {
        self.window
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .advance(frame, event)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passes_run_for_eight_frames_after_each_measured_change() {
        let mut window = ConfidenceWindow::default();
        assert_eq!(window.advance(10, HistoryEvent::None), None);
        assert_eq!(
            window.advance(11, HistoryEvent::Measured),
            Some(ConfidenceRun { previous: false })
        );
        for frame in 12..19 {
            assert_eq!(
                window.advance(frame, HistoryEvent::None),
                Some(ConfidenceRun { previous: true }),
                "frame {frame}"
            );
        }
        assert_eq!(window.advance(19, HistoryEvent::None), None);
        // A later change opens a new window without the old confidence.
        assert_eq!(
            window.advance(30, HistoryEvent::Measured),
            Some(ConfidenceRun { previous: false })
        );
    }

    #[test]
    fn a_reset_closes_the_window_and_a_skipped_frame_drops_the_old_confidence() {
        let mut window = ConfidenceWindow::default();
        assert!(window.advance(5, HistoryEvent::Measured).is_some());
        assert_eq!(window.advance(6, HistoryEvent::Reset), None);
        assert_eq!(window.advance(7, HistoryEvent::None), None);
        assert!(window.advance(8, HistoryEvent::Measured).is_some());
        assert_eq!(
            window.advance(10, HistoryEvent::Measured),
            Some(ConfidenceRun { previous: false })
        );
    }

    #[test]
    fn the_buffer_holds_words_per_pixel_block_and_workgroup() {
        assert_eq!(block_grid(UVec2::new(1920, 1080)), UVec2::new(640, 360));
        assert_eq!(block_grid(UVec2::new(640, 361)), UVec2::new(214, 121));
        assert_eq!(
            buffer_words(UVec2::new(1920, 1080)),
            1920 * 1080 + 6 * 640 * 360 + 2 * 80 * 45 + 2
        );
    }
}
