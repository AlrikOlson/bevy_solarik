//! Per-view textures of the realtime subsurface passes in `subsurface_light.wesl`.
//! A view creates them the first time it renders a scene that holds a
//! subsurface material: 40 bytes per pixel, 83 MB at 1920 × 1080.

use bevy_image::ToExtents;
use bevy_math::UVec2;
use bevy_render::{
    render_resource::{
        TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, TextureView,
    },
    renderer::RenderDevice,
};

use super::alternating_history::AlternatingHistory;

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
    pub history: AlternatingHistory,
}

impl SubsurfaceTargets {
    pub fn new(device: &RenderDevice, size: UVec2) -> Self {
        Self {
            samples: device
                .create_texture(&TextureDescriptor {
                    label: Some("solarik_subsurface_samples"),
                    size: size.to_extents(),
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: TextureFormat::Rgba16Float,
                    usage: TextureUsages::STORAGE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default()),
            history: AlternatingHistory::new(
                device,
                size,
                [
                    "solarik_subsurface_history_a",
                    "solarik_subsurface_history_b",
                ],
            ),
        }
    }
}
