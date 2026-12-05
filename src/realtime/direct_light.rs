//! Per-view textures of the analytic direct light passes: `sample_direct_light`
//! in `restir_di.wesl` and `resolve_direct_light` in `direct_light.wesl`. When a
//! view runs the opaque denoiser, the light of analytic lights (at most 3
//! directional or sphere lights and no emissive meshes) skips that denoiser:
//! every pixel traces its own shadow ray, and the resolve pass filters shadow
//! transmission only over the penumbra width. A view creates the textures the
//! first time it runs the denoiser: 48 bytes per pixel, 100 MB at 1920 × 1080.

use bevy_image::ToExtents;
use bevy_math::UVec2;
use bevy_render::{
    render_resource::{
        TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, TextureView,
    },
    renderer::RenderDevice,
};

use super::alternating_history::AlternatingHistory;

/// Bit of the direct passes' `reset` constant: analytic light skips the opaque
/// denoiser. `spatial_and_shade` then leaves it to `sample_direct_light`.
pub(super) const DIRECT_LIGHT_SPLIT: u32 = 1 << 11;
/// Bit of the resolve pass's `reset` constant: the history read in this frame
/// was written by this view's previous frame, and the view requested no reset.
pub(super) const DIRECT_LIGHT_HISTORY: u32 = 1 << 12;
/// Bit of the resolve pass's `reset` constant: the scene reported a history
/// event for this frame. The resolve pass then keeps at most 4 frames.
pub(super) const DIRECT_LIGHT_CHANGED: u32 = 1 << 13;

pub(super) struct DirectLightTargets {
    /// One sample per pixel and frame (`Rgba32Uint`, 16 bytes per pixel): the
    /// unshadowed light in exposed units as RGB9E5; the half-float ratio of the
    /// shaded sample to it in red and green; blue and the penumbra width in
    /// metres; in bit 0, whether a light shaded in a sampled direction made
    /// the ratio vary for reasons other than shadows.
    pub samples: TextureView,
    /// Two alternating histories (`Rgba32Uint`, 16 bytes per pixel each):
    /// half-float ratio red and green; blue and frame count; raster depth; the
    /// G-buffer normal word with the remembered penumbra width in pixels in
    /// its top 8 bits.
    pub history: AlternatingHistory,
}

impl DirectLightTargets {
    pub fn new(device: &RenderDevice, size: UVec2) -> Self {
        Self {
            samples: sample_texture(device, size),
            history: AlternatingHistory::new(
                device,
                size,
                [
                    "solarik_direct_light_history_a",
                    "solarik_direct_light_history_b",
                ],
            ),
        }
    }
}

/// The sample texture; a 1 × 1 one is bound when analytic light stays in the
/// opaque denoiser.
pub(super) fn sample_texture(device: &RenderDevice, size: UVec2) -> TextureView {
    device
        .create_texture(&TextureDescriptor {
            label: Some("solarik_direct_light_samples"),
            size: size.to_extents(),
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba32Uint,
            usage: TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default())
}
