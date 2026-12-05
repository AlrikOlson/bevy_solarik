use crate::{
    render_asset::{AssetExtractionError, PrepareAssetError, RenderAsset},
    render_resource::{DefaultImageSampler, Sampler, Texture, TextureView},
    renderer::{RenderDevice, RenderQueue},
};
use bevy_asset::{AssetId, RenderAssetUsages};
use bevy_ecs::system::{
    SystemParamItem,
    lifetimeless::{SRes, SResMut},
};
use bevy_image::{Image, ImageSampler};
use bevy_log::warn;
use bevy_math::{AspectRatio, UVec2};
use wgpu::{Extent3d, TexelCopyBufferLayout, TextureFormat, TextureUsages};
use wgpu_types::{TextureDescriptor, TextureViewDescriptor};

/// The GPU-representation of an [`Image`].
/// Consists of the [`Texture`], its [`TextureView`] and the corresponding [`Sampler`], and the texture's size.
#[derive(Debug, Clone)]
pub struct GpuImage {
    pub texture: Texture,
    pub texture_view: TextureView,
    pub sampler: Sampler,
    /// Authored sampler used to retain the binding when only image bytes change.
    pub sampler_descriptor: ImageSampler,
    pub texture_descriptor: TextureDescriptor<Option<&'static str>, &'static [TextureFormat]>,
    pub texture_view_descriptor: Option<TextureViewDescriptor<Option<&'static str>>>,
    pub had_data: bool,
    /// Whether a sparse red-channel volume was observed on upload. A scheduling hint only.
    pub sparse_red_volume: bool,
    /// Increments on each successfully submitted source update, including in-place writes.
    pub content_revision: u64,
}

impl RenderAsset for GpuImage {
    type SourceAsset = Image;
    type Param = (
        SRes<RenderDevice>,
        SRes<RenderQueue>,
        SRes<DefaultImageSampler>,
        SResMut<super::ImageUploads>,
    );

    #[inline]
    fn asset_usage(image: &Self::SourceAsset) -> RenderAssetUsages {
        image.asset_usage
    }

    fn take_gpu_data(
        source: &mut Self::SourceAsset,
        previous_gpu_asset: Option<&Self>,
    ) -> Result<Self::SourceAsset, AssetExtractionError> {
        let data = source.data.take();

        // check if this image originally had data and no longer does, that implies it
        // has already been extracted
        let valid_upload = data.is_some() || previous_gpu_asset.is_none_or(|prev| !prev.had_data);

        valid_upload
            .then(|| Self::SourceAsset {
                data,
                ..source.clone()
            })
            .ok_or(AssetExtractionError::AlreadyExtracted)
    }

    #[inline]
    fn byte_len(image: &Self::SourceAsset) -> Option<usize> {
        upload_data(image).map(<[u8]>::len)
    }

    /// Converts the extracted image into a [`GpuImage`].
    fn prepare_asset(
        image: Self::SourceAsset,
        id: AssetId<Self::SourceAsset>,
        (render_device, render_queue, default_sampler, uploads): &mut SystemParamItem<Self::Param>,
        previous_asset: Option<&Self>,
    ) -> Result<Self, PrepareAssetError<Self::SourceAsset>> {
        let had_data = image.data.is_some();
        let upload = upload_data(&image);
        let texture = if had_data && upload.is_none() {
            // wgpu initializes a fresh attachment to zero before its first read. An explicit
            // all-zero replacement also clears old rendered pixels by publishing a fresh texture.
            render_device.create_texture(&image.texture_descriptor)
        } else if let Some(prev) = previous_asset
            && prev.texture_descriptor == image.texture_descriptor
            && prev.texture.usage().contains(TextureUsages::COPY_DST)
            && image.texture_descriptor.mip_level_count > 1
            && super::mip_stream::write_existing_mips(&image, &prev.texture, render_queue)
        {
            prev.texture.clone()
        } else if let Some(prev) = previous_asset
            && prev.texture_descriptor == image.texture_descriptor
            && (!had_data || image.texture_descriptor.mip_level_count == 1)
            && (!had_data
                || prev
                    .texture_descriptor
                    .usage
                    .contains(TextureUsages::COPY_DST))
            && let Some(block_bytes) = image.texture_descriptor.format.block_copy_size(None)
        {
            if let Some(ref data) = image.data {
                let (block_width, block_height) =
                    image.texture_descriptor.format.block_dimensions();

                // queue copy
                render_queue.write_texture(
                    prev.texture.as_image_copy(),
                    data,
                    TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(image.width().div_ceil(block_width) * block_bytes),
                        rows_per_image: Some(image.height().div_ceil(block_height)),
                    },
                    image.texture_descriptor.size,
                );
            }

            if !image.copy_on_resize {
                // TODO else could clear here? probably not necessary as textures without data are only useful as render
                // targets and will normally be overwritten immediately anyway
            }

            // reuse previous texture
            prev.texture.clone()
        } else if let Some(ref data) = image.data {
            render_device.create_texture_with_data(
                render_queue,
                &image.texture_descriptor,
                image.data_order,
                data,
            )
        } else {
            let new_texture = render_device.create_texture(&image.texture_descriptor);
            if image.copy_on_resize {
                if let Some(previous) = previous_asset {
                    let mut command_encoder =
                        render_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("copy_image_on_resize"),
                        });
                    let copy_size = Extent3d {
                        width: image
                            .texture_descriptor
                            .size
                            .width
                            .min(previous.texture_descriptor.size.width),
                        height: image
                            .texture_descriptor
                            .size
                            .height
                            .min(previous.texture_descriptor.size.height),
                        depth_or_array_layers: image
                            .texture_descriptor
                            .size
                            .depth_or_array_layers
                            .min(previous.texture_descriptor.size.depth_or_array_layers),
                    };

                    command_encoder.copy_texture_to_texture(
                        previous.texture.as_image_copy(),
                        new_texture.as_image_copy(),
                        copy_size,
                    );
                    render_queue.submit([command_encoder.finish()]);
                } else {
                    warn!("No previous asset to copy from for image: {:?}", image);
                }
            }
            new_texture
        };

        let prepared = Self::from_texture(
            &image,
            texture,
            render_device,
            default_sampler,
            previous_asset,
        );
        uploads.record(id, previous_asset, &prepared, upload.map_or(0, <[u8]>::len));
        Ok(prepared)
    }
}

fn upload_data(image: &Image) -> Option<&[u8]> {
    let bytes = image.data.as_deref()?;
    if image
        .texture_descriptor
        .usage
        .contains(TextureUsages::RENDER_ATTACHMENT)
    {
        // Render targets often arrive as a full framebuffer of CPU zeros. Fixed-size
        // comparisons let the compiler check whole vectors in both upload-budget passes.
        let (blocks, tail) = bytes.as_chunks::<128>();
        if blocks.iter().all(|block| block == &[0; 128]) && tail.iter().all(|&byte| byte == 0) {
            return None;
        }
    }
    Some(bytes)
}

/// Probe the base level on upload. A wrong sparsity estimate changes only the shader's cost.
/// Keep the regular shader for GPU-written volumes and formats without CPU colour access.
fn sparse_red_volume(image: &Image) -> bool {
    let desc = &image.texture_descriptor;
    if desc.dimension != wgpu::TextureDimension::D3
        || desc
            .usage
            .intersects(TextureUsages::STORAGE_BINDING | TextureUsages::RENDER_ATTACHMENT)
        || desc.format.block_dimensions() != (1, 1)
        || image.texture_view_descriptor.is_some()
    {
        return false;
    }
    let Some(data) = image.data.as_deref() else {
        return false;
    };
    let size = desc.size;
    let Some(pixels) = size
        .width
        .checked_mul(size.height)
        .and_then(|n| n.checked_mul(size.depth_or_array_layers))
    else {
        return false;
    };
    let Some(stride) = desc.format.block_copy_size(None) else {
        return false;
    };
    if pixels == 0 || data.len() / (stride as usize) < pixels as usize {
        return false;
    }

    // The centres of a 4×4×4 grid avoid sampling a single row of a power-of-two texture.
    let centres = |length: u32| [1, 3, 5, 7].map(|i| (u64::from(length) * i / 8) as u32);
    let mut empty = 0;
    for z in centres(size.depth_or_array_layers) {
        for y in centres(size.height) {
            for x in centres(size.width) {
                let Ok(color) = image.get_color_at_3d(x, y, z) else {
                    return false;
                };
                empty += u32::from(color.to_linear().red == 0.0);
            }
        }
    }
    empty >= 16
}

impl GpuImage {
    pub(super) fn from_texture(
        image: &Image,
        texture: Texture,
        device: &RenderDevice,
        default_sampler: &DefaultImageSampler,
        previous: Option<&Self>,
    ) -> Self {
        let texture_view = if let Some(old) = previous
            && old.texture.id() == texture.id()
            && old.texture_view_descriptor == image.texture_view_descriptor
        {
            old.texture_view.clone()
        } else {
            texture.create_view(
                image
                    .texture_view_descriptor
                    .as_ref()
                    .unwrap_or(&TextureViewDescriptor::default()),
            )
        };
        let sampler = match (&image.sampler, previous) {
            (ImageSampler::Default, _) => (**default_sampler).clone(),
            (ImageSampler::Descriptor(_), Some(old)) if old.sampler_descriptor == image.sampler => {
                old.sampler.clone()
            }
            (ImageSampler::Descriptor(descriptor), _) => {
                device.create_sampler(&descriptor.as_wgpu())
            }
        };
        let sparse_red_volume = if image.data.is_none() {
            previous.is_some_and(|old| {
                old.sparse_red_volume
                    && old.texture.id() == texture.id()
                    && old.texture_view_descriptor == image.texture_view_descriptor
            })
        } else {
            sparse_red_volume(image)
        };
        Self {
            texture,
            texture_view,
            sampler,
            sampler_descriptor: image.sampler.clone(),
            texture_descriptor: image.texture_descriptor.clone(),
            texture_view_descriptor: image.texture_view_descriptor.clone(),
            had_data: image.data.is_some(),
            sparse_red_volume,
            content_revision: previous.map_or(1, |old| old.content_revision.wrapping_add(1)),
        }
    }
}

impl GpuImage {
    /// Interpolation grid for integrating a level-zero volume texture along a ray.
    /// Zero selects texel boundaries (nearest), one selects texel centres (linear),
    /// and two selects both grids for a game-supplied or mixed sampler.
    pub fn volume_filter_mode(&self) -> u32 {
        match &self.sampler_descriptor {
            ImageSampler::Descriptor(s) if s.min_filter == s.mag_filter => {
                u32::from(s.mag_filter == bevy_image::ImageFilterMode::Linear)
            }
            _ => 2,
        }
    }

    /// Returns the aspect ratio (width / height) of a 2D image.
    #[inline]
    pub fn aspect_ratio(&self) -> AspectRatio {
        AspectRatio::try_from_pixels(
            self.texture_descriptor.size.width,
            self.texture_descriptor.size.height,
        )
        .expect(
            "Failed to calculate aspect ratio: Image dimensions must be positive, non-zero values",
        )
    }

    /// Returns the size of a 2D image.
    #[inline]
    pub fn size_2d(&self) -> UVec2 {
        UVec2::new(
            self.texture_descriptor.size.width,
            self.texture_descriptor.size.height,
        )
    }

    /// Gets the view format of this image.
    /// If the view format is not explicitly provided, falls back to the base image format
    #[inline]
    pub fn view_format(&self) -> TextureFormat {
        self.texture_view_descriptor
            .as_ref()
            .and_then(|view_desc| view_desc.format)
            .unwrap_or(self.texture_descriptor.format)
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_painted_texel_is_uploaded_at_any_block_boundary() {
        let mut image = Image::new_target_texture(65, 1, TextureFormat::Rgba8Unorm, None);
        assert!(upload_data(&image).is_none());
        for byte in [0, 127, 128, 255, 256, 259] {
            image.data.as_mut().unwrap()[byte] = 1;
            assert_eq!(upload_data(&image).unwrap()[byte], 1);
            image.data.as_mut().unwrap()[byte] = 0;
        }
        image.texture_descriptor.usage = TextureUsages::TEXTURE_BINDING;
        assert_eq!(upload_data(&image).unwrap().len(), 260);
    }
}
