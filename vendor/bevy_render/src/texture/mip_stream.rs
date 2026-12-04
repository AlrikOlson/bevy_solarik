//! Stream authored mip chains through one Bevy image handle. A complete coarse image
//! remains drawable while budgeted copies populate a private full-resolution texture.
use super::GpuImage;
use crate::{
    render_asset::{ExtractedAssets, RenderAssetBytesPerFrameLimiter, RenderAssets},
    render_resource::{DefaultImageSampler, Texture},
    renderer::{RenderDevice, RenderQueue},
};
use alloc::collections::BTreeSet;
use bevy_asset::AssetId;
use bevy_ecs::prelude::*;
use bevy_image::Image;
use bevy_platform::collections::{HashMap, HashSet};
use core::sync::atomic::Ordering;
use wgpu::{
    Extent3d, Origin3d, TexelCopyBufferLayout, TexelCopyTextureInfo, TextureAspect,
    TextureDimension, TextureUsages,
};
use wgpu_types::TextureDataOrder;

/// Opt a sampled, mipmapped image into coarse residency before its source reaches extraction.
/// Replacing the source in `Assets<Image>` keeps the same handle.
#[derive(Resource, Default, Clone, bevy_extract_macros::ExtractResource)]
#[extract_app(crate::RenderApp)]
pub struct StreamedImageAssets(pub HashSet<AssetId<Image>>);

/// The scene supplies the images needed at full resolution. Other managed images retain their coarse mip tail.
#[derive(Resource, Default)]
pub struct ImageMipDemand(pub HashSet<AssetId<Image>>);

/// Transfers submitted during this frame, including partial writes that are still private.
#[derive(Resource, Default)]
pub struct ImageUploads {
    pub bytes: usize,
    pub streamed_bytes: usize,
    /// Existing material bindings whose image view or sampler was replaced this frame.
    pub changed_bindings: HashSet<AssetId<Image>>,
}
impl ImageUploads {
    pub(super) fn record(
        &mut self,
        id: AssetId<Image>,
        old: Option<&GpuImage>,
        new: &GpuImage,
        bytes: usize,
    ) {
        self.bytes += bytes;
        if old.is_some_and(|old| {
            old.texture_view.id() != new.texture_view.id() || old.sampler.id() != new.sampler.id()
        }) {
            self.changed_bindings.insert(id);
        }
    }
}

#[derive(Clone, Copy)]
struct Part {
    level: u32,
    layer: u32,
    start: usize,
    bytes: usize,
    row_bytes: usize,
    rows: u32,
}
struct Transfer {
    texture: Texture,
    part: usize,
    offset: usize,
}
struct Stream {
    source: Image,
    parts: Vec<Part>,
    preview: Option<GpuImage>,
    transfer: Option<Transfer>,
    full: bool,
}

// Complete D2 subresources in the layout of the authored bytes, including array layers.
fn image_parts(image: &Image) -> Option<Vec<Part>> {
    let desc = &image.texture_descriptor;
    if desc.dimension != TextureDimension::D2 {
        return None;
    }
    let bytes = desc.format.block_copy_size(None)? as usize;
    let (bw, bh) = desc.format.block_dimensions();
    let layers = desc.size.depth_or_array_layers;
    let mut offset = 0;
    let mut parts = Vec::new();
    for i in 0..layers.checked_mul(desc.mip_level_count)? {
        let (level, layer) = match image.data_order {
            TextureDataOrder::LayerMajor => (i % desc.mip_level_count, i / desc.mip_level_count),
            TextureDataOrder::MipMajor => (i / layers, i % layers),
        };
        let size = desc.mip_level_size(level)?;
        let row_bytes = size.width.div_ceil(bw) as usize * bytes;
        let rows = size.height.div_ceil(bh);
        let len = row_bytes.checked_mul(rows as usize)?;
        parts.push(Part {
            level,
            layer,
            start: offset,
            bytes: len,
            row_bytes,
            rows,
        });
        offset = offset.checked_add(len)?;
    }
    (offset == image.data.as_ref()?.len()).then_some(parts)
}

pub(super) fn write_existing_mips(image: &Image, texture: &Texture, queue: &RenderQueue) -> bool {
    let Some(parts) = image_parts(image) else {
        return false;
    };
    let bytes = image.data.as_deref().expect("validated image bytes");
    let desc = &image.texture_descriptor;
    for part in parts {
        let mut size = desc
            .size
            .mip_level_size(part.level, desc.dimension)
            .physical_size(desc.format);
        size.depth_or_array_layers = 1;
        queue.write_texture(
            TexelCopyTextureInfo {
                texture,
                mip_level: part.level,
                origin: Origin3d {
                    x: 0,
                    y: 0,
                    z: part.layer,
                },
                aspect: TextureAspect::All,
            },
            &bytes[part.start..part.start + part.bytes],
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(part.row_bytes as u32),
                rows_per_image: Some(part.rows),
            },
            size,
        );
    }
    true
}

impl Stream {
    fn layout(image: &Image) -> Option<Vec<Part>> {
        let desc = &image.texture_descriptor;
        if desc.dimension != TextureDimension::D2
            || desc.mip_level_count < 2
            || desc.sample_count != 1
            || !desc.usage.contains(TextureUsages::TEXTURE_BINDING)
            || desc
                .usage
                .intersects(TextureUsages::STORAGE_BINDING | TextureUsages::RENDER_ATTACHMENT)
            || image.texture_view_descriptor.as_ref().is_some_and(|v| {
                v.base_mip_level != 0
                    || v.mip_level_count.is_some_and(|n| n != desc.mip_level_count)
            })
        {
            return None;
        }
        image_parts(image)
    }

    fn preview_image(&mut self, budget: usize) -> Image {
        let desc = &self.source.texture_descriptor;
        let (bw, bh) = desc.format.block_dimensions();
        let last = desc.mip_level_count - 1;
        let first = (1..=last)
            .find(|&level| {
                let size = desc.size.mip_level_size(level, desc.dimension);
                size.width.max(size.height) <= 16
                    && size.width.is_multiple_of(bw)
                    && size.height.is_multiple_of(bh)
                    && self
                        .parts
                        .iter()
                        .filter(|p| p.level >= level)
                        .map(|p| p.bytes)
                        .sum::<usize>()
                        <= budget
            })
            .unwrap_or(last);
        // Clone only the descriptor and sampler. The complete source remains available for later promotion.
        let original = self.source.data.take();
        let mut preview = self.source.clone();
        self.source.data = original;
        let data = self.source.data.as_deref().expect("validated mip data");
        let mut tail = Vec::new();
        for part in self.parts.iter().filter(|p| p.level >= first) {
            tail.extend_from_slice(&data[part.start..part.start + part.bytes]);
        }
        let desc = &mut preview.texture_descriptor;
        desc.size = desc.size.mip_level_size(first, desc.dimension);
        // Compressed texture allocations require a block-aligned base level.
        if desc.size.width < bw || desc.size.height < bh {
            desc.size = desc.size.physical_size(desc.format);
        }
        desc.mip_level_count -= first;
        if let Some(view) = &mut preview.texture_view_descriptor
            && view.mip_level_count.is_some()
        {
            view.mip_level_count = Some(desc.mip_level_count);
        }
        preview.data = Some(tail);
        preview
    }

    fn copy(
        &mut self,
        device: &RenderDevice,
        queue: &RenderQueue,
        mut available: usize,
    ) -> (usize, Option<Texture>) {
        let desc = &self.source.texture_descriptor;
        let block = desc
            .format
            .block_copy_size(None)
            .expect("validated copy format") as usize;
        let (bw, bh) = desc.format.block_dimensions();
        let data = self.source.data.as_deref().expect("validated mip data");
        let transfer = self.transfer.get_or_insert_with(|| {
            let mut destination = desc.clone();
            destination.usage |= TextureUsages::COPY_DST;
            Transfer {
                texture: device.create_texture(&destination),
                part: 0,
                offset: 0,
            }
        });
        let mut written = 0;
        while available >= block && transfer.part < self.parts.len() {
            let part = self.parts[transfer.part];
            let x = transfer.offset % part.row_bytes;
            let y = transfer.offset / part.row_bytes;
            let rows = if x == 0 {
                (available / part.row_bytes).min(part.rows as usize - y)
            } else {
                0
            };
            let (pitch, rows) = if rows > 0 {
                (part.row_bytes, rows)
            } else {
                ((available / block * block).min(part.row_bytes - x), 1)
            };
            let bytes = pitch * rows;
            let start = part.start + transfer.offset;
            queue.write_texture(
                TexelCopyTextureInfo {
                    texture: &transfer.texture,
                    mip_level: part.level,
                    origin: Origin3d {
                        x: (x / block) as u32 * bw,
                        y: y as u32 * bh,
                        z: part.layer,
                    },
                    aspect: TextureAspect::All,
                },
                &data[start..start + bytes],
                TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(pitch as u32),
                    rows_per_image: Some(rows as u32),
                },
                Extent3d {
                    width: (pitch / block) as u32 * bw,
                    height: rows as u32 * bh,
                    depth_or_array_layers: 1,
                },
            );
            written += bytes;
            available -= bytes;
            transfer.offset += bytes;
            if transfer.offset == part.bytes {
                transfer.offset = 0;
                transfer.part += 1;
            }
        }
        let done = transfer.part == self.parts.len();
        (
            written,
            done.then(|| self.transfer.take().expect("completed transfer").texture),
        )
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Pending {
    Demote,
    ActivePreview,
    Full,
    DormantPreview,
}

#[derive(Default)]
pub(crate) struct MipStreams {
    images: HashMap<AssetId<Image>, Stream>,
    work: BTreeSet<(Pending, AssetId<Image>)>,
    active: HashSet<AssetId<Image>>,
}

impl MipStreams {
    fn unschedule(&mut self, id: AssetId<Image>) {
        for phase in [
            Pending::Demote,
            Pending::ActivePreview,
            Pending::Full,
            Pending::DormantPreview,
        ] {
            self.work.remove(&(phase, id));
        }
    }
    fn schedule(&mut self, id: AssetId<Image>, active: bool) {
        self.unschedule(id);
        if let Some(stream) = self.images.get(&id) {
            let phase = match (active, stream.preview.is_some()) {
                (true, false) => Pending::ActivePreview,
                (true, true) if !stream.full => Pending::Full,
                (false, false) => Pending::DormantPreview,
                (false, true) if stream.transfer.is_some() || stream.full => Pending::Demote,
                _ => return,
            };
            self.work.insert((phase, id));
        }
    }
}

/// Admission of coarse previews and private full-resolution transfers.
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub struct PrepareStreamedImages;

pub(super) fn prepare_streamed_images(
    mut extracted: ResMut<ExtractedAssets<GpuImage>>,
    mut gpu: ResMut<RenderAssets<GpuImage>>,
    managed: Res<StreamedImageAssets>,
    demand: Option<Res<ImageMipDemand>>,
    budget: Res<RenderAssetBytesPerFrameLimiter>,
    mut uploads: ResMut<ImageUploads>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    sampler: Res<DefaultImageSampler>,
    mut cache: Local<MipStreams>,
) {
    uploads.bytes = 0;
    uploads.streamed_bytes = 0;
    uploads.changed_bindings.clear();
    let cache = &mut *cache;
    if managed.0.is_empty() && cache.images.is_empty() {
        return;
    }
    for id in &extracted.removed {
        cache.images.remove(id);
        cache.unschedule(*id);
    }
    let demand_changed = demand
        .as_ref()
        .map_or_else(|| managed.is_changed(), DetectChanges::is_changed);
    let demand = demand.as_deref().map_or(&managed.0, |d| &d.0);
    if device.is_changed() {
        cache.work.clear();
        for (&id, stream) in &mut cache.images {
            stream.full = false;
            stream.preview = None;
            stream.transfer = None;
            let phase = if demand.contains(&id) {
                Pending::ActivePreview
            } else {
                Pending::DormantPreview
            };
            cache.work.insert((phase, id));
        }
    }
    if demand_changed && cache.active != *demand {
        let changes: Vec<_> = cache.active.symmetric_difference(demand).copied().collect();
        for id in changes {
            cache.schedule(id, demand.contains(&id));
        }
        cache.active.clone_from(demand);
    }
    if managed.is_changed() {
        let released: Vec<_> = cache
            .images
            .keys()
            .filter(|id| !managed.0.contains(*id))
            .copied()
            .collect();
        for id in released {
            let stream = cache.images.remove(&id).expect("tracked image");
            cache.unschedule(id);
            if !extracted.added.contains(&id) {
                extracted.extracted.push((id, stream.source));
                extracted.added.insert(id);
            }
        }
    }
    let incoming = core::mem::take(&mut extracted.extracted);
    for (id, image) in incoming {
        if managed.0.contains(&id)
            && let Some(parts) = Stream::layout(&image)
        {
            cache.images.insert(
                id,
                Stream {
                    source: image,
                    parts,
                    preview: None,
                    transfer: None,
                    full: false,
                },
            );
            cache.schedule(id, demand.contains(&id));
            extracted.added.remove(&id);
            extracted.modified.remove(&id);
        } else {
            cache.images.remove(&id);
            cache.unschedule(id);
            extracted.extracted.push((id, image));
        }
    }
    if cache.work.is_empty() {
        return;
    }
    let maximum = budget.max_bytes.unwrap_or(usize::MAX);
    let mut next_frame = Vec::new();
    // Consume only as much of the ordered queue as this frame can transfer.
    while let Some(&(phase, id)) = cache.work.first() {
        let available = maximum.saturating_sub(budget.bytes_written.load(Ordering::Relaxed));
        if available == 0 && phase != Pending::Demote {
            break;
        }
        cache.work.pop_first();
        let stream = cache.images.get_mut(&id).expect("scheduled image");
        if phase == Pending::Demote {
            stream.transfer = None;
            if stream.full {
                let mut preview = stream.preview.clone().expect("resident preview");
                preview.content_revision = gpu
                    .get(id)
                    .map_or(1, |old| old.content_revision.wrapping_add(1));
                uploads.record(id, gpu.get(id), &preview, 0);
                gpu.insert(id, preview);
                stream.full = false;
            }
            continue;
        }
        if stream.preview.is_none() {
            let preview = stream.preview_image(maximum);
            let data = preview.data.as_deref().expect("coarse mip data");
            if data.len() > available && available < maximum {
                next_frame.push((phase, id));
                break;
            }
            let texture = device.create_texture_with_data(
                &queue,
                &preview.texture_descriptor,
                preview.data_order,
                data,
            );
            let image = GpuImage::from_texture(&preview, texture, &device, &sampler, gpu.get(id));
            budget.write_bytes(data.len());
            uploads.streamed_bytes += data.len();
            uploads.record(id, gpu.get(id), &image, data.len());
            gpu.insert(id, image.clone());
            stream.preview = Some(image);
            if phase == Pending::ActivePreview {
                next_frame.push((Pending::Full, id));
            }
            continue;
        }
        // A positive frame budget can always advance by one physical texel block.
        let minimum = stream
            .source
            .texture_descriptor
            .format
            .block_copy_size(None)
            .expect("validated format") as usize;
        let allowance = if available == maximum {
            available.max(minimum)
        } else {
            available
        };
        let (bytes, completed) = stream.copy(&device, &queue, allowance);
        budget.write_bytes(bytes);
        uploads.bytes += bytes;
        uploads.streamed_bytes += bytes;
        if let Some(texture) = completed {
            let image =
                GpuImage::from_texture(&stream.source, texture, &device, &sampler, gpu.get(id));
            uploads.record(id, gpu.get(id), &image, 0);
            gpu.insert(id, image);
            stream.full = true;
        } else {
            next_frame.push((Pending::Full, id));
        }
    }
    cache.work.extend(next_frame);
}
