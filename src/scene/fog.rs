//! Publish the same local medium that Bevy uses for its camera fog pass.
use bevy_asset::AssetId;
use bevy_ecs::{entity::Entity, system::Query};
use bevy_image::Image;
use bevy_light::FogVolume;
use bevy_math::{Mat4, Vec3};
use bevy_render::{
    render_asset::RenderAssets,
    render_resource::{SamplerId, ShaderType, TextureUsages, TextureViewId},
    texture::GpuImage,
};
use bevy_transform::components::GlobalTransform;
use core::num::NonZeroU32;

/// Homogeneous volumes need no texture slot. Instances sharing an image share its slot.
pub(super) const TEXTURE_SLOTS: NonZeroU32 = NonZeroU32::new(64).unwrap();

#[derive(Clone, Copy, Default, PartialEq, ShaderType)]
pub(super) struct GpuFogVolume {
    uvw_from_world: Mat4,
    offset: Vec3,
    extinction: f32,
    texture_index: u32,
    filter: u32,
}

#[derive(Clone, Copy, PartialEq)]
struct ImageBinding {
    asset: AssetId<Image>,
    view: TextureViewId,
    sampler: SamplerId,
    revision: u64,
}

#[derive(Default)]
pub(super) struct FogScene {
    pub rows: Vec<GpuFogVolume>,
    images: Vec<ImageBinding>,
    next_rows: Vec<GpuFogVolume>,
    next_images: Vec<ImageBinding>,
    pub revision: u64,
    pub bindings_changed: bool,
    pub rows_changed: bool,
    pub over_capacity: bool,
}

impl FogScene {
    pub fn update(
        &mut self,
        volumes: &Query<(Entity, &FogVolume, &GlobalTransform)>,
        assets: &RenderAssets<GpuImage>,
    ) {
        if self.rows.is_empty() && volumes.is_empty() {
            self.rows_changed = false;
            self.bindings_changed = false;
            return;
        }
        self.next_rows.clear();
        self.next_images.clear();
        let mut gpu_authored = false;
        // ECS storage order can change on an unrelated archetype move. Keep descriptor slots
        // and the summation of overlapping optical depths deterministic.
        for (_, volume, transform) in volumes.iter().sort_unstable::<Entity>() {
            let extinction = volume.density_factor * (volume.absorption + volume.scattering);
            if !(extinction.is_finite() && extinction > 0.0) {
                continue;
            }
            let world_from_local = transform.affine();
            if world_from_local.matrix3.determinant() == 0.0 {
                continue;
            }
            let uvw_from_world =
                Mat4::from_translation(Vec3::splat(0.5)) * Mat4::from(world_from_local.inverse());
            if !uvw_from_world.is_finite() || !volume.density_texture_offset.is_finite() {
                continue;
            }
            let mut row = GpuFogVolume {
                uvw_from_world,
                offset: volume.density_texture_offset,
                extinction,
                texture_index: u32::MAX,
                filter: 0,
            };
            if let Some(handle) = &volume.density_texture
                && let Some(image) = assets.get(handle.id())
            {
                let asset = handle.id();
                let index = self
                    .next_images
                    .iter()
                    .position(|entry| entry.asset == asset)
                    .unwrap_or_else(|| {
                        self.next_images.push(ImageBinding {
                            asset,
                            view: image.texture_view.id(),
                            sampler: image.sampler.id(),
                            revision: image.content_revision,
                        });
                        self.next_images.len() - 1
                    });
                row.texture_index = index as u32;
                row.filter = image.volume_filter_mode();
                gpu_authored |= image
                    .texture
                    .usage()
                    .intersects(TextureUsages::STORAGE_BINDING | TextureUsages::RENDER_ATTACHMENT);
            }
            self.next_rows.push(row);
        }
        self.rows_changed = self.rows != self.next_rows;
        self.bindings_changed = self.rows.len() != self.next_rows.len()
            || self.images.len() != self.next_images.len()
            || self
                .images
                .iter()
                .zip(&self.next_images)
                .any(|(a, b)| (a.view, a.sampler) != (b.view, b.sampler));
        if self.rows_changed || self.images != self.next_images || gpu_authored {
            self.revision = self.revision.wrapping_add(1);
        }
        let overflow = self.next_images.len() > TEXTURE_SLOTS.get() as usize;
        if overflow && !self.over_capacity {
            tracing::error!(
                "Ray-scene fog needs {} distinct density images, exceeding the {} texture slots",
                self.next_images.len(),
                TEXTURE_SLOTS
            );
        }
        self.over_capacity = overflow;
        core::mem::swap(&mut self.rows, &mut self.next_rows);
        core::mem::swap(&mut self.images, &mut self.next_images);
    }

    pub fn textures<'a>(
        &'a self,
        assets: &'a RenderAssets<GpuImage>,
        fallback: &'a GpuImage,
    ) -> impl Iterator<Item = &'a GpuImage> + 'a {
        self.images
            .iter()
            .map(|entry| assets.get(entry.asset).expect("resident fog image"))
            .chain(self.images.is_empty().then_some(fallback))
    }
}
