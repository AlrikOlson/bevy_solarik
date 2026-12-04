//! Camera-local lighting for a finite medium. Each volume reuses the view's scratch
//! textures after the preceding volume has been composited.
use bevy_camera::visibility::RenderLayers;
use bevy_ecs::prelude::{Commands, Component, Entity, Local, Query, Res};
use bevy_light::VolumetricFog;
use bevy_render::{
    render_resource::{
        BindGroup, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries, Extent3d,
        FilterMode, LoadOp, Operations, PipelineCache, QuerySet, RenderPassColorAttachment,
        RenderPassDescriptor, RenderPassTimestampWrites, RenderPipeline, Sampler,
        SamplerBindingType, SamplerDescriptor, ShaderStages, StoreOp, TextureDataOrder,
        TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType, TextureUsages,
        TextureView, TextureViewDescriptor,
        binding_types::{sampler, texture_2d},
    },
    renderer::{RenderContext, RenderDevice, RenderQueue},
};
use bevy_utils::default;

use super::render::{ViewVolumetricFog, VolumetricFogPipeline};
use crate::{ExtractedPointLight, GlobalClusterableObjectMeta};

/// Lighting integration for a camera carrying [`VolumetricFog`].
#[derive(Component, Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum FogScattering {
    /// Evaluate the finite path to each light at each camera sample.
    Raymarched,
    /// Reuse direct lighting from a 32³ grid in the volume's local space.
    #[default]
    Single,
    /// Include a second scattering event from the surrounding medium.
    /// The second order uses the isotropic part of the first-order source.
    SecondOrder,
}

/// Per-view pass-boundary timestamps for a one-volume capture on a timestamp-capable device.
/// The pairs at 0, 2 and 4 measure the eye march, light injection and second scattering, respectively.
#[derive(Component)]
pub struct FogPassTimestamps(pub QuerySet);

impl FogPassTimestamps {
    pub(super) fn pair(&self, first: u32) -> Option<RenderPassTimestampWrites<'_>> {
        (first + 1 < self.0.count()).then_some(RenderPassTimestampWrites {
            query_set: &self.0,
            beginning_of_pass_write_index: Some(first),
            end_of_pass_write_index: Some(first + 1),
        })
    }
}

// Eight adjacent Z slices per atlas row. Binding a plain filtered 2D texture also works
// on backends without filterable storage textures or layered render passes.
pub(super) const GRID_SIDE: u32 = 32;
const SLICES_PER_ROW: u32 = 8;
pub(super) const GRID_FORMAT: TextureFormat = TextureFormat::Rgba16Float;

pub(super) struct GridLayouts {
    pub emitters: BindGroupLayoutDescriptor,
    pub sampled: BindGroupLayoutDescriptor,
    pub scatter: BindGroupLayoutDescriptor,
    sampler: Sampler,
}

impl GridLayouts {
    pub fn new(device: &RenderDevice) -> Self {
        let image = || texture_2d(TextureSampleType::Float { filterable: true });
        Self {
            emitters: BindGroupLayoutDescriptor::new(
                "fog light indices",
                &BindGroupLayoutEntries::with_indices(
                    ShaderStages::FRAGMENT,
                    ((3, texture_2d(TextureSampleType::Uint)),),
                ),
            ),
            sampled: BindGroupLayoutDescriptor::new(
                "fog source",
                &BindGroupLayoutEntries::sequential(
                    ShaderStages::FRAGMENT,
                    (image(), sampler(SamplerBindingType::Filtering)),
                ),
            ),
            scatter: BindGroupLayoutDescriptor::new(
                "fog scattering sources",
                &BindGroupLayoutEntries::sequential(
                    ShaderStages::FRAGMENT,
                    (image(), sampler(SamplerBindingType::Filtering), image()),
                ),
            ),
            sampler: device.create_sampler(&SamplerDescriptor {
                mag_filter: FilterMode::Linear,
                min_filter: FilterMode::Linear,
                ..default()
            }),
        }
    }
}

#[derive(Component)]
pub(super) struct ViewLightGrid {
    direct: TextureView,
    light_ids: Vec<u32>,
    emitters: BindGroup,
    second: Option<SecondOrderGrid>,
    pub sampled: BindGroup,
}

struct SecondOrderGrid {
    angular_mean: TextureView,
    resolved: TextureView,
    sources: BindGroup,
}

pub(super) fn prepare_light_grids(
    mut commands: Commands,
    mut views: Query<(
        Entity,
        Option<&VolumetricFog>,
        &FogScattering,
        Option<&ViewVolumetricFog>,
        Option<&RenderLayers>,
        Option<&mut ViewLightGrid>,
    )>,
    lights: Query<(Entity, &ExtractedPointLight, &RenderLayers)>,
    admitted: Res<GlobalClusterableObjectMeta>,
    mut light_ids: Local<Vec<u32>>,
    pipeline: Res<VolumetricFogPipeline>,
    cache: Res<PipelineCache>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
) {
    if views.is_empty() {
        return;
    }
    for (entity, fog, mode, volumes, layers, old) in &mut views {
        if fog.is_none()
            || *mode == FogScattering::Raymarched
            || !volumes.is_some_and(ViewVolumetricFog::has_scattering)
        {
            if old.is_some() {
                commands.entity(entity).remove::<ViewLightGrid>();
            }
            continue;
        }
        let second_order = *mode == FogScattering::SecondOrder;
        // Camera clusters cover only the frustum. An offscreen voxel can still scatter
        // into this view. Publish its admitted point/spot lights with the same layer filter.
        light_ids.clear();
        let layers = layers.unwrap_or_default();
        light_ids.extend(
            lights
                .iter()
                .filter_map(|(light_entity, light, light_layers)| {
                    if !light.volumetric
                        || !light.shadow_maps_enabled
                        || !layers.intersects(light_layers)
                    {
                        return None;
                    }
                    let index = *admitted.entity_to_index.get(&light_entity)?;
                    (index < admitted.gpu_clustered_lights.len()).then_some(index as u32)
                }),
        );
        light_ids.sort_unstable();
        let publish = || {
            let count = light_ids.len() as u32;
            let width = (count + 1).min(device.limits().max_texture_dimension_2d);
            let height = (count + 1).div_ceil(width);
            let mut texels = vec![0u32; (width * height) as usize];
            texels[0] = count;
            texels[1..1 + light_ids.len()].copy_from_slice(&light_ids);
            let image = device
                .create_texture_with_data(
                    &queue,
                    &TextureDescriptor {
                        label: Some("volumetric light indices"),
                        size: Extent3d {
                            width,
                            height,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: TextureDimension::D2,
                        format: TextureFormat::R32Uint,
                        usage: TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    },
                    TextureDataOrder::LayerMajor,
                    bytemuck::cast_slice(&texels),
                )
                .create_view(&default());
            device.create_bind_group(
                "volumetric light indices",
                &cache.get_bind_group_layout(&pipeline.grids.emitters),
                &BindGroupEntries::with_indices(((3, &image),)),
            )
        };
        if let Some(mut grid) = old
            && grid.second.is_some() == second_order
        {
            if grid.light_ids != *light_ids {
                grid.emitters = publish();
                grid.light_ids.clone_from(&light_ids);
            }
            continue;
        }
        let allocate = |label| {
            device
                .create_texture(&TextureDescriptor {
                    label: Some(label),
                    size: Extent3d {
                        width: GRID_SIDE * SLICES_PER_ROW,
                        height: GRID_SIDE * (GRID_SIDE / SLICES_PER_ROW),
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: GRID_FORMAT,
                    usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&TextureViewDescriptor::default())
        };
        let layouts = &pipeline.grids;
        let direct = allocate("fog direct source");
        let second = second_order.then(|| {
            let angular_mean = allocate("fog angular mean and extinction");
            let sources = device.create_bind_group(
                "fog scattering sources",
                &cache.get_bind_group_layout(&layouts.scatter),
                &BindGroupEntries::sequential((&direct, &layouts.sampler, &angular_mean)),
            );
            SecondOrderGrid {
                angular_mean,
                resolved: allocate("fog scattered source"),
                sources,
            }
        });
        let source = second.as_ref().map_or(&direct, |s| &s.resolved);
        let sampled = device.create_bind_group(
            "fog sampled source",
            &cache.get_bind_group_layout(&layouts.sampled),
            &BindGroupEntries::sequential((source, &layouts.sampler)),
        );
        commands.entity(entity).insert(ViewLightGrid {
            direct,
            second,
            sampled,
            emitters: publish(),
            light_ids: light_ids.clone(),
        });
    }
}

impl ViewLightGrid {
    pub fn illuminate(
        &self,
        ctx: &mut RenderContext,
        inject: &RenderPipeline,
        scatter: Option<&RenderPipeline>,
        view: &crate::MeshViewBindGroup,
        volume: &BindGroup,
        offset: u32,
        timer: Option<&FogPassTimestamps>,
    ) {
        let attachment = |texture| {
            Some(RenderPassColorAttachment {
                view: texture,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(Default::default()),
                    store: StoreOp::Store,
                },
            })
        };
        let direct = attachment(&self.direct);
        let mean = self
            .second
            .as_ref()
            .and_then(|s| attachment(&s.angular_mean));
        let targets = [direct, mean];
        let count = 1 + usize::from(self.second.is_some());
        let draw = |ctx: &mut RenderContext,
                    pipeline: &RenderPipeline,
                    targets: &[_],
                    sources: Option<&BindGroup>| {
            let mut pass = ctx
                .command_encoder()
                .begin_render_pass(&RenderPassDescriptor {
                    label: Some("fog light grid"),
                    color_attachments: targets,
                    depth_stencil_attachment: None,
                    timestamp_writes: timer
                        .and_then(|t| t.pair(if sources.is_some() { 4 } else { 2 })),
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &view.main, &view.main_offsets);
            pass.set_bind_group(1, volume, &[offset]);
            pass.set_bind_group(2, sources.unwrap_or(&self.emitters), &[]);
            pass.draw(0..3, 0..1);
        };
        draw(ctx, inject, &targets[..count], None);
        if let (Some(s), Some(scatter)) = (&self.second, scatter) {
            draw(ctx, scatter, &[attachment(&s.resolved)], Some(&s.sources));
        }
    }
}
