//! The opaque denoiser (`opaque_filter.wesl`). It averages the diffuse and the
//! specular light that the lighting passes stored without the surfaces' colour
//! factors (`surface_light.wesl`) over nearby pixels and over the previous
//! frames. Each camera retains the filtered light and the guides of its last
//! completed frame.
use super::{SolarikLighting, view_pipelines::DeferredPipeline};
use alloc::sync::{Arc, Weak};
use bevy_asset::{AssetServer, load_embedded_asset};
use bevy_camera::{MainPassResolutionOverride, NormalizedRenderTarget};
use bevy_core_pipeline::prepass::PreviousViewData;
use bevy_ecs::prelude::*;
use bevy_image::ToExtents;
use bevy_math::{Mat4, UVec2, UVec4};
use bevy_platform::collections::HashMap;
use bevy_reflect::Reflect;
use bevy_render::{
    RenderApp,
    camera::ExtractedCamera,
    extract_component::ExtractComponent,
    render_resource::{
        BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries, BindingResource,
        Buffer, BufferDescriptor, BufferUsages, ComputePass, ComputePipeline,
        ComputePipelineDescriptor, PipelineCache, ShaderStages, StorageTextureAccess,
        TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType, TextureUsages,
        TextureView,
        binding_types::{texture_2d, texture_depth_2d, texture_storage_2d, uniform_buffer},
    },
    renderer::RenderDevice,
    view::{ExtractedView, RetainedViewEntity, ViewUniform},
};
use std::sync::{Mutex, OnceLock};

/// Reconstruction of noisy scene-linear lighting before camera effects.
/// Add to a realtime camera to select raw shading or native-resolution denoising.
/// An active ray-reconstruction provider owns its own denoising.
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq, Default, Reflect, ExtractComponent)]
#[extract_app(RenderApp)]
pub enum SolarikDenoising {
    Raw,
    #[default]
    Spatiotemporal,
}

/// The number of pixels that share one set of lighting rays. Add to a realtime
/// camera to change it.
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq, Default, Reflect, ExtractComponent)]
#[extract_app(RenderApp)]
pub enum SolarikLightingRate {
    /// A square cell of pixels shares one set of lighting rays. The cell is 1
    /// to 4 pixels wide, wider when one pixel covers a smaller angle: 4 pixels
    /// at 1920 x 1080 with a 45 degree vertical field of view.
    #[default]
    Automatic,
    /// Every pixel traces its own lighting rays. A view that `Automatic`
    /// renders with 4-pixel cells traces 16 times as many lighting rays.
    EveryPixel,
}

impl SolarikLightingRate {
    /// Width in pixels of the cells that share one set of lighting rays.
    pub(super) fn cell_width(self, projection: Mat4, height: u32) -> u32 {
        match self {
            Self::Automatic => lighting_cell_width(projection, height),
            Self::EveryPixel => 1,
        }
    }
}

/// Closely spaced camera rays can share rough outgoing scattering when their
/// native surface guides agree. Parallel cameras keep one-pixel cells.
pub(super) fn lighting_cell_width(projection: Mat4, height: u32) -> u32 {
    if projection.w_axis.w != 0.0 {
        return 1;
    }
    let angle = 2.0 / (projection.y_axis.y.abs() * height as f32);
    if angle <= 0.00085 {
        4
    } else if angle <= 0.001 {
        3
    } else if angle <= 0.00125 {
        2
    } else {
        1
    }
}

pub(super) const HAS_SHADING_MAP: u32 = 1 << 29;

/// Bit of the compose pass's flags (`compose.wesl`): the denoiser filtered this
/// frame's light and its two output textures are bound.
pub(super) const FILTERED_LIGHT: u32 = 1 << 14;

#[derive(PartialEq)]
struct CameraKey {
    owner: RetainedViewEntity,
    target: Option<NormalizedRenderTarget>,
    viewport: UVec4,
    projection: Mat4,
    seed: Option<u32>,
}

/// The denoiser's output for one frame, at view-local pixels: 32 bytes per
/// pixel, 66.4 MB at 1920 × 1080.
pub(super) struct HistoryFrame {
    /// Filtered diffuse light in scene units (rgb) and the number of frames it
    /// averages (a). A pixel that shows the filtered diffuse light of another
    /// pixel stores an a of -1 and the offset to that pixel.
    pub diffuse: TextureView,
    /// Filtered specular light in scene units (rgb) and the number of frames
    /// it averages (a). A mirror pixel holds the light its mirror reflects.
    pub specular: TextureView,
    /// The surface that each pixel's filtered light belongs to; the layout is
    /// documented at `previous_guides` in `opaque_filter.wesl`.
    pub guides: TextureView,
}

/// These outputs are produced and consumed within one ordered lighting pass.
#[derive(Default)]
pub(super) struct FilterScratch {
    pub optical: OnceLock<super::optical_reconstruction::Scratch>,
    work: OnceLock<ShadingWork>,
    next: OnceLock<Mutex<HistoryFrame>>,
}

/// Native donor map, packed 8×8 work blocks and indirect dispatch arguments.
pub(super) struct ShadingWork {
    pub map: TextureView,
    pub blocks: TextureView,
    pub dispatch: Buffer,
}

#[derive(Component)]
pub(super) struct History {
    pub previous: HistoryFrame,
    pub scratch: Arc<FilterScratch>,
    size: UVec2,
    key: CameraKey,
    pub last: Option<u32>,
}

impl FilterScratch {
    pub fn next(&self, device: &RenderDevice, size: UVec2) -> &Mutex<HistoryFrame> {
        self.next
            .get_or_init(|| Mutex::new(HistoryFrame::new(device, size)))
    }

    #[cfg(feature = "graphics_debug")]
    pub(super) fn last_shading_dispatch(&self) -> Option<&Buffer> {
        self.work.get().map(|work| &work.dispatch)
    }

    pub fn sampling_work(&self, device: &RenderDevice, size: UVec2) -> &ShadingWork {
        self.work.get_or_init(|| {
            let map = device
                .create_texture(&TextureDescriptor {
                    label: Some("solarik_opaque_shading_samples"),
                    size: UVec2::new(size.x.next_multiple_of(16), size.y.next_multiple_of(16))
                        .to_extents(),
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: TextureFormat::Rg32Uint,
                    usage: TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default());
            let tiles = UVec2::new(size.x.div_ceil(16), size.y.div_ceil(16));
            let blocks = device
                .create_texture(&TextureDescriptor {
                    label: Some("solarik_shading_blocks"),
                    size: UVec2::new(tiles.x * 2, tiles.y * 2 + 1).to_extents(),
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: TextureFormat::Rg32Uint,
                    usage: TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default());
            let dispatch = device.create_buffer(&BufferDescriptor {
                label: Some("solarik_shading_dispatch"),
                size: 16,
                usage: BufferUsages::STORAGE
                    | BufferUsages::INDIRECT
                    | BufferUsages::COPY_DST
                    | if cfg!(feature = "graphics_debug") {
                        BufferUsages::COPY_SRC
                    } else {
                        BufferUsages::empty()
                    },
                mapped_at_creation: false,
            });
            ShadingWork {
                map,
                blocks,
                dispatch,
            }
        })
    }
}

impl HistoryFrame {
    fn new(device: &RenderDevice, size: UVec2) -> Self {
        let texture = |label, format| {
            device
                .create_texture(&TextureDescriptor {
                    label: Some(label),
                    size: size.to_extents(),
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format,
                    usage: TextureUsages::TEXTURE_BINDING
                        | TextureUsages::STORAGE_BINDING
                        | if cfg!(feature = "graphics_debug") {
                            TextureUsages::COPY_SRC
                        } else {
                            TextureUsages::empty()
                        },
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        Self {
            diffuse: texture("solarik_denoised_diffuse_light", TextureFormat::Rgba16Float),
            specular: texture(
                "solarik_denoised_specular_light",
                TextureFormat::Rgba16Float,
            ),
            guides: texture(
                "solarik_denoising_surface_moments",
                TextureFormat::Rgba32Uint,
            ),
        }
    }
}

impl History {
    fn new(
        device: &RenderDevice,
        size: UVec2,
        key: CameraKey,
        scratch: Arc<FilterScratch>,
    ) -> Self {
        Self {
            previous: HistoryFrame::new(device, size),
            scratch,
            size,
            key,
            last: None,
        }
    }
}

pub(super) fn prepare(
    mut cameras: Query<
        (
            Entity,
            &ExtractedCamera,
            &ExtractedView,
            Option<&MainPassResolutionOverride>,
            Option<&crate::SolarikSamplingSeed>,
            Option<&SolarikDenoising>,
            Option<&mut History>,
        ),
        With<SolarikLighting>,
    >,
    #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))] external: Query<
        (),
        With<bevy_anti_alias::dlss::Dlss<bevy_anti_alias::dlss::DlssRayReconstructionFeature>>,
    >,
    device: Res<RenderDevice>,
    mut scratch: Local<HashMap<UVec2, Weak<FilterScratch>>>,
    mut commands: Commands,
) {
    if device.is_changed() {
        scratch.clear();
    }
    for (entity, camera, view, resolution, seed, mode, history) in &mut cameras {
        let Some(size) = resolution.map(|r| r.0).or(camera.physical_viewport_size) else {
            continue;
        };
        let enabled = mode.copied().unwrap_or_default() == SolarikDenoising::Spatiotemporal
            && size.min_element() > 0;
        #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
        let enabled = enabled && !external.contains(entity);
        if !enabled {
            if history.is_some() {
                commands.entity(entity).remove::<History>();
            }
            continue;
        }
        let key = CameraKey {
            owner: view.retained_view_entity,
            target: camera.target.clone(),
            viewport: view.viewport,
            // Bevy's projection jitter is applied to its view uniform later.
            projection: view.clip_from_view,
            seed: seed.map(|s| s.offset()),
        };
        if let Some(mut history) = history
            && !device.is_changed()
            && history.size == size
        {
            if history.key != key {
                history.key = key;
                history.last = None;
            }
            continue;
        }
        let shared = scratch
            .get(&size)
            .and_then(Weak::upgrade)
            .unwrap_or_else(|| {
                scratch.retain(|_, storage| storage.strong_count() > 0);
                let shared = Arc::new(FilterScratch::default());
                scratch.insert(size, Arc::downgrade(&shared));
                shared
            });
        commands
            .entity(entity)
            .insert(History::new(&device, size, key, shared));
    }
}

pub(super) struct Pipelines {
    layout: BindGroupLayoutDescriptor,
    /// `reconstruct` in `opaque_filter.wesl`.
    reconstruct: DeferredPipeline,
}

impl Pipelines {
    pub fn new(assets: &AssetServer) -> Self {
        let layout = BindGroupLayoutDescriptor::new(
            "solarik_denoiser",
            &BindGroupLayoutEntries::sequential(
                ShaderStages::COMPUTE,
                (
                    texture_2d(TextureSampleType::Uint),
                    texture_2d(TextureSampleType::Uint),
                    texture_depth_2d(),
                    texture_2d(TextureSampleType::Float { filterable: false }),
                    texture_2d(TextureSampleType::Float { filterable: false }),
                    texture_2d(TextureSampleType::Float { filterable: false }),
                    texture_2d(TextureSampleType::Uint),
                    texture_storage_2d(TextureFormat::Rgba16Float, StorageTextureAccess::WriteOnly),
                    texture_storage_2d(TextureFormat::Rgba16Float, StorageTextureAccess::WriteOnly),
                    texture_storage_2d(TextureFormat::Rgba32Uint, StorageTextureAccess::ReadWrite),
                    uniform_buffer::<ViewUniform>(true),
                    uniform_buffer::<PreviousViewData>(true),
                    texture_2d(TextureSampleType::Uint),
                    texture_2d(TextureSampleType::Uint),
                    uniform_buffer::<UVec2>(false),
                    texture_2d(TextureSampleType::Float { filterable: false }),
                ),
            ),
        );
        let reconstruct = DeferredPipeline::new(ComputePipelineDescriptor {
            label: Some("solarik_opaque_filter".into()),
            layout: vec![layout.clone()],
            shader: load_embedded_asset!(assets, "opaque_filter.wesl"),
            immediate_size: 8,
            entry_point: Some("reconstruct".into()),
            ..Default::default()
        });
        Self {
            layout,
            reconstruct,
        }
    }

    pub fn selected<'a>(
        &self,
        cache: &'a PipelineCache,
        state: Option<&mut crate::SolarikViewState>,
    ) -> Option<&'a ComputePipeline> {
        crate::camera_status::pipeline(cache, self.reconstruct.id(cache), state)
    }

    /// Filters the light in `inputs.light` into `current`. The compose pass
    /// that follows reads `current` (`compose.wesl`).
    pub fn encode(
        &self,
        pass: &mut ComputePass,
        pipeline: &ComputePipeline,
        device: &RenderDevice,
        cache: &PipelineCache,
        history: &History,
        current: &HistoryFrame,
        inputs: Inputs<'_>,
    ) {
        let previous = &history.previous;
        let bind = device.create_bind_group(
            "solarik_denoising",
            &cache.get_bind_group_layout(&self.layout),
            &BindGroupEntries::sequential((
                inputs.light,
                inputs.gbuffer,
                inputs.depth,
                inputs.motion,
                &previous.diffuse,
                &previous.specular,
                &previous.guides,
                &current.diffuse,
                &current.specular,
                &current.guides,
                inputs.view,
                inputs.previous,
                inputs.hits,
                inputs.sampling_map,
                BindingResource::Buffer(inputs.sky_revisions),
                inputs.confidence,
            )),
        );
        let consecutive = history.last == Some(inputs.frame.wrapping_sub(1));
        let history_valid = inputs.flags
            | u32::from(consecutive && !inputs.reset)
            | (u32::from(consecutive && inputs.mirror_motion) << 1);
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind, &inputs.offsets);
        pass.set_immediates(
            0,
            bytemuck::cast_slice(&[history_valid, inputs.render_frame]),
        );
        pass.dispatch_workgroups(history.size.x.div_ceil(8), history.size.y.div_ceil(8), 1);
    }
}

pub(super) struct Inputs<'a> {
    /// Diffuse and specular light of this frame, as the lighting passes packed
    /// it (`ViewLightingScratch::surface_light`).
    pub light: &'a TextureView,
    pub gbuffer: &'a TextureView,
    pub depth: &'a TextureView,
    pub motion: &'a TextureView,
    pub hits: &'a TextureView,
    pub sampling_map: &'a TextureView,
    pub sky_revisions: bevy_render::render_resource::BufferBinding<'a>,
    /// History confidence per 3 × 3 pixel block, read when `flags` holds
    /// `light_change::HISTORY_CONFIDENCE`.
    pub confidence: &'a TextureView,
    pub flags: u32,
    /// Frame counter that selects the shaded pixel of each lighting cell.
    pub render_frame: u32,
    pub view: BindingResource<'a>,
    pub previous: BindingResource<'a>,
    pub offsets: [u32; 2],
    pub frame: u32,
    pub reset: bool,
    pub mirror_motion: bool,
}

#[cfg(test)]
mod tests {
    use super::{SolarikLightingRate, lighting_cell_width};
    use bevy_camera::{CameraProjection, OrthographicProjection, PerspectiveProjection};
    use bevy_math::Mat4;

    fn perspective(vertical_degrees: f32) -> Mat4 {
        PerspectiveProjection {
            fov: vertical_degrees.to_radians(),
            aspect_ratio: 16.0 / 9.0,
            ..Default::default()
        }
        .get_clip_from_view()
    }

    /// One pixel covers 2 tan(field of view / 2) / rows radians. The three
    /// narrow fields of view are those of the reference tool's glossy floor
    /// test, which needs cells 2, 3 and 4 pixels wide.
    #[test]
    fn a_smaller_angle_per_pixel_widens_the_lighting_cell() {
        assert_eq!(lighting_cell_width(perspective(45.0), 360), 1);
        assert_eq!(lighting_cell_width(perspective(24.0), 360), 2);
        assert_eq!(lighting_cell_width(perspective(19.0), 360), 3);
        assert_eq!(lighting_cell_width(perspective(16.0), 360), 4);
        assert_eq!(lighting_cell_width(perspective(45.0), 1080), 4);
    }

    #[test]
    fn the_every_pixel_rate_overrides_the_automatic_cell_width() {
        let projection = perspective(45.0);
        assert_eq!(
            SolarikLightingRate::default(),
            SolarikLightingRate::Automatic
        );
        assert_eq!(
            SolarikLightingRate::Automatic.cell_width(projection, 1080),
            4
        );
        assert_eq!(
            SolarikLightingRate::EveryPixel.cell_width(projection, 1080),
            1
        );
    }

    #[test]
    fn a_parallel_camera_keeps_one_pixel_cells() {
        let projection = OrthographicProjection::default_3d().get_clip_from_view();
        assert_eq!(lighting_cell_width(projection, 2160), 1);
    }
}
