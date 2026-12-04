//! Scene-linear lighting reconstruction. Each retained camera owns its two histories.
use super::{SolarikLighting, view_pipelines::DeferredPipeline};
use bevy_asset::{AssetServer, load_embedded_asset};
use bevy_camera::{MainPassResolutionOverride, NormalizedRenderTarget};
use bevy_core_pipeline::prepass::PreviousViewData;
use bevy_ecs::prelude::*;
use bevy_image::ToExtents;
use bevy_math::{Mat4, UVec2, UVec4};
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
use core::sync::atomic::{AtomicU64, Ordering};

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

#[derive(PartialEq)]
struct CameraKey {
    owner: RetainedViewEntity,
    target: Option<NormalizedRenderTarget>,
    viewport: UVec4,
    projection: Mat4,
    seed: Option<u32>,
}

struct HistoryFrame {
    signal: TextureView,
    guides: TextureView,
}

/// One view owns its native donor map, packed 8×8 work blocks and indirect dispatch arguments.
pub(super) struct ShadingWork {
    pub map: TextureView,
    pub blocks: TextureView,
    pub dispatch: Buffer,
}

#[derive(Component)]
pub(super) struct History {
    frames: [HistoryFrame; 2],
    pub(super) optical: std::sync::OnceLock<super::optical_reconstruction::Scratch>,
    sampling_work: std::sync::OnceLock<ShadingWork>,
    size: UVec2,
    key: CameraKey,
    pub enabled: bool,
    // Zero is invalid. The low bit selects the last complete write.
    last: AtomicU64,
}

impl History {
    pub(super) fn mirror_frames(
        &self,
        frame: u32,
    ) -> (&TextureView, &TextureView, &TextureView, bool) {
        let last = self.last.load(Ordering::Relaxed);
        let index = (last & 1) as usize;
        (
            &self.frames[index].guides,
            &self.frames[index].signal,
            &self.frames[1 - index].signal,
            last != 0 && (last >> 1) as u32 == frame.wrapping_sub(1),
        )
    }

    pub(super) fn next_guides(&self) -> &TextureView {
        let last = self.last.load(Ordering::Relaxed);
        &self.frames[1 - (last & 1) as usize].guides
    }

    #[cfg(feature = "graphics_debug")]
    pub(super) fn guides(&self) -> Option<&TextureView> {
        let last = self.last.load(Ordering::Relaxed);
        (self.enabled && last != 0).then(|| &self.frames[(last & 1) as usize].guides)
    }

    pub(super) fn sampling_work(&self, device: &RenderDevice) -> &ShadingWork {
        self.sampling_work.get_or_init(|| {
            let map = device
                .create_texture(&TextureDescriptor {
                    label: Some("solarik_opaque_shading_samples"),
                    size: UVec2::new(
                        self.size.x.next_multiple_of(16),
                        self.size.y.next_multiple_of(16),
                    )
                    .to_extents(),
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: TextureFormat::Rg32Uint,
                    usage: TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default());
            let tiles = UVec2::new(self.size.x.div_ceil(16), self.size.y.div_ceil(16));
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
                usage: BufferUsages::STORAGE | BufferUsages::INDIRECT | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            ShadingWork {
                map,
                blocks,
                dispatch,
            }
        })
    }

    #[cfg(feature = "graphics_debug")]
    pub(super) fn signal(&self) -> Option<&TextureView> {
        let last = self.last.load(Ordering::Relaxed);
        (self.enabled && last != 0).then(|| &self.frames[(last & 1) as usize].signal)
    }

    fn new(device: &RenderDevice, size: UVec2, key: CameraKey) -> Self {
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
            frames: core::array::from_fn(|_| HistoryFrame {
                signal: texture("solarik_denoised_radiance", TextureFormat::Rgba16Float),
                guides: texture(
                    "solarik_denoising_surface_moments",
                    TextureFormat::Rgba32Uint,
                ),
            }),
            optical: Default::default(),
            sampling_work: Default::default(),
            size,
            key,
            enabled: true,
            last: AtomicU64::new(0),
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
    mut commands: Commands,
) {
    for (entity, camera, view, resolution, seed, mode, history) in &mut cameras {
        let Some(size) = resolution.map(|r| r.0).or(camera.physical_viewport_size) else {
            continue;
        };
        let enabled = mode.copied().unwrap_or_default() == SolarikDenoising::Spatiotemporal
            && size.min_element() > 0;
        #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
        let enabled = enabled && !external.contains(entity);
        let key = CameraKey {
            owner: view.retained_view_entity,
            target: camera.target.clone(),
            viewport: view.viewport,
            // Bevy's projection jitter is applied to its view uniform later.
            projection: view.clip_from_view,
            seed: seed.map(|s| s.offset()),
        };
        if let Some(mut history) = history {
            if device.is_changed() || history.size != size {
                if enabled {
                    commands
                        .entity(entity)
                        .insert(History::new(&device, size, key));
                } else {
                    commands.entity(entity).remove::<History>();
                }
                continue;
            }
            if history.key != key || history.enabled != enabled {
                history.key = key;
                history.enabled = enabled;
                if !enabled {
                    history.optical.take();
                    history.sampling_work.take();
                }
                history.last.store(0, Ordering::Relaxed);
            }
        } else if enabled {
            commands
                .entity(entity)
                .insert(History::new(&device, size, key));
        }
    }
}

pub(super) struct Pipelines {
    layout: BindGroupLayoutDescriptor,
    passes: [DeferredPipeline; 2],
}

impl Pipelines {
    pub fn new(assets: &AssetServer) -> Self {
        let layout = BindGroupLayoutDescriptor::new(
            "solarik_denoiser",
            &BindGroupLayoutEntries::sequential(
                ShaderStages::COMPUTE,
                (
                    texture_storage_2d(TextureFormat::Rgba16Float, StorageTextureAccess::ReadWrite),
                    texture_2d(TextureSampleType::Uint),
                    texture_depth_2d(),
                    texture_2d(TextureSampleType::Float { filterable: false }),
                    texture_2d(TextureSampleType::Float { filterable: false }),
                    texture_2d(TextureSampleType::Uint),
                    texture_storage_2d(TextureFormat::Rgba16Float, StorageTextureAccess::ReadWrite),
                    texture_storage_2d(TextureFormat::Rgba32Uint, StorageTextureAccess::ReadWrite),
                    uniform_buffer::<ViewUniform>(true),
                    uniform_buffer::<PreviousViewData>(true),
                    texture_2d(TextureSampleType::Uint),
                    texture_2d(TextureSampleType::Uint),
                    uniform_buffer::<UVec2>(false),
                ),
            ),
        );
        let shader = load_embedded_asset!(assets, "opaque_filter.wesl");
        let passes = ["reconstruct", "publish"].map(|entry| {
            DeferredPipeline::new(ComputePipelineDescriptor {
                label: Some(entry.into()),
                layout: vec![layout.clone()],
                shader: shader.clone(),
                immediate_size: 4,
                entry_point: Some(entry.into()),
                ..Default::default()
            })
        });
        Self { layout, passes }
    }

    pub fn selected<'a>(
        &self,
        cache: &'a PipelineCache,
        mut state: Option<&mut crate::SolarikViewState>,
    ) -> Option<[&'a ComputePipeline; 2]> {
        let [a, b] = self.passes.each_ref().map(|pass| {
            crate::camera_status::pipeline(cache, pass.id(cache), state.as_deref_mut())
        });
        Some([a?, b?])
    }

    pub fn encode(
        &self,
        pass: &mut ComputePass,
        pipelines: [&ComputePipeline; 2],
        device: &RenderDevice,
        cache: &PipelineCache,
        history: &History,
        inputs: Inputs<'_>,
    ) {
        let last = history.last.load(Ordering::Relaxed);
        let before = (last & 1) as usize;
        let after = 1 - before;
        let previous = &history.frames[before];
        let current = &history.frames[after];
        let bind = device.create_bind_group(
            "solarik_denoising",
            &cache.get_bind_group_layout(&self.layout),
            &BindGroupEntries::sequential((
                inputs.output,
                inputs.gbuffer,
                inputs.depth,
                inputs.motion,
                &previous.signal,
                &previous.guides,
                &current.signal,
                &current.guides,
                inputs.view,
                inputs.previous,
                inputs.hits,
                inputs.sampling_map,
                BindingResource::Buffer(inputs.sky_revisions),
            )),
        );
        let consecutive = last != 0 && (last >> 1) as u32 == inputs.frame.wrapping_sub(1);
        let history_valid = inputs.flags
            | u32::from(consecutive && !inputs.reset)
            | (u32::from(consecutive && inputs.mirror_motion) << 1);
        for pipeline in pipelines {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind, &inputs.offsets);
            pass.set_immediates(0, bytemuck::bytes_of(&history_valid));
            pass.dispatch_workgroups(history.size.x.div_ceil(8), history.size.y.div_ceil(8), 1);
        }
        // Use a high validity bit so frame zero and either ping-pong index are representable.
        history.last.store(
            (1u64 << 63) | (u64::from(inputs.frame) << 1) | after as u64,
            Ordering::Relaxed,
        );
    }
}

pub(super) struct Inputs<'a> {
    pub output: &'a bevy_render::render_resource::WgpuTextureView,
    pub gbuffer: &'a TextureView,
    pub depth: &'a TextureView,
    pub motion: &'a TextureView,
    pub hits: &'a TextureView,
    pub sampling_map: &'a TextureView,
    pub sky_revisions: bevy_render::render_resource::BufferBinding<'a>,
    pub flags: u32,
    pub view: BindingResource<'a>,
    pub previous: BindingResource<'a>,
    pub offsets: [u32; 2],
    pub frame: u32,
    pub reset: bool,
    pub mirror_motion: bool,
}
