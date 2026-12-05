//! One importance distribution for the environment published by the ray scene.
use super::{SolarikLighting, prepare::SolarikLightingResources};
use crate::scene::RaytracingSceneBindings;
use bevy_asset::{AssetServer, load_embedded_asset};
use bevy_ecs::prelude::*;
use bevy_render::{
    diagnostic::RecordDiagnostics as _,
    render_resource::{
        BindGroup, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries, Buffer,
        BufferDescriptor, BufferUsages, CachedComputePipelineId, ComputePassDescriptor,
        ComputePipelineDescriptor, PipelineCache, SamplerId, ShaderStages, TextureSampleType,
        TextureViewDimension, TextureViewId,
        binding_types::{storage_buffer_sized, texture_2d_array},
    },
    renderer::{RenderContext, RenderDevice},
    texture::GpuImage,
};

const ROWS: u64 = 6 * 128;
const COLUMNS_BYTES: u64 = ROWS * 128 * 4;
const REVISION_OFFSET: u64 = 4;

struct Source {
    key: (TextureViewId, SamplerId, u32),
    groups: u32,
    bindings: BindGroup,
}

#[derive(Resource)]
pub(super) struct SkyDistribution {
    pub(super) table: Buffer,
    revisions: Buffer,
    dispatch: Buffer,
    input_layout: BindGroupLayoutDescriptor,
    table_group: BindGroup,
    pipelines: [CachedComputePipelineId; 4],
    source: Option<Source>,
    pub(super) ready: bool,
    compiled: Option<[bevy_render::render_resource::ComputePipelineId; 4]>,
}

impl SkyDistribution {
    pub(super) fn new(
        device: &RenderDevice,
        cache: &PipelineCache,
        assets: &AssetServer,
        scene: &BindGroupLayoutDescriptor,
    ) -> Self {
        let storage = BufferUsages::STORAGE;
        let table = buffer(
            device,
            "solarik_scene_sky_distribution",
            COLUMNS_BYTES + ROWS * 4,
            storage | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        );
        let revisions = buffer(
            device,
            "solarik_scene_sky_revision",
            8,
            storage | BufferUsages::COPY_SRC,
        );
        let dispatch = buffer(
            device,
            "solarik_scene_sky_work",
            24,
            storage | BufferUsages::INDIRECT,
        );
        let input_layout = BindGroupLayoutDescriptor::new(
            "solarik_sky_source",
            &BindGroupLayoutEntries::sequential(
                ShaderStages::COMPUTE,
                (
                    texture_2d_array(TextureSampleType::Float { filterable: false }),
                    storage_buffer_sized(false, None),
                    storage_buffer_sized(false, None),
                    storage_buffer_sized(false, None),
                ),
            ),
        );
        let table_layout = BindGroupLayoutDescriptor::new(
            "solarik_sky_table",
            &BindGroupLayoutEntries::with_indices(
                ShaderStages::COMPUTE,
                ((24, storage_buffer_sized(false, None)),),
            ),
        );
        let table_group = device.create_bind_group(
            "solarik_sky_table",
            &cache.get_bind_group_layout(&table_layout),
            &BindGroupEntries::with_indices(((24, table.as_entire_binding()),)),
        );
        let update = load_embedded_asset!(assets, "sky_update.wesl");
        let sampling = load_embedded_asset!(assets, "sky_sampling.wesl");
        let pipeline = |name: &'static str, shader, layout, immediate_size| {
            cache.queue_compute_pipeline(ComputePipelineDescriptor {
                label: Some(name.into()),
                layout,
                shader,
                entry_point: Some(name.into()),
                immediate_size,
                ..Default::default()
            })
        };
        let pipelines = [
            pipeline("observe", update.clone(), vec![input_layout.clone()], 4),
            pipeline("publish", update, vec![input_layout.clone()], 4),
            pipeline(
                "build_sky_rows",
                sampling.clone(),
                vec![scene.clone(), table_layout.clone()],
                0,
            ),
            pipeline(
                "build_sky_marginal",
                sampling,
                vec![scene.clone(), table_layout],
                0,
            ),
        ];
        Self {
            table,
            revisions,
            dispatch,
            input_layout,
            table_group,
            pipelines,
            source: None,
            ready: false,
            compiled: None,
        }
    }

    pub(super) fn pending(&self, cache: &PipelineCache) -> Option<CachedComputePipelineId> {
        self.pipelines
            .into_iter()
            .find(|id| cache.get_compute_pipeline(*id).is_none())
    }

    fn bind(
        &self,
        device: &RenderDevice,
        cache: &PipelineCache,
        image: &GpuImage,
        intensity: f32,
    ) -> Source {
        let mut desc = image.texture_view_descriptor.clone().unwrap_or_default();
        desc.dimension = Some(TextureViewDimension::D2Array);
        desc.array_layer_count = Some(6);
        desc.mip_level_count = Some(1);
        let side = (image.texture.width() >> desc.base_mip_level).max(1);
        let groups = side.div_ceil(8).min(64);
        let signatures = buffer(
            device,
            "solarik_sky_tile_signatures",
            6 * u64::from(groups).pow(2) * 8,
            BufferUsages::STORAGE,
        );
        let view = image.texture.create_view(&desc);
        let bindings = device.create_bind_group(
            "solarik_sky_source",
            &cache.get_bind_group_layout(&self.input_layout),
            &BindGroupEntries::sequential((
                &view,
                signatures.as_entire_binding(),
                self.revisions.as_entire_binding(),
                self.dispatch.as_entire_binding(),
            )),
        );
        Source {
            key: (
                image.texture_view.id(),
                image.sampler.id(),
                intensity.to_bits(),
            ),
            groups,
            bindings,
        }
    }

    #[cfg(feature = "graphics_debug")]
    pub(super) fn revision(&self) -> &Buffer {
        &self.revisions
    }
}

// Each successful base pass writes one slot. The other still names the scene
// that produced this camera's history, including after skipped camera frames.
// The shader tests equality, so the order of the slots is immaterial.
#[derive(Default)]
pub(super) struct ViewSkyHistory(core::sync::atomic::AtomicU8);

impl ViewSkyHistory {
    fn checkpoint(&self) -> u8 {
        self.0.load(core::sync::atomic::Ordering::Relaxed)
    }

    pub(super) fn copy_last_revision(
        &self,
        source: &Buffer,
        new_cache: &Buffer,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        let slot = self.checkpoint();
        if slot != 0 {
            let offset = super::world_cache::SKY_REVISIONS_OFFSET;
            // The new view's first observe writes slot zero. Compare both words on the GPU.
            encoder.copy_buffer_to_buffer(
                source,
                offset + 4 * u64::from(slot - 1),
                new_cache,
                offset + 4,
                4,
            );
        }
    }

    pub(super) fn matches_source_presence(&self, sky: &SkyDistribution) -> bool {
        (self.checkpoint() != 0) == sky.source.is_some()
    }

    pub(super) fn observe(
        &self,
        sky: &SkyDistribution,
        cache: &Buffer,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        use core::sync::atomic::Ordering::Relaxed;
        let previous = self.0.load(Relaxed);
        let offset = super::world_cache::SKY_REVISIONS_OFFSET;
        if sky.source.is_some() {
            let next = if previous == 1 { 2 } else { 1 };
            encoder.copy_buffer_to_buffer(
                &sky.revisions,
                REVISION_OFFSET,
                cache,
                offset + 4 * u64::from(next - 1),
                4,
            );
            self.0.store(next, Relaxed);
        } else if previous != 0 {
            encoder.clear_buffer(cache, offset, Some(8));
            self.0.store(0, Relaxed);
        }
    }
}

fn buffer(device: &RenderDevice, name: &'static str, size: u64, usage: BufferUsages) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some(name),
        size,
        usage,
        mapped_at_creation: false,
    })
}

pub(super) fn update(
    mut sky: ResMut<SkyDistribution>,
    scene: Res<RaytracingSceneBindings>,
    views: Query<(), (With<SolarikLighting>, With<SolarikLightingResources>)>,
    device: Res<RenderDevice>,
    cache: Res<PipelineCache>,
    #[cfg(feature = "graphics_debug")] timer: Option<Res<super::graphics_debug::SkyPassTimer>>,
    #[cfg(feature = "graphics_debug")] frame: Res<bevy_diagnostic::FrameCount>,
    mut ctx: RenderContext,
) {
    sky.ready = false;
    let (Some(scene_group), Some((image, intensity))) = (&scene.bind_group, &scene.environment)
    else {
        if sky.source.take().is_some() {
            ctx.command_encoder()
                .clear_buffer(&sky.table, COLUMNS_BYTES, Some(ROWS * 4));
        }
        sky.ready = scene.bind_group.is_some();
        return;
    };
    if views.is_empty() {
        return;
    }
    let [Some(observe), Some(publish), Some(rows), Some(marginal)] =
        sky.pipelines.map(|p| cache.get_compute_pipeline(p))
    else {
        return;
    };
    let key = (
        image.texture_view.id(),
        image.sampler.id(),
        intensity.to_bits(),
    );
    let new_binding = sky.source.as_ref().is_none_or(|s| s.key != key);
    let compiled =
        [observe, publish, rows, marginal].map(bevy_render::render_resource::ComputePipeline::id);
    let recompiled = sky.compiled.replace(compiled) != Some(compiled);
    let changed = new_binding || recompiled;
    if new_binding {
        sky.source = Some(sky.bind(&device, &cache, image, *intensity));
    }
    let source = sky.source.as_ref().unwrap();
    #[cfg(feature = "graphics_debug")]
    let timestamp_writes = timer.as_deref().map(|t| t.begin(frame.0));
    #[cfg(not(feature = "graphics_debug"))]
    let timestamp_writes = None;
    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let mut pass = ctx
        .command_encoder()
        .begin_compute_pass(&ComputePassDescriptor {
            label: Some("solarik_scene_sky"),
            timestamp_writes,
        });
    let span = diagnostics.time_span(&mut pass, "solarik_lighting/sky_distribution");
    pass.set_bind_group(0, &source.bindings, &[]);
    pass.set_pipeline(observe);
    pass.dispatch_workgroups(source.groups, source.groups, 6);
    pass.set_pipeline(publish);
    pass.set_immediates(0, bytemuck::bytes_of(&u32::from(changed)));
    pass.dispatch_workgroups(1, 1, 1);
    pass.set_bind_group(0, scene_group, &[]);
    pass.set_bind_group(1, &sky.table_group, &[]);
    pass.set_pipeline(rows);
    pass.dispatch_workgroups_indirect(&sky.dispatch, 0);
    pass.set_pipeline(marginal);
    pass.dispatch_workgroups_indirect(&sky.dispatch, 12);
    span.end(&mut pass);
    drop(pass);
    sky.ready = true;
}
