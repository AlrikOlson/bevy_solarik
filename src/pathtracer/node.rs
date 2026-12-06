use super::prepare::PathtracerHistory;
use crate::scene::{RaytracingSceneBindings, SkyTable};
use bevy_asset::{AssetServer, load_embedded_asset};
use bevy_ecs::{prelude::*, resource::Resource, system::Commands};
use bevy_render::{
    diagnostic::RecordDiagnostics,
    render_resource::{
        BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries,
        CachedComputePipelineId, ComputePassDescriptor, ComputePipelineDescriptor, PipelineCache,
        ShaderStages, StorageTextureAccess, TextureFormat,
        binding_types::{texture_storage_2d, uniform_buffer},
    },
    renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery},
    view::{ViewTarget, ViewUniform, ViewUniformOffset, ViewUniforms},
};
use bevy_utils::default;

/// Resource holding the pathtracer pipeline configuration.
#[derive(Resource)]
pub struct PathtracerPipelines {
    bind_group_layout: BindGroupLayoutDescriptor,
    pipeline: CachedComputePipelineId,
    #[cfg(feature = "graphics_debug")]
    probes: super::probes::ProbePipeline,
}

impl PathtracerPipelines {
    /// The pipeline of a view and the layout of its film bind group. A view
    /// with a probe list uses the pipeline that reads the list.
    fn of_view(
        &self,
        cache: &PipelineCache,
        has_probes: bool,
    ) -> (CachedComputePipelineId, &BindGroupLayoutDescriptor) {
        #[cfg(feature = "graphics_debug")]
        if has_probes {
            return (self.probes.id(cache), &self.probes.layout);
        }
        let _ = (cache, has_probes);
        (self.pipeline, &self.bind_group_layout)
    }
}

/// Initializes the pathtracer pipelines at render startup.
pub fn init_pathtracer_pipelines(
    mut commands: Commands,
    pipeline_cache: Res<PipelineCache>,
    scene_bindings: Res<RaytracingSceneBindings>,
    asset_server: Res<AssetServer>,
) {
    let film = (
        texture_storage_2d(TextureFormat::Rgba32Float, StorageTextureAccess::ReadWrite),
        texture_storage_2d(TextureFormat::Rgba16Float, StorageTextureAccess::WriteOnly),
        uniform_buffer::<ViewUniform>(true),
        uniform_buffer::<bevy_math::UVec4>(false),
    );
    // The film, and the sampling table of the sky image (`sky_table.wesl`).
    let bind_group_layout = BindGroupLayoutDescriptor::new(
        "pathtracer_bind_group_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::COMPUTE,
            (
                (0, film.0),
                (1, film.1),
                (2, film.2),
                (3, film.3),
                (SkyTable::BINDING, SkyTable::layout_entry()),
            ),
        ),
    );

    let descriptor = ComputePipelineDescriptor {
        label: Some("pathtracer_pipeline".into()),
        layout: vec![
            scene_bindings.bind_group_layout.clone(),
            bind_group_layout.clone(),
        ],
        shader: load_embedded_asset!(asset_server.as_ref(), "pathtracer.wesl"),
        shader_defs: {
            let mut defs = vec![
                "BINDLESS_SURFACE_DETAIL".into(),
                "FOLIAGE_TRANSMISSION".into(),
                "RAY_MATERIAL_FOOTPRINTS".into(),
                "SUBSURFACE_TRANSPORT".into(),
            ];
            if std::env::var("SOLARIK_PATHTRACER_DEBUG_SAMPLE_COUNT").is_ok() {
                defs.push("PATHTRACER_DEBUG_SAMPLE_COUNT".into());
            }
            defs
        },
        ..default()
    };
    #[cfg(feature = "graphics_debug")]
    let probes = super::probes::ProbePipeline::new(
        &descriptor,
        BindGroupLayoutDescriptor::new(
            "pathtracer_probe_bind_group_layout",
            &BindGroupLayoutEntries::with_indices(
                ShaderStages::COMPUTE,
                (
                    (0, film.0),
                    (1, film.1),
                    (2, film.2),
                    (3, film.3),
                    (
                        4,
                        bevy_render::render_resource::binding_types::storage_buffer_read_only_sized(
                            false, None,
                        ),
                    ),
                    (SkyTable::BINDING, SkyTable::layout_entry()),
                ),
            ),
        ),
    );

    commands.insert_resource(PathtracerPipelines {
        bind_group_layout,
        pipeline: pipeline_cache.queue_compute_pipeline(descriptor),
        #[cfg(feature = "graphics_debug")]
        probes,
    });
}

pub fn pathtracer(
    view: ViewQuery<(&mut PathtracerHistory, &ViewTarget, &ViewUniformOffset)>,
    pathtracer_pipelines: Option<Res<PathtracerPipelines>>,
    pipeline_cache: Res<PipelineCache>,
    scene_bindings: Res<RaytracingSceneBindings>,
    view_uniforms: Res<ViewUniforms>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    mut sky_table: ResMut<SkyTable>,
    mut reports: Query<&mut crate::camera_status::ExtractedCameraStatus>,
    mut reset_stats: Local<(u32, u32)>,
    #[cfg(feature = "graphics_debug")] timestamps: Query<&crate::SolarikPassTimestamps>,
    mut ctx: RenderContext,
) {
    #[cfg(feature = "graphics_debug")]
    let timestamp_writes = timestamps
        .get(view.entity())
        .ok()
        .map(crate::SolarikPassTimestamps::writes);
    #[cfg(not(feature = "graphics_debug"))]
    let timestamp_writes = None;
    let mut report = reports.get_mut(view.entity()).ok();
    let (mut history, view_target, view_uniform_offset) = view.into_inner();

    let Some(pathtracer_pipelines) = pathtracer_pipelines else {
        return;
    };

    let (pipeline_id, film_layout) =
        pathtracer_pipelines.of_view(&pipeline_cache, history.probe_buffer().is_some());
    let (Some(pipeline), Some(scene_bind_group), Some(view_uniforms_binding)) = (
        crate::camera_status::pipeline(
            &pipeline_cache,
            pipeline_id,
            report.as_deref_mut().and_then(|s| s.reference_mut()),
        ),
        &scene_bindings.bind_group,
        view_uniforms.uniforms.binding(),
    ) else {
        return;
    };

    history.reset_pending |= history.fog_revision != scene_bindings.fog_revision;
    history.fog_revision = scene_bindings.fog_revision;
    // A new estimate starts with a table of the present sky. Without the
    // table this frame traces nothing.
    if !sky_table.update(
        &render_device,
        &render_queue,
        &pipeline_cache,
        &scene_bindings,
        ctx.command_encoder(),
        history.reset_pending,
    ) {
        return;
    }
    let film_layout = pipeline_cache.get_bind_group_layout(film_layout);
    let target = view_target.get_unsampled_color_attachment().view;
    let sampling = history.sampling_uniform().as_entire_binding();
    let bind_group = match history.probe_buffer() {
        Some(probes) => render_device.create_bind_group(
            "pathtracer_probe_bind_group",
            &film_layout,
            &BindGroupEntries::with_indices((
                (0, &history.view),
                (1, target),
                (2, view_uniforms_binding),
                (3, sampling),
                (4, probes.as_entire_binding()),
                (SkyTable::BINDING, sky_table.buffer().as_entire_binding()),
            )),
        ),
        None => render_device.create_bind_group(
            "pathtracer_bind_group",
            &film_layout,
            &BindGroupEntries::with_indices((
                (0, &history.view),
                (1, target),
                (2, view_uniforms_binding),
                (3, sampling),
                (SkyTable::BINDING, sky_table.buffer().as_entire_binding()),
            )),
        ),
    };

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let command_encoder = ctx.command_encoder();

    let mut pass = command_encoder.begin_compute_pass(&ComputePassDescriptor {
        label: Some("pathtracer"),
        timestamp_writes,
    });
    let span = diagnostics.time_span(&mut pass, "pathtracer");
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, scene_bind_group, &[]);
    pass.set_bind_group(1, &bind_group, &[view_uniform_offset.offset]);
    let restarted = history.reset_pending;
    history.dispatch(&mut pass);
    if let Some(state) = report.as_deref_mut().and_then(|s| s.reference_mut()) {
        *state = crate::SolarikViewState::Dispatched;
    }
    span.end(&mut pass);

    reset_stats.0 += 1;
    reset_stats.1 += u32::from(restarted);
    if reset_stats.0 == 100 {
        tracing::debug!(
            "pathtracer: {} of the last 100 dispatches started a new estimate",
            reset_stats.1
        );
        *reset_stats = (0, 0);
    }
}
