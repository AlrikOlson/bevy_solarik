use super::prepare::PathtracerHistory;
use crate::scene::RaytracingSceneBindings;
use bevy_asset::{AssetServer, load_embedded_asset};
use bevy_ecs::{prelude::*, resource::Resource, system::Commands};
use bevy_render::{
    diagnostic::RecordDiagnostics,
    render_resource::{
        BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries, Buffer,
        BufferInitDescriptor, BufferUsages, CachedComputePipelineId, ComputePassDescriptor,
        ComputePipelineDescriptor, PipelineCache, ShaderStages, StorageTextureAccess,
        TextureFormat,
        binding_types::{texture_storage_2d, uniform_buffer},
    },
    renderer::{RenderContext, RenderDevice, ViewQuery},
    view::{ViewTarget, ViewUniform, ViewUniformOffset, ViewUniforms},
};
use bevy_utils::default;

/// Resource holding the pathtracer pipeline configuration.
#[derive(Resource)]
pub struct PathtracerPipelines {
    bind_group_layout: BindGroupLayoutDescriptor,
    pipeline: CachedComputePipelineId,
    history_modes: [Buffer; 2],
}

/// Initializes the pathtracer pipelines at render startup.
pub fn init_pathtracer_pipelines(
    mut commands: Commands,
    pipeline_cache: Res<PipelineCache>,
    scene_bindings: Res<RaytracingSceneBindings>,
    asset_server: Res<AssetServer>,
    device: Res<RenderDevice>,
) {
    let bind_group_layout = BindGroupLayoutDescriptor::new(
        "pathtracer_bind_group_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                texture_storage_2d(TextureFormat::Rgba32Float, StorageTextureAccess::ReadWrite),
                texture_storage_2d(TextureFormat::Rgba16Float, StorageTextureAccess::WriteOnly),
                uniform_buffer::<ViewUniform>(true),
                uniform_buffer::<u32>(false),
            ),
        ),
    );

    let pipeline = pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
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
            ];
            if std::env::var("SOLARIK_PATHTRACER_DEBUG_SAMPLE_COUNT").is_ok() {
                defs.push("PATHTRACER_DEBUG_SAMPLE_COUNT".into());
            }
            if std::env::var("SOLARIK_RAY_MATERIAL_FILTERING").is_ok_and(|v| v == "1") {
                defs.push("RAY_MATERIAL_FOOTPRINTS".into());
            }
            defs
        },
        ..default()
    });

    // Immutable bindings let different cameras restart in the same submission.
    let history_modes = [0u32, 1].map(|restart| {
        device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("pathtracer history mode"),
            contents: bytemuck::bytes_of(&restart),
            usage: BufferUsages::UNIFORM,
        })
    });
    commands.insert_resource(PathtracerPipelines {
        history_modes,
        bind_group_layout,
        pipeline,
    });
}

pub fn pathtracer(
    view: ViewQuery<(&mut PathtracerHistory, &ViewTarget, &ViewUniformOffset)>,
    pathtracer_pipelines: Option<Res<PathtracerPipelines>>,
    pipeline_cache: Res<PipelineCache>,
    scene_bindings: Res<RaytracingSceneBindings>,
    view_uniforms: Res<ViewUniforms>,
    render_device: Res<RenderDevice>,
    mut reset_stats: Local<(u32, u32)>,
    mut ctx: RenderContext,
) {
    let (mut history, view_target, view_uniform_offset) = view.into_inner();

    let Some(pathtracer_pipelines) = pathtracer_pipelines else {
        return;
    };

    let (Some(pipeline), Some(scene_bind_group), Some(view_uniforms_binding)) = (
        pipeline_cache.get_compute_pipeline(pathtracer_pipelines.pipeline),
        &scene_bindings.bind_group,
        view_uniforms.uniforms.binding(),
    ) else {
        return;
    };

    let bind_group = render_device.create_bind_group(
        "pathtracer_bind_group",
        &pipeline_cache.get_bind_group_layout(&pathtracer_pipelines.bind_group_layout),
        &BindGroupEntries::sequential((
            &history.view,
            view_target.get_unsampled_color_attachment().view,
            view_uniforms_binding,
            pathtracer_pipelines.history_modes[usize::from(history.reset_pending)]
                .as_entire_binding(),
        )),
    );

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let command_encoder = ctx.command_encoder();

    let mut pass = command_encoder.begin_compute_pass(&ComputePassDescriptor {
        label: Some("pathtracer"),
        timestamp_writes: None,
    });
    let span = diagnostics.time_span(&mut pass, "pathtracer");
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, scene_bind_group, &[]);
    pass.set_bind_group(1, &bind_group, &[view_uniform_offset.offset]);
    let restarted = history.reset_pending;
    history.dispatch(&mut pass);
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
