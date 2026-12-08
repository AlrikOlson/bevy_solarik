use super::{
    SolarikLighting, SolarikReflectionAntialiasing,
    prepare::{SolarikLightingResources, light_tile_count},
    view_pipelines::{DeferredPipeline, ViewLightingMode, ViewPipelineSet, ViewPipelineVariants},
    world_cache::{SKY_REVISIONS_OFFSET, WORLD_CACHE_SIZE},
};
use crate::scene::RaytracingSceneBindings;
#[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
use bevy_anti_alias::dlss::ViewDlssRayReconstructionTextures;
use bevy_asset::{AssetServer, Handle, load_embedded_asset};
use bevy_core_pipeline::core_3d::Transparent3d;
use bevy_core_pipeline::prepass::{
    PreviousViewData, PreviousViewUniformOffset, PreviousViewUniforms, ViewPrepassTextures,
};
use bevy_diagnostic::FrameCount;
use bevy_ecs::{prelude::*, resource::Resource, system::Commands};
use bevy_pbr::Transmissive3d;
use bevy_platform::collections::{HashMap, HashSet};
use bevy_render::{
    diagnostic::RecordDiagnostics as _,
    render_resource::{
        BindGroupEntries, BindGroupEntry, BindGroupLayoutDescriptor, BindGroupLayoutEntries,
        CachedComputePipelineId, ComputePassDescriptor, ComputePipelineDescriptor,
        DynamicBindGroupLayoutEntries, LoadOp, PipelineCache, RenderPassDescriptor, ShaderStages,
        StorageTextureAccess, TextureFormat, TextureSampleType,
        binding_types::{
            storage_buffer_read_only_sized, storage_buffer_sized, texture_2d, texture_depth_2d,
            texture_storage_2d, uniform_buffer,
        },
    },
    renderer::{RenderAdapter, RenderContext, RenderDevice, ViewQuery},
    view::{ViewTarget, ViewUniform, ViewUniformOffset, ViewUniforms},
};
use bevy_render::{
    render_phase::{SortedPhaseItem, ViewSortedRenderPhases},
    view::{ExtractedView, RetainedViewEntity},
};
use bevy_shader::{Shader, ShaderDefVal};
use bevy_utils::default;

use super::light_change::{
    FILTER_PASSES, HISTORY_CONFIDENCE, HistoryEvent, PREVIOUS_CONFIDENCE, block_grid,
};
use super::pass_bindings::{
    CACHE_BINDINGS, COMPOSE_BINDINGS, DIRECT_BINDINGS, INDIRECT_BINDINGS, LIGHT_CHANGE_BINDINGS,
    MIRROR_BINDINGS, PRIMARY_BINDINGS, PROPOSAL_BINDINGS, SHADING_COPY_BINDINGS,
    SHADING_MAP_BINDINGS, SPECULAR_BINDINGS, VISIBILITY_BINDINGS, pass_group, pass_layout,
};

/// Step of the random seed between consecutive render frames. The gradient
/// pass in `restir_di.wesl` (`FRAME_SEED_STEP` in `light_change.wesl`) steps
/// back by it to replay the previous frame's light samples.
const FRAME_SEED_STEP: u32 = 5782582;

/// Resource holding the Solarik lighting pipeline configuration.
#[derive(Resource)]
pub struct SolarikLightingPipelines {
    proposal_layout: BindGroupLayoutDescriptor,
    direct_layout: BindGroupLayoutDescriptor,
    cache_layout: BindGroupLayoutDescriptor,
    indirect_layout: BindGroupLayoutDescriptor,
    specular_layout: BindGroupLayoutDescriptor,
    primary_layout: BindGroupLayoutDescriptor,
    visibility_layout: BindGroupLayoutDescriptor,
    visibility: DeferredPipeline,
    /// The entries of [`super::caustics::RECEIVER_PASSES`], which share one layout.
    caustic_receiver: (BindGroupLayoutDescriptor, [DeferredPipeline; 4]),
    /// `subsurface_light` (walk estimates) and `subsurface_resolve` (filter,
    /// history and output), which share one layout.
    subsurface: (BindGroupLayoutDescriptor, [DeferredPipeline; 2]),
    /// `resolve_direct_light` in `direct_light.wesl`, after the opaque denoiser.
    direct_light: (BindGroupLayoutDescriptor, DeferredPipeline),
    /// `sample_direct_light` in `restir_di.wesl`, with the direct layout.
    direct_light_samples: super::view_pipelines::ScenePipelines,
    /// Bound as the direct light samples when analytic light stays in the
    /// opaque denoiser.
    empty_direct_light: bevy_render::render_resource::TextureView,
    shading_map: (BindGroupLayoutDescriptor, DeferredPipeline),
    shading_dispatch: DeferredPipeline,
    shading_copy: (BindGroupLayoutDescriptor, DeferredPipeline),
    /// `compose` in `compose.wesl`: the camera target from the light that
    /// the direct, indirect and specular passes stored and from the opaque
    /// denoiser's filtered light.
    compose: (BindGroupLayoutDescriptor, DeferredPipeline),
    empty_visibility: bevy_render::render_resource::TextureView,
    /// Bound in place of a view's caustic pyramid when the scene has no sun caustics.
    empty_storage: bevy_render::render_resource::Buffer,
    mirrors: (
        BindGroupLayoutDescriptor,
        super::view_pipelines::ScenePipelines,
    ),
    bind_group_layout_world_cache_active_cells_dispatch: BindGroupLayoutDescriptor,
    #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
    bind_group_layout_resolve_dlss_rr_textures: BindGroupLayoutDescriptor,
    decay_world_cache_pipeline: CachedComputePipelineId,
    compact_world_cache_single_block_pipeline: CachedComputePipelineId,
    compact_world_cache_blocks_pipeline: CachedComputePipelineId,
    compact_world_cache_write_active_cells_pipeline: CachedComputePipelineId,
    clear_world_cache_priority_pipeline: CachedComputePipelineId,
    histogram_world_cache_priority_pipeline: CachedComputePipelineId,
    budget_world_cache_priority_pipeline: CachedComputePipelineId,
    select_world_cache_priority_pipeline: CachedComputePipelineId,
    sample_di_for_world_cache_pipeline: super::view_pipelines::ScenePipelines,
    sample_gi_for_world_cache_pipeline: super::view_pipelines::ScenePipelines,
    blend_new_world_cache_samples_pipeline: CachedComputePipelineId,
    presample_light_tiles_pipeline: CachedComputePipelineId,
    di_initial_and_temporal_pipeline: super::view_pipelines::ScenePipelines,
    di_spatial_and_shade_pipeline: super::view_pipelines::ScenePipelines,
    /// `light_gradients` in `restir_di.wesl`, with the direct layout.
    light_gradients_pipeline: super::view_pipelines::ScenePipelines,
    light_change_layout: BindGroupLayoutDescriptor,
    filter_light_gradients_pipeline: CachedComputePipelineId,
    light_confidence_pipeline: CachedComputePipelineId,
    light_change_total_pipeline: CachedComputePipelineId,
    gi_initial_and_temporal_pipeline: super::view_pipelines::ScenePipelines,
    gi_camera_entry_pipeline: super::view_pipelines::ScenePipelines,
    gi_spatial_and_shade_pipeline: super::view_pipelines::ScenePipelines,
    denoising: super::denoise::Pipelines,
    optics: super::optical_reconstruction::Pipelines,
    view_pipelines: ViewPipelineVariants,
}

impl SolarikLightingPipelines {
    /// Queues every pipeline the lighting passes can use for this scene and
    /// view. The passes check readiness stage by stage and stop at the first
    /// pipeline that is not ready, so without this each pipeline would be
    /// queued only after the one before it had compiled, and they would
    /// compile one at a time. Queuing a pipeline again does nothing.
    fn request(
        &self,
        cache: &PipelineCache,
        scene: &RaytracingSceneBindings,
        mode: ViewLightingMode,
        filtering: bool,
    ) {
        let variant = scene.shader_variant();
        let view = self.view_pipelines.for_view(mode);
        view.base_ids(cache, variant);
        if !scene.glass_entities.is_empty() {
            view.glass.select(variant).id(cache);
        }
        if scene.has_foliage || scene.has_canopy {
            view.foliage.id(cache);
        }
        for pipelines in [
            &self.sample_di_for_world_cache_pipeline,
            &self.sample_gi_for_world_cache_pipeline,
            &self.di_initial_and_temporal_pipeline,
            &self.di_spatial_and_shade_pipeline,
            &self.light_gradients_pipeline,
            &self.gi_initial_and_temporal_pipeline,
            &self.gi_camera_entry_pipeline,
            &self.gi_spatial_and_shade_pipeline,
            &self.direct_light_samples,
        ] {
            pipelines.select(variant).id(cache);
        }
        self.compose.1.id(cache);
        if scene.has_sun_caustics {
            self.caustic_receiver.1.iter().for_each(|pass| {
                pass.id(cache);
            });
        }
        if scene.has_subsurface {
            self.subsurface.1.iter().for_each(|pass| {
                pass.id(cache);
            });
        }
        if !filtering {
            return;
        }
        self.denoising.selected(cache, None);
        self.direct_light.1.id(cache);
        self.shading_map.1.id(cache);
        self.shading_dispatch.id(cache);
        self.shading_copy.1.id(cache);
        if scene.has_mirror_material {
            self.mirrors.1.select(variant).id(cache);
        }
        if !scene.has_foliage && variant.geometry.full_coverage() {
            self.optics.selected(cache, variant);
            self.visibility.id(cache);
        }
    }
}

#[cfg(any(not(feature = "dlss"), feature = "force_disable_dlss"))]
type SolarikLightingViewQuery = (
    &'static SolarikLighting,
    &'static ExtractedView,
    &'static SolarikLightingResources,
    &'static ViewTarget,
    &'static ViewPrepassTextures,
    &'static ViewUniformOffset,
    &'static PreviousViewUniformOffset,
);

#[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
type SolarikLightingViewQuery = (
    &'static SolarikLighting,
    &'static ExtractedView,
    &'static SolarikLightingResources,
    &'static ViewTarget,
    &'static ViewPrepassTextures,
    &'static ViewUniformOffset,
    &'static PreviousViewUniformOffset,
    Option<&'static ViewDlssRayReconstructionTextures>,
);

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum GlassCompositor {
    Inline,
    Deferred,
}

/// This frame's owner is chosen before Bevy batches the raster panes.
#[derive(Resource, Default)]
pub struct PrimaryGlassViews {
    pub(super) ready: HashMap<RetainedViewEntity, GlassCompositor>,
    transparent: Vec<(RetainedViewEntity, Transparent3d)>,
    transmissive: Vec<(RetainedViewEntity, Transmissive3d)>,
}

fn take_glass<I: SortedPhaseItem>(
    view: RetainedViewEntity,
    phases: &mut ViewSortedRenderPhases<I>,
    entities: &HashSet<bevy_render::sync_world::MainEntity>,
    retained: &mut Vec<(RetainedViewEntity, I)>,
) {
    if let Some(phase) = phases.get_mut(&view) {
        retained.extend(
            phase
                .items
                .extract_if(.., |(_, entity), _| entities.contains(entity))
                .map(|(_, item)| (view, item)),
        );
    }
}

fn restore_items<I: SortedPhaseItem>(
    retained: &mut Vec<(RetainedViewEntity, I)>,
    phases: &mut ViewSortedRenderPhases<I>,
) {
    for (view, item) in retained.drain(..) {
        if let Some(phase) = phases.get_mut(&view) {
            phase.add_retained(item);
        }
    }
}

/// Restore retained entries before Bevy updates visibility and materials.
/// Pipeline reloads and disabled cameras must regain their raster fallback.
pub fn restore_primary_glass(
    mut state: ResMut<PrimaryGlassViews>,
    mut phases: ResMut<ViewSortedRenderPhases<Transparent3d>>,
    mut transmissive: ResMut<ViewSortedRenderPhases<Transmissive3d>>,
) {
    restore_items(&mut state.transparent, &mut phases);
    restore_items(&mut state.transmissive, &mut transmissive);
}

/// Runs after resource preparation and before phase batching, so a glass item
/// cannot share a raster batch with an instance that remains raster-owned.
pub fn prepare_primary_glass(
    views: Query<(Entity, SolarikLightingViewQuery)>,
    main_entities: Query<&bevy_render::sync_world::MainEntity>,
    histories: Query<&super::denoise::History>,
    pipelines: Option<Res<SolarikLightingPipelines>>,
    cache: Res<PipelineCache>,
    scene: Res<RaytracingSceneBindings>,
    (sky, caustics): (Res<crate::scene::SkyTable>, Res<super::caustics::Caustics>),
    view_uniforms: Res<ViewUniforms>,
    previous_uniforms: Res<PreviousViewUniforms>,
    mut phases: ResMut<ViewSortedRenderPhases<Transparent3d>>,
    mut transmissive: ResMut<ViewSortedRenderPhases<Transmissive3d>>,
    mut ready_views: ResMut<PrimaryGlassViews>,
) {
    ready_views.ready.clear();
    let Some(p) = pipelines else {
        return;
    };
    // Queue every pipeline before the readiness checks below, so they compile
    // side by side.
    for (entity, view) in &views {
        #[cfg(any(not(feature = "dlss"), feature = "force_disable_dlss"))]
        let mode = {
            let _ = view;
            ViewLightingMode::Standard
        };
        #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
        let mode = ViewLightingMode::from_view(view.7);
        let filtering = matches!(mode, ViewLightingMode::Standard) && histories.contains(entity);
        p.request(&cache, &scene, mode, filtering);
    }
    caustics.pending(&scene, &cache);
    if scene.bind_group.is_none()
        || (scene.environment.is_some() && sky.pending(&cache).is_some())
        || scene.glass_entities.is_empty()
        || caustics.pending(&scene, &cache).is_some()
        || (scene.has_sun_caustics
            && p.caustic_receiver
                .1
                .iter()
                .any(|pass| cache.get_compute_pipeline(pass.id(&cache)).is_none()))
        || (scene.has_subsurface
            && p.subsurface
                .1
                .iter()
                .any(|pass| cache.get_compute_pipeline(pass.id(&cache)).is_none()))
        || view_uniforms.uniforms.binding().is_none()
        || previous_uniforms.uniforms.binding().is_none()
    {
        return;
    }
    let ids = [
        p.decay_world_cache_pipeline,
        p.compact_world_cache_single_block_pipeline,
        p.compact_world_cache_blocks_pipeline,
        p.compact_world_cache_write_active_cells_pipeline,
        p.clear_world_cache_priority_pipeline,
        p.histogram_world_cache_priority_pipeline,
        p.budget_world_cache_priority_pipeline,
        p.select_world_cache_priority_pipeline,
        p.sample_di_for_world_cache_pipeline
            .select(scene.shader_variant())
            .id(&cache),
        p.sample_gi_for_world_cache_pipeline
            .select(scene.shader_variant())
            .id(&cache),
        p.blend_new_world_cache_samples_pipeline,
        p.presample_light_tiles_pipeline,
        p.di_initial_and_temporal_pipeline
            .select(scene.shader_variant())
            .id(&cache),
        p.di_spatial_and_shade_pipeline
            .select(scene.shader_variant())
            .id(&cache),
        p.direct_light_samples
            .select(scene.shader_variant())
            .id(&cache),
        p.direct_light.1.id(&cache),
        p.light_gradients_pipeline
            .select(scene.shader_variant())
            .id(&cache),
        p.filter_light_gradients_pipeline,
        p.light_confidence_pipeline,
        p.light_change_total_pipeline,
        p.gi_initial_and_temporal_pipeline
            .select(scene.shader_variant())
            .id(&cache),
        p.gi_spatial_and_shade_pipeline
            .select(scene.shader_variant())
            .id(&cache),
    ];
    if ids
        .into_iter()
        .any(|id| cache.get_compute_pipeline(id).is_none())
    {
        return;
    }
    let glass_main_entities: HashSet<_> = scene
        .glass_entities
        .iter()
        .filter_map(|entity| main_entities.get(*entity).ok().copied())
        .collect();
    for (entity, view) in &views {
        #[cfg(any(not(feature = "dlss"), feature = "force_disable_dlss"))]
        let (_, extracted, _, _, textures, _, _) = view;
        #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
        let (_, extracted, _, _, textures, _, _, rr_textures) = view;
        #[cfg(any(not(feature = "dlss"), feature = "force_disable_dlss"))]
        let mode = ViewLightingMode::Standard;
        #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
        let mode = ViewLightingMode::from_view(rr_textures);
        let view_pipelines = p.view_pipelines.for_view(mode);
        let variant = scene.shader_variant();
        let filtering = matches!(mode, ViewLightingMode::Standard) && histories.contains(entity);
        let (owner, glass_ready) =
            if filtering && !scene.has_foliage && variant.geometry.full_coverage() {
                let specular = view_pipelines.specular.select(variant).id(&cache);
                let visibility = p.visibility.id(&cache);
                let optics = p.optics.selected(&cache, variant);
                (
                    GlassCompositor::Deferred,
                    optics.is_some()
                        && [specular, visibility]
                            .into_iter()
                            .all(|id| cache.get_compute_pipeline(id).is_some()),
                )
            } else {
                (
                    GlassCompositor::Inline,
                    view_pipelines.glass_ready(&cache, variant),
                )
            };
        let denoising_ready = !filtering || p.denoising.selected(&cache, None).is_some();
        if !glass_ready || !denoising_ready {
            continue;
        }
        if textures.deferred_view().is_none()
            || textures.depth_only_view().is_none()
            || textures.motion_vectors_view().is_none()
        {
            continue;
        }
        let id = extracted.retained_view_entity;
        take_glass(
            id,
            &mut phases,
            &glass_main_entities,
            &mut ready_views.transparent,
        );
        take_glass(
            id,
            &mut transmissive,
            &glass_main_entities,
            &mut ready_views.transmissive,
        );
        ready_views.ready.insert(id, owner);
    }
}
pub fn solarik_lighting<const PRIMARY: bool>(
    view: ViewQuery<SolarikLightingViewQuery>,
    solarik_pipelines: Option<Res<SolarikLightingPipelines>>,
    primary_views: Res<PrimaryGlassViews>,
    mut reports: Query<&mut crate::camera_status::ExtractedCameraStatus>,
    pipeline_cache: Res<PipelineCache>,
    scene_bindings: Res<RaytracingSceneBindings>,
    (view_uniforms, previous_view_uniforms): (Res<ViewUniforms>, Res<PreviousViewUniforms>),
    frame_count: Res<FrameCount>,
    render_device: Res<RenderDevice>,
    #[cfg(feature = "graphics_debug")] query_capture: Option<
        Res<super::query_capture::PrimaryQueryCapture>,
    >,
    #[cfg(feature = "graphics_debug")] timestamps: Query<(
        &crate::SolarikPassTimestamps,
        Has<crate::SolarikLightingStageTrace>,
    )>,
    (sky, caustics): (Res<crate::scene::SkyTable>, Res<super::caustics::Caustics>),
    mut denoise_histories: Query<&mut super::denoise::History>,
    cameras: super::world_cache::SourceViews,
    (spatial_reflections, lighting_rates): (
        Query<
            (),
            (
                With<SolarikReflectionAntialiasing>,
                Without<bevy_render::camera::TemporalJitter>,
            ),
        >,
        Query<&super::denoise::SolarikLightingRate>,
    ),
    mut ctx: RenderContext,
) {
    let entity = view.entity();
    let mut camera_history = denoise_histories.get_mut(entity).ok();
    let mut report = reports.get_mut(entity).ok();
    let reflection_samples = if spatial_reflections.contains(entity) {
        4u32
    } else {
        1u32
    };
    #[cfg(feature = "graphics_debug")]
    use crate::SolarikLightingStageTrace as Trace;
    #[cfg(feature = "graphics_debug")]
    let clocks = timestamps.get(entity).ok();
    #[cfg(feature = "graphics_debug")]
    let stage_clock = clocks
        .filter(|(timer, requested)| {
            !PRIMARY && *requested && timer.0.count() >= Trace::QUERY_COUNT
        })
        .map(|(timer, _)| timer);
    #[cfg(feature = "graphics_debug")]
    let timestamp_writes = clocks.and_then(|(timer, _)| {
        if PRIMARY {
            timer.primary_writes()
        } else {
            Some(stage_clock.map_or_else(|| timer.writes(), |t| t.interval(Trace::EMITTERS.1)))
        }
    });
    #[cfg(not(feature = "graphics_debug"))]
    let timestamp_writes = None;
    #[cfg(any(not(feature = "dlss"), feature = "force_disable_dlss"))]
    let (
        solarik_lighting,
        extracted_view,
        solarik_lighting_resources,
        view_target,
        view_prepass_textures,
        view_uniform_offset,
        previous_view_uniform_offset,
    ) = view.into_inner();

    #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
    let (
        solarik_lighting,
        extracted_view,
        solarik_lighting_resources,
        view_target,
        view_prepass_textures,
        view_uniform_offset,
        previous_view_uniform_offset,
        view_dlss_rr_textures,
    ) = view.into_inner();

    let glass = primary_views
        .ready
        .get(&extracted_view.retained_view_entity)
        .copied();
    let owns_glass = glass.is_some();
    if PRIMARY && !scene_bindings.has_foliage && !scene_bindings.has_canopy && !owns_glass {
        return;
    }

    if !sky.ready() {
        if !PRIMARY
            && scene_bindings.environment.is_some()
            && let Some(id) = sky.pending(&pipeline_cache)
        {
            crate::camera_status::pipeline(
                &pipeline_cache,
                id,
                report.as_deref_mut().and_then(|s| s.realtime_mut()),
            );
        }
        return;
    }
    let Some(pipelines) = solarik_pipelines else {
        return;
    };
    let caustic_receiver = if scene_bindings.has_sun_caustics && !PRIMARY {
        if let Some(id) = caustics.pending(&scene_bindings, &pipeline_cache) {
            crate::camera_status::pipeline(
                &pipeline_cache,
                id,
                report.as_deref_mut().and_then(|s| s.realtime_mut()),
            );
            return;
        }
        let mut state = report.as_deref_mut().and_then(|s| s.realtime_mut());
        let [Some(clear), Some(splat), Some(collapse), Some(resolve)] =
            pipelines.caustic_receiver.1.each_ref().map(|pass| {
                crate::camera_status::pipeline(
                    &pipeline_cache,
                    pass.id(&pipeline_cache),
                    state.as_deref_mut(),
                )
            })
        else {
            return;
        };
        Some([clear, splat, collapse, resolve])
    } else {
        None
    };
    // Subsurface pixels lose their diffuse light in the direct and indirect
    // passes, so the frame waits for the pass that restores it.
    let subsurface = if scene_bindings.has_subsurface && !PRIMARY {
        let mut state = report.as_deref_mut().and_then(|s| s.realtime_mut());
        let [Some(light), Some(resolve)] = pipelines.subsurface.1.each_ref().map(|pass| {
            crate::camera_status::pipeline(
                &pipeline_cache,
                pass.id(&pipeline_cache),
                state.as_deref_mut(),
            )
        }) else {
            return;
        };
        Some([light, resolve])
    } else {
        None
    };

    #[cfg(any(not(feature = "dlss"), feature = "force_disable_dlss"))]
    let mode = ViewLightingMode::Standard;
    #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
    let mode = ViewLightingMode::from_view(view_dlss_rr_textures);
    let view_pipelines = pipelines.view_pipelines.for_view(mode);
    let (specular_gi_pipeline, guide_pipeline_id) =
        view_pipelines.base_ids(&pipeline_cache, scene_bindings.shader_variant());
    #[cfg(any(not(feature = "dlss"), feature = "force_disable_dlss"))]
    let _ = guide_pipeline_id;

    let filtering = camera_history
        .as_deref()
        .filter(|_| matches!(mode, ViewLightingMode::Standard));
    let denoiser = if let Some(history) = filtering {
        let state = if PRIMARY {
            None
        } else {
            report.as_deref_mut().and_then(|s| s.realtime_mut())
        };
        let Some(selected) = pipelines.denoising.selected(&pipeline_cache, state) else {
            return;
        };
        Some((history, selected))
    } else {
        None
    };
    // With the opaque denoiser, analytic light skips it (direct_light.rs).
    let direct_light = if denoiser.is_some() && !PRIMARY {
        let mut state = report.as_deref_mut().and_then(|s| s.realtime_mut());
        let mut ready =
            |id| crate::camera_status::pipeline(&pipeline_cache, id, state.as_deref_mut());
        let (Some(sample), Some(resolve)) = (
            ready(
                pipelines
                    .direct_light_samples
                    .select(scene_bindings.shader_variant())
                    .id(&pipeline_cache),
            ),
            ready(pipelines.direct_light.1.id(&pipeline_cache)),
        ) else {
            return;
        };
        Some([sample, resolve])
    } else {
        None
    };
    // The direct passes and light_gradients, which shades the previous frame's
    // direct sample again, read the same flag.
    let direct_split = if direct_light.is_some() {
        super::direct_light::DIRECT_LIGHT_SPLIT
    } else {
        0
    };

    let mut selected_pipeline = |id| {
        crate::camera_status::pipeline(
            &pipeline_cache,
            id,
            if PRIMARY {
                None
            } else {
                report.as_deref_mut().and_then(|s| s.realtime_mut())
            },
        )
    };
    let (
        Some(decay_world_cache_pipeline),
        Some(compact_world_cache_single_block_pipeline),
        Some(compact_world_cache_blocks_pipeline),
        Some(compact_world_cache_write_active_cells_pipeline),
        Some(clear_world_cache_priority_pipeline),
        Some(histogram_world_cache_priority_pipeline),
        Some(budget_world_cache_priority_pipeline),
        Some(select_world_cache_priority_pipeline),
        Some(sample_di_for_world_cache_pipeline),
        Some(sample_gi_for_world_cache_pipeline),
        Some(blend_new_world_cache_samples_pipeline),
        Some(presample_light_tiles_pipeline),
        Some(di_initial_and_temporal_pipeline),
        Some(di_spatial_and_shade_pipeline),
        Some(light_gradients_pipeline),
        Some(filter_light_gradients_pipeline),
        Some(light_confidence_pipeline),
        Some(light_change_total_pipeline),
        Some(gi_initial_and_temporal_pipeline),
        Some(gi_spatial_and_shade_pipeline),
        Some(specular_gi_pipeline),
        Some(compose_pipeline),
        Some(scene_bind_group),
        Some(gbuffer),
        Some(depth_buffer),
        Some(motion_vectors),
        Some(view_uniforms_binding),
        Some(previous_view_uniforms_binding),
    ) = (
        selected_pipeline(pipelines.decay_world_cache_pipeline),
        selected_pipeline(pipelines.compact_world_cache_single_block_pipeline),
        selected_pipeline(pipelines.compact_world_cache_blocks_pipeline),
        selected_pipeline(pipelines.compact_world_cache_write_active_cells_pipeline),
        selected_pipeline(pipelines.clear_world_cache_priority_pipeline),
        selected_pipeline(pipelines.histogram_world_cache_priority_pipeline),
        selected_pipeline(pipelines.budget_world_cache_priority_pipeline),
        selected_pipeline(pipelines.select_world_cache_priority_pipeline),
        selected_pipeline(
            pipelines
                .sample_di_for_world_cache_pipeline
                .select(scene_bindings.shader_variant())
                .id(&pipeline_cache),
        ),
        selected_pipeline(
            pipelines
                .sample_gi_for_world_cache_pipeline
                .select(scene_bindings.shader_variant())
                .id(&pipeline_cache),
        ),
        selected_pipeline(pipelines.blend_new_world_cache_samples_pipeline),
        selected_pipeline(pipelines.presample_light_tiles_pipeline),
        selected_pipeline(
            pipelines
                .di_initial_and_temporal_pipeline
                .select(scene_bindings.shader_variant())
                .id(&pipeline_cache),
        ),
        selected_pipeline(
            pipelines
                .di_spatial_and_shade_pipeline
                .select(scene_bindings.shader_variant())
                .id(&pipeline_cache),
        ),
        selected_pipeline(
            pipelines
                .light_gradients_pipeline
                .select(scene_bindings.shader_variant())
                .id(&pipeline_cache),
        ),
        selected_pipeline(pipelines.filter_light_gradients_pipeline),
        selected_pipeline(pipelines.light_confidence_pipeline),
        selected_pipeline(pipelines.light_change_total_pipeline),
        selected_pipeline(
            pipelines
                .gi_initial_and_temporal_pipeline
                .select(scene_bindings.shader_variant())
                .id(&pipeline_cache),
        ),
        selected_pipeline(
            pipelines
                .gi_spatial_and_shade_pipeline
                .select(scene_bindings.shader_variant())
                .id(&pipeline_cache),
        ),
        selected_pipeline(specular_gi_pipeline),
        selected_pipeline(pipelines.compose.1.id(&pipeline_cache)),
        &scene_bindings.bind_group,
        view_prepass_textures.deferred_view(),
        view_prepass_textures.depth_only_view(),
        view_prepass_textures.motion_vectors_view(),
        view_uniforms.uniforms.binding(),
        previous_view_uniforms.uniforms.binding(),
    )
    else {
        return;
    };

    #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
    let resolve_dlss_rr_textures_pipeline = match guide_pipeline_id {
        Some(id) => {
            let Some(pipeline) = selected_pipeline(id) else {
                return;
            };
            Some(pipeline)
        }
        None => None,
    };

    let primary_pipeline = (PRIMARY && glass == Some(GlassCompositor::Inline))
        .then(|| {
            view_pipelines
                .glass
                .select(scene_bindings.shader_variant())
                .id(&pipeline_cache)
        })
        .and_then(&mut selected_pipeline);
    if PRIMARY && glass == Some(GlassCompositor::Inline) && primary_pipeline.is_none() {
        return;
    }

    let foliage_pipeline = (PRIMARY && (scene_bindings.has_foliage || scene_bindings.has_canopy))
        .then(|| view_pipelines.foliage.id(&pipeline_cache))
        .and_then(selected_pipeline);

    let view_target_attachment = view_target.get_unsampled_color_attachment();

    let s = solarik_lighting_resources;
    let can_record = owns_glass
        && matches!(mode, ViewLightingMode::Standard)
        && !scene_bindings.has_foliage
        && scene_bindings.shader_variant().geometry.full_coverage();
    let record = (can_record && !PRIMARY)
        .then(|| pipeline_cache.get_compute_pipeline(pipelines.visibility.id(&pipeline_cache)))
        .flatten();
    let has_hits = record.is_some()
        || (PRIMARY && can_record && s.scratch.camera_hits.published(entity, frame_count.0));
    let visibility_flags = if has_hits {
        super::camera_visibility::HAS_CAMERA_HITS
    } else {
        0
    };
    let hits = if has_hits {
        s.scratch.camera_hits.image(&render_device, s.view_size)
    } else {
        &pipelines.empty_visibility
    };
    let rate = lighting_rates
        .get(entity)
        .copied()
        .unwrap_or_default()
        .cell_width(extracted_view.clip_from_view, s.view_size.y);
    // Parallel views have no angular ray separation. Share at most adjacent opaque
    // receivers after testing their world-space footprint; optical paths keep their own rate.
    let opaque_rate = if extracted_view.clip_from_view.w_axis.w != 0.0 {
        2
    } else {
        rate
    };
    let sampling = if PRIMARY || opaque_rate == 1 {
        None
    } else {
        filtering.and_then(|history| {
            let class =
                pipeline_cache.get_compute_pipeline(pipelines.shading_map.1.id(&pipeline_cache));
            let dispatch =
                pipeline_cache.get_compute_pipeline(pipelines.shading_dispatch.id(&pipeline_cache));
            let copy =
                pipeline_cache.get_compute_pipeline(pipelines.shading_copy.1.id(&pipeline_cache));
            Some((
                [class?, dispatch?, copy?],
                history.scratch.sampling_work(&render_device, s.view_size),
            ))
        })
    };
    let shading_flags = visibility_flags
        | if sampling.is_some() {
            super::denoise::HAS_SHADING_MAP
        } else {
            0
        };
    let rate_map = sampling.map_or(&pipelines.empty_visibility, |(_, work)| &work.map);
    let eye = if has_hits {
        s.scratch.camera_hits.medium(&render_device)
    } else {
        &pipelines.empty_visibility
    };
    let mirror_pass = if !PRIMARY && scene_bindings.has_mirror_material && reflection_samples == 1 {
        filtering.and_then(|history| {
            pipeline_cache
                .get_compute_pipeline(
                    pipelines
                        .mirrors
                        .1
                        .select(scene_bindings.shader_variant())
                        .id(&pipeline_cache),
                )
                .map(|pipeline| (history, pipeline))
        })
    } else {
        None
    };
    let work_blocks = sampling.map_or(&pipelines.empty_visibility, |(_, work)| &work.blocks);
    let work_dispatch = sampling.map_or(&s.world_cache_active_cells_dispatch, |(_, work)| {
        &work.dispatch
    });
    // A completed pass gives its old history to the next view. A skipped pass keeps
    // the camera's last image. The spare never serves as another camera's history.
    let scratch = filtering.filter(|_| !PRIMARY).map(|h| h.scratch.clone());
    let mut next = scratch.as_ref().map(|shared| {
        shared
            .next(&render_device, s.view_size)
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    });
    // Screen pyramid of focused sunlight: the caustic resolve of the base pass
    // writes it, and the glass, foliage and optical passes of the view read it.
    let caustic_pyramid = if scene_bindings.has_sun_caustics {
        s.caustic_pyramid.get_or_init(|| {
            render_device.create_buffer(&bevy_render::render_resource::BufferDescriptor {
                label: Some("solarik_caustic_pyramid"),
                size: super::caustics::pyramid_bytes(s.view_size),
                usage: bevy_render::render_resource::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        })
    } else {
        &pipelines.empty_storage
    };
    let entries = BindGroupEntries::with_indices((
        (0, view_target_attachment.view),
        (1, s.light_tile_samples.as_entire_binding()),
        (2, &s.light_tile_resolved_samples),
        (3, &s.di_reservoirs_a),
        (4, s.scratch.records.as_entire_binding()),
        (5, s.gi_reservoirs_a.as_entire_binding()),
        (6, s.scratch.records.as_entire_binding()),
        (7, gbuffer),
        (8, depth_buffer),
        (9, motion_vectors),
        (10, &s.previous_surface),
        (12, view_uniforms_binding.clone()),
        (13, previous_view_uniforms_binding.clone()),
        (14, s.world_cache.buffer.as_entire_binding()),
        (21, s.world_cache_b.as_entire_binding()),
        (23, s.world_cache_active_cells_count.as_entire_binding()),
        (crate::scene::SkyTable::BINDING, sky.view()),
        (25, hits),
        (26, hits),
        (27, rate_map),
        (28, rate_map),
        (29, eye),
        (30, eye),
        (
            31,
            mirror_pass
                .and(next.as_deref())
                .map_or(&pipelines.empty_visibility, |frame| &frame.guides),
        ),
        (36, work_blocks),
        (37, work_blocks),
        (38, work_dispatch.as_entire_binding()),
        (39, &s.light_tile_resolved_samples),
        (40, caustics.map.as_entire_binding()),
        (44, s.light_change.buffer.as_entire_binding()),
        (45, &s.light_change.confidence),
        (46, &s.light_change.confidence),
    ));
    let direct_light_targets = direct_light.map(|_| {
        s.direct_light.get_or_init(|| {
            super::direct_light::DirectLightTargets::new(&render_device, s.view_size)
        })
    });
    // A bind group takes at most 32 indexed resources.
    let further_entries = BindGroupEntries::with_indices((
        (47, caustic_pyramid.as_entire_binding()),
        (
            48,
            direct_light_targets.map_or(&pipelines.empty_direct_light, |targets| &targets.samples),
        ),
        (51, &s.scratch.surface_light),
    ));
    let group = |layout| {
        pass_group(
            &render_device,
            &pipeline_cache,
            layout,
            entries.iter().chain(further_entries.iter()),
        )
    };
    let bind_group = group(if PRIMARY {
        &pipelines.primary_layout
    } else {
        &pipelines.direct_layout
    });
    #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
    let bind_group_resolve_dlss_rr_textures = view_dlss_rr_textures.map(|d| {
        render_device.create_bind_group(
            "solarik_lighting_bind_group_resolve_dlss_rr_textures",
            &pipeline_cache
                .get_bind_group_layout(&pipelines.bind_group_layout_resolve_dlss_rr_textures),
            &BindGroupEntries::sequential((
                &d.diffuse_albedo.default_view,
                &d.specular_albedo.default_view,
                &d.normal_roughness.default_view,
                &d.depth.default_view,
                &d.specular_motion_vectors.default_view,
            )),
        )
    });

    // A seeded view advances on successful lighting passes, independently of app startup.
    // Its primary compositor uses the clock value consumed by the base pass.
    let render_frame = if s.seed.is_some() {
        s.completed_frames
            .load(core::sync::atomic::Ordering::Relaxed)
            .saturating_sub(u32::from(PRIMARY))
    } else {
        frame_count.0
    };
    let frame_index = render_frame
        .wrapping_mul(FRAME_SEED_STEP)
        .wrapping_add(s.seed.unwrap_or(0));
    // Light-only changes leave the geometry radius infinite. Passes that test
    // each pixel's lighting keep their history; the others restart below.
    let stable_radius = s.history.stable_radius(
        scene_bindings.history_generation,
        scene_bindings.history_stable_radius,
    );
    let lights_changed = !solarik_lighting.reset
        && scene_bindings.history_lights_changed
        && s.history
            .has_one_pending_event(scene_bindings.history_generation);
    let regional = std::env::var("SOLARIK_REGIONAL_HISTORY").is_ok_and(|v| v == "1")
        && scene_bindings.history_regional
        && s.history
            .has_one_pending_event(scene_bindings.history_generation);
    let reset_flags = if solarik_lighting.reset || (stable_radius == 0.0 && !regional) {
        1u32
    } else if regional {
        6u32
    } else if stable_radius.is_finite() {
        2u32
    } else {
        0u32
    };
    // History of these passes has no per-pixel light test: any light change
    // restarts it, as a global scene change does.
    let unguarded_flags = if lights_changed { 1u32 } else { reset_flags };

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();

    let command_encoder = ctx.command_encoder();

    if let Some((_, work)) = sampling {
        command_encoder.clear_buffer(&work.dispatch, 0, None);
    }
    // Clear the view target if we're the first node to write to it
    if !PRIMARY && matches!(view_target_attachment.ops.load, LoadOp::Clear(_)) {
        command_encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("solarik_lighting_clear"),
            color_attachments: &[Some(view_target_attachment)],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
    }

    // Queue the cold variant with the ordinary view, so opening another camera never
    // waits for it. Its unused temporal-input slot can hold immutable world lighting.
    let entry_pipeline = (!PRIMARY).then(|| {
        pipelines
            .gi_camera_entry_pipeline
            .select(scene_bindings.shader_variant())
            .id(&pipeline_cache)
    });
    let first_draw = !s.history.has_rendered();
    let light_source = if first_draw
        && let Some(pipeline) =
            entry_pipeline.and_then(|id| pipeline_cache.get_compute_pipeline(id))
    {
        super::world_cache::source_for_view(
            &cameras,
            entity,
            extracted_view,
            scene_bindings.history_generation,
            &sky,
        )
        .map(|source| (source, pipeline))
    } else {
        None
    };
    if !PRIMARY {
        if let Some((source, _)) = light_source {
            source.sky_history.copy_last_revision(
                &source.world_cache.buffer,
                &s.world_cache.buffer,
                command_encoder,
            );
        }
        s.sky_history
            .observe(&sky, &s.world_cache.buffer, command_encoder);
    }
    let mut pass = command_encoder.begin_compute_pass(&ComputePassDescriptor {
        label: Some("solarik_lighting"),
        timestamp_writes,
    });

    let dx = solarik_lighting_resources.view_size.x.div_ceil(8);
    let dy = solarik_lighting_resources.view_size.y.div_ceil(8);

    pass.set_bind_group(0, scene_bind_group, &[]);
    pass.set_bind_group(
        1,
        &bind_group,
        &[
            view_uniform_offset.offset,
            previous_view_uniform_offset.offset,
        ],
    );

    if PRIMARY {
        #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
        if let Some(group) = &bind_group_resolve_dlss_rr_textures {
            pass.set_bind_group(2, group, &[]);
        }
        if let Some(pipeline) =
            foliage_pipeline.filter(|_| scene_bindings.has_foliage || scene_bindings.has_canopy)
        {
            let span = diagnostics.time_span(&mut pass, "solarik_lighting/primary_foliage");
            pass.set_pipeline(pipeline);
            let capture_frame = 0u32;
            #[cfg(feature = "graphics_debug")]
            let capture_frame = if let Some(capture) = &query_capture {
                #[cfg(any(not(feature = "dlss"), feature = "force_disable_dlss"))]
                let rr = false;
                #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
                let rr = view_dlss_rr_textures.is_some();
                if !rr {
                    pass.set_bind_group(2, &capture.empty_group, &[]);
                }
                pass.set_bind_group(3, &capture.group, &[]);
                u32::from(capture.frame == Some(render_frame))
            } else {
                capture_frame
            };
            pass.set_immediates(
                0,
                bytemuck::cast_slice(&[
                    frame_index,
                    capture_frame,
                    render_frame,
                    stable_radius.to_bits(),
                ]),
            );
            pass.dispatch_workgroups(dx, dy, 1);
            span.end(&mut pass);
        }
        if let Some(owner) = glass {
            let cell_width = if owner == GlassCompositor::Deferred {
                // Optical subdivision bisects cells in powers of two.
                if rate == 3 { 2 } else { rate }
            } else {
                1
            };
            let constants = [
                frame_index,
                (u32::from(denoiser.is_some()) << 31) | visibility_flags | cell_width,
                render_frame,
                stable_radius.to_bits(),
            ];
            if owner == GlassCompositor::Deferred {
                let Some(history) = filtering.filter(|_| has_hits) else {
                    return;
                };
                let Some(stages) = pipelines
                    .optics
                    .selected(&pipeline_cache, scene_bindings.shader_variant())
                else {
                    return;
                };
                let sampling = super::optical_reconstruction::Sampling::new(
                    cell_width,
                    scene_bindings.shader_variant(),
                );
                pipelines.optics.encode(
                    &mut pass,
                    stages,
                    &history.scratch.optical,
                    &render_device,
                    &pipeline_cache,
                    s.view_size,
                    &sampling,
                    constants,
                );
                #[cfg(feature = "graphics_debug")]
                s.optical_shading
                    .record_shading(frame_count.0, sampling.lighting, true);
                return;
            }
            let Some(pipeline) = primary_pipeline else {
                return;
            };
            pass.set_pipeline(pipeline);
            pass.set_immediates(0, bytemuck::cast_slice(&constants));
            let (x, y) = if denoiser.is_some() {
                (dx.next_multiple_of(2), dy.next_multiple_of(2))
            } else {
                (dx, dy)
            };
            pass.dispatch_workgroups(x, y, 1);
            #[cfg(feature = "graphics_debug")]
            s.optical_shading
                .record_shading(frame_count.0, cell_width, false);
        }
        return;
    }

    // A light change or a bounded geometry change keeps the history of the
    // indirect, denoising and subsurface passes where the measured direct
    // lighting did not change (light_change.rs). The measurement runs in the
    // frame of each such change and the 7 frames after it.
    let event = if reset_flags == 1 {
        HistoryEvent::Reset
    } else if lights_changed || reset_flags & 2 != 0 {
        HistoryEvent::Measured
    } else {
        HistoryEvent::None
    };
    let confidence_run = s.light_change.advance(render_frame, event);
    let confidence_flag = if confidence_run.is_some() {
        HISTORY_CONFIDENCE
    } else {
        0
    };
    let indirect_flags = if confidence_run.is_some() {
        reset_flags | HISTORY_CONFIDENCE
    } else {
        unguarded_flags
    };
    let blocks = block_grid(s.view_size);
    let (block_x, block_y) = (blocks.x.div_ceil(8), blocks.y.div_ceil(8));

    // Metal stage-boundary counters require a new pass. Each stage binds its
    // own view resources. Restore the shared scene binding after each split.
    macro_rules! trace_stage {
        ($stage:ident) => {
            #[cfg(feature = "graphics_debug")]
            if let Some(timer) = stage_clock {
                drop(pass);
                let (label, indices) = Trace::$stage;
                pass = command_encoder.begin_compute_pass(&ComputePassDescriptor {
                    label: Some(label),
                    timestamp_writes: Some(timer.interval(indices)),
                });
                pass.set_bind_group(0, scene_bind_group, &[]);
            }
        };
    }

    let d = diagnostics.time_span(&mut pass, "solarik_lighting/presample_light_tiles");
    let proposal_group = group(&pipelines.proposal_layout);
    pass.set_pipeline(presample_light_tiles_pipeline);
    pass.set_bind_group(1, &proposal_group, &[]);
    pass.set_immediates(
        0,
        bytemuck::cast_slice(&[
            frame_index,
            unguarded_flags,
            render_frame,
            stable_radius.to_bits(),
        ]),
    );
    pass.dispatch_workgroups(light_tile_count(s.view_size), 1, 1);
    d.end(&mut pass);

    // The direct reservoirs and per-pixel luminances still hold the previous
    // frame's final samples. Measuring before the world cache update lets the
    // cache use this frame's change.
    if let Some(run) = confidence_run {
        let d = diagnostics.time_span(&mut pass, "solarik_lighting/light_change");
        pass.set_bind_group(
            1,
            &bind_group,
            &[
                view_uniform_offset.offset,
                previous_view_uniform_offset.offset,
            ],
        );
        pass.set_pipeline(light_gradients_pipeline);
        pass.set_immediates(
            0,
            bytemuck::cast_slice(&[
                frame_index,
                reset_flags | shading_flags | direct_split,
                render_frame,
                stable_radius.to_bits(),
            ]),
        );
        pass.dispatch_workgroups(block_x, block_y, 1);
        pass.set_bind_group(
            1,
            &group(&pipelines.light_change_layout),
            &[
                view_uniform_offset.offset,
                previous_view_uniform_offset.offset,
            ],
        );
        pass.set_pipeline(filter_light_gradients_pipeline);
        for index in 0..FILTER_PASSES {
            pass.set_immediates(
                0,
                bytemuck::cast_slice(&[frame_index, index << 8, render_frame, 0]),
            );
            pass.dispatch_workgroups(block_x, block_y, 1);
        }
        let previous = if run.previous { PREVIOUS_CONFIDENCE } else { 0 };
        pass.set_pipeline(light_confidence_pipeline);
        pass.set_immediates(
            0,
            bytemuck::cast_slice(&[frame_index, previous, render_frame, 0]),
        );
        pass.dispatch_workgroups(block_x, block_y, 1);
        pass.set_pipeline(light_change_total_pipeline);
        pass.dispatch_workgroups(1, 1, 1);
        d.end(&mut pass);
    }

    // On a color-only publication the old points and normals still lie on the
    // current scene. Discard all their energy before issuing this frame's rays.
    let relight_positions = unguarded_flags == 1
        && !solarik_lighting.reset
        && scene_bindings.history_only_color_images
        && s.history
            .has_one_pending_event(scene_bindings.history_generation);
    // A newly created view has no cells to decay, select, or trace.
    // Its visible queries still run below and populate next frame's cache.
    if !first_draw {
        trace_stage!(CACHE);
        let d = diagnostics.time_span(&mut pass, "solarik_lighting/world_cache");
        let cache_group = group(&pipelines.cache_layout);
        pass.set_bind_group(1, &cache_group, &[view_uniform_offset.offset]);
        let indirect_group = |buffer: &bevy_render::render_resource::Buffer| {
            render_device.create_bind_group(
                "solarik_world_cache_indirect",
                &pipeline_cache.get_bind_group_layout(
                    &pipelines.bind_group_layout_world_cache_active_cells_dispatch,
                ),
                &BindGroupEntries::single(buffer.as_entire_binding()),
            )
        };
        let active_work = indirect_group(&s.world_cache_priority_dispatch);
        let selected_work = indirect_group(&s.world_cache_active_cells_dispatch);
        pass.set_bind_group(2, &active_work, &[]);

        // A measured light change blends new samples by the measured fraction
        // instead of resetting the cache.
        let cache_reset = indirect_flags;
        let cache_flags = cache_reset | (u32::from(relight_positions) << 3);
        pass.set_pipeline(decay_world_cache_pipeline);
        pass.set_immediates(
            0,
            bytemuck::cast_slice(&[
                frame_index,
                cache_flags,
                render_frame,
                stable_radius.to_bits(),
            ]),
        );
        pass.dispatch_workgroups((WORLD_CACHE_SIZE / 1024) as u32, 1, 1);

        if cache_reset & 1 == 0 || relight_positions {
            pass.set_pipeline(compact_world_cache_single_block_pipeline);
            pass.dispatch_workgroups((WORLD_CACHE_SIZE / 1024) as u32, 1, 1);

            pass.set_pipeline(compact_world_cache_blocks_pipeline);
            pass.dispatch_workgroups(1, 1, 1);

            pass.set_pipeline(compact_world_cache_write_active_cells_pipeline);
            pass.dispatch_workgroups((WORLD_CACHE_SIZE / 1024) as u32, 1, 1);
        }
        pass.set_bind_group(2, &selected_work, &[]);

        pass.set_pipeline(clear_world_cache_priority_pipeline);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(histogram_world_cache_priority_pipeline);
        pass.dispatch_workgroups_indirect(&s.world_cache_priority_dispatch, 0);
        pass.set_pipeline(budget_world_cache_priority_pipeline);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(select_world_cache_priority_pipeline);
        pass.dispatch_workgroups_indirect(&s.world_cache_priority_dispatch, 0);

        pass.set_bind_group(2, None, &[]);

        pass.set_pipeline(sample_di_for_world_cache_pipeline);
        pass.set_immediates(
            0,
            bytemuck::cast_slice(&[
                frame_index,
                cache_reset,
                render_frame,
                stable_radius.to_bits(),
            ]),
        );
        pass.dispatch_workgroups_indirect(
            &solarik_lighting_resources.world_cache_active_cells_dispatch,
            0,
        );

        pass.set_pipeline(sample_gi_for_world_cache_pipeline);
        pass.set_immediates(
            0,
            bytemuck::cast_slice(&[
                frame_index,
                cache_reset,
                render_frame,
                stable_radius.to_bits(),
            ]),
        );
        pass.dispatch_workgroups_indirect(
            &solarik_lighting_resources.world_cache_active_cells_dispatch,
            0,
        );

        pass.set_pipeline(blend_new_world_cache_samples_pipeline);
        pass.dispatch_workgroups_indirect(
            &solarik_lighting_resources.world_cache_active_cells_dispatch,
            0,
        );

        d.end(&mut pass);
    }

    trace_stage!(COVERAGE);
    if let Some(pipeline) = record {
        let span = diagnostics.time_span(&mut pass, "solarik_lighting/camera_visibility");
        let visibility_group = group(&pipelines.visibility_layout);
        pass.set_pipeline(pipeline);
        pass.set_bind_group(1, &visibility_group, &[view_uniform_offset.offset]);
        let guides = glass == Some(GlassCompositor::Deferred)
            && rate > 1
            && scene_bindings.shader_variant().geometry
                == crate::scene::RaySceneVariant::UntexturedTriangles;
        pass.set_immediates(
            0,
            bytemuck::cast_slice(&[frame_index, u32::from(guides), render_frame, 0]),
        );
        pass.dispatch_workgroups(dx, dy, 1);
        s.scratch.camera_hits.publish(entity, frame_count.0);
        span.end(&mut pass);
    }
    let local_motion = !solarik_lighting.reset
        && scene_bindings.history_motion_only
        && s.history
            .has_one_pending_event(scene_bindings.history_generation);
    if let (Some((history, pipeline)), Some(current)) = (mirror_pass, next.as_deref()) {
        let consecutive = history.last == Some(frame_count.0.wrapping_sub(1));
        let scratch = BindGroupEntries::with_indices((
            (32, &current.guides),
            (33, &history.previous.guides),
            (34, &history.previous.specular),
            (35, &current.specular),
        ));
        let group = pass_group(
            &render_device,
            &pipeline_cache,
            &pipelines.mirrors.0,
            entries.iter().chain(scratch.iter()),
        );
        pass.set_bind_group(
            1,
            &group,
            &[
                view_uniform_offset.offset,
                previous_view_uniform_offset.offset,
            ],
        );
        pass.set_pipeline(pipeline);
        pass.set_immediates(
            0,
            bytemuck::cast_slice(&[
                frame_index,
                shading_flags,
                render_frame,
                u32::from(consecutive && (unguarded_flags == 0 || local_motion)),
            ]),
        );
        pass.dispatch_workgroups(dx, dy, 1);
    }
    if let (Some(([classify, finish_dispatch, _], _)), Some(current)) = (sampling, next.as_deref())
    {
        let primitives = BindGroupEntries::with_indices(((34, &current.specular),));
        let group = pass_group(
            &render_device,
            &pipeline_cache,
            &pipelines.shading_map.0,
            entries.iter().chain(primitives.iter()),
        );
        pass.set_pipeline(classify);
        pass.set_bind_group(1, &group, &[view_uniform_offset.offset]);
        pass.set_immediates(
            0,
            bytemuck::cast_slice(&[
                frame_index,
                visibility_flags | opaque_rate | (u32::from(mirror_pass.is_some()) << 27),
                render_frame,
                0,
            ]),
        );
        pass.dispatch_workgroups(dx.div_ceil(2), dy.div_ceil(2), 1);
        pass.set_pipeline(finish_dispatch);
        pass.dispatch_workgroups(1, 1, 1);
    }
    let dispatch_shading = |pass: &mut bevy_render::render_resource::ComputePass,
                            pipeline: &bevy_render::render_resource::ComputePipeline,
                            values: [u32; 4]| {
        pass.set_pipeline(pipeline);
        pass.set_immediates(0, bytemuck::cast_slice(&values));
        if let Some((_, work)) = sampling {
            pass.dispatch_workgroups_indirect(&work.dispatch, 0);
        } else {
            pass.dispatch_workgroups(dx, dy, 1);
        }
    };
    trace_stage!(DIRECT);
    let d = diagnostics.time_span(&mut pass, "solarik_lighting/direct_lighting");
    pass.set_bind_group(
        1,
        &bind_group,
        &[
            view_uniform_offset.offset,
            previous_view_uniform_offset.offset,
        ],
    );
    let direct_constants = [
        frame_index,
        reset_flags | shading_flags | direct_split,
        render_frame,
        stable_radius.to_bits(),
    ];
    dispatch_shading(
        &mut pass,
        di_initial_and_temporal_pipeline,
        direct_constants,
    );
    dispatch_shading(&mut pass, di_spatial_and_shade_pipeline, direct_constants);
    // Analytic light at every pixel, outside the shading map's donor cells.
    if let Some([sample, _]) = direct_light {
        pass.set_pipeline(sample);
        pass.set_immediates(0, bytemuck::cast_slice(&direct_constants));
        pass.dispatch_workgroups(dx, dy, 1);
    }

    d.end(&mut pass);

    trace_stage!(DIFFUSE);
    let d = diagnostics.time_span(&mut pass, "solarik_lighting/diffuse_indirect_lighting");

    let indirect_group = group(&pipelines.indirect_layout);
    let entry_group = light_source.map(|(source, _)| {
        let input = BindGroupEntry {
            binding: 5,
            resource: source.world_cache.buffer.as_entire_binding(),
        };
        pass_group(
            &render_device,
            &pipeline_cache,
            &pipelines.indirect_layout,
            entries
                .iter()
                .chain(further_entries.iter())
                .map(|entry| if entry.binding == 5 { &input } else { entry }),
        )
    });
    pass.set_bind_group(
        1,
        entry_group.as_ref().unwrap_or(&indirect_group),
        &[
            view_uniform_offset.offset,
            previous_view_uniform_offset.offset,
        ],
    );
    dispatch_shading(
        &mut pass,
        light_source.map_or(gi_initial_and_temporal_pipeline, |(_, pipeline)| pipeline),
        [
            frame_index,
            indirect_flags | shading_flags,
            render_frame,
            stable_radius.to_bits(),
        ],
    );

    if entry_group.is_some() {
        pass.set_bind_group(
            1,
            &indirect_group,
            &[
                view_uniform_offset.offset,
                previous_view_uniform_offset.offset,
            ],
        );
    }
    dispatch_shading(
        &mut pass,
        gi_spatial_and_shade_pipeline,
        [
            frame_index,
            indirect_flags | shading_flags,
            render_frame,
            stable_radius.to_bits(),
        ],
    );

    d.end(&mut pass);

    // Write the opaque guides before specular shading replaces them at mirror pixels.
    // The indirect layout leaves room for all five guide outputs on eight-slot devices.
    #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
    if let (Some(bind_group_resolve_dlss_rr_textures), Some(resolve_dlss_rr_textures_pipeline)) = (
        &bind_group_resolve_dlss_rr_textures,
        resolve_dlss_rr_textures_pipeline,
    ) {
        pass.set_bind_group(2, bind_group_resolve_dlss_rr_textures, &[]);
        pass.set_pipeline(resolve_dlss_rr_textures_pipeline);
        pass.dispatch_workgroups(dx, dy, 1);
    }

    trace_stage!(SPECULAR);
    let specular_group = group(&pipelines.specular_layout);
    pass.set_bind_group(
        1,
        &specular_group,
        &[
            view_uniform_offset.offset,
            previous_view_uniform_offset.offset,
        ],
    );
    let d = diagnostics.time_span(&mut pass, "solarik_lighting/specular_indirect_lighting");
    dispatch_shading(
        &mut pass,
        specular_gi_pipeline,
        [
            frame_index,
            reflection_samples,
            shading_flags,
            u32::from(denoiser.is_some())
                | (u32::from(mirror_pass.is_some()) << 1)
                | (u32::from(
                    mirror_pass.is_some()
                        && relight_positions
                        && scene_bindings.history_gained_emissive_detail,
                ) << 2),
        ],
    );
    d.end(&mut pass);

    trace_stage!(RESOLVE);
    if let Some(([_, _, publish], _)) = sampling {
        let group = group(&pipelines.shading_copy.0);
        pass.set_pipeline(publish);
        pass.set_bind_group(1, &group, &[view_uniform_offset.offset]);
        pass.set_immediates(
            0,
            bytemuck::cast_slice(&[frame_index, shading_flags, render_frame, 0]),
        );
        pass.dispatch_workgroups(dx, dy, 1);
    }

    // Every subsurface pixel runs one walk. Its estimate waits in the
    // subsurface targets until the resolve pass after the opaque denoiser.
    let subsurface = subsurface.map(|passes| {
        let targets = s.subsurface.get_or_init(|| {
            super::subsurface_history::SubsurfaceTargets::new(&render_device, s.view_size)
        });
        let frame = targets.history.frame(frame_count.0);
        let textures = BindGroupEntries::with_indices((
            (41, &targets.samples),
            (42, frame.previous),
            (43, frame.current),
        ));
        let group = pass_group(
            &render_device,
            &pipeline_cache,
            &pipelines.subsurface.0,
            entries.iter().chain(textures.iter()),
        );
        let flags = shading_flags
            | if filtering.is_some() {
                super::subsurface_history::SUBSURFACE_FILTERED
            } else {
                0
            }
            | if frame.consecutive && !solarik_lighting.reset {
                super::subsurface_history::SUBSURFACE_HISTORY
            } else {
                0
            }
            | if unguarded_flags != 0 {
                super::subsurface_history::SUBSURFACE_LIGHTING_CHANGED
            } else {
                0
            }
            | confidence_flag;
        (passes, targets, frame, group, flags)
    });
    let subsurface_offsets = [
        view_uniform_offset.offset,
        previous_view_uniform_offset.offset,
    ];
    if let Some(([light, _], _, _, group, flags)) = &subsurface {
        let span = diagnostics.time_span(&mut pass, "solarik_lighting/subsurface");
        pass.set_pipeline(light);
        pass.set_bind_group(0, scene_bind_group, &[]);
        pass.set_bind_group(1, group, &subsurface_offsets);
        pass.set_immediates(
            0,
            bytemuck::cast_slice(&[frame_index, *flags, render_frame, 0]),
        );
        pass.dispatch_workgroups(dx, dy, 1);
        span.end(&mut pass);
    }

    // The lighting passes above stored each opaque pixel's light without the
    // surface's colour factors. The opaque denoiser filters that light.
    let filtered = denoiser.zip(next.as_deref());
    if let Some(((history, selected), current)) = filtered {
        let span = diagnostics.time_span(&mut pass, "solarik_lighting/denoise");
        pipelines.denoising.encode(
            &mut pass,
            selected,
            &render_device,
            &pipeline_cache,
            history,
            current,
            super::denoise::Inputs {
                light: &s.scratch.surface_light,
                gbuffer,
                depth: depth_buffer,
                motion: motion_vectors,
                hits,
                sampling_map: rate_map,
                sky_revisions: bevy_render::render_resource::BufferBinding {
                    buffer: &s.world_cache.buffer,
                    offset: SKY_REVISIONS_OFFSET,
                    size: bevy_render::render_resource::BufferSize::new(8),
                },
                confidence: &s.light_change.confidence,
                flags: shading_flags
                    | confidence_flag
                    // Parallel rays retain their native filter footprint.
                    | (if sampling.is_some() { rate } else { 1 } << 16)
                    | (u32::from(mirror_pass.is_some()) << 27),
                render_frame,
                view: view_uniforms_binding,
                previous: previous_view_uniforms_binding,
                offsets: [
                    view_uniform_offset.offset,
                    previous_view_uniform_offset.offset,
                ],
                frame: frame_count.0,
                reset: unguarded_flags != 0 && confidence_run.is_none(),
                mirror_motion: local_motion,
            },
        );
        span.end(&mut pass);
    }

    // This pass writes the camera target: each pixel's emission plus its
    // light times its own colour factors. It takes the filtered light where
    // the denoiser stored some, and the light of the lighting passes elsewhere.
    {
        let span = diagnostics.time_span(&mut pass, "solarik_lighting/compose");
        // Without the denoiser the shader reads neither texture.
        let unfiltered = &s.light_change.confidence;
        let (diffuse, specular, flag) =
            filtered.map_or((unfiltered, unfiltered, 0), |(_, frame)| {
                (
                    &frame.diffuse,
                    &frame.specular,
                    super::denoise::FILTERED_LIGHT,
                )
            });
        let light = BindGroupEntries::with_indices((
            (51, &s.scratch.surface_light),
            (52, diffuse),
            (53, specular),
        ));
        let group = pass_group(
            &render_device,
            &pipeline_cache,
            &pipelines.compose.0,
            entries.iter().chain(light.iter()),
        );
        pass.set_pipeline(compose_pipeline);
        pass.set_bind_group(0, scene_bind_group, &[]);
        pass.set_bind_group(1, &group, &[view_uniform_offset.offset]);
        pass.set_immediates(
            0,
            bytemuck::cast_slice(&[frame_index, shading_flags | flag, render_frame, 0]),
        );
        pass.dispatch_workgroups(dx, dy, 1);
        span.end(&mut pass);
    }

    // Analytic light joins the HDR target after the opaque denoiser, which
    // would otherwise widen its shadow edges.
    if let (Some([_, resolve]), Some(targets)) = (direct_light, direct_light_targets) {
        let span = diagnostics.time_span(&mut pass, "solarik_lighting/direct_light_resolve");
        let frame = targets.history.frame(frame_count.0);
        let textures = BindGroupEntries::with_indices((
            (48, &targets.samples),
            (49, frame.previous),
            (50, frame.current),
        ));
        let group = pass_group(
            &render_device,
            &pipeline_cache,
            &pipelines.direct_light.0,
            entries.iter().chain(textures.iter()),
        );
        let flags = shading_flags
            | if frame.consecutive && !solarik_lighting.reset {
                super::direct_light::DIRECT_LIGHT_HISTORY
            } else {
                0
            }
            | if unguarded_flags != 0 {
                super::direct_light::DIRECT_LIGHT_CHANGED
            } else {
                0
            }
            | confidence_flag;
        pass.set_pipeline(resolve);
        pass.set_bind_group(0, scene_bind_group, &[]);
        pass.set_bind_group(
            1,
            &group,
            &[
                view_uniform_offset.offset,
                previous_view_uniform_offset.offset,
            ],
        );
        pass.set_immediates(
            0,
            bytemuck::cast_slice(&[frame_index, flags, render_frame, 0]),
        );
        pass.dispatch_workgroups(dx, dy, 1);
        span.end(&mut pass);
        targets.history.finish(&frame);
    }

    // Subsurface light joins the HDR target after the opaque denoiser, which
    // would otherwise widen its scattering profile.
    if let Some(([_, resolve], targets, frame, group, flags)) = &subsurface {
        let span = diagnostics.time_span(&mut pass, "solarik_lighting/subsurface_resolve");
        pass.set_pipeline(resolve);
        pass.set_bind_group(0, scene_bind_group, &[]);
        pass.set_bind_group(1, group, &subsurface_offsets);
        pass.set_immediates(
            0,
            bytemuck::cast_slice(&[frame_index, *flags, render_frame, 0]),
        );
        pass.dispatch_workgroups(dx, dy, 1);
        span.end(&mut pass);
        if flags & super::subsurface_history::SUBSURFACE_FILTERED != 0 {
            targets.history.finish(frame);
        }
    }

    if let Some([clear, splat, collapse, resolve]) = caustic_receiver {
        use super::caustics::{PYRAMID_LEVELS, SPLAT_GROUPS, pyramid_level_size};
        let size = solarik_lighting_resources.view_size;
        let receivers = group(&pipelines.caustic_receiver.0);
        pass.set_bind_group(0, scene_bind_group, &[]);
        pass.set_bind_group(1, &receivers, &[view_uniform_offset.offset]);
        let immediates = |level: u32| {
            [
                frame_index,
                shading_flags,
                render_frame,
                (level as f32).to_bits(),
            ]
        };
        // Immediates are checked against the layout of the bound pipeline.
        pass.set_pipeline(clear);
        pass.set_immediates(0, bytemuck::cast_slice(&immediates(0)));
        pass.dispatch_workgroups(size.x.div_ceil(8), size.y.div_ceil(8), 1);
        pass.set_pipeline(splat);
        pass.dispatch_workgroups(SPLAT_GROUPS[0], SPLAT_GROUPS[1], 1);
        pass.set_pipeline(collapse);
        for level in (2..PYRAMID_LEVELS).rev() {
            let fine = pyramid_level_size(size, level - 1);
            pass.set_immediates(0, bytemuck::cast_slice(&immediates(level)));
            pass.dispatch_workgroups(fine.x.div_ceil(8), fine.y.div_ceil(8), 1);
        }
        pass.set_pipeline(resolve);
        pass.dispatch_workgroups(size.x.div_ceil(8), size.y.div_ceil(8), 1);
    }
    drop(pass);
    s.world_cache.sample(
        ctx.command_encoder(),
        if first_draw { 0 } else { render_frame },
    );
    if let (Some(history), Some(next)) = (camera_history.as_deref_mut(), next.as_deref_mut()) {
        core::mem::swap(&mut history.previous, next);
        history.last = Some(frame_count.0);
    }
    #[cfg(feature = "graphics_debug")]
    s.reflection_samples
        .store(reflection_samples, core::sync::atomic::Ordering::Relaxed);
    // Earlier returns (missing scene/pipelines and the primary compositor)
    // leave both scene events and explicit full resets pending for this view.
    s.history.rendered(scene_bindings.history_generation);
    if let Some(state) = report.as_deref_mut().and_then(|s| s.realtime_mut()) {
        *state = crate::SolarikViewState::Dispatched;
    }
    if s.seed.is_some() || cfg!(feature = "graphics_debug") {
        s.completed_frames
            .fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    }

    diagnostics.record_u32(
        ctx.command_encoder(),
        &s.world_cache_active_cells_count.slice(..),
        "solarik_lighting/world_cache_active_cells_count",
    );
    for (word, name) in [
        (96, "world_cache_selected_cells"),
        (97, "world_cache_unlit_cells"),
        (98, "world_cache_selected_unlit"),
        (99, "world_cache_selected_refresh"),
        (100, "world_cache_oldest_age"),
        (101, "world_cache_updated_cells"),
        (102, "world_cache_reset"),
        (103, "world_cache_local_reset"),
        (104, "world_cache_adaptive_allocator"),
        (105, "world_cache_starved_candidates"),
        (106, "world_cache_high_priority_candidates"),
    ] {
        diagnostics.record_u32(
            ctx.command_encoder(),
            &s.world_cache_b.slice(word * 4..(word + 1) * 4),
            format!("solarik_lighting/{name}"),
        );
    }
}

/// Initializes the Solarik lighting pipelines at render startup.
pub fn init_solari_lighting_pipelines(
    mut commands: Commands,
    adapter: Res<RenderAdapter>,
    device: Res<RenderDevice>,
    pipeline_cache: Res<PipelineCache>,
    scene_bindings: Res<RaytracingSceneBindings>,
    asset_server: Res<AssetServer>,
) {
    let raster_subpixel_bits = adapter
        .raster_subpixel_precision_bits()
        .unwrap_or(4)
        .min(24);
    tracing::info!(
        raster_subpixel_bits,
        "Solarik raster reconstruction precision"
    );
    let entries = DynamicBindGroupLayoutEntries::new_with_indices(
        ShaderStages::COMPUTE,
        (
            (
                0,
                texture_storage_2d(TextureFormat::Rgba16Float, StorageTextureAccess::ReadWrite),
            ),
            (1, storage_buffer_sized(false, None)),
            (2, texture_2d(TextureSampleType::Uint)),
            (
                3,
                texture_storage_2d(TextureFormat::Rgba32Uint, StorageTextureAccess::ReadWrite),
            ),
            (4, storage_buffer_sized(false, None)),
            (5, storage_buffer_sized(false, None)),
            (6, storage_buffer_sized(false, None)),
            (7, texture_2d(TextureSampleType::Uint)),
            (8, texture_depth_2d()),
            (9, texture_2d(TextureSampleType::Float { filterable: true })),
            (
                10,
                texture_storage_2d(TextureFormat::Rgba32Uint, StorageTextureAccess::ReadWrite),
            ),
            (12, uniform_buffer::<ViewUniform>(true)),
            (13, uniform_buffer::<PreviousViewData>(true)),
            (14, storage_buffer_sized(false, None)),
            (21, storage_buffer_sized(false, None)),
            (23, storage_buffer_sized(false, None)),
            (
                crate::scene::SkyTable::BINDING,
                crate::scene::SkyTable::layout_entry(),
            ),
            (25, texture_2d(TextureSampleType::Uint)),
            (
                26,
                texture_storage_2d(TextureFormat::Rgba32Uint, StorageTextureAccess::WriteOnly),
            ),
            (27, texture_2d(TextureSampleType::Uint)),
            (
                28,
                texture_storage_2d(TextureFormat::Rg32Uint, StorageTextureAccess::WriteOnly),
            ),
            (
                29,
                texture_storage_2d(TextureFormat::Rgba32Uint, StorageTextureAccess::WriteOnly),
            ),
            (30, texture_2d(TextureSampleType::Uint)),
            (31, texture_2d(TextureSampleType::Uint)),
            (
                32,
                texture_storage_2d(TextureFormat::Rgba32Uint, StorageTextureAccess::WriteOnly),
            ),
            (33, texture_2d(TextureSampleType::Uint)),
            (
                34,
                texture_2d(TextureSampleType::Float { filterable: false }),
            ),
            (
                35,
                texture_storage_2d(TextureFormat::Rgba16Float, StorageTextureAccess::WriteOnly),
            ),
            (
                36,
                texture_storage_2d(TextureFormat::Rg32Uint, StorageTextureAccess::WriteOnly),
            ),
            (37, texture_2d(TextureSampleType::Uint)),
            (38, storage_buffer_sized(false, None)),
            (
                39,
                texture_storage_2d(TextureFormat::Rgba32Uint, StorageTextureAccess::WriteOnly),
            ),
        ),
    )
    .extend_with_indices((
        (40, storage_buffer_read_only_sized(false, None)),
        (
            41,
            texture_storage_2d(TextureFormat::Rgba16Float, StorageTextureAccess::ReadWrite),
        ),
        (42, texture_2d(TextureSampleType::Uint)),
        (
            43,
            texture_storage_2d(TextureFormat::Rgba32Uint, StorageTextureAccess::WriteOnly),
        ),
        (44, storage_buffer_sized(false, None)),
        (
            45,
            texture_storage_2d(TextureFormat::R32Float, StorageTextureAccess::WriteOnly),
        ),
        (
            46,
            texture_2d(TextureSampleType::Float { filterable: false }),
        ),
        (47, storage_buffer_sized(false, None)),
        (
            48,
            texture_storage_2d(TextureFormat::Rgba32Uint, StorageTextureAccess::ReadWrite),
        ),
        (49, texture_2d(TextureSampleType::Uint)),
        (
            50,
            texture_storage_2d(TextureFormat::Rgba32Uint, StorageTextureAccess::WriteOnly),
        ),
        (
            51,
            texture_storage_2d(TextureFormat::Rgba32Uint, StorageTextureAccess::ReadWrite),
        ),
        (
            52,
            texture_2d(TextureSampleType::Float { filterable: false }),
        ),
        (
            53,
            texture_2d(TextureSampleType::Float { filterable: false }),
        ),
    ));
    let receiver_layout = pass_layout(
        "solarik_caustic_receivers",
        &entries[..],
        super::pass_bindings::CAUSTIC_RECEIVER_BINDINGS,
    );
    let subsurface_layout = pass_layout(
        "solarik_subsurface",
        &entries[..],
        super::pass_bindings::SUBSURFACE_BINDINGS,
    );
    let direct_light_layout = pass_layout(
        "solarik_direct_light",
        &entries[..],
        super::pass_bindings::DIRECT_LIGHT_BINDINGS,
    );
    let emitter_layout = BindGroupLayoutDescriptor::new(
        "solarik_caustic_emission",
        &BindGroupLayoutEntries::single(ShaderStages::COMPUTE, storage_buffer_sized(false, None)),
    );
    let proposal_layout = pass_layout("solarik_light_proposals", &entries[..], PROPOSAL_BINDINGS);
    let direct_layout = pass_layout("solarik_direct", &entries[..], DIRECT_BINDINGS);
    let light_change_layout =
        pass_layout("solarik_light_change", &entries[..], LIGHT_CHANGE_BINDINGS);
    let cache_layout = pass_layout("solarik_cache", &entries[..], CACHE_BINDINGS);
    let indirect_layout = pass_layout("solarik_indirect", &entries[..], INDIRECT_BINDINGS);
    let mirror_layout = pass_layout("solarik_mirror_visibility", &entries[..], MIRROR_BINDINGS);
    let specular_layout = pass_layout("solarik_specular", &entries[..], SPECULAR_BINDINGS);
    let primary_layout = pass_layout("solarik_primary", &entries[..], PRIMARY_BINDINGS);
    let sampling_layout = pass_layout(
        "solarik_shading_samples",
        &entries[..],
        SHADING_MAP_BINDINGS,
    );
    let copy_layout = pass_layout(
        "solarik_publish_samples",
        &entries[..],
        SHADING_COPY_BINDINGS,
    );
    let compose_layout = pass_layout("solarik_compose", &entries[..], COMPOSE_BINDINGS);
    let visibility_layout = pass_layout(
        "solarik_camera_visibility",
        &entries[..],
        VISIBILITY_BINDINGS,
    );

    let bind_group_layout_world_cache_active_cells_dispatch = BindGroupLayoutDescriptor::new(
        "solarik_lighting_bind_group_layout_world_cache_active_cells_dispatch",
        &BindGroupLayoutEntries::single(ShaderStages::COMPUTE, storage_buffer_sized(false, None)),
    );

    #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
    let bind_group_layout_resolve_dlss_rr_textures = BindGroupLayoutDescriptor::new(
        "solarik_lighting_bind_group_layout_resolve_dlss_rr_textures",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                texture_storage_2d(TextureFormat::Rgba8Unorm, StorageTextureAccess::WriteOnly),
                texture_storage_2d(TextureFormat::Rgba8Unorm, StorageTextureAccess::WriteOnly),
                texture_storage_2d(TextureFormat::Rgba16Float, StorageTextureAccess::WriteOnly),
                texture_storage_2d(TextureFormat::R32Float, StorageTextureAccess::WriteOnly),
                texture_storage_2d(TextureFormat::Rg16Float, StorageTextureAccess::WriteOnly),
            ),
        ),
    );

    #[cfg(feature = "graphics_debug")]
    let direct_capture = std::env::var("SOLARIK_PRIMARY_DIRECT_ONLY").as_deref() == Ok("1");
    #[cfg(feature = "graphics_debug")]
    let query_capture = (direct_capture
        || std::env::var("SOLARIK_PRIMARY_QUERY_ONLY").as_deref() == Ok("1"))
    .then(|| {
        super::query_capture::PrimaryQueryCapture::new(&device, &pipeline_cache, direct_capture)
    });
    let pipeline_descriptor = |view_layout: &BindGroupLayoutDescriptor,
                               label: &'static str,
                               entry_point: &'static str,
                               shader: Handle<Shader>,
                               extra_bind_group_layout: Option<&BindGroupLayoutDescriptor>,
                               extra_shader_defs: Vec<ShaderDefVal>| {
        let mut layout = vec![
            scene_bindings.bind_group_layout.clone(),
            view_layout.clone(),
        ];
        if let Some(extra_bind_group_layout) = extra_bind_group_layout {
            layout.push(extra_bind_group_layout.clone());
        }

        let mut shader_defs = vec![ShaderDefVal::UInt(
            "WORLD_CACHE_SIZE".into(),
            WORLD_CACHE_SIZE as u32,
        )];
        shader_defs.extend_from_slice(&extra_shader_defs);
        shader_defs.push(ShaderDefVal::UInt(
            "RASTER_SUBPIXEL_BITS".into(),
            raster_subpixel_bits,
        ));
        shader_defs.push("BINDLESS_SURFACE_DETAIL".into());
        if std::env::var("SOLARIK_ADAPTIVE_CACHE_BUDGET").is_ok_and(|v| v == "1") {
            shader_defs.push("ADAPTIVE_CACHE_BUDGET".into());
        }
        if std::env::var("SOLARIK_REGIONAL_HISTORY").is_ok_and(|v| v == "1") {
            shader_defs.push("REGIONAL_HISTORY".into());
        }
        if !shader_defs.contains(&"UNTEXTURED_TRIANGLES".into()) {
            shader_defs.push("RAY_MATERIAL_FOOTPRINTS".into());
        }
        #[cfg(feature = "graphics_debug")]
        if entry_point == "primary_foliage"
            && std::env::var("SOLARIK_PRIMARY_QUERY_ONLY").as_deref() == Ok("1")
        {
            tracing::warn!("Primary canopy query-only diagnostic enabled; radiance is invalid");
            shader_defs.push("PRIMARY_CANOPY_QUERY_ONLY".into());
            let capture = query_capture.as_ref().expect("query capture configured");
            if layout.len() == 2 {
                layout.push(capture.empty_layout.clone());
            }
            layout.push(capture.layout.clone());
        }

        #[cfg(feature = "graphics_debug")]
        if entry_point == "primary_foliage"
            && std::env::var("SOLARIK_PRIMARY_DIRECT_ONLY").as_deref() == Ok("1")
        {
            assert!(
                std::env::var("SOLARIK_PRIMARY_QUERY_ONLY").as_deref() != Ok("1"),
                "Direct-only and query-only diagnostics are exclusive"
            );
            tracing::warn!(
                "Primary canopy direct-only diagnostic enabled; indirect lighting is absent"
            );
            shader_defs.push("PRIMARY_CANOPY_DIRECT_ONLY".into());
            let capture = query_capture
                .as_ref()
                .expect("direct light capture configured");
            if layout.len() == 2 {
                layout.push(capture.empty_layout.clone());
            }
            layout.push(capture.layout.clone());
        }

        ComputePipelineDescriptor {
            label: Some(label.into()),
            layout,
            immediate_size: 16,
            shader,
            shader_defs,
            entry_point: Some(entry_point.into()),
            ..default()
        }
    };

    let create_pipeline = |view_layout, label, entry, shader, extra_layout, defs| {
        pipeline_cache.queue_compute_pipeline(pipeline_descriptor(
            view_layout,
            label,
            entry,
            shader,
            extra_layout,
            defs,
        ))
    };
    let deferred_pipeline = |view_layout, label, entry, shader, layout, defs| {
        DeferredPipeline::new(pipeline_descriptor(
            view_layout,
            label,
            entry,
            shader,
            layout,
            defs,
        ))
    };

    commands.insert_resource(super::caustics::Caustics::new(
        &device,
        &pipeline_cache,
        &emitter_layout,
        super::caustics::PASSES
            .iter()
            .map(|&(label, entry, _)| {
                super::view_pipelines::ScenePipelines::new(deferred_pipeline(
                    &emitter_layout,
                    label,
                    entry,
                    load_embedded_asset!(asset_server.as_ref(), "caustic_trace.wesl"),
                    None,
                    vec![],
                ))
            })
            .collect(),
    ));
    let diffuse_initial = |entry| {
        let mut defs = vec![
            "WORLD_CACHE_FIRST_BOUNCE_LIGHT_LEAK_PREVENTION".into(),
            "VIEW_LIGHT_PROPOSALS".into(),
            "FOLIAGE_TRANSMISSION".into(),
        ];
        if entry {
            defs.push("CAMERA_CACHE_SOURCE".into());
        }
        super::view_pipelines::ScenePipelines::new(deferred_pipeline(
            &indirect_layout,
            if entry {
                "solarik_camera_entry_diffuse"
            } else {
                "solarik_lighting_gi_initial_and_temporal_pipeline"
            },
            "initial_and_temporal",
            load_embedded_asset!(asset_server.as_ref(), "restir_gi.wesl"),
            None,
            defs,
        ))
    };
    commands.insert_resource(SolarikLightingPipelines {
        proposal_layout: proposal_layout.clone(),
        direct_layout: direct_layout.clone(),
        cache_layout: cache_layout.clone(),
        indirect_layout: indirect_layout.clone(),
        specular_layout: specular_layout.clone(),
        primary_layout: primary_layout.clone(),
        visibility_layout: visibility_layout.clone(),
        shading_map: (
            sampling_layout.clone(),
            deferred_pipeline(
                &sampling_layout,
                "solarik_opaque_sampling_map",
                "classify_samples",
                load_embedded_asset!(asset_server.as_ref(), "opaque_sampling.wesl"),
                None,
                vec![],
            ),
        ),
        shading_dispatch: deferred_pipeline(
            &sampling_layout,
            "solarik_finish_opaque_dispatch",
            "finish_dispatch",
            load_embedded_asset!(asset_server.as_ref(), "opaque_sampling.wesl"),
            None,
            vec![],
        ),
        shading_copy: (
            copy_layout.clone(),
            deferred_pipeline(
                &copy_layout,
                "solarik_publish_opaque_samples",
                "publish_samples",
                load_embedded_asset!(asset_server.as_ref(), "opaque_sampling.wesl"),
                None,
                vec![],
            ),
        ),
        compose: (
            compose_layout.clone(),
            deferred_pipeline(
                &compose_layout,
                "solarik_compose_surface_light",
                "compose",
                load_embedded_asset!(asset_server.as_ref(), "compose.wesl"),
                None,
                vec![],
            ),
        ),
        visibility: deferred_pipeline(
            &visibility_layout,
            "solarik_camera_visibility",
            "record_camera_hits",
            load_embedded_asset!(asset_server.as_ref(), "camera_visibility.wesl"),
            None,
            vec!["FULL_COVERAGE_TRIANGLES".into()],
        ),
        empty_visibility: super::camera_visibility::texture(&device, bevy_math::UVec2::ONE),
        empty_storage: device.create_buffer(&bevy_render::render_resource::BufferDescriptor {
            label: Some("solarik_empty_storage"),
            size: 16,
            usage: bevy_render::render_resource::BufferUsages::STORAGE,
            mapped_at_creation: false,
        }),
        mirrors: (
            mirror_layout.clone(),
            super::view_pipelines::ScenePipelines::new(deferred_pipeline(
                &mirror_layout,
                "solarik_mirror_visibility",
                "mirror_visibility",
                load_embedded_asset!(asset_server.as_ref(), "mirror_visibility.wesl"),
                None,
                vec![],
            )),
        ),
        bind_group_layout_world_cache_active_cells_dispatch:
            bind_group_layout_world_cache_active_cells_dispatch.clone(),
        #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
        bind_group_layout_resolve_dlss_rr_textures: bind_group_layout_resolve_dlss_rr_textures
            .clone(),
        decay_world_cache_pipeline: create_pipeline(
            &cache_layout,
            "solarik_lighting_decay_world_cache_pipeline",
            "decay_world_cache",
            load_embedded_asset!(asset_server.as_ref(), "world_cache_compact.wesl"),
            Some(&bind_group_layout_world_cache_active_cells_dispatch),
            vec!["WORLD_CACHE_NON_ATOMIC_LIFE_BUFFER".into()],
        ),
        compact_world_cache_single_block_pipeline: create_pipeline(
            &cache_layout,
            "solarik_lighting_compact_world_cache_single_block_pipeline",
            "compact_world_cache_single_block",
            load_embedded_asset!(asset_server.as_ref(), "world_cache_compact.wesl"),
            Some(&bind_group_layout_world_cache_active_cells_dispatch),
            vec!["WORLD_CACHE_NON_ATOMIC_LIFE_BUFFER".into()],
        ),
        compact_world_cache_blocks_pipeline: create_pipeline(
            &cache_layout,
            "solarik_lighting_compact_world_cache_blocks_pipeline",
            "compact_world_cache_blocks",
            load_embedded_asset!(asset_server.as_ref(), "world_cache_compact.wesl"),
            Some(&bind_group_layout_world_cache_active_cells_dispatch),
            vec!["WORLD_CACHE_NON_ATOMIC_LIFE_BUFFER".into()],
        ),
        compact_world_cache_write_active_cells_pipeline: create_pipeline(
            &cache_layout,
            "solarik_lighting_compact_world_cache_write_active_cells_pipeline",
            "compact_world_cache_write_active_cells",
            load_embedded_asset!(asset_server.as_ref(), "world_cache_compact.wesl"),
            Some(&bind_group_layout_world_cache_active_cells_dispatch),
            vec!["WORLD_CACHE_NON_ATOMIC_LIFE_BUFFER".into()],
        ),
        clear_world_cache_priority_pipeline: create_pipeline(
            &cache_layout,
            "solarik_lighting_clear_world_cache_priority_pipeline",
            "clear_world_cache_priority",
            load_embedded_asset!(asset_server.as_ref(), "world_cache_priority.wesl"),
            Some(&bind_group_layout_world_cache_active_cells_dispatch),
            vec!["WORLD_CACHE_PRIORITY_ATOMIC_BUFFER".into()],
        ),
        histogram_world_cache_priority_pipeline: create_pipeline(
            &cache_layout,
            "solarik_lighting_histogram_world_cache_priority_pipeline",
            "histogram_world_cache_priority",
            load_embedded_asset!(asset_server.as_ref(), "world_cache_priority.wesl"),
            Some(&bind_group_layout_world_cache_active_cells_dispatch),
            vec!["WORLD_CACHE_PRIORITY_ATOMIC_BUFFER".into()],
        ),
        budget_world_cache_priority_pipeline: create_pipeline(
            &cache_layout,
            "solarik_lighting_budget_world_cache_priority_pipeline",
            "budget_world_cache_priority",
            load_embedded_asset!(asset_server.as_ref(), "world_cache_priority.wesl"),
            Some(&bind_group_layout_world_cache_active_cells_dispatch),
            vec!["WORLD_CACHE_PRIORITY_ATOMIC_BUFFER".into()],
        ),
        select_world_cache_priority_pipeline: create_pipeline(
            &cache_layout,
            "solarik_lighting_select_world_cache_priority_pipeline",
            "select_world_cache_priority",
            load_embedded_asset!(asset_server.as_ref(), "world_cache_priority.wesl"),
            Some(&bind_group_layout_world_cache_active_cells_dispatch),
            vec!["WORLD_CACHE_PRIORITY_ATOMIC_BUFFER".into()],
        ),
        sample_di_for_world_cache_pipeline: super::view_pipelines::ScenePipelines::new(
            deferred_pipeline(
                &cache_layout,
                "solarik_lighting_sample_di_for_world_cache_pipeline",
                "sample_di",
                load_embedded_asset!(asset_server.as_ref(), "world_cache_update.wesl"),
                None,
                vec!["WORLD_CACHE_PRIORITY_ATOMIC_BUFFER".into()],
            ),
        ),
        sample_gi_for_world_cache_pipeline: super::view_pipelines::ScenePipelines::new(
            deferred_pipeline(
                &cache_layout,
                "solarik_lighting_sample_gi_for_world_cache_pipeline",
                "sample_gi",
                load_embedded_asset!(asset_server.as_ref(), "world_cache_update.wesl"),
                None,
                vec![
                    "WORLD_CACHE_PRIORITY_ATOMIC_BUFFER".into(),
                    "WORLD_CACHE_QUERY_ATOMIC_MAX_LIFETIME".into(),
                    "FOLIAGE_TRANSMISSION".into(),
                ],
            ),
        ),
        blend_new_world_cache_samples_pipeline: create_pipeline(
            &cache_layout,
            "solarik_lighting_blend_new_world_cache_samples_pipeline",
            "blend_new_samples",
            load_embedded_asset!(asset_server.as_ref(), "world_cache_update.wesl"),
            None,
            vec!["WORLD_CACHE_PRIORITY_ATOMIC_BUFFER".into()],
        ),
        presample_light_tiles_pipeline: create_pipeline(
            &proposal_layout,
            "solarik_lighting_presample_light_tiles_pipeline",
            "presample_light_tiles",
            load_embedded_asset!(asset_server.as_ref(), "presample_light_tiles.wesl"),
            None,
            vec![],
        ),
        di_initial_and_temporal_pipeline: super::view_pipelines::ScenePipelines::new(
            deferred_pipeline(
                &direct_layout,
                "solarik_lighting_di_initial_and_temporal_pipeline",
                "initial_and_temporal",
                load_embedded_asset!(asset_server.as_ref(), "restir_di.wesl"),
                None,
                vec![],
            ),
        ),
        di_spatial_and_shade_pipeline: super::view_pipelines::ScenePipelines::new(
            deferred_pipeline(
                &direct_layout,
                "solarik_lighting_di_spatial_and_shade_pipeline",
                "spatial_and_shade",
                load_embedded_asset!(asset_server.as_ref(), "restir_di.wesl"),
                None,
                vec![],
            ),
        ),
        light_gradients_pipeline: super::view_pipelines::ScenePipelines::new(deferred_pipeline(
            &direct_layout,
            "solarik_lighting_light_gradients_pipeline",
            "light_gradients",
            load_embedded_asset!(asset_server.as_ref(), "restir_di.wesl"),
            None,
            vec![],
        )),
        filter_light_gradients_pipeline: create_pipeline(
            &light_change_layout,
            "solarik_lighting_filter_light_gradients_pipeline",
            "filter_light_gradients",
            load_embedded_asset!(asset_server.as_ref(), "light_confidence.wesl"),
            None,
            vec![],
        ),
        light_confidence_pipeline: create_pipeline(
            &light_change_layout,
            "solarik_lighting_light_confidence_pipeline",
            "light_confidence",
            load_embedded_asset!(asset_server.as_ref(), "light_confidence.wesl"),
            None,
            vec![],
        ),
        light_change_total_pipeline: create_pipeline(
            &light_change_layout,
            "solarik_lighting_light_change_total_pipeline",
            "light_change_total",
            load_embedded_asset!(asset_server.as_ref(), "light_confidence.wesl"),
            None,
            vec![],
        ),
        light_change_layout,
        gi_initial_and_temporal_pipeline: diffuse_initial(false),
        gi_camera_entry_pipeline: diffuse_initial(true),
        gi_spatial_and_shade_pipeline: super::view_pipelines::ScenePipelines::new(
            deferred_pipeline(
                &indirect_layout,
                "solarik_lighting_gi_spatial_and_shade_pipeline",
                "spatial_and_shade",
                load_embedded_asset!(asset_server.as_ref(), "restir_gi.wesl"),
                None,
                vec![],
            ),
        ),
        caustic_receiver: (
            receiver_layout.clone(),
            super::caustics::RECEIVER_PASSES.map(|(label, entry)| {
                deferred_pipeline(
                    &receiver_layout,
                    label,
                    entry,
                    load_embedded_asset!(asset_server.as_ref(), "caustic_resolve.wesl"),
                    None,
                    vec![],
                )
            }),
        ),
        subsurface: (
            subsurface_layout.clone(),
            [
                ("solarik_subsurface_light", "subsurface_light"),
                ("solarik_subsurface_resolve", "subsurface_resolve"),
            ]
            .map(|(label, entry)| {
                deferred_pipeline(
                    &subsurface_layout,
                    label,
                    entry,
                    load_embedded_asset!(asset_server.as_ref(), "subsurface_light.wesl"),
                    None,
                    vec![],
                )
            }),
        ),
        direct_light: (
            direct_light_layout.clone(),
            deferred_pipeline(
                &direct_light_layout,
                "solarik_direct_light_resolve",
                "resolve_direct_light",
                load_embedded_asset!(asset_server.as_ref(), "direct_light.wesl"),
                None,
                vec![],
            ),
        ),
        direct_light_samples: super::view_pipelines::ScenePipelines::new(deferred_pipeline(
            &direct_layout,
            "solarik_direct_light_samples",
            "sample_direct_light",
            load_embedded_asset!(asset_server.as_ref(), "restir_di.wesl"),
            None,
            vec![],
        )),
        empty_direct_light: super::direct_light::sample_texture(&device, bevy_math::UVec2::ONE),
        denoising: super::denoise::Pipelines::new(&asset_server),
        optics: super::optical_reconstruction::Pipelines::new(|entry, scratch| {
            pipeline_descriptor(
                &primary_layout,
                entry,
                entry,
                load_embedded_asset!(asset_server.as_ref(), "optical_reconstruction.wesl"),
                Some(scratch),
                vec![
                    "FOCUSED_SURFACES".into(),
                    "FOCUSED_SCREEN".into(),
                    "FOLIAGE_TRANSMISSION".into(),
                    "DEFER_OPTICAL_LIGHTING".into(),
                ],
            )
        }),
        view_pipelines: ViewPipelineVariants {
            standard: ViewPipelineSet {
                foliage: deferred_pipeline(
                    &primary_layout,
                    "solarik_primary_foliage",
                    "primary_foliage",
                    load_embedded_asset!(asset_server.as_ref(), "primary_foliage.wesl"),
                    None,
                    vec![
                        "FOCUSED_SURFACES".into(),
                        "FOCUSED_SCREEN".into(),
                        "FOLIAGE_TRANSMISSION".into(),
                    ],
                ),
                glass: super::view_pipelines::ScenePipelines::new(deferred_pipeline(
                    &primary_layout,
                    "solarik_primary_glass",
                    "primary_glass",
                    load_embedded_asset!(asset_server.as_ref(), "primary_glass.wesl"),
                    None,
                    vec![
                        "FOCUSED_SURFACES".into(),
                        "FOCUSED_SCREEN".into(),
                        "FOLIAGE_TRANSMISSION".into(),
                    ],
                )),
                specular: super::view_pipelines::ScenePipelines::new(deferred_pipeline(
                    &specular_layout,
                    "solarik_lighting_specular_gi_pipeline",
                    "specular_gi",
                    load_embedded_asset!(asset_server.as_ref(), "specular_gi.wesl"),
                    None,
                    vec![
                        "FOCUSED_SURFACES".into(),
                        "FOLIAGE_TRANSMISSION".into(),
                        "NATIVE_MIRROR_SAMPLING".into(),
                        "VIEW_LIGHT_PROPOSALS".into(),
                    ],
                )),
                guides: None,
            },
            #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
            ray_reconstruction: ViewPipelineSet {
                foliage: deferred_pipeline(
                    &primary_layout,
                    "solarik_primary_foliage_rr",
                    "primary_foliage",
                    load_embedded_asset!(asset_server.as_ref(), "primary_foliage.wesl"),
                    Some(&bind_group_layout_resolve_dlss_rr_textures),
                    vec![
                        "FOCUSED_SURFACES".into(),
                        "FOCUSED_SCREEN".into(),
                        "FOLIAGE_TRANSMISSION".into(),
                        "DLSS_RR_GUIDE_BUFFERS".into(),
                    ],
                ),
                glass: super::view_pipelines::ScenePipelines::new(deferred_pipeline(
                    &primary_layout,
                    "solarik_primary_glass_rr",
                    "primary_glass",
                    load_embedded_asset!(asset_server.as_ref(), "primary_glass.wesl"),
                    Some(&bind_group_layout_resolve_dlss_rr_textures),
                    vec![
                        "FOCUSED_SURFACES".into(),
                        "FOCUSED_SCREEN".into(),
                        "FOLIAGE_TRANSMISSION".into(),
                        "DLSS_RR_GUIDE_BUFFERS".into(),
                    ],
                )),
                specular: super::view_pipelines::ScenePipelines::new(deferred_pipeline(
                    &specular_layout,
                    "solarik_lighting_specular_gi_with_psr_pipeline",
                    "specular_gi",
                    load_embedded_asset!(asset_server.as_ref(), "specular_gi.wesl"),
                    Some(&bind_group_layout_resolve_dlss_rr_textures),
                    vec![
                        "FOCUSED_SURFACES".into(),
                        "FOLIAGE_TRANSMISSION".into(),
                        "DLSS_RR_GUIDE_BUFFERS".into(),
                    ],
                )),
                guides: Some(deferred_pipeline(
                    &indirect_layout,
                    "solarik_lighting_resolve_dlss_rr_textures_pipeline",
                    "resolve_dlss_rr_textures",
                    load_embedded_asset!(asset_server.as_ref(), "resolve_dlss_rr_textures.wesl"),
                    Some(&bind_group_layout_resolve_dlss_rr_textures),
                    vec!["DLSS_RR_GUIDE_BUFFERS".into()],
                )),
            },
        },
    });
    #[cfg(feature = "graphics_debug")]
    if let Some(capture) = query_capture {
        commands.insert_resource(capture);
    }
}
