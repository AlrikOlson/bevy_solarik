//! A view requests its own lighting variants; unused variants never enter the queue.
use crate::scene::{RayScenePipelineKey, RaySceneVariant};
use bevy_render::render_resource::{
    CachedComputePipelineId, ComputePipelineDescriptor, PipelineCache,
};
use std::sync::OnceLock;

#[derive(Clone, Copy, Default)]
pub(super) enum ViewLightingMode {
    #[default]
    Standard,
    #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
    RayReconstruction,
}

#[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
impl ViewLightingMode {
    pub fn from_view(
        textures: Option<&bevy_anti_alias::dlss::ViewDlssRayReconstructionTextures>,
    ) -> Self {
        if textures.is_some() {
            Self::RayReconstruction
        } else {
            Self::Standard
        }
    }
}

pub(super) struct DeferredPipeline {
    descriptor: ComputePipelineDescriptor,
    id: OnceLock<CachedComputePipelineId>,
    clear_id: OnceLock<CachedComputePipelineId>,
}

impl DeferredPipeline {
    pub fn new(descriptor: ComputePipelineDescriptor) -> Self {
        Self {
            descriptor,
            id: OnceLock::new(),
            clear_id: OnceLock::new(),
        }
    }

    pub fn id(&self, cache: &PipelineCache) -> CachedComputePipelineId {
        self.queue_with(|descriptor| cache.queue_compute_pipeline(descriptor))
    }

    fn queue_with(
        &self,
        queue: impl FnOnce(ComputePipelineDescriptor) -> CachedComputePipelineId,
    ) -> CachedComputePipelineId {
        // Keep the registered ID across shader reloads. Bevy owns its readiness.
        *self.id.get_or_init(|| queue(self.descriptor.clone()))
    }
}

// A scene with no local media can compile the finite-volume integrator out of its
// expensive lighting passes. Keep each ID on demand across geometry and medium edits.
pub(super) struct SelectedPipeline<'a> {
    base: &'a DeferredPipeline,
    has_fog: bool,
}

impl SelectedPipeline<'_> {
    pub fn id(&self, cache: &PipelineCache) -> CachedComputePipelineId {
        self.queue_with(|descriptor| cache.queue_compute_pipeline(descriptor))
    }

    fn queue_with(
        &self,
        queue: impl FnOnce(ComputePipelineDescriptor) -> CachedComputePipelineId,
    ) -> CachedComputePipelineId {
        if self.has_fog {
            return self.base.queue_with(queue);
        }
        *self.base.clear_id.get_or_init(|| {
            let mut descriptor = self.base.descriptor.clone();
            descriptor.shader_defs.push("NO_FOG_VOLUMES".into());
            queue(descriptor)
        })
    }
}

// A full-coverage triangle scene needs only hardware closest hits. Keep the
// larger variant available for thin panes, cutouts and filtered geometry.
pub(super) struct ScenePipelines {
    general: DeferredPipeline,
    masked: DeferredPipeline,
    triangles: DeferredPipeline,
    untextured: DeferredPipeline,
    opaque: [DeferredPipeline; 3],
}

impl ScenePipelines {
    pub fn new(general: DeferredPipeline) -> Self {
        let mut descriptor = general.descriptor.clone();
        descriptor.shader_defs.push("TRIANGLES_ONLY".into());
        let masked = DeferredPipeline::new(descriptor.clone());
        descriptor
            .shader_defs
            .push("FULL_COVERAGE_TRIANGLES".into());
        let triangles = DeferredPipeline::new(descriptor.clone());
        descriptor
            .shader_defs
            .retain(|def| def != &"RAY_MATERIAL_FOOTPRINTS".into());
        descriptor.shader_defs.push("UNTEXTURED_TRIANGLES".into());
        let untextured = DeferredPipeline::new(descriptor);
        let opaque = [&masked, &triangles, &untextured].map(|base| {
            let mut descriptor = base.descriptor.clone();
            descriptor.shader_defs.push("OPAQUE_TRANSPORT".into());
            DeferredPipeline::new(descriptor)
        });
        Self {
            general,
            masked,
            triangles,
            untextured,
            opaque,
        }
    }

    pub fn select(&self, key: RayScenePipelineKey) -> SelectedPipeline<'_> {
        let base = match key.geometry {
            RaySceneVariant::OpaqueMasked => &self.opaque[0],
            RaySceneVariant::OpaqueFullCoverage => &self.opaque[1],
            RaySceneVariant::OpaqueUntextured => &self.opaque[2],
            RaySceneVariant::General => &self.general,
            RaySceneVariant::MaskedTriangles => &self.masked,
            RaySceneVariant::FullCoverage => &self.triangles,
            RaySceneVariant::UntexturedTriangles => &self.untextured,
        };
        SelectedPipeline {
            base,
            has_fog: key.has_fog,
        }
    }
}

pub(super) struct ViewPipelineSet {
    pub foliage: DeferredPipeline,
    pub glass: ScenePipelines,
    pub specular: ScenePipelines,
    pub guides: Option<DeferredPipeline>,
}

impl ViewPipelineSet {
    pub fn base_ids(
        &self,
        cache: &PipelineCache,
        variant: RayScenePipelineKey,
    ) -> (CachedComputePipelineId, Option<CachedComputePipelineId>) {
        (
            self.specular.select(variant).id(cache),
            self.guides.as_ref().map(|pipeline| pipeline.id(cache)),
        )
    }

    pub fn glass_ready(&self, cache: &PipelineCache, variant: RayScenePipelineKey) -> bool {
        self.glass_ready_with(
            variant,
            |descriptor| cache.queue_compute_pipeline(descriptor),
            |id| cache.get_compute_pipeline(id).is_some(),
        )
    }

    fn glass_ready_with(
        &self,
        variant: RayScenePipelineKey,
        mut queue: impl FnMut(ComputePipelineDescriptor) -> CachedComputePipelineId,
        mut ready: impl FnMut(CachedComputePipelineId) -> bool,
    ) -> bool {
        let ids = [
            Some(self.specular.select(variant).queue_with(&mut queue)),
            Some(self.glass.select(variant).queue_with(&mut queue)),
            self.guides
                .as_ref()
                .map(|pipeline| pipeline.queue_with(&mut queue)),
        ];
        ids.into_iter().flatten().all(&mut ready)
    }
}

pub(super) struct ViewPipelineVariants {
    pub standard: ViewPipelineSet,
    #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
    pub ray_reconstruction: ViewPipelineSet,
}

impl ViewPipelineVariants {
    pub fn for_view(&self, mode: ViewLightingMode) -> &ViewPipelineSet {
        match mode {
            ViewLightingMode::Standard => &self.standard,
            #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
            ViewLightingMode::RayReconstruction => &self.ray_reconstruction,
        }
    }
}

#[cfg(test)]
#[path = "view_pipelines.tests.rs"]
mod tests;
