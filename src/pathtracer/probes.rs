//! Probes: the reference path tracer starts each film texel's paths at a point
//! that the caller gives, in place of the camera. A test or a diagnostic uses
//! them to measure the light at any point of a scene with the estimator that
//! renders the reference images.
use alloc::sync::Arc;
use bevy_ecs::component::Component;
use bevy_math::Vec3;
use bevy_render::{
    RenderApp,
    extract_component::ExtractComponent,
    render_resource::{
        BindGroupLayoutDescriptor, Buffer, BufferInitDescriptor, BufferUsages,
        CachedComputePipelineId, ComputePipelineDescriptor, PipelineCache,
    },
    renderer::RenderDevice,
};
use std::sync::OnceLock;

/// One measurement that the path tracer makes in place of a camera pixel.
/// The layout matches `Probe` in `pathtracer.wesl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Probe {
    position: [f32; 3],
    kind: u32,
    direction: [f32; 3],
    unused: f32,
}

impl Probe {
    /// Each channel of a hit position when the ray meets no surface.
    pub const MISS: f32 = 1.0e30;

    fn new(kind: u32, position: Vec3, direction: Vec3) -> Self {
        Self {
            position: position.to_array(),
            kind,
            direction: direction.to_array(),
            unused: 0.0,
        }
    }

    /// Irradiance at `position` on a surface with unit normal `normal`: the
    /// light that arrives from the hemisphere around the normal, each
    /// direction weighted by the cosine of its angle to the normal. The film
    /// texel holds the mean over the traced paths. The paths start 1 mm in
    /// front of the surface, as the paths that leave a real surface do.
    #[must_use]
    pub fn irradiance(position: Vec3, normal: Vec3) -> Self {
        Self::new(0, position, normal)
    }

    /// Four probes of the first surface on the ray from `origin` along unit
    /// `direction`. The ray passes through glass, as the indirect rays of the
    /// realtime renderer do. In order:
    ///
    /// 1. the position of the hit, or `MISS` in each channel without a surface;
    /// 2. the surface's geometric normal as a ray hit reports it (toward the
    ///    ray's origin on a double-sided material, the front face's normal
    ///    otherwise), or zero without a surface;
    /// 3. the surface's base colour, or zero without a surface;
    /// 4. the result of [`Probe::surface`].
    #[must_use]
    pub fn hit(origin: Vec3, direction: Vec3) -> [Self; 4] {
        [1, 2, 3, 4].map(|kind| Self::new(kind, origin, direction))
    }

    /// One probe of the first surface on the ray from `origin` along unit
    /// `direction`, traced as [`Probe::hit`] traces it. Its three channels:
    ///
    /// 1. a sum of flags: [`Probe::EMITS`] when the surface's material emits,
    ///    [`Probe::SINGLE_SIDED_BACK`] when the ray meets the back of a
    ///    triangle with a single-sided material, and
    ///    [`Probe::DOUBLE_SIDED_BACK`] when it meets the back of a triangle
    ///    with a double-sided material;
    /// 2. the share of light that the surface transmits diffusely;
    /// 3. the distance along the ray, or -1 without a surface.
    #[must_use]
    pub fn surface(origin: Vec3, direction: Vec3) -> Self {
        Self::new(4, origin, direction)
    }

    /// Flag of [`Probe::surface`]: the surface's material emits light.
    pub const EMITS: u32 = 1;
    /// Flag of [`Probe::surface`]: the ray meets the back of a triangle whose
    /// material is single-sided. Its reported normal points away from the ray's
    /// origin.
    pub const SINGLE_SIDED_BACK: u32 = 2;
    /// Flag of [`Probe::surface`]: the ray meets the back of a triangle whose
    /// material is double-sided. Its reported normal points toward the ray's
    /// origin.
    pub const DOUBLE_SIDED_BACK: u32 = 4;
}

/// Put this next to [`super::Pathtracer`] on a camera: film texel `i` (column
/// `i % width`, row `i / width`) then holds the result of probe `i`, and the
/// texels after the last probe hold 0. Replacing the list restarts the film.
/// An empty list leaves the camera's own image on the film.
#[derive(Component, Clone, ExtractComponent)]
#[extract_app(RenderApp)]
pub struct PathtracerProbes(pub Arc<[Probe]>);

/// The GPU copy of one probe list.
pub(super) struct ProbeList {
    source: Arc<[Probe]>,
    pub(super) buffer: Buffer,
}

impl ProbeList {
    pub(super) fn new(device: &RenderDevice, probes: &PathtracerProbes) -> Self {
        Self {
            source: probes.0.clone(),
            buffer: device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("pathtracer probes"),
                contents: bytemuck::cast_slice(&probes.0),
                usage: BufferUsages::STORAGE,
            }),
        }
    }

    /// Whether this is the GPU copy of `probes`.
    pub(super) fn holds(&self, probes: &PathtracerProbes) -> bool {
        Arc::ptr_eq(&self.source, &probes.0)
    }

    pub(super) fn source(&self) -> Arc<[Probe]> {
        self.source.clone()
    }
}

/// The path tracer pipeline that reads a probe list. It is compiled when the
/// first camera with probes renders, so a program that uses no probes does not
/// pay for it.
pub(super) struct ProbePipeline {
    pub(super) layout: BindGroupLayoutDescriptor,
    descriptor: ComputePipelineDescriptor,
    id: OnceLock<CachedComputePipelineId>,
}

impl ProbePipeline {
    /// `camera` describes the camera pipeline, whose second bind group holds
    /// the film. `layout` is that group with the probe list added.
    pub(super) fn new(
        camera: &ComputePipelineDescriptor,
        layout: BindGroupLayoutDescriptor,
    ) -> Self {
        let mut descriptor = camera.clone();
        descriptor.label = Some("pathtracer_probe_pipeline".into());
        descriptor.layout[1] = layout.clone();
        descriptor.shader_defs.push("PATH_PROBES".into());
        Self {
            layout,
            descriptor,
            id: OnceLock::new(),
        }
    }

    pub(super) fn id(&self, cache: &PipelineCache) -> CachedComputePipelineId {
        *self
            .id
            .get_or_init(|| cache.queue_compute_pipeline(self.descriptor.clone()))
    }
}
