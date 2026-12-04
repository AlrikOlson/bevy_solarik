//! Stream rigid architectural surfaces using one coarse parent and one detailed page per region.
//! Clone a page to instance it. All instances and cameras share its uploaded geometry.
use super::{MeshPreparationError, prepare_raytracing_mesh};
use alloc::sync::Arc;
use bevy_app::{App, Plugin, PostUpdate};
use bevy_asset::RenderAssetUsages;
use bevy_camera::{
    primitives::{Aabb, MeshAabb},
    visibility::{Visibility, VisibilitySystems},
};
use bevy_ecs::{component::Component, resource::Resource, schedule::IntoScheduleConfigs};
use bevy_mesh::Mesh;
#[cfg(feature = "meshlet")]
use bevy_pbr::experimental::meshlet::MeshletMesh;
use bevy_render::{
    Render, RenderApp, RenderSystems, extract_resource::ExtractResourcePlugin, mesh::RenderMesh,
    render_asset::RenderAsset,
};
use bevy_transform::components::Transform;
use thiserror::Error;

mod residency;

/// Immutable CPU source for a drawable page. Raster and rays use the same triangle surface.
/// The source survives eviction so that a camera can return to it without rebuilding the mesh.
#[derive(Clone)]
pub struct GeometryPage(Arc<Source>);

#[derive(Clone)]
struct Source {
    mesh: Mesh,
    bounds: Aabb,
    bytes: usize,
    #[cfg(feature = "meshlet")]
    packed: Option<MeshletMesh>,
}

impl GeometryPage {
    /// Prepare a rigid triangle mesh before inserting any of its data into GPU asset storage.
    pub fn new(mut mesh: Mesh) -> Result<Self, MeshPreparationError> {
        prepare_raytracing_mesh(&mut mesh)?;
        if mesh.has_morph_targets() || mesh.contains_attribute(Mesh::ATTRIBUTE_JOINT_INDEX) {
            return Err(MeshPreparationError::Deformed);
        }
        let bounds = mesh
            .get_aabb()
            .ok_or(MeshPreparationError::InvalidAttribute(
                Mesh::ATTRIBUTE_POSITION.name,
            ))?;
        let bytes = RenderMesh::byte_len(&mesh).ok_or(MeshPreparationError::Extracted)?;
        mesh.asset_usage = RenderAssetUsages::RENDER_WORLD;
        Ok(Self(Arc::new(Source {
            mesh,
            bounds,
            bytes,
            #[cfg(feature = "meshlet")]
            packed: None,
        })))
    }

    /// Attach the offline meshlet BVH compiled from this very surface. Its internal LOD,
    /// occlusion and indirect draws stay under Bevy's meshlet renderer.
    #[cfg(feature = "meshlet")]
    #[must_use]
    pub fn with_meshlets(mut self, packed: MeshletMesh) -> Self {
        Arc::make_mut(&mut self.0).packed = Some(packed);
        self
    }

    fn key(&self) -> usize {
        Arc::as_ptr(&self.0).addr()
    }

    fn bytes(&self, _meshlets: bool) -> usize {
        #[cfg(feature = "meshlet")]
        if _meshlets && let Some(packed) = &self.0.packed {
            return self.0.bytes + packed.storage_bytes();
        }
        self.0.bytes
    }
}

/// Geometry page pairs must agree on the raster pipeline's vertex layout and page representation.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum PagePairError {
    /// Supply a finite nonnegative upper bound on local-space surface displacement.
    #[error("a page's maximum deviation must be finite and nonnegative")]
    Deviation,
    /// Both levels need the same vertex attributes and raster representation.
    #[error("parent and detail pages need matching vertex layouts and raster representations")]
    Layout,
}

/// Owns an entity's raster mesh, ray mesh and bounds. Its material and transform still belong to the game.
/// Keep the same parent when replacing detail. An existing drawable stays visible until its successor is ready.
#[derive(Component, Clone)]
#[require(Transform, Visibility)]
pub struct PagedMesh3d {
    root: GeometryPage,
    detail: GeometryPage,
    bounds: Aabb,
    deviation: f32,
}

impl PagedMesh3d {
    /// `deviation` bounds the parent-to-detail surface displacement in local metres.
    pub fn new(
        root: GeometryPage,
        detail: GeometryPage,
        deviation: f32,
    ) -> Result<Self, PagePairError> {
        if !deviation.is_finite() || deviation < 0.0 {
            return Err(PagePairError::Deviation);
        }
        let layout = |source: &Source| source.mesh.contains_attribute(Mesh::ATTRIBUTE_COLOR);
        if layout(&root.0) != layout(&detail.0) {
            return Err(PagePairError::Layout);
        }
        #[cfg(feature = "meshlet")]
        if root.0.packed.is_some() != detail.0.packed.is_some() {
            return Err(PagePairError::Layout);
        }
        let bounds = Aabb::from_min_max(
            root.0.bounds.min().min(detail.0.bounds.min()).into(),
            root.0.bounds.max().max(detail.0.bounds.max()).into(),
        );
        Ok(Self {
            root,
            detail,
            bounds,
            deviation,
        })
    }
}

/// Limits for source vertex/index payloads and packed meshlet geometry, shared across cameras.
/// Roots and pages waiting for GPU completion consume the pool. Driver heaps and BLAS have separate costs.
#[derive(Resource, Clone, Copy, Debug)]
pub struct GeometryPageBudget {
    /// Bytes available for all active, uploading and retiring pages.
    pub resident_bytes: usize,
    /// Maximum new page payload to admit per rendered frame. Individual pages must fit.
    pub upload_bytes_per_frame: usize,
    /// Refine a visible parent above this projected deviation in physical pixels.
    pub pixel_error: f32,
}

impl Default for GeometryPageBudget {
    fn default() -> Self {
        Self {
            resident_bytes: 8 << 20,
            upload_bytes_per_frame: 512 << 10,
            pixel_error: 1.0,
        }
    }
}

/// Actual page admissions and selected draws for the latest game update.
#[derive(Resource, Default, Clone, Copy, Debug)]
pub struct GeometryPageUsage {
    /// Total charged bytes, including pages awaiting a queue completion.
    pub resident_bytes: usize,
    /// Bytes still charged after removing their last draw or cancelling an upload.
    pub retiring_bytes: usize,
    /// Newly staged bytes in this update.
    pub admitted_bytes: usize,
    /// Distinct rooted payload bytes requested by the scene, including shared roots once.
    pub root_bytes: usize,
    /// Instances currently drawing a GPU-ready detailed page.
    pub detailed_instances: usize,
    /// Instances currently drawing their GPU-ready coarse parent.
    pub coarse_instances: usize,
    /// Instances waiting for their first drawable.
    pub waiting_instances: usize,
    /// Largest projected demand among directly or indirectly visible candidates drawing their parent.
    pub max_coarse_error_pixels: f32,
}

pub(super) struct GeometryPagingPlugin;
impl Plugin for GeometryPagingPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<GeometryPageBudget>()
            .init_resource::<GeometryPageUsage>()
            .init_resource::<residency::Fence>()
            .add_systems(
                PostUpdate,
                residency::update
                    .after(VisibilitySystems::VisibilityPropagate)
                    .after(VisibilitySystems::UpdateFrusta)
                    .before(VisibilitySystems::CheckVisibility),
            );
    }
    fn finish(&self, app: &mut App) {
        if app.get_sub_app(RenderApp).is_none() {
            return;
        }
        let ray = crate::device::resolve(app).scene.is_available();
        app.add_plugins(ExtractResourcePlugin::<residency::Fence>::default());
        let render = app.sub_app_mut(RenderApp);
        render.add_systems(
            Render,
            residency::complete_after_submission.in_set(RenderSystems::Cleanup),
        );
        if !ray {
            render.add_systems(
                Render,
                residency::publish_raster_readiness.in_set(RenderSystems::PrepareResources),
            );
        }
    }
}
