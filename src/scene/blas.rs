#[cfg(target_vendor = "apple")]
mod metal_pose;
use super::light_sampling::{triangle_edges, world_areas};
use alloc::{collections::VecDeque, sync::Arc};
use bevy_asset::AssetId;
use bevy_ecs::{
    resource::Resource,
    system::{Res, ResMut},
};
use bevy_math::{Mat4, Vec3};
use bevy_mesh::{Indices, Mesh};
use bevy_platform::collections::{HashMap, HashSet};
use bevy_render::{
    mesh::{
        RenderMesh,
        allocator::{MeshAllocator, MeshBufferSlice},
    },
    render_asset::ExtractedAssets,
    render_resource::*,
    renderer::{RenderDevice, RenderQueue},
};

/// After compacting this many vertices worth of meshes per frame, no further BLAS will be compacted.
/// Lower this number to distribute the work across more frames.
const MAX_COMPACTION_VERTICES_PER_FRAME: u32 = 400_000;

#[derive(Resource, Default)]
pub struct BlasManager {
    pub(crate) generation: u64,
    revisions: HashMap<AssetId<Mesh>, u64>,
    vertex_words: HashMap<AssetId<Mesh>, u32>,
    pub(super) partial_vertex_alpha: HashSet<AssetId<Mesh>>,
    pub(super) bounds: HashMap<AssetId<Mesh>, super::history::Bounds>,
    blas: HashMap<AssetId<Mesh>, Blas>,
    triangle_edges: HashMap<AssetId<Mesh>, Arc<[[Vec3; 2]]>>,
    #[cfg(target_vendor = "apple")]
    metal_poses: HashMap<AssetId<Mesh>, metal_pose::MetalPose>,
    // Each posed mesh owns immutable indices and one persistent BLAS allocation.
    poses: HashMap<AssetId<Mesh>, (BlasTriangleGeometrySizeDescriptor, u64, u64)>,
    // A mesh can be replaced while an older allocation is still queued.
    compaction_queue: VecDeque<(AssetId<Mesh>, u64, u32, bool)>,
    opacity: OpacityBook,
    /// Meshes whose BLAS was dropped because its opacity no longer matched
    /// the materials on it; rebuilt by `prepare_raytracing_blas` next frame.
    rebuild_queue: Vec<AssetId<Mesh>>,
    /// Meshes whose BLAS handle, revision, vertex layout, bounds, vertex
    /// alpha or triangle areas changed since the scene last took this set.
    changed: HashSet<AssetId<Mesh>>,
}

impl BlasManager {
    pub(super) fn revision(&self, mesh: &AssetId<Mesh>) -> u64 {
        self.revisions.get(mesh).copied().unwrap_or(0)
    }
    pub(super) fn vertex_words(&self, mesh: &AssetId<Mesh>) -> Option<u32> {
        self.vertex_words.get(mesh).copied()
    }

    pub(super) fn mesh_world_areas(&self, mesh: &AssetId<Mesh>, transform: Mat4) -> (f64, f32) {
        self.triangle_edges
            .get(mesh)
            .map_or((0.0, 0.0), |edges| world_areas(edges, transform))
    }

    pub fn get(&self, mesh: &AssetId<Mesh>) -> Option<&Blas> {
        self.blas.get(mesh)
    }

    /// The meshes changed since the last call, for the scene to republish
    /// their instances.
    pub(super) fn take_changed(&mut self) -> HashSet<AssetId<Mesh>> {
        core::mem::take(&mut self.changed)
    }

    /// Add `required` to the meshes that need alpha-tested acceleration
    /// structures and remove `released`, dropping each existing BLAS that was
    /// built the other way. Costs the changed meshes only.
    pub(super) fn update_non_opaque_meshes(
        &mut self,
        required: &[AssetId<Mesh>],
        released: &[AssetId<Mesh>],
    ) {
        for mesh in self.opacity.update(required, released) {
            self.drop_for_opacity(mesh);
        }
    }

    /// Tell the manager which meshes carry an alpha-masked or blended
    /// material this frame. Their BLAS is built without the OPAQUE flag so
    /// the shader gets to alpha-test every candidate hit; a BLAS built with
    /// the wrong flag is dropped here and rebuilt next frame.
    pub fn set_non_opaque_meshes(&mut self, meshes: HashSet<AssetId<Mesh>>) {
        for mesh in self.opacity.require(meshes) {
            self.drop_for_opacity(mesh);
        }
    }

    fn drop_for_opacity(&mut self, mesh: AssetId<Mesh>) {
        if self.blas.remove(&mesh).is_some() {
            self.generation = self.generation.wrapping_add(1);
            self.revisions.insert(mesh, self.generation);
            self.changed.insert(mesh);
            #[cfg(target_vendor = "apple")]
            if let Some(pose) = self.metal_poses.get_mut(&mesh) {
                pose.invalidate();
            }
            self.rebuild_queue.push(mesh);
        }
    }
}

/// Which meshes need alpha-tested (non-opaque) acceleration structures, and
/// which opacity each built BLAS actually has. Pure bookkeeping, so the
/// rebuild decision can be tested without a GPU.
#[derive(Default)]
struct OpacityBook {
    required_non_opaque: HashSet<AssetId<Mesh>>,
    built_non_opaque: HashMap<AssetId<Mesh>, bool>,
}

impl OpacityBook {
    /// Replace the requirement; returns the meshes whose existing BLAS was
    /// built with the other opacity and must be rebuilt.
    fn require(&mut self, meshes: HashSet<AssetId<Mesh>>) -> Vec<AssetId<Mesh>> {
        self.required_non_opaque = meshes;
        let stale: Vec<_> = self
            .built_non_opaque
            .iter()
            .filter(|(mesh, built)| **built != self.required_non_opaque.contains(*mesh))
            .map(|(mesh, _)| *mesh)
            .collect();
        for mesh in &stale {
            self.built_non_opaque.remove(mesh);
        }
        stale
    }

    /// Change the requirement of the given meshes only; returns the ones whose
    /// existing BLAS was built with the other opacity.
    fn update(
        &mut self,
        required: &[AssetId<Mesh>],
        released: &[AssetId<Mesh>],
    ) -> Vec<AssetId<Mesh>> {
        for mesh in released {
            self.required_non_opaque.remove(mesh);
        }
        self.required_non_opaque.extend(required.iter().copied());
        let stale: Vec<_> = required
            .iter()
            .chain(released)
            .filter(|mesh| {
                self.built_non_opaque
                    .get(*mesh)
                    .is_some_and(|built| *built != self.required_non_opaque.contains(*mesh))
            })
            .copied()
            .collect();
        for mesh in &stale {
            self.built_non_opaque.remove(mesh);
        }
        stale
    }

    fn is_non_opaque(&self, mesh: &AssetId<Mesh>) -> bool {
        self.required_non_opaque.contains(mesh)
    }

    fn record_built(&mut self, mesh: AssetId<Mesh>, non_opaque: bool) {
        self.built_non_opaque.insert(mesh, non_opaque);
    }

    fn forget(&mut self, mesh: &AssetId<Mesh>) {
        self.built_non_opaque.remove(mesh);
    }
}

pub fn prepare_raytracing_blas(
    mut blas_manager: ResMut<BlasManager>,
    extracted_meshes: Res<ExtractedAssets<RenderMesh>>,
    readiness: Res<bevy_render::scene_readiness::SceneGeometryReadiness>,
    mesh_allocator: Res<MeshAllocator>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    diagnostics: Option<Res<bevy_render::diagnostic::DiagnosticsRecorder>>,
) {
    let _cpu_profile = bevy_render::diagnostic::profile_scope("scene.blas_prepare");
    let mut required = blas_manager.opacity.required_non_opaque.clone();
    required.extend(readiness.alpha_requested::<Mesh>());
    blas_manager.set_non_opaque_meshes(required);
    // Delete BLAS for deleted or modified meshes
    for asset_id in extracted_meshes
        .removed
        .iter()
        .chain(extracted_meshes.modified.iter())
    {
        if blas_manager.blas.remove(asset_id).is_some() {
            blas_manager.generation = blas_manager.generation.wrapping_add(1);
        }
        blas_manager.changed.insert(*asset_id);
        blas_manager.revisions.remove(asset_id);
        blas_manager.poses.remove(asset_id);
        #[cfg(target_vendor = "apple")]
        blas_manager.metal_poses.remove(asset_id);
        blas_manager.triangle_edges.remove(asset_id);
        blas_manager.vertex_words.remove(asset_id);
        blas_manager.partial_vertex_alpha.remove(asset_id);
        blas_manager.bounds.remove(asset_id);
        blas_manager.opacity.forget(asset_id);
    }

    for (asset_id, mesh) in &extracted_meshes.extracted {
        blas_manager.changed.insert(*asset_id);
        if let Some(words) = ray_vertex_words(mesh) {
            blas_manager.vertex_words.insert(*asset_id, words);
            #[cfg(target_vendor = "apple")]
            if words == super::pose::Vertex::WORDS
                && let Some(Indices::U32(indices)) = mesh.indices()
                && let Some(pose) = metal_pose::MetalPose::new(&render_device, indices)
            {
                blas_manager.metal_poses.insert(*asset_id, pose);
            }
            if let Some(bevy_mesh::VertexAttributeValues::Float32x4(colors)) =
                mesh.attribute(Mesh::ATTRIBUTE_COLOR)
                && colors
                    .iter()
                    .any(|rgba| !rgba[3].is_finite() || rgba[3] < 1.0)
            {
                blas_manager.partial_vertex_alpha.insert(*asset_id);
            } else {
                blas_manager.partial_vertex_alpha.remove(asset_id);
            }
            if let Some(bounds) = super::history::Bounds::from_mesh(mesh) {
                blas_manager.bounds.insert(*asset_id, bounds);
            }
            blas_manager
                .triangle_edges
                .insert(*asset_id, triangle_edges(mesh).into());
        }
    }

    // Meshes whose opacity changed keep their allocation; only the BLAS is
    // rebuilt (a mesh that was freed meanwhile is simply skipped).
    let rebuilds: Vec<AssetId<Mesh>> = blas_manager
        .rebuild_queue
        .drain(..)
        .filter(|asset_id| {
            !extracted_meshes.modified.contains(asset_id)
                && !extracted_meshes.removed.contains(asset_id)
                && mesh_allocator.mesh_vertex_slice(asset_id).is_some()
                && mesh_allocator.mesh_index_slice(asset_id).is_some()
        })
        .collect();

    if extracted_meshes.extracted.is_empty() && rebuilds.is_empty() {
        return;
    }

    // Create new BLAS for added or changed meshes
    let mut scheduled: HashSet<AssetId<Mesh>> = HashSet::default();
    let blas_resources = extracted_meshes
        .extracted
        .iter()
        .filter(|(_, mesh)| ray_vertex_words(mesh).is_some())
        .map(|(asset_id, _)| *asset_id)
        .chain(rebuilds)
        .filter(|asset_id| scheduled.insert(*asset_id))
        .filter_map(|asset_id| {
            let vertex_stride = u64::from(blas_manager.vertex_words(&asset_id)?) * 16;
            let vertex_slice = mesh_allocator.mesh_vertex_slice(&asset_id)?;
            let index_slice = mesh_allocator.mesh_index_slice(&asset_id)?;

            let non_opaque = blas_manager.opacity.is_non_opaque(&asset_id);
            let build_flags = if vertex_stride == super::pose::Vertex::STRIDE {
                AccelerationStructureFlags::PREFER_FAST_BUILD
            } else {
                AccelerationStructureFlags::PREFER_FAST_TRACE
                    | AccelerationStructureFlags::ALLOW_COMPACTION
            };
            #[cfg(target_vendor = "apple")]
            let build_flags = if blas_manager.metal_poses.contains_key(&asset_id) {
                metal_pose::FLAGS
            } else {
                build_flags
            };
            let (blas, blas_size) = allocate_blas(
                &vertex_slice,
                &index_slice,
                &asset_id,
                non_opaque,
                build_flags,
                &render_device,
            );

            blas_manager.blas.insert(asset_id, blas);
            blas_manager.changed.insert(asset_id);
            blas_manager.generation = blas_manager.generation.wrapping_add(1);
            let revision = blas_manager.generation;
            blas_manager.revisions.insert(asset_id, revision);
            blas_manager.opacity.record_built(asset_id, non_opaque);
            if vertex_stride == super::pose::Vertex::STRIDE {
                blas_manager
                    .poses
                    .insert(asset_id, (blas_size.clone(), 0, 0));
            } else {
                blas_manager.compaction_queue.push_back((
                    asset_id,
                    revision,
                    blas_size.vertex_count,
                    false,
                ));
            }

            Some((
                asset_id,
                vertex_slice,
                index_slice,
                blas_size,
                vertex_stride,
            ))
        })
        .collect::<Vec<_>>();

    if blas_resources.is_empty() {
        return;
    }

    // Build geometry into each BLAS
    let build_entries = blas_resources
        .iter()
        .map(
            |(asset_id, vertex_slice, index_slice, blas_size, vertex_stride)| {
                let geometry = BlasTriangleGeometry {
                    size: blas_size,
                    vertex_buffer: vertex_slice.buffer,
                    first_vertex: vertex_slice.range.start,
                    vertex_stride: *vertex_stride,
                    index_buffer: Some(index_slice.buffer),
                    first_index: Some(index_slice.range.start),
                    transform_buffer: None,
                    transform_buffer_offset: None,
                };
                BlasBuildEntry {
                    blas: &blas_manager.blas[asset_id],
                    geometry: BlasGeometries::TriangleGeometries(vec![geometry]),
                }
            },
        )
        .collect::<Vec<_>>();

    let mut command_encoder = render_device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("build_blas_command_encoder"),
    });
    use bevy_render::diagnostic::RecordDiagnostics;
    let diagnostics = diagnostics.as_deref();
    let span = diagnostics.time_span(&mut command_encoder, "scene/blas_build");
    command_encoder.build_acceleration_structures(&build_entries, &[]);
    span.end(&mut command_encoder);
    render_queue.submit([command_encoder.finish()]);
}

/// Upload current/previous vertices once for raster and rays. All writes, BLAS
/// builds and the dependent TLAS are ordered on the same render queue.
pub(super) fn update_posed_blas(
    frames: Res<super::pose::PoseFrames>,
    #[cfg(feature = "graphics_debug")] mut stats: ResMut<super::graphics_debug::PoseBuildStats>,
    mut manager: ResMut<BlasManager>,
    allocator: Res<MeshAllocator>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    diagnostics: Option<Res<bevy_render::diagnostic::DiagnosticsRecorder>>,
) {
    const STRIDE: u64 = super::pose::Vertex::STRIDE;
    #[cfg(feature = "graphics_debug")]
    {
        *stats = Default::default();
    }
    let mut changed = Vec::new();
    for frame in &frames.0 {
        let Some((size, written, shape)) = manager.poses.get_mut(&frame.mesh) else {
            continue;
        };
        if *written == frame.revision {
            continue;
        }
        let Some(vertices) = allocator.mesh_vertex_slice(&frame.mesh) else {
            continue;
        };
        let Some(indices) = allocator.mesh_index_slice(&frame.mesh) else {
            continue;
        };
        if vertices.range.len() != frame.vertices.len() {
            continue;
        }
        queue.write_buffer(
            vertices.buffer,
            u64::from(vertices.range.start) * STRIDE,
            bytemuck::cast_slice(&frame.vertices),
        );
        #[cfg(feature = "graphics_debug")]
        {
            stats.uploaded_bytes += vertices.range.len() as u64 * STRIDE;
        }
        *written = frame.revision;
        if *shape == frame.shape {
            continue;
        }
        *shape = frame.shape;
        changed.push((frame.mesh, size.clone(), vertices, indices));
        manager
            .triangle_edges
            .insert(frame.mesh, frame.edges.clone());
        if let Some(bounds) = super::history::Bounds::from_extents(frame.min, frame.max) {
            manager.bounds.insert(frame.mesh, bounds);
        }
        manager.generation = manager.generation.wrapping_add(1);
        let revision = manager.generation;
        manager.revisions.insert(frame.mesh, revision);
        manager.changed.insert(frame.mesh);
    }
    #[cfg(target_vendor = "apple")]
    {
        let BlasManager {
            blas, metal_poses, ..
        } = &mut *manager;
        let mut batch = metal_pose::MetalPoseBatch::default();
        changed.retain(|(id, size, vertices, _)| {
            if let (Some(native), Some(blas)) = (metal_poses.get_mut(id), blas.get_mut(id))
                && let Some(_mode) = native.encode(&device, &mut batch, blas, vertices, size)
            {
                #[cfg(feature = "graphics_debug")]
                match _mode {
                    wgpu::hal::AccelerationStructureBuildMode::Update => stats.refits += 1,
                    wgpu::hal::AccelerationStructureBuildMode::Build => stats.rebuilds += 1,
                }
                return false;
            }
            true
        });
        let _submitted = batch.submit(&device, &queue);
        #[cfg(feature = "graphics_debug")]
        {
            stats.submissions += u32::from(_submitted);
        }
    }
    if changed.is_empty() {
        return;
    }
    #[cfg(feature = "graphics_debug")]
    {
        stats.rebuilds += changed.len() as u32;
        stats.submissions += 1;
    }
    let entries: Vec<_> = changed
        .iter()
        .filter_map(|(id, size, vertices, indices)| {
            Some(BlasBuildEntry {
                blas: manager.get(id)?,
                geometry: BlasGeometries::TriangleGeometries(vec![BlasTriangleGeometry {
                    size,
                    vertex_buffer: vertices.buffer,
                    first_vertex: vertices.range.start,
                    vertex_stride: STRIDE,
                    index_buffer: Some(indices.buffer),
                    first_index: Some(indices.range.start),
                    transform_buffer: None,
                    transform_buffer_offset: None,
                }]),
            })
        })
        .collect();
    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("posed_mesh_blas"),
    });
    use bevy_render::diagnostic::RecordDiagnostics;
    let diagnostics = diagnostics.as_deref();
    let span = diagnostics.time_span(&mut encoder, "scene/posed_blas");
    encoder.build_acceleration_structures(&entries, &[]);
    span.end(&mut encoder);
    queue.submit([encoder.finish()]);
}

/// Publish only requested BLAS after build commands have been submitted. Running
/// after binding also observes opacity-triggered revocation in the current frame.
pub fn publish_readiness(
    manager: Res<BlasManager>,
    meshes: Res<bevy_render::render_asset::RenderAssets<RenderMesh>>,
    readiness: Option<Res<bevy_render::scene_readiness::SceneGeometryReadiness>>,
    materials: Res<super::extract::StandardMaterialAssets>,
    bindings: Res<bevy_pbr::RenderMaterialBindings>,
    images: Res<bevy_render::render_asset::RenderAssets<bevy_render::texture::GpuImage>>,
    registrations: Res<crate::material::Registrations>,
) {
    if let Some(readiness) = readiness {
        for id in readiness.requested::<bevy_image::Image>() {
            readiness.publish(id.untyped(), images.get(id).is_some());
        }
        for id in readiness.requested::<Mesh>() {
            readiness.publish(
                id.untyped(),
                manager.get(&id).is_some() && meshes.get(id).is_some(),
            );
        }
        for id in readiness.requested::<bevy_pbr::StandardMaterial>() {
            let ready = registrations.gpu_ready(id, &bindings, &images)
                && bindings.contains_key(&id.untyped())
                && materials.get(&id).is_some_and(|material| {
                    [
                        &material.base_color_texture,
                        &material.normal_map_texture,
                        &material.emissive_texture,
                        &material.metallic_roughness_texture,
                    ]
                    .into_iter()
                    .flatten()
                    .all(|image| images.get(image.id()).is_some())
                });
            readiness.publish(id.untyped(), ready);
        }
    }
}

/// wgpu 29 compaction locks pending writes before command indices, while
/// submission locks them in the opposite order. Run this bounded work alone
/// in the render schedule, including against device-only asset uploads.
pub fn compact_raytracing_blas(world: &mut bevy_ecs::world::World) {
    world.resource_scope(
        |world, mut manager: bevy_ecs::change_detection::Mut<BlasManager>| {
            compact_ready_blas(&mut manager, world.resource::<RenderQueue>());
        },
    );
}

fn compact_ready_blas(blas_manager: &mut BlasManager, render_queue: &RenderQueue) {
    let queue_size = blas_manager.compaction_queue.len();
    let mut meshes_processed = 0;
    let mut vertices_compacted = 0;

    while !blas_manager.compaction_queue.is_empty()
        && vertices_compacted < MAX_COMPACTION_VERTICES_PER_FRAME
        && meshes_processed < queue_size
    {
        meshes_processed += 1;

        let (mesh, revision, vertex_count, compaction_started) =
            blas_manager.compaction_queue.pop_front().unwrap();

        if blas_manager.revision(&mesh) != revision {
            continue;
        }
        let Some(blas) = blas_manager.get(&mesh) else {
            continue;
        };

        if !compaction_started {
            blas.prepare_compaction_async(|_| {});
        }

        if blas.ready_for_compaction() {
            let compacted_blas = render_queue.compact_blas(blas);
            blas_manager.blas.insert(mesh, compacted_blas);
            blas_manager.changed.insert(mesh);
            blas_manager.generation = blas_manager.generation.wrapping_add(1);

            vertices_compacted += vertex_count;
            continue;
        }

        // BLAS not ready for compaction, put back in queue
        blas_manager
            .compaction_queue
            .push_back((mesh, revision, vertex_count, true));
    }
}

fn allocate_blas(
    vertex_slice: &MeshBufferSlice,
    index_slice: &MeshBufferSlice,
    asset_id: &AssetId<Mesh>,
    non_opaque: bool,
    flags: AccelerationStructureFlags,
    render_device: &RenderDevice,
) -> (Blas, BlasTriangleGeometrySizeDescriptor) {
    let blas_size = BlasTriangleGeometrySizeDescriptor {
        vertex_format: Mesh::ATTRIBUTE_POSITION.format,
        vertex_count: vertex_slice.range.len() as u32,
        index_format: Some(IndexFormat::Uint32),
        index_count: Some(index_slice.range.len() as u32),
        // Without OPAQUE every hit on this geometry is a candidate the
        // shader's trace_ray loop alpha-tests before confirming.
        flags: if non_opaque {
            AccelerationStructureGeometryFlags::empty()
        } else {
            AccelerationStructureGeometryFlags::OPAQUE
        },
    };

    let blas = render_device.wgpu_device().create_blas(
        &CreateBlasDescriptor {
            label: Some(&asset_id.to_string()),
            flags,
            update_mode: AccelerationStructureUpdateMode::Build,
        },
        BlasGeometrySizeDescriptors::Triangles {
            descriptors: vec![blas_size.clone()],
        },
    );

    (blas, blas_size)
}

fn ray_vertex_words(mesh: &Mesh) -> Option<u32> {
    if mesh.enable_raytracing
        && mesh.primitive_topology() == PrimitiveTopology::TriangleList
        && matches!(mesh.indices(), Some(Indices::U32(..)))
    {
        return super::mesh::vertex_words(mesh);
    }
    None
}

#[cfg(test)]
#[path = "blas_compaction_tests.rs"]
mod compaction_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_asset::uuid::Uuid;

    fn mesh(n: u128) -> AssetId<Mesh> {
        AssetId::from(Uuid::from_u128(n))
    }

    #[test]
    fn a_new_requirement_rebuilds_only_the_blas_built_the_other_way() {
        let mut book = OpacityBook::default();
        book.record_built(mesh(1), false);
        book.record_built(mesh(2), false);
        book.record_built(mesh(3), true);

        // Mesh 1 now needs alpha testing, mesh 3 no longer does, mesh 2 is unchanged.
        let stale: HashSet<_> = book
            .require(HashSet::from_iter([mesh(1)]))
            .into_iter()
            .collect();
        assert_eq!(stale, HashSet::from_iter([mesh(1), mesh(3)]));
        assert!(book.is_non_opaque(&mesh(1)));
        assert!(!book.is_non_opaque(&mesh(2)));
        assert!(!book.is_non_opaque(&mesh(3)));

        // Once rebuilt the right way, the same requirement asks for nothing.
        book.record_built(mesh(1), true);
        book.record_built(mesh(3), false);
        assert!(book.require(HashSet::from_iter([mesh(1)])).is_empty());
    }

    #[test]
    fn a_requirement_delta_rebuilds_only_its_own_meshes_built_the_other_way() {
        let mut book = OpacityBook::default();
        book.record_built(mesh(1), false);
        book.record_built(mesh(2), true);
        book.record_built(mesh(3), true);
        assert!(
            book.require(HashSet::from_iter([mesh(2), mesh(3)]))
                .is_empty()
        );
        let stale: HashSet<_> = book.update(&[mesh(1)], &[mesh(2)]).into_iter().collect();
        assert_eq!(stale, HashSet::from_iter([mesh(1), mesh(2)]));
        assert!(book.is_non_opaque(&mesh(1)) && book.is_non_opaque(&mesh(3)));
        assert!(!book.is_non_opaque(&mesh(2)));
        assert!(book.update(&[mesh(3)], &[]).is_empty(), "already required");
    }

    #[test]
    fn a_mesh_never_built_is_not_a_rebuild() {
        let mut book = OpacityBook::default();
        assert!(book.require(HashSet::from_iter([mesh(9)])).is_empty());
        assert!(book.is_non_opaque(&mesh(9)));
        book.record_built(mesh(9), true);
        book.forget(&mesh(9));
        assert!(
            book.require(HashSet::new()).is_empty(),
            "forgotten meshes are not rebuilt"
        );
    }
}
