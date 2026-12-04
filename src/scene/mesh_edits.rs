//! Validate a rigid mesh save before Bevy replaces its resident buffers.
use super::{MeshPreparationError, blas::BlasManager, prepare_raytracing_mesh};
use alloc::sync::Arc;
use bevy_asset::AssetId;
use bevy_ecs::{
    resource::Resource,
    system::{Res, ResMut},
};
use bevy_mesh::Mesh;
use bevy_platform::collections::{HashMap, HashSet};
use bevy_render::{
    mesh::{ATTRIBUTE_PREVIOUS_POSITION, RenderMesh},
    render_asset::{ExtractedAssets, RenderAssets},
};
use std::sync::{PoisonError, RwLock};

/// Last accepted rigid mesh save and the error from a rejected successor.
/// Revision zero means that this asset has yet to become drawable.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshRevision {
    pub accepted: u64,
    pub error: Option<MeshPreparationError>,
}

/// Shared by the game and the render world. Query an authored ray mesh by its Bevy asset ID.
#[derive(Resource, Clone, Default)]
pub struct SolarikMeshRevisions(Arc<RwLock<HashMap<AssetId<Mesh>, MeshRevision>>>);

impl SolarikMeshRevisions {
    pub fn get(&self, id: AssetId<Mesh>) -> Option<MeshRevision> {
        self.0
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&id)
            .copied()
    }
}

#[derive(Resource, Default)]
pub(super) struct PendingMeshEdits(HashSet<AssetId<Mesh>>);

pub(super) fn validate(
    mut changes: ResMut<ExtractedAssets<RenderMesh>>,
    revisions: Res<SolarikMeshRevisions>,
    mut pending: ResMut<PendingMeshEdits>,
    rows: super::instance_rows::SceneRows,
    readiness: Res<bevy_render::scene_readiness::SceneGeometryReadiness>,
) {
    if changes.extracted.is_empty() && changes.removed.is_empty() && changes.modified.is_empty() {
        return;
    }
    let mut records = revisions.0.write().unwrap_or_else(PoisonError::into_inner);
    for id in &changes.removed {
        records.remove(id);
        pending.0.remove(id);
    }
    // Stock Bevy raster assets can have ray tracing enabled on their mesh
    // descriptor too. Only Solarik participants and explicit prewarms request this contract.
    let mut requested: HashSet<_> = rows.sources().into_iter().map(|(mesh, _)| mesh).collect();
    requested.extend(readiness.requested::<Mesh>());
    let changes = &mut *changes;
    changes.extracted.retain_mut(|(id, mesh)| {
        if !requested.contains(id) && !records.contains_key(id) {
            return true;
        }
        // Animated sources and the renderer's posed output have their own admission path.
        if mesh.contains_attribute(ATTRIBUTE_PREVIOUS_POSITION)
            || mesh.contains_attribute(Mesh::ATTRIBUTE_JOINT_INDEX)
            || matches!(mesh.try_has_morph_targets(), Ok(true))
        {
            records.remove(id);
            pending.0.remove(id);
            return true;
        }
        let record = records.entry(*id).or_default();
        match prepare_raytracing_mesh(mesh) {
            Ok(()) => {
                record.error = None;
                pending.0.insert(*id);
                true
            }
            Err(error) => {
                record.error = Some(error);
                pending.0.remove(id);
                changes.added.remove(id);
                false
            }
        }
    });
    // A modification can arrive without usable render data. Keep the last
    // admitted slabs until a complete successor arrives or the asset is unused.
    changes
        .modified
        .retain(|id| !records.contains_key(id) || changes.added.contains(id));
}

pub(super) fn publish(
    mut pending: ResMut<PendingMeshEdits>,
    revisions: Res<SolarikMeshRevisions>,
    meshes: Res<RenderAssets<RenderMesh>>,
    blas: Res<BlasManager>,
) {
    if pending.0.is_empty() {
        return;
    }
    let mut records = revisions.0.write().unwrap_or_else(PoisonError::into_inner);
    pending.0.retain(|id| {
        if meshes.get(*id).is_none() || blas.get(id).is_none() {
            return true;
        }
        if let Some(record) = records.get_mut(id) {
            record.accepted = record.accepted.saturating_add(1);
        }
        false
    });
}
