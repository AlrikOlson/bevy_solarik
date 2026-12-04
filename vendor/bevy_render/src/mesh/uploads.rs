//! Admit a whole mesh before its slabs, render metadata and acceleration structures change.
use crate::{
    mesh::{Mesh, MeshMetadataFallbackMesh, RenderMesh},
    render_asset::{ExtractedAssets, RenderAsset, RenderAssetBytesPerFrameLimiter},
};
use alloc::collections::VecDeque;
use bevy_asset::AssetId;
use bevy_ecs::system::{Local, Res, ResMut};

/// Deferred saves retain their old drawable. Newer saves supersede pending data
/// for the same ID and releasing the asset cancels any pending upload.
pub fn admit_mesh_uploads(
    budget: Res<RenderAssetBytesPerFrameLimiter>,
    fallback: Option<Res<MeshMetadataFallbackMesh>>,
    mut extracted: ResMut<ExtractedAssets<RenderMesh>>,
    mut pending: Local<VecDeque<(AssetId<Mesh>, Mesh, bool)>>,
) {
    if budget.max_bytes.is_none() && pending.is_empty() {
        return;
    }
    pending.retain(|(id, _, _)| {
        !extracted.added.contains(id)
            && !extracted.modified.contains(id)
            && !extracted.removed.contains(id)
    });
    for (id, mesh) in core::mem::take(&mut extracted.extracted) {
        // The renderer's metadata fallback is required even with uploads suspended.
        if fallback
            .as_ref()
            .is_some_and(|fallback| fallback.0.id() == id)
        {
            extracted.extracted.push((id, mesh));
            continue;
        }
        extracted.added.remove(&id);
        let modified = extracted.modified.remove(&id);
        pending.push_back((id, mesh, modified));
    }
    while !budget.exhausted() {
        let Some((id, mesh, modified)) = pending.pop_front() else {
            break;
        };
        budget.write_bytes(RenderMesh::byte_len(&mesh).unwrap_or_default());
        extracted.added.insert(id);
        if modified {
            extracted.modified.insert(id);
        }
        extracted.extracted.push((id, mesh));
    }
}
