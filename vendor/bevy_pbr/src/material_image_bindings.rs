//! Rebind affected raster materials on the same frame that a resident texture view changes.
use super::{Material, MeshMaterial3d, RenderMaterialInstances};
use bevy_asset::AssetId;
use bevy_ecs::system::{Local, Res, ResMut};
use bevy_image::Image;
use bevy_platform::collections::{HashMap, HashSet};
use bevy_render::{
    erased_render_asset::ExtractedAssets,
    scene_readiness::SceneGeometryReadiness,
    texture::{ImageMipDemand, ImageUploads, StreamedImageAssets},
};
use core::hash::Hash;

pub(super) struct ImageUsers<M: Material> {
    sources: HashMap<AssetId<M>, M>,
    users: HashMap<AssetId<Image>, HashSet<AssetId<M>>>,
    waiting: HashSet<AssetId<M>>,
}
impl<M: Material> Default for ImageUsers<M> {
    fn default() -> Self {
        Self {
            sources: HashMap::default(),
            users: HashMap::default(),
            waiting: HashSet::default(),
        }
    }
}
impl<M: Material> ImageUsers<M> {
    fn remove(&mut self, material: AssetId<M>) {
        self.waiting.remove(&material);
        if let Some(source) = self.sources.remove(&material) {
            source.visit_dependencies(&mut |dependency| {
                if let Ok(id) = dependency.try_typed::<Image>()
                    && let Some(users) = self.users.get_mut(&id)
                {
                    users.remove(&material);
                    if users.is_empty() {
                        self.users.remove(&id);
                    }
                }
            });
        }
    }
    fn remember(&mut self, id: AssetId<M>, material: &M, managed: &StreamedImageAssets) -> bool {
        self.remove(id);
        let mut uses_images = false;
        let mut streamed = false;
        material.visit_dependencies(&mut |dependency| {
            if let Ok(image) = dependency.try_typed::<Image>() {
                self.users.entry(image).or_default().insert(id);
                uses_images = true;
                streamed |= managed.0.contains(&image);
            }
        });
        if uses_images {
            self.sources.insert(id, material.clone());
        }
        streamed
    }
}

pub(super) fn refresh<M: Material>(
    uploads: Res<ImageUploads>,
    managed: Res<StreamedImageAssets>,
    demand: Option<Res<ImageMipDemand>>,
    instances: Res<RenderMaterialInstances>,
    prewarm: Option<Res<SceneGeometryReadiness>>,
    mut extracted: ResMut<ExtractedAssets<MeshMaterial3d<M>>>,
    mut users: Local<ImageUsers<M>>,
) where
    M::Data: PartialEq + Eq + Hash + Clone,
{
    if extracted.extracted.is_empty()
        && extracted.removed.is_empty()
        && uploads.changed_bindings.is_empty()
        && users.waiting.is_empty()
    {
        return;
    }
    for &id in &extracted.removed {
        users.remove(id);
    }
    let mut wanted: HashSet<AssetId<M>> = HashSet::default();
    if demand.is_some() && (!users.waiting.is_empty() || !managed.0.is_empty()) {
        wanted.extend(
            instances
                .instances
                .values()
                .filter_map(|i| i.asset_id.try_typed::<M>().ok()),
        );
        if let Some(prewarm) = prewarm {
            wanted.extend(prewarm.requested::<M>());
        }
        if managed.0.is_empty() {
            wanted.extend(users.waiting.iter().copied());
        }
    }
    // Keep the CPU description of unused streamable materials. Allocating their raster bindings
    // makes every draw that shares the slab declare unrelated textures to the GPU.
    let incoming = core::mem::take(&mut extracted.extracted);
    for (id, source) in incoming {
        if users.remember(id, &source, &managed) && demand.is_some() && !wanted.contains(&id) {
            users.waiting.insert(id);
        } else {
            extracted.extracted.push((id, source));
        }
    }
    if let Some(demand) = demand
        && !users.waiting.is_empty()
        && (bevy_ecs::change_detection::DetectChanges::is_changed(&demand)
            || !extracted.added.is_empty())
    {
        for image in &demand.0 {
            if let Some(bindings) = users.users.get(image) {
                wanted.extend(bindings.iter().copied());
            }
        }
    }
    for id in wanted {
        if users.waiting.remove(&id) {
            extracted.added.insert(id);
            extracted.extracted.push((id, users.sources[&id].clone()));
        }
    }
    for image in &uploads.changed_bindings {
        if let Some(materials) = users.users.get(image) {
            for &id in materials {
                if !users.waiting.contains(&id) && extracted.added.insert(id) {
                    extracted.modified.insert(id);
                    extracted.extracted.push((id, users.sources[&id].clone()));
                }
            }
        }
    }
}
