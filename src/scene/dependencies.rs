//! History depends on assets actually used by the scene, not unrelated arrivals.
#[cfg(test)]
#[path = "dependencies_tests.rs"]
mod tests;
use super::{
    binder::RayInstanceInput, blas::BlasManager, extract::StandardMaterialAssets, history::Bounds,
};
use bevy_asset::AssetId;
use bevy_image::Image;
use bevy_mesh::Mesh;
use bevy_pbr::StandardMaterial;
use bevy_platform::collections::{HashMap, HashSet};
use bevy_render::{
    render_asset::RenderAssets,
    render_resource::{SamplerId, TextureId, TextureViewId},
    texture::GpuImage,
};
use core::hash::{Hash, Hasher};

type ImageState = Option<(TextureId, SamplerId, u64)>;

#[derive(PartialEq)]
struct EnvironmentImages {
    sky: Option<(TextureViewId, SamplerId)>,
    weather: ImageState,
}
#[derive(PartialEq)]
struct MaterialState {
    hash: u64,
    uses: super::material_residency::MaterialImages,
    images: Vec<ImageState>,
    emitter: bool,
    color_maps_only: bool,
    emissive_extent: bevy_math::UVec2,
    ready: bool,
}
impl MaterialState {
    fn is_color_update_from(&self, old: &Self) -> bool {
        old.ready
            && self.ready
            && self.color_maps_only
            && old.hash == self.hash
            && old.uses == self.uses
    }
}

#[derive(Clone, Copy, PartialEq)]
struct MeshState {
    revision: u64,
    ready: bool,
    bounds: Option<Bounds>,
}
#[derive(Default)]
pub(super) struct Dependencies {
    meshes: HashMap<AssetId<Mesh>, MeshState>,
    materials: HashMap<AssetId<StandardMaterial>, MaterialState>,
    global_images: Option<EnvironmentImages>,
}
#[derive(Default)]
pub(super) struct Changes {
    pub meshes: HashSet<AssetId<Mesh>>,
    pub rebound: HashSet<AssetId<Mesh>>,
    pub materials: HashSet<AssetId<StandardMaterial>>,
    pub global: bool,
    pub material_table_changed: bool,
    /// All changed surfaces kept the same opaque geometry and normal field.
    pub only_color_images: bool,
    pub gained_emissive_detail: bool,
    old_bounds: HashMap<AssetId<Mesh>, Option<Bounds>>,
    old_emitters: HashSet<AssetId<StandardMaterial>>,
}
impl Changes {
    pub fn affects(&self, input: &RayInstanceInput) -> bool {
        self.meshes.contains(&input.mesh) || self.materials.contains(&input.material)
    }
    pub fn old_bounds(&self, input: &RayInstanceInput, fallback: Option<Bounds>) -> Option<Bounds> {
        if self.old_emitters.contains(&input.material) {
            return None;
        }
        self.old_bounds
            .get(&input.mesh)
            .copied()
            .unwrap_or(fallback)
    }
}
fn image_state(images: &RenderAssets<GpuImage>, handle: Option<AssetId<Image>>) -> ImageState {
    handle.and_then(|id| images.get(id)).map(|image| {
        (
            image.texture.id(),
            image.sampler.id(),
            image.content_revision,
        )
    })
}
type Extensions<'a> = (
    &'a crate::surface_detail::DetailedRayMaterials,
    &'a crate::gaussian::GaussianRayMaterials,
    &'a crate::lommel::LommelRayMaterials,
    &'a crate::subsurface::SubsurfaceRayMaterials,
);

fn extended_material_state(
    id: AssetId<StandardMaterial>,
    material: &StandardMaterial,
    fingerprint: u64,
    images: &RenderAssets<GpuImage>,
    (detailed, gaussian, lommel, subsurface): Extensions<'_>,
) -> MaterialState {
    let detail = detailed.0.get(&id);
    let water = gaussian.0.get(&id);
    // Registry membership is not itself a scene-wide lighting change. Seal
    // every parameter of the extensions actually used by this material.
    let mut hash = std::collections::hash_map::DefaultHasher::new();
    fingerprint.hash(&mut hash);
    format!("{detail:?}").hash(&mut hash);
    format!("{water:?}").hash(&mut hash);
    lommel.0.contains(&id).hash(&mut hash);
    format!("{:?}", subsurface.0.get(&id)).hash(&mut hash);
    let uses = super::material_residency::MaterialImages::new(
        material,
        detail,
        water.map(|water| water.mask.id()),
    );
    let dependencies: Vec<_> = uses
        .maps
        .iter()
        .chain(&uses.atlases)
        .map(|&id| image_state(images, Some(id)))
        .collect();
    MaterialState {
        hash: hash.finish(),
        color_maps_only: material.alpha_mode == bevy_material::AlphaMode::Opaque
            && material.specular_transmission == 0.0
            && material.normal_map_texture.is_none()
            && material.metallic_roughness_texture.is_none()
            && detail.is_none()
            && water.is_none(),
        emissive_extent: material
            .emissive_texture
            .as_ref()
            .and_then(|handle| images.get(handle.id()))
            .map_or(bevy_math::UVec2::ZERO, GpuImage::size_2d),
        ready: dependencies.iter().all(Option::is_some),
        images: dependencies,
        uses,
        emitter: material.emissive.red != 0.0
            || material.emissive.green != 0.0
            || material.emissive.blue != 0.0,
    }
}

impl Dependencies {
    pub fn admit_materials(
        &self,
        previous: &HashMap<AssetId<StandardMaterial>, u32, bevy_platform::hash::FixedHasher>,
        limits: [usize; 2],
    ) -> (
        Vec<AssetId<StandardMaterial>>,
        super::SceneMaterialResidency,
    ) {
        let mut ordered: Vec<_> = self
            .materials
            .iter()
            .filter(|(_, state)| state.ready)
            .collect();
        ordered
            .sort_unstable_by_key(|(id, _)| (previous.get(*id).copied().unwrap_or(u32::MAX), **id));
        super::material_residency::admit(
            ordered.into_iter().map(|(&id, state)| (id, &state.uses)),
            limits,
        )
    }

    pub fn observe(
        &mut self,
        inputs: impl Iterator<Item = (AssetId<Mesh>, AssetId<StandardMaterial>)>,
        blas: &BlasManager,
        materials: &StandardMaterialAssets,
        images: &RenderAssets<GpuImage>,
        extensions: Extensions<'_>,
        [sky, weather]: [Option<AssetId<Image>>; 2],
    ) -> Changes {
        let mut mesh_ids: HashSet<AssetId<Mesh>> = HashSet::default();
        let mut material_ids: HashSet<AssetId<StandardMaterial>> = HashSet::default();
        for (mesh, material) in inputs {
            mesh_ids.insert(mesh);
            material_ids.insert(material);
        }
        let mut changes = Changes {
            only_color_images: true,
            ..Default::default()
        };
        let globals = EnvironmentImages {
            // The sky pass compares the resident texels, including in-place queue writes.
            // Its upload counter can advance even when all sampled pixels are identical.
            sky: sky
                .and_then(|id| images.get(id))
                .map(|image| (image.texture_view.id(), image.sampler.id())),
            weather: image_state(images, weather),
        };
        changes.global = self
            .global_images
            .as_ref()
            .is_some_and(|old| old != &globals);
        self.global_images = Some(globals);
        let mut next_meshes = HashMap::default();
        for id in mesh_ids {
            let state = MeshState {
                revision: blas.revision(&id),
                ready: blas.get(&id).is_some(),
                bounds: blas.bounds.get(&id).copied(),
            };
            if let Some(old) = self.meshes.get(&id)
                && *old != state
            {
                changes.meshes.insert(id);
                changes.old_bounds.insert(id, old.bounds);
            }
            next_meshes.insert(id, state);
        }
        // Removed instances still need their old bounds, even after the asset
        // itself was unloaded before the scene publication reached this binder.
        for (&id, state) in &self.meshes {
            changes.old_bounds.entry(id).or_insert(state.bounds);
        }
        let mut next_materials = HashMap::default();
        for id in material_ids {
            let state = materials.get(&id).map(|material| {
                extended_material_state(
                    id,
                    material,
                    materials.fingerprint(&id),
                    images,
                    extensions,
                )
            });
            let old = self.materials.get(&id);
            if old.is_some_and(|m| m.emitter) {
                changes.old_emitters.insert(id);
            }
            if state.as_ref() != old {
                changes.materials.insert(id);
                if let Some((previous, next)) = old.zip(state.as_ref())
                    && next.is_color_update_from(previous)
                {
                    changes.gained_emissive_detail |=
                        next.emissive_extent.cmpgt(previous.emissive_extent).any();
                } else {
                    changes.only_color_images = false;
                }
                changes.global |=
                    old.is_some_and(|m| m.emitter) || state.as_ref().is_none_or(|s| s.emitter);
            }
            if let Some(state) = state {
                next_materials.insert(id, state);
            }
        }
        for (&id, state) in &self.materials {
            if state.emitter {
                changes.old_emitters.insert(id);
            }
        }
        changes.material_table_changed =
            !changes.materials.is_empty() || self.materials.len() != next_materials.len();
        changes.only_color_images &= !changes.materials.is_empty()
            && changes.meshes.is_empty()
            && self.materials.len() == next_materials.len();
        self.meshes = next_meshes;
        self.materials = next_materials;
        changes
    }
}
