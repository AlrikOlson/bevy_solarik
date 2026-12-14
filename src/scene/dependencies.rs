//! History depends on assets actually used by the scene, not unrelated arrivals.
//! The scene reports which meshes and materials started or stopped being used
//! and which meshes changed, so an observation costs those changes and one
//! lookup per image a used material reads, not a walk over the scene.
#[cfg(test)]
#[path = "dependencies_tests.rs"]
mod tests;
use super::{
    binder::RayInstanceInput, blas::BlasManager, extract::StandardMaterialAssets, history::Bounds,
    material_residency::MaterialImages, scene_users::Transitions,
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
    uses: MaterialImages,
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

/// The part of a material's state that only its asset and the extension
/// registries decide, kept until either changes.
struct Sealed {
    fingerprint: u64,
    hash: u64,
    uses: MaterialImages,
    emissive: Option<AssetId<Image>>,
    emitter: bool,
    color_maps_only: bool,
}
impl Sealed {
    fn images(&self) -> impl Iterator<Item = AssetId<Image>> + '_ {
        self.uses.maps.iter().chain(&self.uses.atlases).copied()
    }
    fn state(&self, images: &RenderAssets<GpuImage>) -> MaterialState {
        let states: Vec<_> = self
            .images()
            .map(|id| image_state(images, Some(id)))
            .collect();
        MaterialState {
            hash: self.hash,
            uses: self.uses.clone(),
            ready: states.iter().all(Option::is_some),
            images: states,
            emitter: self.emitter,
            color_maps_only: self.color_maps_only,
            emissive_extent: self
                .emissive
                .and_then(|id| images.get(id))
                .map_or(bevy_math::UVec2::ZERO, GpuImage::size_2d),
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
struct MeshState {
    revision: u64,
    ready: bool,
    bounds: Option<Bounds>,
}
impl MeshState {
    fn of(blas: &BlasManager, id: &AssetId<Mesh>) -> Self {
        Self {
            revision: blas.revision(id),
            ready: blas.get(id).is_some(),
            bounds: blas.bounds.get(id).copied(),
        }
    }
}

#[derive(Default)]
pub(super) struct Dependencies {
    meshes: HashMap<AssetId<Mesh>, MeshState>,
    materials: HashMap<AssetId<StandardMaterial>, MaterialState>,
    /// Used materials whose asset has not arrived.
    missing: HashSet<AssetId<StandardMaterial>>,
    sealed: HashMap<AssetId<StandardMaterial>, Sealed>,
    /// Each image a used material reads: its last state and its materials.
    images: HashMap<AssetId<Image>, (ImageState, HashSet<AssetId<StandardMaterial>>)>,
    /// Used materials that emit.
    emitters: HashSet<AssetId<StandardMaterial>>,
    global_images: Option<EnvironmentImages>,
}

/// What changed in the scene's use of resources since the last observation.
pub(super) struct Usage<'a> {
    pub transitions: &'a Transitions,
    /// Meshes whose BLAS, revision or bounds may have changed.
    pub changed_meshes: &'a HashSet<AssetId<Mesh>>,
    /// Material assets changed: compare every used material's fingerprint.
    pub assets_changed: bool,
    /// Images changed: compare every image a used material reads.
    pub images_changed: bool,
    /// Extension registries changed: seal every used material again.
    pub extensions_changed: bool,
}

#[derive(Default)]
pub(super) struct Changes {
    pub meshes: HashSet<AssetId<Mesh>>,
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

fn seal(
    id: AssetId<StandardMaterial>,
    material: &StandardMaterial,
    fingerprint: u64,
    (detailed, gaussian, lommel, subsurface): Extensions<'_>,
) -> Sealed {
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
    Sealed {
        fingerprint,
        hash: hash.finish(),
        uses: MaterialImages::new(material, detail, water.map(|water| water.mask.id())),
        emissive: material
            .emissive_texture
            .as_ref()
            .map(bevy_asset::Handle::id),
        emitter: material.emissive.red != 0.0
            || material.emissive.green != 0.0
            || material.emissive.blue != 0.0,
        color_maps_only: material.alpha_mode == bevy_material::AlphaMode::Opaque
            && material.specular_transmission == 0.0
            && material.normal_map_texture.is_none()
            && material.metallic_roughness_texture.is_none()
            && detail.is_none()
            && water.is_none(),
    }
}

#[cfg(test)]
fn extended_material_state(
    id: AssetId<StandardMaterial>,
    material: &StandardMaterial,
    fingerprint: u64,
    images: &RenderAssets<GpuImage>,
    extensions: Extensions<'_>,
) -> MaterialState {
    seal(id, material, fingerprint, extensions).state(images)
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

    /// Bounds an input had before this frame's changes: none for an emitter,
    /// whose light reaches anywhere.
    pub fn old_bounds(
        &self,
        changes: &Changes,
        input: &RayInstanceInput,
        fallback: impl FnOnce() -> Option<Bounds>,
    ) -> Option<Bounds> {
        if changes.old_emitters.contains(&input.material) {
            return None;
        }
        if let Some(bounds) = changes.old_bounds.get(&input.mesh) {
            return *bounds;
        }
        self.meshes
            .get(&input.mesh)
            .map_or_else(fallback, |state| state.bounds)
    }

    pub fn observe(
        &mut self,
        usage: &Usage<'_>,
        blas: &BlasManager,
        materials: &StandardMaterialAssets,
        images: &RenderAssets<GpuImage>,
        extensions: Extensions<'_>,
        [sky, weather]: [Option<AssetId<Image>>; 2],
    ) -> Changes {
        let mut changes = Changes {
            only_color_images: true,
            old_emitters: self.emitters.clone(),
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
        self.observe_meshes(usage, blas, &mut changes);
        let published = self.materials.len();
        for id in &usage.transitions.stopped_materials {
            self.forget_material(*id);
        }
        let mut check = usage.transitions.started_materials.clone();
        if usage.assets_changed || usage.extensions_changed {
            check.extend(self.materials.keys().chain(&self.missing).copied());
        } else if usage.images_changed {
            check.extend(self.materials_of_changed_images(images));
        }
        for id in check {
            let reseal = usage.extensions_changed;
            self.check_material(id, reseal, (materials, images, extensions), &mut changes);
        }
        let count_changed = self.materials.len() != published;
        changes.material_table_changed = !changes.materials.is_empty() || count_changed;
        changes.only_color_images &=
            !changes.materials.is_empty() && changes.meshes.is_empty() && !count_changed;
        changes
    }

    fn observe_meshes(&mut self, usage: &Usage<'_>, blas: &BlasManager, changes: &mut Changes) {
        let transitions = usage.transitions;
        // Removed instances still need their old bounds, even after the asset
        // itself was unloaded before the scene publication reached this binder.
        for id in &transitions.stopped_meshes {
            if let Some(old) = self.meshes.remove(id) {
                changes.old_bounds.insert(*id, old.bounds);
            }
        }
        for id in &transitions.started_meshes {
            self.meshes.insert(*id, MeshState::of(blas, id));
        }
        for id in usage.changed_meshes {
            if transitions.started_meshes.contains(id) {
                continue;
            }
            let Some(old) = self.meshes.get_mut(id) else {
                continue;
            };
            let state = MeshState::of(blas, id);
            if *old != state {
                changes.meshes.insert(*id);
                changes.old_bounds.insert(*id, old.bounds);
                *old = state;
            }
        }
    }

    fn check_material(
        &mut self,
        id: AssetId<StandardMaterial>,
        reseal: bool,
        (materials, images, extensions): (
            &StandardMaterialAssets,
            &RenderAssets<GpuImage>,
            Extensions<'_>,
        ),
        changes: &mut Changes,
    ) {
        let Some(material) = materials.get(&id) else {
            self.unseal(id);
            self.missing.insert(id);
            self.emitters.remove(&id);
            if self.materials.remove(&id).is_some() {
                // An unknown used material must fail closed.
                changes.materials.insert(id);
                changes.only_color_images = false;
                changes.global = true;
            }
            return;
        };
        self.missing.remove(&id);
        let fingerprint = materials.fingerprint(&id);
        if reseal
            || self
                .sealed
                .get(&id)
                .is_none_or(|s| s.fingerprint != fingerprint)
        {
            self.unseal(id);
            let sealed = seal(id, material, fingerprint, extensions);
            for image in sealed.images() {
                let entry = self
                    .images
                    .entry(image)
                    .or_insert_with(|| (image_state(images, Some(image)), HashSet::default()));
                entry.1.insert(id);
            }
            self.sealed.insert(id, sealed);
        }
        let state = self.sealed[&id].state(images);
        let old = self.materials.get(&id);
        if old != Some(&state) {
            changes.materials.insert(id);
            if let Some(previous) = old
                && state.is_color_update_from(previous)
            {
                changes.gained_emissive_detail |=
                    state.emissive_extent.cmpgt(previous.emissive_extent).any();
            } else {
                changes.only_color_images = false;
            }
            changes.global |= old.is_some_and(|m| m.emitter) || state.emitter;
        }
        if state.emitter {
            self.emitters.insert(id);
        } else {
            self.emitters.remove(&id);
        }
        self.materials.insert(id, state);
    }

    /// Materials that read an image whose state changed since it was last read.
    fn materials_of_changed_images(
        &mut self,
        images: &RenderAssets<GpuImage>,
    ) -> Vec<AssetId<StandardMaterial>> {
        let mut changed = Vec::new();
        for (&image, (state, users)) in &mut self.images {
            let now = image_state(images, Some(image));
            if *state != now {
                *state = now;
                changed.extend(users.iter().copied());
            }
        }
        changed
    }

    fn forget_material(&mut self, id: AssetId<StandardMaterial>) {
        self.unseal(id);
        self.materials.remove(&id);
        self.missing.remove(&id);
        self.emitters.remove(&id);
    }

    fn unseal(&mut self, id: AssetId<StandardMaterial>) {
        let Some(sealed) = self.sealed.remove(&id) else {
            return;
        };
        for image in sealed.images() {
            if let Some((_, users)) = self.images.get_mut(&image) {
                users.remove(&id);
                if users.is_empty() {
                    self.images.remove(&image);
                }
            }
        }
    }
}
