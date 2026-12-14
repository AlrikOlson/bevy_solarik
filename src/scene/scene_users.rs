//! Which scene slots use each mesh and material, kept as slot inputs change,
//! so a changed resource reaches its instances without a scan of the scene.
//! It also counts, per mesh, the users whose material needs any-hit tests:
//! the meshes that need an alpha-tested acceleration structure.
use bevy_asset::AssetId;
use bevy_mesh::Mesh;
use bevy_pbr::StandardMaterial;
use bevy_platform::collections::{HashMap, HashSet};

#[cfg(test)]
#[path = "scene_users_tests.rs"]
mod tests;

/// Resources that a slot's input names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Use {
    pub mesh: AssetId<Mesh>,
    pub material: AssetId<StandardMaterial>,
}

/// Resources that started or stopped being used since the last
/// [`SceneUsers::take_transitions`], with zero-crossings netted out.
#[derive(Default, Debug)]
pub(super) struct Transitions {
    pub started_meshes: HashSet<AssetId<Mesh>>,
    pub stopped_meshes: HashSet<AssetId<Mesh>>,
    pub started_materials: HashSet<AssetId<StandardMaterial>>,
    pub stopped_materials: HashSet<AssetId<StandardMaterial>>,
    /// Meshes that gained or lost their last user with an any-hit material.
    pub non_opaque_started: HashSet<AssetId<Mesh>>,
    pub non_opaque_stopped: HashSet<AssetId<Mesh>>,
}

#[derive(Default)]
pub(super) struct SceneUsers {
    slots: Vec<Option<Use>>,
    meshes: HashMap<AssetId<Mesh>, HashSet<u32>>,
    materials: HashMap<AssetId<StandardMaterial>, HashSet<u32>>,
    /// Per mesh, the users whose material needs any-hit tests.
    any_hit: HashMap<AssetId<Mesh>, u32>,
    /// Whether each used material needs any-hit tests, as counted.
    material_any_hit: HashMap<AssetId<StandardMaterial>, bool>,
    transitions: Transitions,
}

/// Record a count crossing zero, netting a stop against a start in the same
/// frame and the other way round.
fn cross<T: Copy + Eq + core::hash::Hash>(
    started: &mut HashSet<T>,
    stopped: &mut HashSet<T>,
    id: T,
    now_used: bool,
) {
    let (into, out_of) = if now_used {
        (started, stopped)
    } else {
        (stopped, started)
    };
    if !out_of.remove(&id) {
        into.insert(id);
    }
}

impl SceneUsers {
    /// Change the resources that `slot` uses. `any_hit` says whether a
    /// material needs any-hit tests; it is asked once per material while the
    /// material is in use.
    pub(super) fn set(
        &mut self,
        slot: u32,
        next: Option<Use>,
        any_hit: &impl Fn(AssetId<StandardMaterial>) -> bool,
    ) {
        let index = slot as usize;
        if self.slots.len() <= index {
            self.slots.resize(index + 1, None);
        }
        if self.slots[index] == next {
            return;
        }
        if let Some(old) = self.slots[index].take() {
            self.release(slot, old);
        }
        if let Some(next) = next {
            self.hold(slot, next, any_hit);
        }
        self.slots[index] = next;
    }

    fn hold(&mut self, slot: u32, used: Use, any_hit: &impl Fn(AssetId<StandardMaterial>) -> bool) {
        let mesh_users = self.meshes.entry(used.mesh).or_default();
        mesh_users.insert(slot);
        if mesh_users.len() == 1 {
            let t = &mut self.transitions;
            cross(
                &mut t.started_meshes,
                &mut t.stopped_meshes,
                used.mesh,
                true,
            );
        }
        let material_users = self.materials.entry(used.material).or_default();
        material_users.insert(slot);
        if material_users.len() == 1 {
            self.material_any_hit
                .insert(used.material, any_hit(used.material));
            let t = &mut self.transitions;
            cross(
                &mut t.started_materials,
                &mut t.stopped_materials,
                used.material,
                true,
            );
        }
        if self.material_any_hit[&used.material] {
            self.count_any_hit(used.mesh, true);
        }
    }

    fn release(&mut self, slot: u32, used: Use) {
        if self.material_any_hit[&used.material] {
            self.count_any_hit(used.mesh, false);
        }
        if let Some(users) = self.meshes.get_mut(&used.mesh) {
            users.remove(&slot);
            if users.is_empty() {
                self.meshes.remove(&used.mesh);
                let t = &mut self.transitions;
                cross(
                    &mut t.started_meshes,
                    &mut t.stopped_meshes,
                    used.mesh,
                    false,
                );
            }
        }
        if let Some(users) = self.materials.get_mut(&used.material) {
            users.remove(&slot);
            if users.is_empty() {
                self.materials.remove(&used.material);
                self.material_any_hit.remove(&used.material);
                let t = &mut self.transitions;
                cross(
                    &mut t.started_materials,
                    &mut t.stopped_materials,
                    used.material,
                    false,
                );
            }
        }
    }

    fn count_any_hit(&mut self, mesh: AssetId<Mesh>, add: bool) {
        let count = self.any_hit.entry(mesh).or_insert(0);
        if add {
            *count += 1;
        } else {
            *count -= 1;
        }
        let crossed = (add && *count == 1) || (!add && *count == 0);
        if *count == 0 {
            self.any_hit.remove(&mesh);
        }
        if crossed {
            let t = &mut self.transitions;
            cross(
                &mut t.non_opaque_started,
                &mut t.non_opaque_stopped,
                mesh,
                add,
            );
        }
    }

    /// Ask every used material again whether it needs any-hit tests, and move
    /// the counts of the materials whose answer changed.
    pub(super) fn refresh_any_hit(&mut self, any_hit: &impl Fn(AssetId<StandardMaterial>) -> bool) {
        let flipped: Vec<_> = self
            .material_any_hit
            .iter_mut()
            .filter_map(|(&material, needs)| {
                let now = any_hit(material);
                (core::mem::replace(needs, now) != now).then_some((material, now))
            })
            .collect();
        for (material, now) in flipped {
            let meshes: Vec<_> = self.materials[&material]
                .iter()
                .filter_map(|&slot| self.slots[slot as usize].map(|used| used.mesh))
                .collect();
            for mesh in meshes {
                self.count_any_hit(mesh, now);
            }
        }
    }

    pub(super) fn mesh_users(&self, mesh: &AssetId<Mesh>) -> impl Iterator<Item = u32> + '_ {
        self.meshes.get(mesh).into_iter().flatten().copied()
    }

    pub(super) fn material_users(
        &self,
        material: &AssetId<StandardMaterial>,
    ) -> impl Iterator<Item = u32> + '_ {
        self.materials.get(material).into_iter().flatten().copied()
    }

    /// Meshes with at least one user whose material needs any-hit tests.
    pub(super) fn non_opaque_meshes(&self) -> impl Iterator<Item = AssetId<Mesh>> + '_ {
        self.any_hit.keys().copied()
    }

    pub(super) fn is_non_opaque(&self, mesh: &AssetId<Mesh>) -> bool {
        self.any_hit.contains_key(mesh)
    }

    pub(super) fn take_transitions(&mut self) -> Transitions {
        core::mem::take(&mut self.transitions)
    }
}
