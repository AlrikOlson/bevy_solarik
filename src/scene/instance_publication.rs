//! Per-slot scene publication, shared by the full rebuild and the dirty-slot
//! update.
//!
//! What a slot publishes depends only on its own input and on the two
//! resources it names: its material's entry in the retained material table
//! and its mesh's retained source. The scene-wide values (transport flags,
//! mirrors, foliage, glass owners, closed bodies, emitters) are sums of
//! per-slot shares, and the TLAS order is the compact active list, which only
//! slots joining or leaving it change. So republishing just the dirty slots,
//! in ascending order, ends with the same rows, TLAS entries and scene-wide
//! values as republishing every slot in that order.
//!
//! A mesh's source is read once and kept until the mesh changes. The caller
//! names the changed meshes with [`Publication::dirty_slots`], which forgets
//! their sources and adds every user of them to the slots to publish.
use super::*;
use crate::scene::scene_users::SceneUsers;
use alloc::collections::BTreeMap;

#[cfg(test)]
#[path = "instance_publication_tests.rs"]
mod tests;

const INACTIVE: u32 = u32::MAX;

/// Where a mesh's vertices and indices live, as the mesh allocator reports them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct MeshSource {
    pub vertex_buffer: BufferId,
    pub vertex_offset: u32,
    pub vertex_words: u32,
    pub index_buffer: BufferId,
    pub index_offset: u32,
    pub triangle_count: u32,
}

/// The per-mesh facts publication reads: from the BLAS manager and the mesh
/// allocator in a scene, from a table in tests.
pub(super) trait MeshFacts {
    /// The mesh's buffers, or `None` while it has no BLAS or no allocation.
    fn source(&mut self, mesh: AssetId<Mesh>) -> Option<MeshSource>;
    /// Vertex colours punch holes in a closed body made of this mesh.
    fn partial_vertex_alpha(&self, mesh: AssetId<Mesh>) -> bool;
    /// World-space bounds of the mesh under `transform`.
    fn extents(&self, mesh: AssetId<Mesh>, transform: Affine3A) -> Option<(Vec3, Vec3)>;
    /// World-space emitting area and largest triangle area.
    fn world_areas(&self, mesh: AssetId<Mesh>, transform: Mat4) -> (f64, f32);
}

/// Binding-array positions of the buffers that kept mesh sources name. A
/// position is freed when no kept source names its buffer any more, so a
/// replaced slab buffer is not held, and the next new buffer takes the
/// lowest free position.
#[derive(Default)]
pub(super) struct BindingList {
    ids: Vec<Option<BufferId>>,
    sources: Vec<u32>,
    positions: HashMap<BufferId, u32>,
    free: alloc::collections::BTreeSet<u32>,
    revision: u64,
}
impl BindingList {
    fn acquire(&mut self, id: BufferId) -> u32 {
        if let Some(&position) = self.positions.get(&id) {
            self.sources[position as usize] += 1;
            return position;
        }
        self.revision += 1;
        let position = self.free.pop_first().unwrap_or_else(|| {
            self.ids.push(None);
            self.sources.push(0);
            u32::try_from(self.ids.len() - 1).expect("binding array length")
        });
        self.ids[position as usize] = Some(id);
        self.sources[position as usize] = 1;
        self.positions.insert(id, position);
        position
    }
    fn release(&mut self, position: u32) {
        let sources = &mut self.sources[position as usize];
        *sources -= 1;
        if *sources == 0
            && let Some(id) = self.ids[position as usize].take()
        {
            self.positions.remove(&id);
            self.free.insert(position);
            self.revision += 1;
        }
    }
    /// Each position's buffer; `None` for a free position.
    pub(super) fn ids(&self) -> &[Option<BufferId>] {
        &self.ids
    }
    /// Changes whenever a position gains or loses its buffer.
    pub(super) fn revision(&self) -> u64 {
        self.revision
    }
}

/// The material table a full publication builds: each material's row and
/// which materials blend. A thin variant of a closed body is appended the
/// first time a vertex-painted mesh uses it.
#[derive(Default)]
pub(super) struct MaterialTable {
    pub(super) ids: HashMap<AssetId<StandardMaterial>, u32, FixedHasher>,
    pub(super) blended: HashSet<AssetId<StandardMaterial>>,
    thin: HashMap<u32, u32>,
}
impl MaterialTable {
    fn thin_variant(&mut self, base: u32, storage: &mut SceneStorage) -> u32 {
        *self.thin.entry(base).or_insert_with(|| {
            let mut pane = storage.materials.get()[base as usize];
            pane.flags = (pane.flags & !MATERIAL_FLAG_SOLID_DIELECTRIC) | MATERIAL_FLAG_ALPHA_BLEND;
            let detail = storage.detail_parameters.get()[base as usize].clone();
            let variant = u32::try_from(storage.materials.get().len()).expect("material count");
            storage.materials.get_mut().push(pane);
            storage.detail_parameters.get_mut().push(detail);
            variant
        })
    }
}

/// Per transport bit, how many published slots carry it.
#[derive(Clone, Default, PartialEq, Debug)]
pub(super) struct TransportCounts([usize; 32]);
impl TransportCounts {
    fn add(&mut self, flags: u32) {
        for (bit, count) in self.0.iter_mut().enumerate() {
            *count += usize::from(flags & (1 << bit) != 0);
        }
    }
    fn remove(&mut self, flags: u32) {
        for (bit, count) in self.0.iter_mut().enumerate() {
            *count -= usize::from(flags & (1 << bit) != 0);
        }
    }
    fn flags(&self) -> u32 {
        self.0.iter().enumerate().fold(0, |flags, (bit, count)| {
            flags | if *count > 0 { 1 << bit } else { 0 }
        })
    }
}

/// An emissive slot's light source, before the alias table weighs it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Emitter {
    pub entity: SceneInstance,
    pub flux: f64,
    pub triangle_count: u32,
}

/// A slot's share of the scene-wide values, kept to withdraw it again.
#[derive(Clone, Debug, PartialEq)]
struct Share {
    mesh: AssetId<Mesh>,
    flags: u32,
    shadow_only: bool,
    mirror: bool,
    foliage: bool,
    glass: Option<Entity>,
}

/// The TLAS entry of one active slot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Descriptor {
    pub mesh: AssetId<Mesh>,
    pub transform: [f32; 12],
    pub slot: u32,
    pub mask: u8,
}

/// What publishing a frame's slots reads and writes besides the publication.
pub(super) struct Frame<'a, F: MeshFacts> {
    pub facts: &'a mut F,
    pub storage: &'a mut SceneStorage,
    pub glass_entities: &'a mut HashSet<Entity>,
    pub alpha_testing: bool,
    /// Rows whose transforms, geometry or material record changed, for the upload.
    pub transform_rows: Vec<u32>,
    pub geometry_rows: Vec<u32>,
    pub material_rows: Vec<u32>,
}

/// Directional and local lights of a frame, with their power estimates.
#[derive(Default)]
pub(super) struct Lights {
    pub directional: Vec<(Entity, GpuDirectionalLight, f64)>,
    pub local: Vec<(Entity, GpuLocalLight, f64, bool)>,
}

#[derive(Default)]
pub(super) struct Publication {
    pub(super) table: MaterialTable,
    sources: HashMap<AssetId<Mesh>, GpuInstanceGeometryIds>,
    pub(super) vertex_buffers: BindingList,
    pub(super) index_buffers: BindingList,
    shares: Vec<Option<Share>>,
    active: Vec<u32>,
    position: Vec<u32>,
    changed: Vec<u32>,
    transport: TransportCounts,
    shadow_only: usize,
    mirrors: usize,
    foliage: usize,
    glass: HashMap<Entity, u32>,
    solids: BTreeMap<u32, (Vec3, Vec3)>,
    emitters: BTreeMap<u32, Emitter>,
    solids_changed: bool,
    emitters_changed: bool,
    medium: super::super::medium_index::MediumIndex,
}

impl Publication {
    /// Start a full rebuild: the given table, no sources, no shares. The
    /// active list keeps its order, so every slot that stays published keeps
    /// its TLAS address.
    pub(super) fn reset(&mut self, table: MaterialTable, glass_entities: &mut HashSet<Entity>) {
        self.table = table;
        self.sources.clear();
        self.vertex_buffers = BindingList::default();
        self.index_buffers = BindingList::default();
        self.shares.iter_mut().for_each(|share| *share = None);
        self.transport = TransportCounts::default();
        self.shadow_only = 0;
        self.mirrors = 0;
        self.foliage = 0;
        self.glass.clear();
        glass_entities.clear();
        self.solids.clear();
        self.emitters.clear();
        self.solids_changed = true;
        self.emitters_changed = true;
        self.changed.extend(0..self.active.len() as u32);
    }

    /// The mesh's buffers must be read again: release its binding positions.
    fn forget_source(&mut self, mesh: &AssetId<Mesh>) {
        if let Some(source) = self.sources.remove(mesh) {
            self.vertex_buffers.release(source.vertex_buffer_id);
            self.index_buffers.release(source.index_buffer_id);
        }
    }

    /// The slots a dirty-slot update publishes, ascending: those whose input
    /// changed and every user of a changed mesh, whose source is read again.
    pub(super) fn dirty_slots<'a>(
        &mut self,
        changed_inputs: impl Iterator<Item = u32>,
        changed_meshes: impl Iterator<Item = &'a AssetId<Mesh>>,
        users: &SceneUsers,
    ) -> Vec<u32> {
        let mut dirty: Vec<u32> = changed_inputs.collect();
        for mesh in changed_meshes {
            self.forget_source(mesh);
            dirty.extend(users.mesh_users(mesh));
        }
        dirty.sort_unstable();
        dirty.dedup();
        dirty
    }

    /// Withdraw a slot that left the scene.
    pub(super) fn remove(&mut self, slot: u32, glass_entities: &mut HashSet<Entity>) {
        self.withdraw(slot, glass_entities);
        self.deactivate(slot);
    }

    /// Publish one slot from its input: rows, share and TLAS membership. Its
    /// transforms are written when its input changed or it was not published.
    pub(super) fn publish<F: MeshFacts>(
        &mut self,
        slot: u32,
        input: &RayInstanceInput,
        frame: &mut Frame<'_, F>,
        input_changed: bool,
    ) {
        let write_transform = input_changed || !self.is_active(slot);
        self.withdraw(slot, frame.glass_entities);
        let Some((material_id, material)) = self.material(input, frame) else {
            return self.deactivate(slot);
        };
        let Some(geometry) = self.source(input.mesh, frame.facts) else {
            return self.deactivate(slot);
        };
        let geometry = self.add_share(slot, input, &material, geometry, frame);
        let index = slot as usize;
        let storage = &mut *frame.storage;
        let changed = publication_rows::write(
            index,
            input,
            (&geometry, material_id),
            (
                storage.transforms.get_mut(),
                storage.previous_frame_transforms.get_mut(),
                storage.geometry_ids.get_mut(),
                storage.material_ids.get_mut(),
            ),
            write_transform,
        );
        if write_transform {
            frame.transform_rows.push(slot);
        }
        if changed.geometry {
            frame.geometry_rows.push(slot);
        }
        if changed.material {
            frame.material_rows.push(slot);
        }
        self.activate(slot);
    }

    fn material<F: MeshFacts>(
        &mut self,
        input: &RayInstanceInput,
        frame: &mut Frame<'_, F>,
    ) -> Option<(u32, GpuMaterial)> {
        let mut id = *self.table.ids.get(&input.material)?;
        // A shared Blend material can cover one mesh completely while vertex
        // paint punches holes in another. Only a fully covered body encloses a medium.
        if frame.facts.partial_vertex_alpha(input.mesh)
            && self.table.blended.contains(&input.material)
            && frame
                .storage
                .materials
                .get()
                .get(id as usize)
                .is_some_and(|m| m.flags & MATERIAL_FLAG_SOLID_DIELECTRIC != 0)
        {
            id = self.table.thin_variant(id, frame.storage);
        }
        let material = *frame.storage.materials.get().get(id as usize)?;
        Some((id, material))
    }

    fn source<F: MeshFacts>(
        &mut self,
        mesh: AssetId<Mesh>,
        facts: &mut F,
    ) -> Option<GpuInstanceGeometryIds> {
        if let Some(geometry) = self.sources.get(&mesh) {
            return Some(geometry.clone());
        }
        let source = facts.source(mesh)?;
        let geometry = GpuInstanceGeometryIds {
            vertex_buffer_id: self.vertex_buffers.acquire(source.vertex_buffer),
            vertex_buffer_offset: source.vertex_offset,
            vertex_stride_words: source.vertex_words,
            index_buffer_id: self.index_buffers.acquire(source.index_buffer),
            index_buffer_offset: source.index_offset,
            triangle_count: source.triangle_count,
            ..Default::default()
        };
        self.sources.insert(mesh, geometry.clone());
        Some(geometry)
    }

    /// Add the slot's share and return its geometry row, with the emitter's
    /// area when it emits. The alias table sets the light probability later.
    fn add_share<F: MeshFacts>(
        &mut self,
        slot: u32,
        input: &RayInstanceInput,
        material: &GpuMaterial,
        geometry: GpuInstanceGeometryIds,
        frame: &mut Frame<'_, F>,
    ) -> GpuInstanceGeometryIds {
        assert!(slot < (1 << 24), "TLAS custom slot capacity");
        if input.shadow_only {
            self.shadow_only += 1;
        } else if material.flags & MATERIAL_FLAG_SOLID_DIELECTRIC != 0 {
            let extents = frame
                .facts
                .extents(input.mesh, input.transform)
                .unwrap_or((Vec3::splat(-f32::MAX), Vec3::splat(f32::MAX)));
            self.solids.insert(slot, extents);
            self.solids_changed = true;
        }
        self.transport.add(material.flags);
        let share = Share {
            mesh: input.mesh,
            flags: material.flags,
            shadow_only: input.shadow_only,
            mirror: material.mirror_candidate(input.shadow_only),
            foliage: frame.alpha_testing && (material.flags >> 16) != 0,
            glass: (!input.shadow_only
                && frame.alpha_testing
                && material.flags & COMPOSITED_MATERIALS != 0)
                .then_some(input.entity.entity),
        };
        self.mirrors += usize::from(share.mirror);
        self.foliage += usize::from(share.foliage);
        if let Some(entity) = share.glass {
            let owners = self.glass.entry(entity).or_insert(0);
            *owners += 1;
            if *owners == 1 {
                frame.glass_entities.insert(entity);
            }
        }
        self.store_share(slot, share);
        if input.shadow_only || material.emissive == Vec3::ZERO {
            return geometry;
        }
        // Texture-average emission is not available on the CPU. The
        // material factor is a power estimate; PDFs remain exact.
        let (area, max_triangle_area) = frame
            .facts
            .world_areas(input.mesh, Mat4::from(input.transform));
        self.emitters.insert(
            slot,
            Emitter {
                entity: input.entity,
                flux: emitter_flux(material, area),
                triangle_count: geometry.triangle_count,
            },
        );
        self.emitters_changed = true;
        GpuInstanceGeometryIds {
            light_probability: frame.storage.geometry_ids.get()[slot as usize].light_probability,
            emitter_area: area as f32,
            max_triangle_area,
            ..geometry
        }
    }

    fn store_share(&mut self, slot: u32, share: Share) {
        let index = slot as usize;
        if self.shares.len() <= index {
            self.shares.resize(index + 1, None);
        }
        self.shares[index] = Some(share);
    }

    fn withdraw(&mut self, slot: u32, glass_entities: &mut HashSet<Entity>) {
        let Some(share) = self.shares.get_mut(slot as usize).and_then(Option::take) else {
            return;
        };
        self.transport.remove(share.flags);
        self.shadow_only -= usize::from(share.shadow_only);
        self.mirrors -= usize::from(share.mirror);
        self.foliage -= usize::from(share.foliage);
        if let Some(entity) = share.glass
            && let Some(owners) = self.glass.get_mut(&entity)
        {
            *owners -= 1;
            if *owners == 0 {
                self.glass.remove(&entity);
                glass_entities.remove(&entity);
            }
        }
        if self.solids.remove(&slot).is_some() {
            self.solids_changed = true;
        }
        if self.emitters.remove(&slot).is_some() {
            self.emitters_changed = true;
        }
    }

    fn activate(&mut self, slot: u32) {
        let index = slot as usize;
        if self.position.len() <= index {
            self.position.resize(index + 1, INACTIVE);
        }
        let address = match self.position[index] {
            INACTIVE => {
                let address = u32::try_from(self.active.len()).expect("TLAS address");
                self.active.push(slot);
                self.position[index] = address;
                address
            }
            address => address,
        };
        self.changed.push(address);
    }

    fn deactivate(&mut self, slot: u32) {
        let Some(&address) = self.position.get(slot as usize).filter(|&&a| a != INACTIVE) else {
            return;
        };
        self.position[slot as usize] = INACTIVE;
        let last = u32::try_from(self.active.len() - 1).expect("TLAS address");
        self.active.swap_remove(address as usize);
        if let Some(&moved) = self.active.get(address as usize) {
            self.position[moved as usize] = address;
            self.changed.push(address);
        }
        self.changed.push(last);
    }

    /// The compact TLAS order: each address's slot.
    pub(super) fn active(&self) -> &[u32] {
        &self.active
    }

    pub(super) fn is_active(&self, slot: u32) -> bool {
        self.position
            .get(slot as usize)
            .is_some_and(|&address| address != INACTIVE)
    }

    /// Transport flags of every published material, with the shadow-only bit.
    pub(super) fn transport_flags(&self) -> u32 {
        self.transport.flags()
            | if self.shadow_only > 0 {
                SCENE_HAS_SHADOW_ONLY
            } else {
                0
            }
    }

    pub(super) fn has_mirror(&self) -> bool {
        self.mirrors != 0
    }

    pub(super) fn has_foliage(&self) -> bool {
        self.foliage != 0
    }

    /// Closed bodies: the indexed ones and the bounds around all of them.
    pub(super) fn medium(&self) -> (&super::super::medium_index::MediumIndex, Vec3, Vec3) {
        let (min, max) = self.solids.values().fold(
            (Vec3::splat(f32::MAX), Vec3::splat(-f32::MAX)),
            |(min, max), (lower, upper)| (min.min(*lower), max.max(*upper)),
        );
        (&self.medium, min, max)
    }

    /// The TLAS addresses whose entry changed since the last call, in
    /// ascending order, with their new entries (`None` past the active end).
    pub(super) fn take_tlas_changes(
        &mut self,
        transforms: &[Mat4],
    ) -> Vec<(u32, Option<Descriptor>)> {
        if core::mem::take(&mut self.solids_changed) {
            self.index_solids();
        }
        let mut changed = core::mem::take(&mut self.changed);
        changed.sort_unstable();
        changed.dedup();
        let indexed = &self.medium.bodies[..self.medium.indexed_count()];
        changed
            .into_iter()
            .map(|address| {
                let descriptor = self.active.get(address as usize).map(|&slot| {
                    let share = self.shares[slot as usize]
                        .as_ref()
                        .expect("an active slot has a share");
                    Descriptor {
                        mesh: share.mesh,
                        transform: tlas_transform(&transforms[slot as usize]),
                        slot,
                        mask: super::super::medium_index::mask(
                            slot,
                            share.shadow_only,
                            instance_mask(share.flags),
                            indexed,
                        ),
                    }
                });
                (address, descriptor)
            })
            .collect()
    }

    /// Rebuild the closed-body index; the bodies' masks may all change.
    fn index_solids(&mut self) {
        self.medium = super::super::medium_index::MediumIndex::default();
        for (&slot, &(lower, upper)) in &self.solids {
            self.medium.add(slot, lower, upper);
            if let Some(&address) = self.position.get(slot as usize) {
                self.changed.push(address);
            }
        }
    }

    /// Each kept mesh source.
    #[cfg(test)]
    pub(super) fn sources(
        &self,
    ) -> impl Iterator<Item = (&AssetId<Mesh>, &GpuInstanceGeometryIds)> {
        self.sources.iter()
    }

    /// Whether the emitters changed since the last light publication.
    pub(super) fn emitters_changed(&self) -> bool {
        self.emitters_changed
    }

    /// Publish every light source in shader order: emitters by slot, then
    /// directional, then local lights; weigh them with the alias table and
    /// write each emitter's probability into its geometry row. Returns
    /// whether the light list's owners changed since the previous frame.
    pub(super) fn publish_lights(
        &mut self,
        lights: &Lights,
        storage: &mut SceneStorage,
        previous_owners: &mut Vec<SceneInstance>,
        geometry_rows: &mut Vec<u32>,
    ) -> bool {
        self.emitters_changed = false;
        let sources = storage.light_sources.get_mut();
        sources.clear();
        let directional = storage.directional_lights.get_mut();
        directional.clear();
        let local = storage.local_lights.get_mut();
        local.clear();
        let mut fluxes = Vec::with_capacity(self.emitters.len() + lights.directional.len());
        let mut owners = Vec::with_capacity(fluxes.capacity() + lights.local.len());
        for (&slot, emitter) in &self.emitters {
            sources.push(GpuLightSource::new_emissive_mesh_light(
                slot,
                emitter.triangle_count,
            ));
            fluxes.push(emitter.flux);
            owners.push(emitter.entity);
        }
        for (entity, light, flux) in &lights.directional {
            let id = u32::try_from(directional.len()).expect("directional light count");
            directional.push(light.clone());
            sources.push(GpuLightSource::new_directional_light(id));
            fluxes.push(*flux);
            owners.push((*entity).into());
        }
        for (entity, light, flux, spot) in &lights.local {
            let id = u32::try_from(local.len()).expect("local light count");
            local.push(*light);
            sources.push(if *spot {
                GpuLightSource::new_spot_light(id)
            } else {
                GpuLightSource::new_point_light(id)
            });
            fluxes.push(*flux);
            owners.push((*entity).into());
        }
        assert!(
            sources.len() <= u16::MAX as usize,
            "Too many light sources in the scene, maximum is 65535."
        );
        let ids: HashMap<SceneInstance, u32> = owners
            .iter()
            .enumerate()
            .map(|(id, &owner)| (owner, id as u32))
            .collect();
        let translations = storage.previous_frame_light_id_translations.get_mut();
        translations.clear();
        translations.extend(previous_owners.iter().map(|owner| {
            ids.get(owner)
                .copied()
                .unwrap_or(LIGHT_NOT_PRESENT_THIS_FRAME)
        }));
        for (source, bin) in sources.iter_mut().zip(build_alias_table(&fluxes)) {
            source.selection_probability = bin.probability;
            source.alias_threshold = bin.threshold;
            source.alias_index = bin.alias;
            if source.kind & 1 == 0 {
                publication_rows::set_light_probability(
                    source.id as usize,
                    bin.probability,
                    storage.geometry_ids.get_mut(),
                    geometry_rows,
                );
            }
        }
        let settle = *previous_owners != owners;
        *previous_owners = owners;
        settle
    }
}

/// A power estimate of an emissive surface of `area` square metres.
fn emitter_flux(material: &GpuMaterial, area: f64) -> f64 {
    // A double-sided material emits from both faces of each triangle
    // (`emits_toward` in raytracing_scene_bindings.wesl).
    let emitting_faces = if material.flags & MATERIAL_FLAG_DOUBLE_SIDED != 0 {
        2.0
    } else {
        1.0
    };
    let cone = if material.emission_cone.w > 0.0 {
        let radius = f64::from(material.emission_cone.w);
        radius * radius / (1.0 + radius * radius)
    } else {
        1.0
    };
    luminance(material.emissive) * area * emitting_faces * f64::from(PI) * cone
}
