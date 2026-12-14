//! The dirty-slot update against a full rebuild from the same inputs.
use super::*;
use bevy_asset::uuid::Uuid;

/// xorshift64*: a failing sequence replays from its seed.
struct Random(u64);
impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn chance(&mut self, percent: usize) -> bool {
        self.below(100) < percent
    }
    fn coordinate(&mut self) -> f32 {
        self.below(2001) as f32 / 10.0 - 100.0
    }
}

const MESHES: usize = 12;
const MATERIALS: usize = 10;

fn mesh(n: usize) -> AssetId<Mesh> {
    AssetId::from(Uuid::from_u128(n as u128 + 1))
}
fn mesh_number(id: AssetId<Mesh>) -> usize {
    match id {
        AssetId::Uuid { uuid } => uuid.as_u128() as usize - 1,
        AssetId::Index { .. } => unreachable!("test meshes are named by number"),
    }
}
fn material(n: usize) -> AssetId<StandardMaterial> {
    AssetId::from(Uuid::from_u128(n as u128 + 1000))
}
fn material_number(id: AssetId<StandardMaterial>) -> usize {
    match id {
        AssetId::Uuid { uuid } => uuid.as_u128() as usize - 1000,
        AssetId::Index { .. } => unreachable!("test materials are named by number"),
    }
}

#[derive(Clone)]
struct FakeMesh {
    source: Option<MeshSource>,
    partial: bool,
    size: f32,
    area: f64,
}

struct Facts<'a>(&'a [FakeMesh]);
impl MeshFacts for Facts<'_> {
    fn source(&mut self, id: AssetId<Mesh>) -> Option<MeshSource> {
        self.0[mesh_number(id)].source
    }
    fn partial_vertex_alpha(&self, id: AssetId<Mesh>) -> bool {
        self.0[mesh_number(id)].partial
    }
    fn extents(&self, id: AssetId<Mesh>, transform: Affine3A) -> Option<(Vec3, Vec3)> {
        let centre = Vec3::from(transform.translation);
        let size = Vec3::splat(self.0[mesh_number(id)].size);
        Some((centre - size, centre + size))
    }
    fn world_areas(&self, id: AssetId<Mesh>, transform: Mat4) -> (f64, f32) {
        let area = self.0[mesh_number(id)].area * (1.0 + f64::from(transform.w_axis.x.abs()));
        (area, area as f32 / 8.0)
    }
}

#[derive(Clone, Copy)]
struct FakeMaterial {
    gpu: GpuMaterial,
    blend: bool,
    ready: bool,
}

/// Material behaviours the scene distinguishes: opaque, cut-out foliage,
/// a thin pane, a closed glass body, an emitter, a mirror, an unsupported blend.
fn gpu_material(kind: usize, tint: f32) -> GpuMaterial {
    let flags = [
        MATERIAL_FLAG_OPAQUE,
        MATERIAL_FLAG_ALPHA_MASK | MATERIAL_FLAG_DOUBLE_SIDED | (300 << 16),
        MATERIAL_FLAG_ALPHA_BLEND,
        MATERIAL_FLAG_SOLID_DIELECTRIC,
        MATERIAL_FLAG_OPAQUE | MATERIAL_FLAG_DOUBLE_SIDED,
        MATERIAL_FLAG_OPAQUE,
        MATERIAL_FLAG_DIFFUSE_BLEND,
    ][kind % 7];
    GpuMaterial {
        normal_map_texture_id: TEXTURE_MAP_NONE,
        base_color_texture_id: TEXTURE_MAP_NONE,
        emissive_texture_id: TEXTURE_MAP_NONE,
        metallic_roughness_texture_id: TEXTURE_MAP_NONE,
        base_color: Vec3::splat(tint),
        perceptual_roughness: 0.5,
        emissive: if kind % 7 == 4 {
            Vec3::new(tint, 1.0, 2.0)
        } else {
            Vec3::ZERO
        },
        metallic: if kind % 7 == 5 { 1.0 } else { 0.0 },
        alpha_cutoff: 0.5,
        flags,
        base_color_alpha: 1.0,
        reflectance: 0.5,
        emission_cone: if kind % 3 == 0 { Vec4::W } else { Vec4::ZERO },
        gaussian: Vec4::ZERO,
        medium: Vec4::W,
        anisotropy: 0.0,
    }
}

struct Scene {
    meshes: Vec<FakeMesh>,
    materials: Vec<FakeMaterial>,
    vertex_buffers: [BufferId; 3],
    index_buffers: [BufferId; 2],
    inputs: BTreeMap<u32, RayInstanceInput>,
    free: Vec<u32>,
    retiring: Vec<u32>,
    capacity: u32,
    owners: u64,
    lights: Lights,
}

impl Scene {
    fn new(random: &mut Random) -> Self {
        let mut scene = Self {
            meshes: Vec::new(),
            materials: Vec::new(),
            vertex_buffers: [BufferId::new(), BufferId::new(), BufferId::new()],
            index_buffers: [BufferId::new(), BufferId::new()],
            inputs: BTreeMap::new(),
            free: Vec::new(),
            retiring: Vec::new(),
            capacity: 0,
            owners: 0,
            lights: Lights::default(),
        };
        scene.meshes = (0..MESHES).map(|_| scene.fake_mesh(random)).collect();
        scene.materials = (0..MATERIALS)
            .map(|kind| FakeMaterial {
                gpu: gpu_material(kind, 0.25),
                blend: kind % 7 == 3 && kind < 7,
                ready: kind != 8,
            })
            .collect();
        scene.set_lights(1.0);
        scene
    }
    fn fake_mesh(&self, random: &mut Random) -> FakeMesh {
        FakeMesh {
            source: (!random.chance(15)).then(|| MeshSource {
                vertex_buffer: self.vertex_buffers[random.below(3)],
                vertex_offset: random.below(64) as u32 * 16,
                vertex_words: 8 + random.below(3) as u32 * 4,
                index_buffer: self.index_buffers[random.below(2)],
                index_offset: random.below(64) as u32 * 3,
                triangle_count: 1 + random.below(40) as u32,
            }),
            partial: random.chance(30),
            size: 0.5 + random.below(4) as f32,
            area: 1.0 + random.below(9) as f64,
        }
    }
    fn set_lights(&mut self, strength: f32) {
        let sun = GpuDirectionalLight {
            direction_to_light: Vec3::Y,
            cos_theta_max: 0.99,
            luminance: Vec3::splat(strength),
            inverse_pdf: 1.0,
        };
        let lamp = GpuLocalLight::default();
        self.lights = Lights {
            directional: vec![(Entity::from_bits(9_000), sun, f64::from(strength) * 3.0)],
            local: vec![(Entity::from_bits(9_001), lamp, 2.0, false)],
        };
    }
    fn live(&self, random: &mut Random) -> Option<u32> {
        (!self.inputs.is_empty()).then(|| {
            *self
                .inputs
                .keys()
                .nth(random.below(self.inputs.len()))
                .unwrap()
        })
    }
    fn input(&mut self, random: &mut Random) -> RayInstanceInput {
        self.owners += 1;
        let transform = Affine3A::from_translation(Vec3::new(
            random.coordinate(),
            random.coordinate(),
            random.coordinate(),
        ));
        RayInstanceInput {
            entity: SceneInstance {
                entity: Entity::from_bits(self.owners),
                part: random.below(3) as u32,
            },
            shadow_only: random.chance(10),
            mesh: mesh(random.below(MESHES)),
            material: material(random.below(MATERIALS)),
            transform,
            previous: transform,
        }
    }
    fn users(&self, id: AssetId<Mesh>) -> impl Iterator<Item = u32> + '_ {
        self.inputs
            .iter()
            .filter(move |(_, input)| input.mesh == id)
            .map(|(&slot, _)| slot)
    }
}

/// One frame's edits, as the scene's inputs and resources report them.
#[derive(Default)]
struct Edits {
    removed: Vec<u32>,
    dirty: Vec<u32>,
    meshes: Vec<AssetId<Mesh>>,
    material_table: bool,
    lights: bool,
}

fn edit(scene: &mut Scene, random: &mut Random) -> Edits {
    let mut edits = Edits::default();
    scene.free.append(&mut scene.retiring);
    let count = if random.chance(10) {
        0
    } else {
        1 + random.below(6)
    };
    for _ in 0..count {
        match random.below(10) {
            0 | 1 => {
                let slot = scene.free.pop().unwrap_or_else(|| {
                    scene.capacity += 1;
                    scene.capacity - 1
                });
                let input = scene.input(random);
                scene.inputs.insert(slot, input);
                edits.dirty.push(slot);
            }
            2 => {
                if let Some(slot) = scene.live(random) {
                    scene.inputs.remove(&slot);
                    scene.retiring.push(slot);
                    edits.removed.push(slot);
                }
            }
            3 => {
                if let Some(slot) = scene.live(random) {
                    let input = scene.inputs.get_mut(&slot).unwrap();
                    input.previous = input.transform;
                    input.transform = Affine3A::from_translation(Vec3::new(
                        random.coordinate(),
                        0.0,
                        random.coordinate(),
                    ));
                    edits.dirty.push(slot);
                }
            }
            4 => {
                if let Some(slot) = scene.live(random) {
                    let input = scene.inputs.get_mut(&slot).unwrap();
                    input.previous = input.transform;
                    edits.dirty.push(slot);
                }
            }
            5 => {
                if let Some(slot) = scene.live(random) {
                    scene.inputs.get_mut(&slot).unwrap().material =
                        material(random.below(MATERIALS));
                    edits.dirty.push(slot);
                }
            }
            6 => {
                if let Some(slot) = scene.live(random) {
                    scene.inputs.get_mut(&slot).unwrap().mesh = mesh(random.below(MESHES));
                    edits.dirty.push(slot);
                }
            }
            7 => {
                let n = random.below(MATERIALS);
                let changed = &mut scene.materials[n];
                match random.below(3) {
                    0 => changed.gpu = gpu_material(random.below(7), random.below(4) as f32),
                    1 => changed.ready = !changed.ready,
                    _ => changed.blend = !changed.blend,
                }
                edits.material_table = true;
            }
            8 => {
                let n = random.below(MESHES);
                scene.meshes[n] = scene.fake_mesh(random);
                edits.meshes.push(mesh(n));
                let users: Vec<_> = scene.users(mesh(n)).collect();
                edits.dirty.extend(users);
            }
            _ => {
                scene.set_lights(1.0 + random.below(5) as f32);
                edits.lights = true;
            }
        }
    }
    edits.removed.sort_unstable();
    edits.removed.dedup();
    edits.dirty.sort_unstable();
    edits.dirty.dedup();
    edits.dirty.retain(|slot| scene.inputs.contains_key(slot));
    edits
}

#[derive(Default)]
struct Side {
    publication: Publication,
    storage: SceneStorage,
    glass: HashSet<Entity>,
    owners: Vec<SceneInstance>,
    tlas: Vec<Option<Descriptor>>,
    /// The light list's owners changed last frame: publish its translations again.
    settle: bool,
}

impl Side {
    fn table(&mut self, scene: &Scene) -> MaterialTable {
        self.storage.materials.get_mut().clear();
        self.storage.detail_parameters.get_mut().clear();
        let mut table = MaterialTable::default();
        for (n, fake) in scene.materials.iter().enumerate() {
            if !fake.ready {
                continue;
            }
            let id = self.storage.materials.get().len() as u32;
            table.ids.insert(material(n), id);
            if fake.blend {
                table.blended.insert(material(n));
            }
            self.storage.materials.get_mut().push(fake.gpu);
            self.storage
                .detail_parameters
                .get_mut()
                .push(GpuSurfaceDetail {
                    textures: UVec4::splat(n as u32),
                    ..Default::default()
                });
        }
        table
    }
    fn grow(&mut self, capacity: u32) {
        let capacity = capacity as usize;
        let storage = &mut self.storage;
        storage
            .transforms
            .get_mut()
            .resize(capacity, Mat4::IDENTITY);
        storage
            .previous_frame_transforms
            .get_mut()
            .resize(capacity, Mat4::IDENTITY);
        storage
            .geometry_ids
            .get_mut()
            .resize(capacity, GpuInstanceGeometryIds::default());
        storage.material_ids.get_mut().resize(capacity, 0);
        if self.tlas.len() < capacity {
            self.tlas.resize(capacity, None);
        }
    }
    /// Publish one frame; returns how many TLAS entries and rows changed.
    fn frame(&mut self, scene: &Scene, edits: &Edits, full: bool) -> (usize, usize) {
        self.grow(scene.capacity);
        for &slot in &edits.removed {
            self.publication.remove(slot, &mut self.glass);
        }
        let mut facts = Facts(&scene.meshes);
        if full {
            let table = self.table(scene);
            self.publication.reset(table, &mut self.glass);
        } else {
            for &id in &edits.meshes {
                self.publication.forget_source(&id);
            }
        }
        let mut frame = Frame {
            facts: &mut facts,
            storage: &mut self.storage,
            glass_entities: &mut self.glass,
            alpha_testing: true,
            geometry_rows: Vec::new(),
            material_rows: Vec::new(),
        };
        if full {
            for (&slot, input) in &scene.inputs {
                self.publication.publish(slot, input, &mut frame, true);
            }
        } else {
            for &slot in &edits.dirty {
                self.publication
                    .publish(slot, &scene.inputs[&slot], &mut frame, true);
            }
        }
        let mut rows = frame.geometry_rows;
        let material_rows = frame.material_rows.len();
        if full || edits.lights || self.settle || self.publication.emitters_changed() {
            self.settle = self.publication.publish_lights(
                &scene.lights,
                &mut self.storage,
                &mut self.owners,
                &mut rows,
            );
        }
        let changes = self
            .publication
            .take_tlas_changes(self.storage.transforms.get());
        let tlas_changes = changes.len();
        for (address, descriptor) in changes {
            self.tlas[address as usize] = descriptor;
        }
        (tlas_changes, rows.len() + material_rows)
    }
    fn geometry(&self, slot: u32) -> (BufferId, BufferId, [u32; 9]) {
        let row = &self.storage.geometry_ids.get()[slot as usize];
        (
            self.publication.vertex_buffers.ids()[row.vertex_buffer_id as usize],
            self.publication.index_buffers.ids()[row.index_buffer_id as usize],
            [
                row.vertex_buffer_offset,
                row.vertex_stride_words,
                row.index_buffer_offset,
                row.triangle_count,
                row.light_probability.to_bits(),
                row.emitter_area.to_bits(),
                row.max_triangle_area.to_bits(),
                0,
                0,
            ],
        )
    }
    fn material(&self, slot: u32) -> (GpuMaterial, UVec4) {
        let id = self.storage.material_ids.get()[slot as usize] as usize;
        (
            self.storage.materials.get()[id],
            self.storage.detail_parameters.get()[id].textures,
        )
    }
}

fn lights(side: &Side) -> Vec<[u32; 5]> {
    side.storage
        .light_sources
        .get()
        .iter()
        .map(|s| {
            [
                s.kind,
                s.id,
                s.selection_probability.to_bits(),
                s.alias_threshold.to_bits(),
                s.alias_index,
            ]
        })
        .collect()
}

fn assert_same(update: &Side, rebuild: &Side, scene: &Scene, frame: usize) {
    let (a, b) = (&update.publication, &rebuild.publication);
    assert_eq!(a.active(), b.active(), "frame {frame}: TLAS order");
    for &slot in a.active() {
        let (s, t) = (slot as usize, &update.storage);
        let r = &rebuild.storage;
        assert_eq!(
            t.transforms.get()[s],
            r.transforms.get()[s],
            "frame {frame} slot {slot}"
        );
        assert_eq!(
            t.previous_frame_transforms.get()[s],
            r.previous_frame_transforms.get()[s],
            "frame {frame} slot {slot}: previous transform"
        );
        assert_eq!(
            update.geometry(slot),
            rebuild.geometry(slot),
            "frame {frame} slot {slot}"
        );
        assert_eq!(
            update.material(slot),
            rebuild.material(slot),
            "frame {frame} slot {slot}"
        );
        let input = &scene.inputs[&slot];
        assert_eq!(t.transforms.get()[s], Mat4::from(input.transform));
        assert_eq!(
            t.previous_frame_transforms.get()[s],
            Mat4::from(input.previous)
        );
    }
    assert_eq!(update.tlas, rebuild.tlas, "frame {frame}: TLAS entries");
    for (address, entry) in update.tlas.iter().enumerate() {
        assert_eq!(entry.map(|e| e.slot), a.active().get(address).copied());
    }
    assert_eq!(a.transport_flags(), b.transport_flags(), "frame {frame}");
    assert_eq!(a.has_mirror(), b.has_mirror(), "frame {frame}");
    assert_eq!(a.has_foliage(), b.has_foliage(), "frame {frame}");
    assert_eq!(update.glass, rebuild.glass, "frame {frame}: glass owners");
    let (am, amin, amax) = a.medium();
    let (bm, bmin, bmax) = b.medium();
    assert_eq!(
        (amin, amax),
        (bmin, bmax),
        "frame {frame}: closed body bounds"
    );
    assert_eq!(am.indexed_count(), bm.indexed_count(), "frame {frame}");
    for (x, y) in am.bodies.iter().zip(&bm.bodies).take(am.indexed_count()) {
        assert_eq!((x.lower, x.upper), (y.lower, y.upper), "frame {frame}");
    }
    assert_eq!(
        lights(update),
        lights(rebuild),
        "frame {frame}: light sources"
    );
    assert_eq!(update.owners, rebuild.owners, "frame {frame}: light owners");
    assert_eq!(
        update.storage.previous_frame_light_id_translations.get(),
        rebuild.storage.previous_frame_light_id_translations.get(),
        "frame {frame}: light id translations"
    );
}

/// Every slot that can publish is active, and nothing else is.
fn assert_membership(side: &Side, scene: &Scene) {
    for (&slot, input) in &scene.inputs {
        let ready = scene.materials[material_number(input.material)].ready;
        let source = scene.meshes[mesh_number(input.mesh)].source.is_some();
        assert_eq!(
            side.publication.is_active(slot),
            ready && source,
            "slot {slot}"
        );
    }
    assert!(
        side.publication
            .active()
            .iter()
            .all(|slot| scene.inputs.contains_key(slot))
    );
}

#[test]
fn dirty_slot_updates_equal_a_full_rebuild_through_random_edits() {
    for seed in 1..=40u64 {
        let mut random = Random(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let mut scene = Scene::new(&mut random);
        let (mut update, mut rebuild) = (Side::default(), Side::default());
        for frame in 0..60 {
            let edits = edit(&mut scene, &mut random);
            // A change to the material table takes the full path.
            update.frame(&scene, &edits, frame == 0 || edits.material_table);
            rebuild.frame(&scene, &edits, true);
            assert_same(&update, &rebuild, &scene, frame);
            assert_membership(&update, &scene);
        }
    }
}

#[test]
fn a_frame_without_changes_publishes_no_tlas_entry_and_no_row() {
    let mut random = Random(7);
    let mut scene = Scene::new(&mut random);
    let mut side = Side::default();
    for frame in 0..20 {
        let edits = edit(&mut scene, &mut random);
        side.frame(&scene, &edits, frame == 0 || edits.material_table);
    }
    assert!(!side.publication.active().is_empty());
    assert_eq!(side.frame(&scene, &Edits::default(), false), (0, 0));
    assert!(!side.publication.emitters_changed());
}

#[test]
fn a_moved_slot_changes_only_its_own_tlas_entry() {
    let mut random = Random(11);
    let mut scene = Scene::new(&mut random);
    for mesh in &mut scene.meshes {
        mesh.source.get_or_insert(MeshSource {
            vertex_buffer: scene.vertex_buffers[0],
            vertex_offset: 0,
            vertex_words: 8,
            index_buffer: scene.index_buffers[0],
            index_offset: 0,
            triangle_count: 2,
        });
    }
    for material in &mut scene.materials {
        *material = FakeMaterial {
            gpu: gpu_material(0, 0.5),
            blend: false,
            ready: true,
        };
    }
    let mut side = Side::default();
    let mut edits = Edits::default();
    for slot in 0..50 {
        let input = scene.input(&mut random);
        scene.inputs.insert(slot, input);
        edits.dirty.push(slot);
    }
    scene.capacity = 50;
    side.frame(&scene, &edits, true);
    let moved = 17;
    let input = scene.inputs.get_mut(&moved).unwrap();
    input.previous = input.transform;
    input.transform = Affine3A::from_translation(Vec3::ONE);
    side.grow(scene.capacity);
    let mut facts = Facts(&scene.meshes);
    let mut frame = Frame {
        facts: &mut facts,
        storage: &mut side.storage,
        glass_entities: &mut side.glass,
        alpha_testing: true,
        geometry_rows: Vec::new(),
        material_rows: Vec::new(),
    };
    side.publication
        .publish(moved, &scene.inputs[&moved], &mut frame, true);
    let changes = side
        .publication
        .take_tlas_changes(side.storage.transforms.get());
    assert_eq!(changes.len(), 1);
    assert_eq!(changes[0].1.map(|d| d.slot), Some(moved));
}
