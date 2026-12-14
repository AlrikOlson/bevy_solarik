#![expect(
    clippy::print_stdout,
    reason = "Explicit diagnostics emit measured selection receipts."
)]
use super::*;
use crate::scene::instance_changes::RayInstanceChanges;
use crate::scene::{RaytracingAssembly3d, RaytracingAssemblyPart, RaytracingMesh3d};
use bevy_ecs::{system::SystemState, world::World};
use bevy_pbr::{MeshMaterial3d, PreviousGlobalTransform};
use bevy_transform::components::GlobalTransform;

fn assembly(offsets: &[f32]) -> RaytracingAssembly3d {
    RaytracingAssembly3d::new(
        offsets
            .iter()
            .map(|x| RaytracingAssemblyPart {
                mesh: Handle::default(),
                material: Handle::default(),
                transform: Affine3A::from_translation(Vec3::X * *x),
            })
            .collect::<Vec<_>>(),
    )
}
fn rows_for(
    world: &mut World,
    state: &mut SystemState<(SceneRows, RayInstanceChanges)>,
    root: Entity,
) -> (Vec<RayInstanceInput>, HashSet<Entity>) {
    let (rows, mut changed) = state.get_mut(world).unwrap();
    let root_rows = rows.for_root(root);
    let full: Vec<_> = rows.iter().filter(|r| r.entity.entity == root).collect();
    assert!(root_rows == full, "delta and full snapshot expansion agree");
    (root_rows, changed.collect())
}
#[test]
fn delta_roots_reorder_shrink_remove_and_preserve_ordinary_owner() {
    let mut world = World::new();
    let root = world
        .spawn((assembly(&[1., 2., 3.]), RaytracingMesh3d::default()))
        .id();
    let unrelated = world.spawn(assembly(&[4., 5.])).id();
    let mut state = SystemState::<(SceneRows, RayInstanceChanges)>::new(&mut world);
    let mut owners = super::super::input_roots::InputRoots::default();
    owners.clear();
    let (initial, changed) = rows_for(&mut world, &mut state, root);
    assert_eq!(changed.len(), 2);
    let other = state.get_mut(&mut world).unwrap().0.for_root(unrelated);
    for row in initial.iter().chain(other.iter()) {
        owners.observe(row);
    }
    assert_eq!(owners.len(), 2);
    assert_eq!(initial.len(), 4);
    world.entity_mut(root).insert(assembly(&[3., 1., 2.]));
    let (reordered, changed) = rows_for(&mut world, &mut state, root);
    assert_eq!(changed, HashSet::from_iter([root]));
    assert!(owners.replace(root, &reordered).is_empty());
    assert_ne!(initial[1].transform, reordered[1].transform);
    world.entity_mut(root).insert(assembly(&[3.]));
    let (shrunk, _) = rows_for(&mut world, &mut state, root);
    assert_eq!(
        owners.replace(root, &shrunk),
        [initial[2].entity, initial[3].entity]
    );
    world.entity_mut(root).remove::<RaytracingAssembly3d>();
    let (single, changed) = rows_for(&mut world, &mut state, root);
    assert_eq!(changed, HashSet::from_iter([root]));
    assert_eq!(owners.replace(root, &single), [initial[1].entity]);
    assert_eq!(single.len(), 1);
    world.despawn(root);
    let (removed, changed) = rows_for(&mut world, &mut state, root);
    assert!(removed.is_empty());
    assert!(changed.contains(&root));
    assert_eq!(owners.replace(root, &removed), [initial[0].entity]);
    assert_eq!(owners.len(), 1, "unrelated root was never removed");
    assert!(owners.replace(unrelated, &other).is_empty());
}
#[test]
fn delta_previous_transform_settles_without_occluder_change_and_dependencies_republish() {
    let mut world = World::new();
    let root = world
        .spawn((
            assembly(&[1., 2.]),
            GlobalTransform::from_translation(Vec3::X),
            PreviousGlobalTransform(Affine3A::IDENTITY),
        ))
        .id();
    let mut state = SystemState::<(SceneRows, RayInstanceChanges)>::new(&mut world);
    let (initial, _) = rows_for(&mut world, &mut state, root);
    let mut cache = SceneCache::default();
    cache.slots.begin();
    let opaque = |_| false;
    let mut pass = InputPass::default();
    for row in initial.iter().cloned() {
        observe_instance(&mut cache, row, &opaque, &mut pass);
    }
    assert!(
        pass.changed.iter().all(|(_, old)| old.is_none()),
        "new parts"
    );
    let first = cache.slots.get_part(initial[0].entity).unwrap();
    world
        .entity_mut(root)
        .insert(PreviousGlobalTransform(Affine3A::from_translation(Vec3::X)));
    let (settled, changed) = rows_for(&mut world, &mut state, root);
    assert_eq!(changed, HashSet::from_iter([root]));
    let mut pass = InputPass::default();
    for (old, new) in initial.iter().zip(settled.iter()) {
        assert!(same_occluder(old, new));
        observe_instance(&mut cache, new.clone(), &opaque, &mut pass);
    }
    assert_eq!(pass.changed.len(), 2, "motion history is still published");
    let mut pass = InputPass::default();
    for row in settled.iter().cloned() {
        observe_instance(&mut cache, row, &opaque, &mut pass);
    }
    assert!(pass.changed.is_empty(), "settled rows are retained");
    let SceneCache {
        publication, users, ..
    } = &mut cache;
    let dirty = publication.dirty_slots(core::iter::empty(), [settled[0].mesh].iter(), users);
    assert_eq!(
        dirty.len(),
        2,
        "a change to their mesh republishes unchanged inputs"
    );
    assert_eq!(cache.slots.get_part(initial[0].entity), Some(first));
    world.entity_mut(root).remove::<PreviousGlobalTransform>();
    let (no_previous, changed) = rows_for(&mut world, &mut state, root);
    assert_eq!(changed, HashSet::from_iter([root]));
    assert!(no_previous == settled);
}

#[test]
fn shared_source_pairs_match_full_expansion_without_root_transform_work() {
    let mut world = World::new();
    let shared = assembly(&[1., 2., 3.]);
    let root = world.spawn(shared.clone()).id();
    for i in 1..512 {
        world.spawn((
            shared.clone(),
            GlobalTransform::from_translation(Vec3::X * i as f32),
        ));
    }
    world.spawn(RaytracingMesh3d::default());
    let mut materials = bevy_asset::Assets::<StandardMaterial>::default();
    let different = materials.add(StandardMaterial::default());
    world.spawn(RaytracingAssembly3d::new(vec![RaytracingAssemblyPart {
        mesh: Handle::default(),
        material: different,
        transform: Affine3A::IDENTITY,
    }]));
    let mut state = SystemState::<SceneRows>::new(&mut world);
    for replacement in [assembly(&[4.]), assembly(&[]), shared.clone()] {
        world.entity_mut(root).insert(replacement);
        let rows = state.get_mut(&mut world).unwrap();
        let full: HashSet<_> = rows
            .iter()
            .map(|input| (input.mesh, input.material))
            .collect();
        assert_eq!(rows.sources(), full);
    }
    world.entity_mut(root).remove::<RaytracingAssembly3d>();
    let rows = state.get_mut(&mut world).unwrap();
    assert_eq!(
        rows.sources(),
        rows.iter()
            .map(|input| (input.mesh, input.material))
            .collect()
    );
}

#[test]
fn resource_users_match_full_parts_at_forest_scale_and_after_replacement() {
    let mut world = World::new();
    let forest = assembly(&[0., 1., 2.]);
    let forest_root = world.spawn(forest.clone()).id();
    for _ in 1..262_144 {
        world.spawn(forest.clone());
    }
    let meshes = bevy_asset::Assets::<Mesh>::default();
    let materials = bevy_asset::Assets::<StandardMaterial>::default();
    let mesh = meshes.reserve_handle();
    let material = materials.reserve_handle();
    let terrain = RaytracingAssembly3d::new(vec![RaytracingAssemblyPart {
        mesh: mesh.clone(),
        material: material.clone(),
        transform: Affine3A::IDENTITY,
    }]);
    let mut ground: HashSet<_> = (0..16).map(|_| world.spawn(terrain.clone()).id()).collect();
    let single = world
        .spawn((
            RaytracingMesh3d(mesh.clone()),
            MeshMaterial3d(material.clone()),
        ))
        .id();
    ground.insert(single);
    let mut state = SystemState::<SceneRows>::new(&mut world);
    let mut cache = SceneCache::default();
    cache.slots.begin();
    let opaque = |_| false;
    let mut pass = InputPass::default();
    for row in state.get(&world).unwrap().iter() {
        observe_instance(&mut cache, row, &opaque, &mut pass);
    }
    let owners = |cache: &SceneCache, slots: Vec<u32>| -> HashSet<Entity> {
        slots
            .into_iter()
            .map(|slot| {
                cache.instance_inputs[slot as usize]
                    .as_ref()
                    .unwrap()
                    .entity
                    .entity
            })
            .collect()
    };
    let start = Instant::now();
    let mesh_users: Vec<u32> = cache.users.mesh_users(&mesh.id()).collect();
    let material_users: Vec<u32> = cache.users.material_users(&material.id()).collect();
    let elapsed = start.elapsed();
    assert_eq!(owners(&cache, mesh_users), ground);
    assert_eq!(owners(&cache, material_users), ground);
    println!(
        "ray resource users: {} found, 262144 forest roots kept, {:?}",
        ground.len(),
        elapsed
    );
    // The forest root becomes terrain: its three forest parts leave.
    world
        .entity_mut(forest_root)
        .insert(RaytracingAssembly3d::new(terrain.0.to_vec()));
    ground.insert(forest_root);
    let rows = state.get(&world).unwrap().for_root(forest_root);
    let mut pass = InputPass::default();
    for part in cache.input_roots.replace(forest_root, &rows) {
        if let Some(slot) = cache.slots.get_part(part) {
            cache.users.set(slot.index, None, &opaque);
        }
    }
    for row in rows {
        observe_instance(&mut cache, row, &opaque, &mut pass);
    }
    let mesh_users: Vec<u32> = cache.users.mesh_users(&mesh.id()).collect();
    assert_eq!(owners(&cache, mesh_users), ground);
    assert!(
        cache
            .users
            .mesh_users(&meshes.reserve_handle().id())
            .next()
            .is_none(),
        "an unused mesh has no users"
    );
}

#[test]
fn shadow_participation_tracks_an_assembly_and_its_single_mesh() {
    use super::super::RaytracingShadowOnly;
    let mut world = World::new();
    let root = world
        .spawn((assembly(&[1.0, 2.0]), RaytracingMesh3d::default()))
        .id();
    let mut state = SystemState::<(SceneRows, RayInstanceChanges)>::new(&mut world);
    for shadow_only in [false, true, false] {
        if shadow_only {
            world.entity_mut(root).insert(RaytracingShadowOnly);
        } else {
            world.entity_mut(root).remove::<RaytracingShadowOnly>();
        }
        let (rows, changed) = rows_for(&mut world, &mut state, root);
        assert!(changed.contains(&root));
        assert_eq!(rows.len(), 3);
        assert!(rows.iter().all(|row| row.shadow_only == shadow_only));
    }
}
