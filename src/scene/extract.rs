use super::{RaytracingMesh3d, collimated::RaytracingMaterial3d};
use bevy_asset::{AssetEvent, AssetId, Assets};
use bevy_camera::visibility::InheritedVisibility;
use bevy_ecs::{
    change_detection::DetectChangesMut,
    lifecycle::RemovedComponents,
    message::MessageReader,
    query::{Added, Changed, Or, With},
    resource::Resource,
    system::{Commands, Query, Res, ResMut},
};
use bevy_pbr::{MeshMaterial3d, PreviousGlobalTransform, StandardMaterial};
use bevy_platform::collections::{HashMap, HashSet};
use bevy_render::{Extract, extract_resource::ExtractResource, sync_world::RenderEntity};
use bevy_transform::components::GlobalTransform;
use core::hash::{Hash, Hasher};

pub fn extract_raytracing_scene(
    instances: Extract<
        Query<(
            RenderEntity,
            &RaytracingMesh3d,
            &InheritedVisibility,
            Option<&bevy_render::mesh::PosedMesh3d>,
            Option<&MeshMaterial3d<StandardMaterial>>,
            Option<&RaytracingMaterial3d>,
            &GlobalTransform,
            Option<&PreviousGlobalTransform>,
        )>,
    >,
    mut removed_raytracing_meshes: Extract<RemovedComponents<RaytracingMesh3d>>,
    render_entities: Extract<Query<RenderEntity>>,
    mut commands: Commands,
    existing: Query<(
        &RaytracingMesh3d,
        &MeshMaterial3d<StandardMaterial>,
        &GlobalTransform,
        Option<&PreviousGlobalTransform>,
    )>,
) {
    let _cpu_profile = bevy_render::diagnostic::profile_scope("scene.extract");
    for main_entity in removed_raytracing_meshes.read() {
        if let Ok(render_entity) = render_entities.get(main_entity) {
            commands.entity(render_entity).remove::<RaytracingMesh3d>();
        }
    }

    for (
        render_entity,
        source,
        visibility,
        pose,
        material,
        override_material,
        transform,
        previous_frame_transform,
    ) in &instances
    {
        if !visibility.get() {
            if existing.contains(render_entity) {
                commands.entity(render_entity).remove::<RaytracingMesh3d>();
            }
            continue;
        }
        let mesh = pose.map_or(&source.0, |p| &p.0.0);
        let Some(material) = override_material
            .map(|m| &m.0)
            .or_else(|| material.map(|m| &m.0))
        else {
            commands.entity(render_entity).remove::<RaytracingMesh3d>();
            continue;
        };
        if let Ok((old_mesh, old_material, old_transform, old_previous)) =
            existing.get(render_entity)
            && old_mesh.id() == mesh.id()
            && old_material.id() == material.id()
            && old_transform.affine() == transform.affine()
            && old_previous.map(|t| t.0) == previous_frame_transform.map(|t| t.0)
        {
            continue;
        }
        let mut commands = commands.entity(render_entity);
        if previous_frame_transform.is_none() {
            commands.remove::<PreviousGlobalTransform>();
        }

        match previous_frame_transform.cloned() {
            Some(previous_frame_transform) => commands.insert((
                RaytracingMesh3d(mesh.clone()),
                MeshMaterial3d(material.clone()),
                *transform,
                previous_frame_transform,
            )),
            None => commands.insert((
                RaytracingMesh3d(mesh.clone()),
                MeshMaterial3d(material.clone()),
                *transform,
            )),
        };
    }
}

#[derive(Resource, Default)]
pub struct StandardMaterialAssets {
    materials: HashMap<AssetId<StandardMaterial>, StandardMaterial>,
    fingerprints: HashMap<AssetId<StandardMaterial>, u64>,
    initialized: bool,
}

impl core::ops::Deref for StandardMaterialAssets {
    type Target = HashMap<AssetId<StandardMaterial>, StandardMaterial>;
    fn deref(&self) -> &Self::Target {
        &self.materials
    }
}
impl StandardMaterialAssets {
    pub(super) fn fingerprint(&self, id: &AssetId<StandardMaterial>) -> u64 {
        self.fingerprints[id]
    }
    fn update(
        &mut self,
        id: AssetId<StandardMaterial>,
        material: Option<&StandardMaterial>,
    ) -> bool {
        let Some(material) = material else {
            self.fingerprints.remove(&id);
            return self.materials.remove(&id).is_some();
        };
        // Preserve complete-field invalidation, but only hash changed assets.
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        format!("{material:?}").hash(&mut hash);
        let fingerprint = hash.finish();
        if self.fingerprints.get(&id) == Some(&fingerprint) {
            return false;
        }
        self.materials.insert(id, material.clone());
        self.fingerprints.insert(id, fingerprint);
        true
    }
}

impl ExtractResource<bevy_render::RenderApp> for StandardMaterialAssets {
    type Source = Assets<StandardMaterial>;

    fn extract_resource(source: &Self::Source) -> Self {
        let mut extracted = Self {
            initialized: true,
            ..Default::default()
        };
        for (id, material) in source.iter() {
            extracted.update(id, Some(material));
        }
        extracted
    }
}

// Extract commands are applied on the render thread. Material demand must see
// this frame's game-world visibility and overrides before those commands run.
#[derive(bevy_ecs::system::SystemParam)]
pub(super) struct MaterialUsers<'w, 's> {
    single: Query<
        'w,
        's,
        (
            &'static InheritedVisibility,
            Option<&'static MeshMaterial3d<StandardMaterial>>,
            Option<&'static RaytracingMaterial3d>,
        ),
        Or<(With<RaytracingMesh3d>, With<bevy_mesh::Mesh3d>)>,
    >,
    assemblies: Query<
        'w,
        's,
        (
            &'static InheritedVisibility,
            &'static super::RaytracingAssembly3d,
        ),
    >,
    changed: Query<
        'w,
        's,
        (),
        (
            Or<(With<RaytracingMesh3d>, With<bevy_mesh::Mesh3d>)>,
            Or<(
                Added<RaytracingMesh3d>,
                Added<bevy_mesh::Mesh3d>,
                Changed<InheritedVisibility>,
                Changed<MeshMaterial3d<StandardMaterial>>,
                Changed<RaytracingMaterial3d>,
            )>,
        ),
    >,
    assembly_changed: Query<
        'w,
        's,
        (),
        (
            With<super::RaytracingAssembly3d>,
            Or<(
                Changed<InheritedVisibility>,
                Changed<super::RaytracingAssembly3d>,
            )>,
        ),
    >,
    reraster: RemovedComponents<'w, 's, bevy_mesh::Mesh3d>,
    remesh: RemovedComponents<'w, 's, RaytracingMesh3d>,
    reassembly: RemovedComponents<'w, 's, super::RaytracingAssembly3d>,
    rematerial: RemovedComponents<'w, 's, MeshMaterial3d<StandardMaterial>>,
    reoverride: RemovedComponents<'w, 's, RaytracingMaterial3d>,
}

impl MaterialUsers<'_, '_> {
    fn changed(&mut self) -> bool {
        let removed = self
            .remesh
            .read()
            .chain(self.reraster.read())
            .chain(self.reassembly.read())
            .chain(self.rematerial.read())
            .chain(self.reoverride.read())
            .count();
        removed != 0 || !self.changed.is_empty() || !self.assembly_changed.is_empty()
    }
    fn active(&self) -> HashSet<AssetId<StandardMaterial>> {
        let mut materials: HashSet<_> = self
            .single
            .iter()
            .filter(|(visible, _, _)| visible.get())
            .flat_map(|(_, base, proxy)| {
                [base.map(|m| m.id()), proxy.map(|p| p.0.id())]
                    .into_iter()
                    .flatten()
            })
            .collect();
        let mut visited: HashSet<_> = HashSet::default();
        for (visible, assembly) in &self.assemblies {
            if visible.get() && visited.insert(alloc::sync::Arc::as_ptr(&assembly.0)) {
                materials.extend(assembly.0.iter().map(|part| part.material.id()));
            }
        }
        materials
    }
}

#[derive(Default)]
pub(super) struct MaterialDemand {
    active: HashSet<AssetId<StandardMaterial>>,
    prewarm: Vec<AssetId<StandardMaterial>>,
}

pub(super) fn extract_standard_materials(
    source: Extract<Res<Assets<StandardMaterial>>>,
    mut events: Extract<MessageReader<AssetEvent<StandardMaterial>>>,
    mut users: Extract<MaterialUsers>,
    readiness: Option<Res<bevy_render::scene_readiness::SceneGeometryReadiness>>,
    mut demand: bevy_ecs::system::Local<MaterialDemand>,
    mut extracted: ResMut<StandardMaterialAssets>,
) {
    let prewarm = readiness
        .as_ref()
        .map_or_else(Vec::new, |r| r.requested::<StandardMaterial>());
    let changed_rows = users.changed();
    let mut edits: HashSet<AssetId<StandardMaterial>> = HashSet::default();
    let storage = extracted.bypass_change_detection();
    let mut changed = false;
    if !storage.initialized || changed_rows || prewarm != demand.prewarm {
        let mut wanted = users.active();
        wanted.extend(prewarm.iter().copied());
        for id in demand.active.difference(&wanted) {
            changed |= storage.update(*id, None);
        }
        edits.extend(wanted.difference(&demand.active).copied());
        demand.active = wanted;
        demand.prewarm = prewarm;
        storage.initialized = true;
    }
    for event in events.read() {
        if let AssetEvent::Added { id } | AssetEvent::Modified { id } | AssetEvent::Removed { id } =
            *event
            && demand.active.contains(&id)
        {
            edits.insert(id);
        }
    }
    for id in edits {
        changed |= storage.update(id, source.get(id));
    }
    if changed {
        extracted.set_changed();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_ecs::{change_detection::DetectChanges, schedule::Schedule, world::World};
    use bevy_math::{Affine3A, Vec3};
    use bevy_render::MainWorld;

    #[test]
    fn material_events_preserve_static_fingerprints_and_track_changes_and_removal() {
        use bevy_ecs::message::Messages;
        let mut source = Assets::<StandardMaterial>::default();
        let a = source.add(StandardMaterial::default());
        let b = source.add(StandardMaterial::default());
        let mut main = MainWorld::default();
        main.insert_resource(source);
        main.init_resource::<Messages<AssetEvent<StandardMaterial>>>();
        let mut render = World::new();
        render.insert_resource(main);
        render.init_resource::<StandardMaterialAssets>();
        for handle in [&a, &b] {
            render.resource_mut::<MainWorld>().spawn((
                RaytracingMesh3d::default(),
                MeshMaterial3d(handle.clone()),
                InheritedVisibility::VISIBLE,
            ));
        }
        let mut schedule = Schedule::default();
        schedule.add_systems(extract_standard_materials);
        schedule.run(&mut render);
        let initial = render
            .resource::<StandardMaterialAssets>()
            .fingerprint(&a.id());
        let tick = render
            .get_resource_ref::<StandardMaterialAssets>()
            .unwrap()
            .last_changed();
        render.increment_change_tick();
        render
            .resource_mut::<MainWorld>()
            .resource_mut::<Messages<AssetEvent<StandardMaterial>>>()
            .write(AssetEvent::Modified { id: a.id() });
        schedule.run(&mut render);
        assert_eq!(
            render
                .get_resource_ref::<StandardMaterialAssets>()
                .unwrap()
                .last_changed(),
            tick,
            "identical writes must not dirty the extracted scene"
        );
        {
            let mut main = render.resource_mut::<MainWorld>();
            main.resource_mut::<Assets<StandardMaterial>>()
                .get_mut(&a)
                .unwrap()
                .perceptual_roughness = 0.25;
            main.resource_mut::<Messages<AssetEvent<StandardMaterial>>>()
                .write(AssetEvent::Modified { id: a.id() });
        }
        schedule.run(&mut render);
        let assets = render.resource::<StandardMaterialAssets>();
        assert_ne!(assets.fingerprint(&a.id()), initial);
        assert_eq!(assets.fingerprint(&b.id()), initial);
        assert_eq!(assets[&a.id()].perceptual_roughness, 0.25);
        {
            let mut main = render.resource_mut::<MainWorld>();
            main.resource_mut::<Assets<StandardMaterial>>()
                .remove(a.id());
            main.resource_mut::<Messages<AssetEvent<StandardMaterial>>>()
                .write(AssetEvent::Removed { id: a.id() });
        }
        schedule.run(&mut render);
        let assets = render.resource::<StandardMaterialAssets>();
        assert!(!assets.contains_key(&a.id()));
        assert!(!assets.fingerprints.contains_key(&a.id()));
        assert!(assets.contains_key(&b.id()));
    }

    #[test]
    fn extraction_reuses_unchanged_data_and_tracks_motion_and_material_lifetimes() {
        let mut render = World::new();
        let render_entity = render.spawn_empty().id();
        let mut materials = Assets::<StandardMaterial>::default();
        let material = materials.add(StandardMaterial::default());
        let override_material = materials.add(StandardMaterial::default());
        let mut main = MainWorld::default();
        let main_entity = main
            .spawn((
                RenderEntity::from(render_entity),
                RaytracingMesh3d::default(),
                InheritedVisibility::VISIBLE,
                MeshMaterial3d(material.clone()),
                GlobalTransform::IDENTITY,
                PreviousGlobalTransform(Affine3A::IDENTITY),
            ))
            .id();
        render.insert_resource(main);
        let mut schedule = Schedule::default();
        schedule.add_systems(extract_raytracing_scene);
        let extract = |render: &mut World, schedule: &mut Schedule| {
            render.increment_change_tick();
            schedule.run(render);
        };
        extract(&mut render, &mut schedule);
        let first_tick = render
            .entity(render_entity)
            .get_ref::<GlobalTransform>()
            .unwrap()
            .last_changed();
        extract(&mut render, &mut schedule);
        assert_eq!(
            render
                .entity(render_entity)
                .get_ref::<GlobalTransform>()
                .unwrap()
                .last_changed(),
            first_tick,
            "unchanged extraction must not dirty scene transforms"
        );

        let moved = GlobalTransform::from_translation(Vec3::new(4.0, 5.0, 6.0));
        render
            .resource_mut::<MainWorld>()
            .entity_mut(main_entity)
            .insert(moved);
        extract(&mut render, &mut schedule);
        assert_eq!(
            render
                .get::<GlobalTransform>(render_entity)
                .unwrap()
                .affine(),
            moved.affine()
        );
        assert_eq!(
            render
                .get::<PreviousGlobalTransform>(render_entity)
                .unwrap()
                .0,
            Affine3A::IDENTITY
        );
        render
            .resource_mut::<MainWorld>()
            .entity_mut(main_entity)
            .insert(PreviousGlobalTransform(moved.affine()));
        extract(&mut render, &mut schedule);
        assert_eq!(
            render
                .get::<PreviousGlobalTransform>(render_entity)
                .unwrap()
                .0,
            moved.affine()
        );

        render
            .resource_mut::<MainWorld>()
            .entity_mut(main_entity)
            .insert(RaytracingMaterial3d(override_material.clone()));
        extract(&mut render, &mut schedule);
        assert_eq!(
            render
                .get::<MeshMaterial3d<StandardMaterial>>(render_entity)
                .unwrap()
                .id(),
            override_material.id()
        );
        render
            .resource_mut::<MainWorld>()
            .entity_mut(main_entity)
            .remove::<(RaytracingMaterial3d, PreviousGlobalTransform)>();
        extract(&mut render, &mut schedule);
        assert_eq!(
            render
                .get::<MeshMaterial3d<StandardMaterial>>(render_entity)
                .unwrap()
                .id(),
            material.id()
        );
        assert!(
            render
                .get::<PreviousGlobalTransform>(render_entity)
                .is_none()
        );

        render
            .resource_mut::<MainWorld>()
            .entity_mut(main_entity)
            .remove::<MeshMaterial3d<StandardMaterial>>();
        extract(&mut render, &mut schedule);
        assert!(
            render.get::<RaytracingMesh3d>(render_entity).is_none(),
            "missing material must stop stale ray participation"
        );
        render
            .resource_mut::<MainWorld>()
            .entity_mut(main_entity)
            .insert(MeshMaterial3d(material));
        extract(&mut render, &mut schedule);
        assert!(render.get::<RaytracingMesh3d>(render_entity).is_some());
        for (visibility, drawable) in [
            (InheritedVisibility::HIDDEN, false),
            (InheritedVisibility::VISIBLE, true),
        ] {
            render
                .resource_mut::<MainWorld>()
                .entity_mut(main_entity)
                .insert(visibility);
            extract(&mut render, &mut schedule);
            assert_eq!(
                render.get::<RaytracingMesh3d>(render_entity).is_some(),
                drawable,
                "rays follow propagated hierarchy visibility"
            );
        }
        render
            .resource_mut::<MainWorld>()
            .entity_mut(main_entity)
            .remove::<RaytracingMesh3d>();
        extract(&mut render, &mut schedule);
        assert!(
            render.get::<RaytracingMesh3d>(render_entity).is_none(),
            "removed mesh must stop ray participation"
        );
    }
}
