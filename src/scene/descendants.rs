//! Ray trace every mesh below an entity, for example the root of a spawned glTF scene.
use super::{MeshPreparationError, RaytracingMesh3d, prepare_raytracing_mesh};
use bevy_asset::{AssetId, Assets};
use bevy_ecs::{
    component::Component,
    entity::Entity,
    hierarchy::{ChildOf, Children},
    query::{Added, Changed, Has, Or, With, Without},
    system::{Commands, Local, Query, ResMut},
};
use bevy_mesh::{Mesh, Mesh3d};
use bevy_pbr::{MeshMaterial3d, StandardMaterial};
use bevy_platform::collections::HashMap;
use thiserror::Error;

/// Add this to an entity, such as the root of a spawned glTF scene, to ray trace
/// every mesh entity below it, including meshes spawned later.
///
/// Each mesh asset is prepared once with [`prepare_raytracing_mesh`], then each
/// mesh entity receives a [`RaytracingMesh3d`] for the same asset. A mesh entity
/// that cannot be ray traced keeps its raster drawing and receives a
/// [`RaytracingImportError`] that names the reason.
#[derive(Component, Debug, Clone, Copy, Default)]
pub struct RaytraceDescendants;

/// Why a mesh below a [`RaytraceDescendants`] entity is not ray traced.
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum RaytracingImportError {
    /// The mesh asset failed [`prepare_raytracing_mesh`].
    #[error(transparent)]
    Mesh(#[from] MeshPreparationError),
    /// The ray tracer reads materials from `MeshMaterial3d<StandardMaterial>`.
    #[error("the ray tracer needs a StandardMaterial on the mesh entity")]
    Material,
}

/// A mesh entity below a [`RaytraceDescendants`] entity whose asset is not prepared yet.
#[derive(Component)]
pub(super) struct PendingRaytracing;

type Unclaimed = (
    Without<RaytracingMesh3d>,
    Without<RaytracingImportError>,
    Without<PendingRaytracing>,
);

/// Mark the meshes of new roots, and new or moved meshes below an existing root.
pub(super) fn find_descendant_meshes(
    mut commands: Commands,
    new_roots: Query<Entity, Added<RaytraceDescendants>>,
    roots: Query<(), With<RaytraceDescendants>>,
    children: Query<&Children>,
    parents: Query<&ChildOf>,
    unclaimed: Query<(), (With<Mesh3d>, Unclaimed)>,
    arrived: Query<
        Entity,
        (
            With<Mesh3d>,
            Or<(Added<Mesh3d>, Changed<ChildOf>)>,
            Unclaimed,
        ),
    >,
) {
    for root in &new_roots {
        for entity in core::iter::once(root).chain(children.iter_descendants(root)) {
            if unclaimed.contains(entity) {
                commands.entity(entity).insert(PendingRaytracing);
            }
        }
    }
    for entity in &arrived {
        let below_root = roots.contains(entity)
            || parents
                .iter_ancestors(entity)
                .any(|ancestor| roots.contains(ancestor));
        if below_root && !new_roots.contains(entity) {
            commands.entity(entity).insert(PendingRaytracing);
        }
    }
}

/// Prepare each pending mesh's asset once and start ray tracing the entity.
pub(super) fn prepare_descendant_meshes(
    mut commands: Commands,
    pending: Query<
        (Entity, &Mesh3d, Has<MeshMaterial3d<StandardMaterial>>),
        With<PendingRaytracing>,
    >,
    mut meshes: ResMut<Assets<Mesh>>,
    mut prepared_assets: Local<HashMap<AssetId<Mesh>, Result<(), MeshPreparationError>>>,
) {
    for (entity, mesh, has_material) in &pending {
        let mut entity_commands = commands.entity(entity);
        if !has_material {
            entity_commands
                .remove::<PendingRaytracing>()
                .insert(RaytracingImportError::Material);
            continue;
        }
        // Preparing an asset marks it changed, which uploads it again, so each
        // asset is prepared once for all of its entities.
        let prepared = match prepared_assets.get(&mesh.0.id()) {
            Some(result) => *result,
            None => {
                // The asset may still be loading; try again next frame.
                let Some(mut asset) = meshes.get_mut(&mesh.0) else {
                    continue;
                };
                let result = prepare_raytracing_mesh(&mut asset);
                prepared_assets.insert(mesh.0.id(), result);
                result
            }
        };
        entity_commands.remove::<PendingRaytracing>();
        match prepared {
            Ok(()) => {
                entity_commands.insert(RaytracingMesh3d(mesh.0.clone()));
            }
            Err(error) => {
                tracing::warn!("mesh entity {entity} is not ray traced: {error}");
                entity_commands.insert(RaytracingImportError::Mesh(error));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_asset::{Handle, RenderAssetUsages};
    use bevy_ecs::{
        schedule::{IntoScheduleConfigs, Schedule},
        world::World,
    };
    use bevy_mesh::{Indices, PrimitiveTopology};

    fn triangle(uvs: bool) -> Mesh {
        let mut mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        )
        .with_inserted_attribute(
            Mesh::ATTRIBUTE_POSITION,
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0, 0.0, 1.0]; 3])
        .with_inserted_indices(Indices::U16(vec![0, 1, 2]));
        if uvs {
            mesh.insert_attribute(
                Mesh::ATTRIBUTE_UV_0,
                vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            );
        }
        mesh
    }

    fn schedule() -> Schedule {
        let mut schedule = Schedule::default();
        schedule.add_systems((find_descendant_meshes, prepare_descendant_meshes).chain());
        schedule
    }

    fn material() -> MeshMaterial3d<StandardMaterial> {
        MeshMaterial3d(Handle::default())
    }

    #[test]
    fn meshes_below_a_root_are_prepared_once_and_ray_traced() {
        let mut world = World::new();
        let mut meshes = Assets::<Mesh>::default();
        let shared = meshes.add(triangle(true));
        let broken = meshes.add(triangle(false));
        world.insert_resource(meshes);
        let root = world.spawn(RaytraceDescendants).id();
        let child = world
            .spawn((ChildOf(root), Mesh3d(shared.clone()), material()))
            .id();
        let grandchild = world
            .spawn((ChildOf(child), Mesh3d(shared.clone()), material()))
            .id();
        let no_uvs = world
            .spawn((ChildOf(root), Mesh3d(broken), material()))
            .id();
        let no_material = world.spawn((ChildOf(root), Mesh3d(shared.clone()))).id();
        let outside = world.spawn((Mesh3d(shared.clone()), material())).id();
        let mut schedule = schedule();
        schedule.run(&mut world);

        for entity in [child, grandchild] {
            assert_eq!(
                world.get::<RaytracingMesh3d>(entity).map(|m| m.0.id()),
                Some(shared.id()),
                "mesh below the root is ray traced"
            );
        }
        let assets = world.resource::<Assets<Mesh>>();
        let prepared = assets.get(&shared).expect("mesh asset");
        assert!(prepared.contains_attribute(Mesh::ATTRIBUTE_TANGENT));
        assert!(matches!(prepared.indices(), Some(Indices::U32(_))));
        assert_eq!(
            world.get::<RaytracingImportError>(no_uvs),
            Some(&RaytracingImportError::Mesh(
                MeshPreparationError::MissingAttribute(Mesh::ATTRIBUTE_UV_0.name)
            ))
        );
        assert!(world.get::<RaytracingMesh3d>(no_uvs).is_none());
        assert_eq!(
            world.get::<RaytracingImportError>(no_material),
            Some(&RaytracingImportError::Material)
        );
        assert!(world.get::<RaytracingMesh3d>(outside).is_none());

        // A mesh spawned below the root later, for example by a scene that
        // finishes loading, is ray traced on the next run.
        let late = world
            .spawn((ChildOf(child), Mesh3d(shared.clone()), material()))
            .id();
        schedule.run(&mut world);
        assert!(world.get::<RaytracingMesh3d>(late).is_some());
    }

    #[test]
    fn a_mesh_whose_asset_is_still_loading_waits() {
        let mut world = World::new();
        world.insert_resource(Assets::<Mesh>::default());
        let loading = Handle::<Mesh>::default();
        let root = world.spawn(RaytraceDescendants).id();
        let child = world
            .spawn((ChildOf(root), Mesh3d(loading.clone()), material()))
            .id();
        let mut schedule = schedule();
        schedule.run(&mut world);
        assert!(world.get::<RaytracingMesh3d>(child).is_none());
        assert!(world.get::<RaytracingImportError>(child).is_none());

        world
            .resource_mut::<Assets<Mesh>>()
            .insert(loading.id(), triangle(true))
            .expect("insert the loaded asset");
        schedule.run(&mut world);
        assert!(world.get::<RaytracingMesh3d>(child).is_some());
    }
}
