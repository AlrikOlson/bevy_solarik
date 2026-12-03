//! Open a rigid glTF scene with its authored materials and joints, then frame it at its own scale.
use super::{Result, studio};
use bevy::{
    asset::{LoadState, RecursiveDependencyLoadState},
    camera::Exposure,
    gltf::GltfAssetLabel,
    light::SunDisk,
    mesh::VertexAttributeValues,
    prelude::*,
    render::view::Tonemapping,
    world_serialization::WorldInstanceReady,
};
use bevy_solarik::scene::{RaytracingMesh3d, prepare_raytracing_mesh};
use std::{
    path::Path,
    time::{Duration, Instant},
};

#[derive(Component)]
struct Loaded;

pub(super) struct Bounds {
    min: Vec3,
    max: Vec3,
    projected: Vec<Vec3>,
}

pub(super) fn load(app: &mut App, file: &Path) -> Result<Bounds> {
    let name = file
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or("invalid model filename")?;
    let server = app.world().resource::<AssetServer>().clone();
    let scene = server.load(GltfAssetLabel::Scene(0).from_asset(name.to_owned()));
    let root = app
        .world_mut()
        .spawn(WorldAssetRoot(scene.clone()))
        .observe(|event: On<WorldInstanceReady>, mut commands: Commands| {
            commands.entity(event.entity).insert(Loaded);
        })
        .id();
    let start = Instant::now();
    while app.world().get::<Loaded>(root).is_none()
        || !server.is_loaded_with_dependencies(scene.id())
    {
        if let Some(LoadState::Failed(cause)) = server.get_load_state(scene.id()) {
            return Err(format!("{name}: {cause}").into());
        }
        if let Some(RecursiveDependencyLoadState::Failed(cause)) =
            server.get_recursive_dependency_load_state(scene.id())
        {
            return Err(format!("{name} dependency: {cause}").into());
        }
        if start.elapsed() > Duration::from_secs(90) {
            return Err(format!(
                "timed out loading the first scene and its dependencies in {name}"
            )
            .into());
        }
        app.update();
        std::thread::sleep(Duration::from_millis(2));
    }
    // The transform propagation step gives each vertex its authored world position.
    app.update();
    let world = app.world_mut();
    let mut meshes = world.query::<(
        Entity,
        &Mesh3d,
        &GlobalTransform,
        Option<&MeshMaterial3d<StandardMaterial>>,
    )>();
    let parts = meshes
        .iter(world)
        .map(|(e, mesh, t, material)| (e, mesh.0.clone(), *t, material.is_some()))
        .collect::<Vec<_>>();
    let mut bounds = Bounds {
        min: Vec3::splat(f32::INFINITY),
        max: Vec3::splat(f32::NEG_INFINITY),
        projected: Vec::new(),
    };
    let direction = view_direction();
    let right = Vec3::Y.cross(direction).normalize();
    let up = direction.cross(right);
    let mut triangles = 0;
    for (entity, handle, transform, has_material) in &parts {
        if !has_material {
            return Err(format!("{name} mesh {entity} has no imported PBR material").into());
        }
        let part = world
            .get::<Name>(*entity)
            .map_or_else(|| entity.to_string(), |name| name.to_string());
        let mut assets = world.resource_mut::<Assets<Mesh>>();
        let mut mesh = assets
            .get_mut(handle)
            .ok_or_else(|| format!("{name} mesh {entity} did not load"))?;
        prepare_raytracing_mesh(&mut mesh).map_err(|cause| format!("{name}, {part}: {cause}"))?;
        let Some(VertexAttributeValues::Float32x3(positions)) =
            mesh.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            return Err(format!("{name} mesh {entity} has no three-dimensional positions").into());
        };
        for position in positions {
            let p = transform.transform_point(Vec3::from_array(*position));
            bounds.min = bounds.min.min(p);
            bounds.max = bounds.max.max(p);
            bounds
                .projected
                .push(Vec3::new(p.dot(right), p.dot(up), p.dot(direction)));
        }
        triangles += mesh
            .indices()
            .ok_or_else(|| format!("{name} mesh {entity} has no indices"))?
            .len()
            / 3;
    }
    for (entity, handle, _, _) in &parts {
        world
            .entity_mut(*entity)
            .insert(RaytracingMesh3d(handle.clone()));
    }
    if !bounds.min.is_finite() || !bounds.max.is_finite() || bounds.max == bounds.min {
        return Err(format!("{name} contains no measurable rigid geometry").into());
    }
    eprintln!(
        "Loaded {} model instances, {triangles} triangles, bounds in metres {:?} to {:?}",
        parts.len(),
        bounds.min,
        bounds.max
    );
    Ok(bounds)
}

fn view_direction() -> Vec3 {
    Vec3::new(0.68, 0.045, 1.0).normalize()
}

pub(super) fn stage(world: &mut World, camera: Entity, bounds: Bounds, state: &str) -> Result<()> {
    if !matches!(state, "live" | "reference") {
        return Err("use model-live or model-reference".into());
    }
    let focus = (bounds.min + bounds.max) * 0.5;
    let extent = bounds.max - bounds.min;
    let radius = extent.length() * 0.5;
    let floor = Vec3::new(focus.x, bounds.min.y - radius * 0.0151, focus.z);
    let canvas = StandardMaterial {
        base_color: Color::srgb(0.70, 0.69, 0.64),
        perceptual_roughness: 0.84,
        ..default()
    };
    studio::put(
        world,
        Mesh::from(Cuboid::new(radius * 40.0, radius * 0.03, radius * 40.0)),
        canvas.clone(),
        Transform::from_translation(floor),
    )?;
    studio::put(
        world,
        studio::sweep(),
        canvas,
        Transform::from_xyz(focus.x, bounds.min.y - radius * 0.0001, focus.z)
            .with_scale(Vec3::splat(radius * 6.0)),
    )?;
    studio::environment(world, 64, 0.65, |d| {
        let window = d
            .dot(Vec3::new(-0.55, 0.63, 0.53).normalize())
            .max(0.0)
            .powi(10);
        Vec3::splat(0.16 + 0.25 * d.y.max(0.0)) + Vec3::new(2.5, 2.35, 2.15) * window
    });
    for (direction, colour, illuminance, diameter) in [
        (
            Vec3::new(-0.75, 0.90, 0.65),
            Color::srgb(1.0, 0.92, 0.84),
            6.5,
            0.30,
        ),
        (
            Vec3::new(0.58, 0.63, -0.76),
            Color::srgb(0.78, 0.86, 1.0),
            2.0,
            0.54,
        ),
    ] {
        world.spawn((
            DirectionalLight {
                color: colour,
                illuminance,
                ..default()
            },
            SunDisk {
                angular_size: diameter,
                ..default()
            },
            Transform::from_translation(direction).looking_at(Vec3::ZERO, Vec3::Y),
        ));
    }
    let fov = 30.0_f32.to_radians();
    let direction = view_direction();
    let right = Vec3::Y.cross(direction).normalize();
    let up = direction.cross(right);
    let low = bounds
        .projected
        .iter()
        .copied()
        .fold(Vec3::splat(f32::INFINITY), Vec3::min);
    let high = bounds
        .projected
        .iter()
        .copied()
        .fold(Vec3::splat(f32::NEG_INFINITY), Vec3::max);
    let mid = (low + high) * 0.5;
    let focus = right * mid.x + up * mid.y + direction * mid.z;
    // A long power lead can double the model's bounding radius. Frame the vertices
    // visible from this camera so the shade and fine hardware still fill the image.
    let slope = (fov * 0.5).tan() * 0.86;
    let distance = bounds
        .projected
        .iter()
        .map(|p| {
            let offset = *p - mid;
            offset.z + (offset.x.abs() * 9.0 / 16.0).max(offset.y.abs()) / slope
        })
        .fold(0.0, f32::max);
    let eye = focus + direction * distance;
    world.entity_mut(camera).insert((
        bevy::camera::ShadowLodOrigin,
        Transform::from_translation(eye).looking_at(focus, Vec3::Y),
        Projection::Perspective(PerspectiveProjection {
            fov,
            near: radius * 0.002,
            far: radius * 90.0,
            ..default()
        }),
        Exposure { ev100: 0.55 },
        Tonemapping::AgX,
    ));
    Ok(())
}
