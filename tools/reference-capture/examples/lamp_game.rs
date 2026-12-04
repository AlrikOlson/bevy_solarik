//! Press Space to move the light across the block.
use bevy::{camera::Exposure, prelude::*};
use bevy_solarik::prelude::*;

fn main() {
    App::new()
        .add_plugins((DefaultPlugins, SolarikPlugins))
        .add_systems(Startup, (add_camera, add_scene))
        .add_systems(Update, move_lamp)
        .run();
}

fn add_camera(mut commands: Commands) {
    commands.spawn((
        Camera3d::default(),
        SolarikLighting::default(),
        Exposure { ev100: 4.0 },
        Transform::from_xyz(3.0, 2.5, 4.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
}

#[derive(Component)]
struct Lamp;

fn add_scene(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    commands.insert_resource(GlobalAmbientLight::NONE);
    let mut cube = Mesh::from(Cuboid::new(1.0, 1.0, 1.0));
    prepare_raytracing_mesh(&mut cube).expect("the cube has positions, normals and UVs");
    let mesh = meshes.add(cube);

    let block = Transform::from_xyz(0.0, 0.5, 0.0);
    let floor = Transform::from_xyz(0.0, -0.1, 0.0).with_scale(Vec3::new(7.0, 0.2, 7.0));

    for (pose, colour) in [
        (block, Color::srgb(0.65, 0.18, 0.08)),
        (floor, Color::WHITE),
    ] {
        commands.spawn((
            Mesh3d(mesh.clone()),
            RaytracingMesh3d(mesh.clone()),
            MeshMaterial3d(materials.add(StandardMaterial::from(colour))),
            pose,
        ));
    }

    commands.spawn((
        Lamp,
        PointLight {
            intensity: 1800.0,
            radius: 0.08,
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(-2.0, 2.5, 1.0),
    ));
}

fn move_lamp(keys: Res<ButtonInput<KeyCode>>, mut lamps: Query<&mut Transform, With<Lamp>>) {
    if keys.just_pressed(KeyCode::Space) {
        for mut lamp in &mut lamps {
            lamp.translation.x = -lamp.translation.x;
        }
    }
}
