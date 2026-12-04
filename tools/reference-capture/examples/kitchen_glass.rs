//! Space plays or pauses the 121-pose kitchen motion. Arrow keys scrub it.
use bevy::{camera::Exposure, prelude::*, render::view::Tonemapping};
use bevy_solarik::prelude::*;
use solarik_reference::scene::{self, Subject, kitchen};

#[derive(Resource, Default)]
struct Playback {
    phase: f32,
    playing: bool,
    thin_panes: bool,
}

fn main() {
    App::new()
        .add_plugins((
            DefaultPlugins.set(WindowPlugin {
                primary_window: Some(Window {
                    title: "Kitchen glass · Space to play · Arrows to scrub · G to switch glass"
                        .into(),
                    ..default()
                }),
                ..default()
            }),
            SolarikPlugins,
        ))
        .init_resource::<Playback>()
        .add_systems(Startup, setup)
        .add_systems(Update, (controls, move_kitchen).chain())
        .run();
}

fn setup(world: &mut World) {
    scene::setup(world, Subject::Kitchen)
        .expect("the kitchen meshes have complete vertex attributes");
    let (eye, look, fov) = kitchen::camera(0.0);
    world.spawn((
        Camera3d::default(),
        Projection::Perspective(PerspectiveProjection {
            near: 0.001,
            fov: fov.to_radians(),
            ..default()
        }),
        Exposure { ev100: 0.0 },
        Tonemapping::Reinhard,
        Transform::from_translation(eye).looking_at(look, Vec3::Y),
        SolarikLighting::default(),
    ));
}

fn controls(
    keys: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
    mut motion: ResMut<Playback>,
    mut commands: Commands,
) {
    if keys.just_pressed(KeyCode::KeyG) {
        motion.thin_panes = !motion.thin_panes;
        let thin = motion.thin_panes;
        commands.queue(move |world: &mut World| kitchen::use_thin_panes(world, thin));
    }
    if keys.just_pressed(KeyCode::Space) {
        if motion.phase == 1.0 {
            motion.phase = 0.0;
        }
        motion.playing = !motion.playing;
    }
    let direction =
        i32::from(keys.pressed(KeyCode::ArrowRight)) - i32::from(keys.pressed(KeyCode::ArrowLeft));
    if direction != 0 || motion.playing {
        let speed = if direction != 0 {
            direction as f32
        } else {
            1.0
        };
        motion.phase = (motion.phase + speed * time.delta_secs() / 6.0).clamp(0.0, 1.0);
        if motion.phase == 1.0 || direction != 0 {
            motion.playing = false;
        }
    }
}

fn move_kitchen(world: &mut World) {
    let playback = world.resource_ref::<Playback>();
    if !playback.is_changed() {
        return;
    }
    let phase = playback.phase;
    kitchen::set_pose(world, phase);
    let (eye, look, _) = kitchen::camera(phase);
    for mut transform in world
        .query_filtered::<&mut Transform, With<Camera3d>>()
        .iter_mut(world)
    {
        *transform = Transform::from_translation(eye).looking_at(look, Vec3::Y);
    }
}
