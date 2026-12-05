//! Space plays the glass motion, arrows scrub, B closes the shutter and S changes the solar disk.
use bevy::{camera::Exposure, prelude::*, render::view::Tonemapping};
use bevy_solarik::prelude::*;
use solarik_reference::scene::{self, Subject, kitchen};

#[derive(Resource, Default)]
struct Playback {
    phase: f32,
    playing: bool,
    thin_panes: bool,
    blocked: bool,
    wide_sun: bool,
    counter_view: bool,
}

fn main() {
    App::new()
        .add_plugins((
            DefaultPlugins.set(WindowPlugin {
                primary_window: Some(Window {
                    title: "Kitchen glass · Space/Arrows move · C view · G glass · B shutter · S sun size"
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
    let sun = kitchen::add_sun(world).expect("the kitchen shutter has complete vertex attributes");
    world.insert_resource(sun);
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
    sun: Res<kitchen::KitchenSun>,
) {
    if keys.just_pressed(KeyCode::KeyC) {
        motion.counter_view = !motion.counter_view;
    }
    if keys.just_pressed(KeyCode::KeyB) {
        motion.blocked = !motion.blocked;
        let (sun, blocked) = (*sun, motion.blocked);
        commands.queue(move |world: &mut World| sun.set_blocked(world, blocked));
    }
    if keys.just_pressed(KeyCode::KeyS) {
        motion.wide_sun = !motion.wide_sun;
        let (sun, wide) = (*sun, motion.wide_sun);
        commands.queue(move |world: &mut World| sun.set_wide(world, wide));
    }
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
    let camera = if playback.counter_view {
        kitchen::counter_camera()
    } else {
        let (eye, look, _) = kitchen::camera(phase);
        Transform::from_translation(eye).looking_at(look, Vec3::Y)
    };
    kitchen::set_pose(world, phase);
    for mut transform in world
        .query_filtered::<&mut Transform, With<Camera3d>>()
        .iter_mut(world)
    {
        *transform = camera;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shutter_source_and_counter_view_respond_to_game_input() {
        let mut app = App::new();
        app.init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<StandardMaterial>>()
            .init_resource::<Time>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<Playback>()
            .add_systems(Startup, setup)
            .add_systems(Update, (controls, move_kitchen).chain());
        app.update();
        let state = |world: &mut World| {
            let sun = world.resource::<kitchen::KitchenSun>().light;
            let width = world.get::<bevy::light::SunDisk>(sun).unwrap().angular_size;
            let shutter = world
                .query::<(&Name, &Transform)>()
                .iter(world)
                .find(|(name, _)| name.as_str() == "Sun shutter")
                .unwrap()
                .1
                .translation;
            let camera = *world
                .query_filtered::<&Transform, With<Camera3d>>()
                .single(world)
                .unwrap();
            (width, shutter, camera)
        };
        let original = state(app.world_mut());
        for turn in 0..2 {
            let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            keys.reset_all();
            for key in [KeyCode::KeyB, KeyCode::KeyS, KeyCode::KeyC] {
                keys.press(key);
            }
            app.update();
            let current = state(app.world_mut());
            if turn == 0 {
                assert!(current.0 > original.0);
                assert!((original.1 - current.1 - Vec3::Z * 0.55).length() < 1e-6);
                assert_eq!(current.2, kitchen::counter_camera());
            } else {
                assert_eq!(current, original);
            }
        }
    }
}
