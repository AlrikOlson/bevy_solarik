//! A picket fence on a matte floor under a moving sun, with a polished sphere
//! and a matte sphere beside it. The sun is the only light, so the realtime
//! renderer samples it through its analytic-light path. The capture tool's
//! fixed exposure is EV100 0. Over 121 frames at 60 frames per second:
//!
//! - Frames 0 to 59: the sun turns from azimuth 20 degrees to 79 degrees,
//!   1 degree per frame, 30 degrees above the floor.
//! - Frame 60: the sun jumps 90 degrees, to azimuth 169 degrees, and stays.
//! - Frame 90: the sun is switched off.
//! - Frame 105: the sun is switched on again at azimuth 169 degrees.
//!
//! Lengths are metres.
use super::{SceneObject, ray_mesh};
use crate::Result;
use bevy::{light::SunDisk, prelude::*};
use bevy_solarik::scene::RaytracingMesh3d;

/// Frames of one replay, frame 0 included.
pub const FRAMES: u32 = 121;
/// Named frames for still images and the reference comparison.
pub const POSES: [(&str, u32); 4] = [("turning", 30), ("jumped", 60), ("off", 90), ("on", 105)];

const ELEVATION_DEGREES: f32 = 30.0;
const START_AZIMUTH_DEGREES: f32 = 20.0;
const TURN_FRAMES: u32 = 60;
const JUMP_DEGREES: f32 = 90.0;
/// First frame with the sun switched off.
pub const OFF_FRAME: u32 = 90;
/// First frame with the sun switched on again.
pub const ON_FRAME: u32 = 105;
const ILLUMINANCE_LUX: f32 = 4.0;
/// Angular diameter of the sun in radians: a 2.9 degree source.
const ANGULAR_SIZE: f32 = 0.05;

const SLATS: u32 = 9;
const SLAT_WIDTH: f32 = 0.05;
const SLAT_GAP: f32 = 0.04;
const SLAT_HEIGHT: f32 = 0.5;
const SLAT_DEPTH: f32 = 0.02;

#[derive(Resource)]
pub struct SunRig {
    sun: Entity,
}

pub fn camera() -> (Vec3, Vec3, f32) {
    (Vec3::new(0.0, 1.1, 1.6), Vec3::new(0.0, 0.1, 0.0), 40.0)
}

/// Sun azimuth in degrees at `frame`.
#[must_use]
pub fn azimuth_degrees(frame: u32) -> f32 {
    let turned = frame.min(TURN_FRAMES - 1) as f32;
    let jump = if frame >= TURN_FRAMES {
        JUMP_DEGREES
    } else {
        0.0
    };
    START_AZIMUTH_DEGREES + turned + jump
}

/// Direction towards the sun at `frame`.
#[must_use]
pub fn sun_direction(frame: u32) -> Vec3 {
    let azimuth = azimuth_degrees(frame).to_radians();
    let (sin_e, cos_e) = ELEVATION_DEGREES.to_radians().sin_cos();
    // Azimuth 0 points at the camera (+z); positive azimuths turn towards -x.
    Vec3::new(-azimuth.sin() * cos_e, sin_e, azimuth.cos() * cos_e)
}

/// Sun illuminance in lux at `frame`.
#[must_use]
pub fn illuminance(frame: u32) -> f32 {
    if (OFF_FRAME..ON_FRAME).contains(&frame) {
        0.0
    } else {
        ILLUMINANCE_LUX
    }
}

fn spawn(
    world: &mut World,
    name: &'static str,
    mesh: &Handle<Mesh>,
    material: &Handle<StandardMaterial>,
    transform: Transform,
) {
    world.spawn((
        SceneObject,
        Name::new(name),
        Mesh3d(mesh.clone()),
        RaytracingMesh3d(mesh.clone()),
        MeshMaterial3d(material.clone()),
        transform,
    ));
}

fn surface(
    world: &mut World,
    rgb: Vec3,
    roughness: f32,
    metallic: f32,
) -> Handle<StandardMaterial> {
    world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: Color::linear_rgb(rgb.x, rgb.y, rgb.z),
            perceptual_roughness: roughness,
            metallic,
            ..default()
        })
}

pub(super) fn setup(world: &mut World) -> Result<()> {
    let cube = ray_mesh(world, Cuboid::new(1.0, 1.0, 1.0).into())?;
    let sphere = ray_mesh(world, Sphere::new(1.0).mesh().uv(64, 32))?;
    let floor = surface(world, Vec3::splat(0.5), 0.8, 0.0);
    let paint = surface(world, Vec3::new(0.7, 0.66, 0.6), 0.6, 0.0);
    let steel = surface(world, Vec3::new(0.9, 0.88, 0.85), 0.15, 1.0);
    let clay = surface(world, Vec3::new(0.6, 0.3, 0.2), 0.7, 0.0);

    spawn(
        world,
        "Floor",
        &cube,
        &floor,
        Transform::from_xyz(0.0, -0.01, 0.0).with_scale(Vec3::new(3.0, 0.02, 3.0)),
    );
    let pitch = SLAT_WIDTH + SLAT_GAP;
    let first = -0.5 * pitch * (SLATS - 1) as f32;
    for slat in 0..SLATS {
        spawn(
            world,
            "Fence slat",
            &cube,
            &paint,
            Transform::from_xyz(first + pitch * slat as f32, SLAT_HEIGHT / 2.0, -0.2)
                .with_scale(Vec3::new(SLAT_WIDTH, SLAT_HEIGHT, SLAT_DEPTH)),
        );
    }
    spawn(
        world,
        "Fence rail",
        &cube,
        &paint,
        Transform::from_xyz(0.0, 0.35, -0.225).with_scale(Vec3::new(
            pitch * SLATS as f32,
            0.04,
            0.02,
        )),
    );
    spawn(
        world,
        "Polished sphere",
        &sphere,
        &steel,
        Transform::from_xyz(-0.3, 0.12, 0.25).with_scale(Vec3::splat(0.12)),
    );
    spawn(
        world,
        "Matte sphere",
        &sphere,
        &clay,
        Transform::from_xyz(0.3, 0.12, 0.25).with_scale(Vec3::splat(0.12)),
    );
    let sun = world
        .spawn((
            SceneObject,
            Name::new("Sun"),
            DirectionalLight {
                color: Color::WHITE,
                illuminance: illuminance(0),
                ..default()
            },
            SunDisk {
                angular_size: ANGULAR_SIZE,
                ..default()
            },
            Transform::IDENTITY.looking_to(-sun_direction(0), Vec3::Y),
        ))
        .id();
    world.insert_resource(SunRig { sun });
    Ok(())
}

/// Set the sun of `frame`.
pub fn animate(world: &mut World, frame: u32) -> Result<()> {
    let sun = world.resource::<SunRig>().sun;
    let mut entity = world.entity_mut(sun);
    entity.insert(Transform::IDENTITY.looking_to(-sun_direction(frame), Vec3::Y));
    let mut light = entity
        .get_mut::<DirectionalLight>()
        .ok_or("the sun lost its light")?;
    let lux = illuminance(frame);
    if light.illuminance != lux {
        light.illuminance = lux;
    }
    Ok(())
}

pub fn release(world: &mut World) {
    world.remove_resource::<SunRig>();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sun_turns_one_degree_per_frame_then_jumps_ninety_degrees() {
        assert_eq!(azimuth_degrees(0), 20.0);
        assert_eq!(azimuth_degrees(59), 79.0);
        assert_eq!(azimuth_degrees(60), 169.0);
        assert_eq!(azimuth_degrees(120), 169.0);
        for frame in 1..TURN_FRAMES {
            let step = sun_direction(frame).angle_between(sun_direction(frame - 1));
            // One degree of azimuth at 30 degrees elevation is cos(30°) degrees of arc.
            assert!((step.to_degrees() - 30f32.to_radians().cos()).abs() < 1e-3);
        }
        assert!(sun_direction(0).y > 0.49 && sun_direction(0).y < 0.51);
    }

    #[test]
    fn the_sun_is_off_from_frame_ninety_until_frame_one_hundred_and_five() {
        assert_eq!(illuminance(89), ILLUMINANCE_LUX);
        assert_eq!(illuminance(90), 0.0);
        assert_eq!(illuminance(104), 0.0);
        assert_eq!(illuminance(105), ILLUMINANCE_LUX);
        assert_eq!(illuminance(120), ILLUMINANCE_LUX);
    }

    #[test]
    fn every_pose_is_a_replay_frame() {
        assert!(POSES.iter().all(|&(_, frame)| frame < FRAMES));
    }
}
