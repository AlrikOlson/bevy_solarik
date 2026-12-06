//! A plain rough diffuse floor half shadowed by a black plate 0.6 m above it,
//! under a sun that shines straight down. The plate covers x < 0, so the
//! shadow edge lies on the line x = 0 of the floor. The cases differ in the
//! size of the sun disk and in the camera: one looks down from 0.45 m with an
//! 8 degree field of view (0.33 mm per pixel at 384 x 192), the other from the
//! same height with a 60 degree field of view at 1920 x 1080. The sky is
//! black and the plate reflects nothing, so the shadowed half receives no
//! light and the edge goes from the lit level to zero.
use super::{SceneObject, ray_mesh};
use crate::Result;
use bevy::{light::SunDisk, prelude::*};
use bevy_solarik::scene::RaytracingMesh3d;

pub const PLATE_HEIGHT_M: f32 = 0.6;
pub const CAMERA_HEIGHT_M: f32 = 0.45;
/// Full angle of the real sun's disk, in radians.
pub const SUN_DISK_RAD: f32 = 0.0093;
const FLOOR_COLOR: f32 = 0.8;
const SUN_LUX: f32 = 10.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Case {
    pub name: &'static str,
    /// Full angle of the sun disk in radians; zero for a point-like sun.
    pub sun_disk_rad: f32,
    pub vertical_fov_degrees: f32,
    pub dimensions: [u32; 2],
}

pub const CASES: [Case; 4] = [
    Case {
        name: "shadow-edge-hard-close",
        sun_disk_rad: 0.0,
        vertical_fov_degrees: 8.0,
        dimensions: [384, 192],
    },
    Case {
        name: "shadow-edge-sun-close",
        sun_disk_rad: SUN_DISK_RAD,
        vertical_fov_degrees: 8.0,
        dimensions: [384, 192],
    },
    Case {
        name: "shadow-edge-hard-wide",
        sun_disk_rad: 0.0,
        vertical_fov_degrees: 60.0,
        dimensions: [1920, 1080],
    },
    Case {
        name: "shadow-edge-sun-wide",
        sun_disk_rad: SUN_DISK_RAD,
        vertical_fov_degrees: 60.0,
        dimensions: [1920, 1080],
    },
];

impl Case {
    /// Floor width that one pixel covers, in metres.
    pub fn metres_per_pixel(&self) -> f32 {
        2.0 * CAMERA_HEIGHT_M * (0.5 * self.vertical_fov_degrees.to_radians()).tan()
            / self.dimensions[1] as f32
    }
}

pub fn camera(case: usize) -> (Vec3, Vec3, f32) {
    // The small z offset keeps the up vector of `looking_at` off the view axis.
    (
        Vec3::new(0.0, CAMERA_HEIGHT_M, 1.0e-4),
        Vec3::ZERO,
        CASES[case].vertical_fov_degrees,
    )
}

pub fn setup(world: &mut World, case: usize) -> Result<()> {
    floor_and_plate(world)?;
    world.spawn((
        SceneObject,
        DirectionalLight {
            color: Color::WHITE,
            illuminance: SUN_LUX,
            ..default()
        },
        SunDisk {
            angular_size: CASES[case].sun_disk_rad,
            ..default()
        },
        // Straight down; Z is perpendicular to the light direction.
        Transform::IDENTITY.looking_to(-Vec3::Y, Vec3::Z),
    ));
    Ok(())
}

/// The floor, 2 m x 2 m with its top at y = 0, and the black plate, 1.5 m x
/// 2 m at y = `PLATE_HEIGHT_M`, which covers x from -1.5 m to 0.
pub(super) fn floor_and_plate(world: &mut World) -> Result<()> {
    let floor = ray_mesh(world, Cuboid::new(2.0, 0.01, 2.0).into())?;
    let floor_material = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: Color::linear_rgb(FLOOR_COLOR, FLOOR_COLOR, FLOOR_COLOR),
            perceptual_roughness: 1.0,
            metallic: 0.0,
            ..default()
        });
    world.spawn((
        SceneObject,
        Name::new("Floor"),
        Mesh3d(floor.clone()),
        RaytracingMesh3d(floor),
        MeshMaterial3d(floor_material),
        Transform::from_xyz(0.0, -0.005, 0.0),
    ));
    let plate = ray_mesh(world, Cuboid::new(1.5, 0.002, 2.0).into())?;
    let black = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: Color::BLACK,
            perceptual_roughness: 1.0,
            reflectance: 0.0,
            ..default()
        });
    world.spawn((
        SceneObject,
        Name::new("Shadow plate"),
        Mesh3d(plate.clone()),
        RaytracingMesh3d(plate),
        MeshMaterial3d(black),
        Transform::from_xyz(-0.75, PLATE_HEIGHT_M, 0.0),
    ));
    Ok(())
}
