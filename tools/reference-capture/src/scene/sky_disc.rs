//! The floor and the black plate of `shadow_edge`, lit by a sky image in place
//! of a sun. The image holds one disc of constant radiance on a uniform
//! background. The plate covers x from -1.5 m to 0 at a height of 0.6 m and
//! reflects nothing.
//!
//! Case 0 is a small sun: a disc of 1.5 degrees half-angle and radiance 4,000
//! on a black background. Its centre direction (1, 1, 0.12) lies on the edge
//! between two faces of the cube image, 44.8 degrees above the horizon. A
//! cosine-distributed ray from a floor point meets the disc with a
//! probability of 0.05%. The floor point `LIT` sees the whole disc, and the
//! plate hides the whole disc from the floor point `SHADOWED`.
//!
//! Case 1 is a broad light: a cap of 25 degrees half-angle and radiance 2 on
//! a background of radiance 0.25. Cosine-distributed rays alone measure its
//! irradiance with little noise.
use super::{cubemap, shadow_edge};
use crate::Result;
use bevy::{math::DVec3, prelude::*};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Case {
    pub name: &'static str,
    /// Direction from the scene to the disc's centre; normalised on use.
    pub direction: Vec3,
    pub half_angle_degrees: f32,
    /// Radiance inside the disc, equal in the three channels.
    pub radiance: f32,
    /// Radiance of every other direction.
    pub background: f32,
    /// Texels per edge of a face of the cube image.
    pub face: u32,
}

pub const CASES: [Case; 2] = [
    Case {
        name: "sky-disc-small",
        direction: Vec3::new(1.0, 1.0, 0.12),
        half_angle_degrees: 1.5,
        radiance: 4000.0,
        background: 0.0,
        face: 256,
    },
    Case {
        name: "sky-disc-broad",
        direction: Vec3::new(0.3, 1.0, -0.2),
        half_angle_degrees: 25.0,
        radiance: 2.0,
        background: 0.25,
        face: 256,
    },
];

/// A floor point 0.5 m outside the plate's edge, 1 cm above the floor.
pub const LIT: Vec3 = Vec3::new(0.5, 0.01, 0.2);
/// A floor point under the plate, 1 cm above the floor. In case 0 the ray
/// from it to the disc's centre meets the plate 0.21 m inside the plate's edge.
pub const SHADOWED: Vec3 = Vec3::new(-0.8, 0.01, 0.2);
/// A point above the floor and the plate. A probe here that faces up sees
/// the upper half of the sky and nothing else.
pub const ABOVE: Vec3 = Vec3::new(0.0, 3.0, 0.0);

impl Case {
    /// Radiance that the sky image holds for the world direction `direction`.
    pub fn sky(&self, direction: Vec3) -> f32 {
        let cosine = direction.normalize().dot(self.direction.normalize());
        if cosine >= self.half_angle_degrees.to_radians().cos() {
            self.radiance
        } else {
            self.background
        }
    }

    /// Irradiance from the sky image at an unoccluded point with unit normal
    /// `normal`: the sum over the image's texels of radiance x cosine of the
    /// angle to the normal x the texel's solid angle. One channel; the three
    /// channels are equal.
    pub fn irradiance(&self, normal: DVec3) -> f64 {
        let size = f64::from(self.face);
        let mut sum = 0.0;
        for face in 0..6 {
            for y in 0..self.face {
                for x in 0..self.face {
                    let u = (2.0 * f64::from(x) + 1.0) / size - 1.0;
                    let v = (2.0 * f64::from(y) + 1.0) / size - 1.0;
                    // The directions of `cubemap`, with the same change of
                    // handedness.
                    let cube = match face {
                        0 => DVec3::new(1.0, -v, -u),
                        1 => DVec3::new(-1.0, -v, u),
                        2 => DVec3::new(u, 1.0, v),
                        3 => DVec3::new(u, -1.0, -v),
                        4 => DVec3::new(u, -v, 1.0),
                        _ => DVec3::new(-u, -v, -1.0),
                    };
                    let world = (cube * DVec3::new(1.0, 1.0, -1.0)).normalize();
                    let r2 = 1.0 + u * u + v * v;
                    let solid_angle = (2.0 / size) * (2.0 / size) / (r2 * r2.sqrt());
                    sum += f64::from(self.sky(world.as_vec3()))
                        * world.dot(normal).max(0.0)
                        * solid_angle;
                }
            }
        }
        sum
    }
}

pub fn camera(_case: usize) -> (Vec3, Vec3, f32) {
    (Vec3::new(0.0, 0.9, 3.0), Vec3::new(0.0, 0.2, 0.0), 40.0)
}

pub fn setup(world: &mut World, case: usize) -> Result<()> {
    shadow_edge::floor_and_plate(world)?;
    let case = CASES[case];
    let sky = world
        .resource_mut::<Assets<Image>>()
        .add(cubemap(case.face, |direction| {
            Vec3::splat(case.sky(direction))
        }));
    world.insert_resource(bevy_solarik::scene::SolarikSkyLight {
        image: Some(sky),
        intensity: 1.0,
    });
    Ok(())
}
