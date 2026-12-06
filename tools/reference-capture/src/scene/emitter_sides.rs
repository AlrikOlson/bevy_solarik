//! A 6 m square emitter in the plane y = 0 between two rows of five square
//! receivers: one row 1 m below the plane and one row 1 m above it. Each
//! receiver is turned 45 degrees about x, so its lit face points at the plane
//! and at the camera. The five receivers of a row are a diffuse surface, a
//! rough metal, a glossy metal, a polished metal and a mirror (`RECEIVERS`).
//!
//! The emitter is black and reflects nothing, the sky is black, and every
//! straight line from a receiver below the plane to a receiver above it
//! crosses the emitter. A row therefore receives light only when the
//! emitter's face on its side emits.
//!
//! The cases differ in the emitter:
//!
//! - one-sided: a single-sided material. The face whose vertices run
//!   counter-clockwise points to -y, so only the lower row is lit.
//! - double-sided: a double-sided material. Both rows are lit.
//! - mirrored: the single-sided emitter under a transform that mirrors x. The
//!   mirror image reverses the order of the vertices, so the counter-clockwise
//!   face points to +y and only the upper row is lit.
//! - unculled: the single-sided emitter with back-face culling switched off,
//!   seen from above. The rasteriser draws its back face, which does not emit.
//!
//! The camera is 7 m in front of the origin and 0.6 m off the plane. In the
//! first three cases it is on the side of a face that emits and sees that face
//! between the two rows. In the unculled case it sees the back face.
//!
//! Two more cases repeat the one-sided and the unculled case behind a window:
//! a slab of glass 5 cm thick, 2 m in front of the camera, that covers the
//! camera's whole view. Every camera ray is refracted at both faces of the
//! slab, so the realtime renderer shades the emitter and the receivers in its
//! glass pass in place of the passes that shade rasterised surfaces.
use super::{place, ray_mesh};
use crate::Result;
use bevy::{prelude::*, render::render_resource::Face};
use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};

/// Radiance of the emitter in every colour channel.
pub const RADIANCE: f32 = 1.0;
/// Side of the square emitter, in metres.
pub const EMITTER_SIDE_M: f32 = 6.0;
/// Side of each square receiver, in metres.
pub const RECEIVER_SIDE_M: f32 = 0.7;
/// Distance of each receiver's centre from the emitter's plane, in metres.
pub const RECEIVER_DISTANCE_M: f32 = 1.0;
/// Base colour of every receiver in each linear colour channel.
pub const RECEIVER_COLOUR: f32 = 0.8;
/// Vertical field of view of the camera, in degrees.
const FOV_DEGREES: f32 = 30.0;
/// Width, height and thickness of the window, in metres.
const WINDOW_SIZE_M: Vec3 = Vec3::new(2.4, 2.4, 0.05);
/// z of the window's centre, in metres. The camera is at z = 7 m.
const WINDOW_Z_M: f32 = 5.0;
/// Index of refraction of the window's glass.
pub const WINDOW_IOR: f32 = 1.5;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Emitter {
    OneSided,
    DoubleSided,
    Mirrored,
    Unculled,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Case {
    pub name: &'static str,
    pub emitter: Emitter,
    /// Whether the camera looks through the window.
    pub window: bool,
}

pub const CASES: [Case; 6] = [
    Case {
        name: "emitter-one-sided",
        emitter: Emitter::OneSided,
        window: false,
    },
    Case {
        name: "emitter-double-sided",
        emitter: Emitter::DoubleSided,
        window: false,
    },
    Case {
        name: "emitter-mirrored",
        emitter: Emitter::Mirrored,
        window: false,
    },
    Case {
        name: "emitter-unculled",
        emitter: Emitter::Unculled,
        window: false,
    },
    Case {
        name: "emitter-one-sided-window",
        emitter: Emitter::OneSided,
        window: true,
    },
    Case {
        name: "emitter-unculled-window",
        emitter: Emitter::Unculled,
        window: true,
    },
];

impl Emitter {
    /// Whether the emitter's face toward the row at y = `side` metres emits.
    /// `side` is -1 for the lower row and 1 for the upper row.
    pub fn emits_toward(self, side: f32) -> bool {
        match self {
            Self::OneSided | Self::Unculled => side < 0.0,
            Self::DoubleSided => true,
            Self::Mirrored => side > 0.0,
        }
    }

    /// y of the camera, in metres.
    fn camera_height(self) -> f32 {
        match self {
            Self::OneSided | Self::DoubleSided => -0.6,
            Self::Mirrored | Self::Unculled => 0.6,
        }
    }

    /// Whether the face that the camera sees emits.
    pub fn camera_sees_emitting_face(self) -> bool {
        self.emits_toward(self.camera_height())
    }
}

/// One receiver of a row.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Receiver {
    pub name: &'static str,
    /// x of the receiver's centre, in metres.
    pub x: f32,
    pub metallic: f32,
    pub perceptual_roughness: f32,
}

/// The receivers of each row. The realtime renderer takes the emitter's light
/// on the diffuse one from light samples, on the rough metal from light
/// samples and from reflection rays that hit the emitter, and on the glossy
/// metal from reflection rays only. The polished metal is not a mirror for the
/// mirror pass, because its metallic value is below 1: its reflection ray
/// reads a black emitter's radiance from the triangle's positions
/// (`constant_emitter_radiance`). The mirror takes the light from the mirror
/// pass.
pub const RECEIVERS: [Receiver; 5] = [
    Receiver {
        name: "diffuse",
        x: -2.2,
        metallic: 0.0,
        perceptual_roughness: 1.0,
    },
    Receiver {
        name: "rough metal",
        x: -1.1,
        metallic: 1.0,
        perceptual_roughness: 0.5,
    },
    Receiver {
        name: "glossy metal",
        x: 0.0,
        metallic: 1.0,
        perceptual_roughness: 0.12,
    },
    Receiver {
        name: "polished metal",
        x: 1.1,
        metallic: 0.99,
        perceptual_roughness: 0.0,
    },
    Receiver {
        name: "mirror",
        x: 2.2,
        metallic: 1.0,
        perceptual_roughness: 0.0,
    },
];

/// Position and orientation of the receiver at x = `x` metres in the row at
/// y = `side` metres. Its lit face is the +z face of a square in the local xy
/// plane.
pub fn receiver_transform(x: f32, side: f32) -> Transform {
    Transform::from_xyz(x, side * RECEIVER_DISTANCE_M, 0.0)
        .with_rotation(Quat::from_rotation_x(side * FRAC_PI_4))
}

pub fn camera(case: usize) -> (Vec3, Vec3, f32) {
    (
        Vec3::new(0.0, CASES[case].emitter.camera_height(), 7.0),
        Vec3::ZERO,
        FOV_DEGREES,
    )
}

pub fn setup(world: &mut World, case: usize) -> Result<()> {
    let emitter = CASES[case].emitter;
    let double_sided = emitter == Emitter::DoubleSided;
    let panel = ray_mesh(
        world,
        Mesh::from(Rectangle::new(EMITTER_SIDE_M, EMITTER_SIDE_M)),
    )?;
    let glow = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: Color::BLACK,
            emissive: LinearRgba::rgb(RADIANCE, RADIANCE, RADIANCE),
            reflectance: 0.0,
            double_sided,
            cull_mode: (!double_sided && emitter != Emitter::Unculled).then_some(Face::Back),
            ..default()
        });
    // A rotation of 90 degrees about x turns the rectangle's +z face, whose
    // vertices run counter-clockwise, toward -y.
    let mut transform = Transform::from_rotation(Quat::from_rotation_x(FRAC_PI_2));
    if emitter == Emitter::Mirrored {
        transform.scale = Vec3::new(-1.0, 1.0, 1.0);
    }
    place(world, &panel, &glow, transform);

    let square = ray_mesh(
        world,
        Mesh::from(Rectangle::new(RECEIVER_SIDE_M, RECEIVER_SIDE_M)),
    )?;
    for receiver in &RECEIVERS {
        let surface = world
            .resource_mut::<Assets<StandardMaterial>>()
            .add(StandardMaterial {
                base_color: Color::linear_rgb(RECEIVER_COLOUR, RECEIVER_COLOUR, RECEIVER_COLOUR),
                metallic: receiver.metallic,
                perceptual_roughness: receiver.perceptual_roughness,
                reflectance: 0.0,
                ..default()
            });
        for side in [-1.0, 1.0] {
            place(
                world,
                &square,
                &surface,
                receiver_transform(receiver.x, side),
            );
        }
    }

    if CASES[case].window {
        let slab = ray_mesh(
            world,
            Mesh::from(Cuboid::new(
                WINDOW_SIZE_M.x,
                WINDOW_SIZE_M.y,
                WINDOW_SIZE_M.z,
            )),
        )?;
        // A material with full specular transmission and a thickness above
        // zero is a solid volume of glass for the ray-traced passes.
        let glass = world
            .resource_mut::<Assets<StandardMaterial>>()
            .add(StandardMaterial {
                specular_transmission: 1.0,
                thickness: WINDOW_SIZE_M.z,
                ior: WINDOW_IOR,
                perceptual_roughness: 0.0,
                cull_mode: None,
                ..default()
            });
        place(
            world,
            &slab,
            &glass,
            Transform::from_xyz(0.0, 0.0, WINDOW_Z_M),
        );
    }
    Ok(())
}
