//! Two fitting-room mirrors and a moving subject. Each glass face has its own hinge.
use super::{SceneObject, actor, material as make_material, place};
use crate::Result;
use bevy::prelude::*;
use std::f32::consts::{PI, TAU};

/// The front face of the unit cube lies half a thickness from the mesh origin.
const GLASS: f32 = 0.025;
const FRAME: f32 = 0.085;
const MARKER: Vec3 = Vec3::new(-0.47, 1.94, 0.12);

#[derive(Clone, Copy)]
enum MovingPart {
    Panel { rear: bool, frame: bool },
    Subject(Transform),
}

#[derive(Component)]
struct Motion(MovingPart);

fn phase(frame: u32) -> f32 {
    frame.saturating_sub(12) as f32 * TAU / 120.0
}

/// Parallel during the opening translation, then independently yawing around their centers.
/// Local +Z always points into the room on the reflecting face.
pub fn plane(frame: u32, rear: bool) -> Transform {
    let t = phase(frame);
    let tilt = ((frame.saturating_sub(43) as f32) / 18.0).min(1.0);
    let (center, yaw) = if rear {
        (
            Vec3::new(-0.05, 1.44, 2.38 + 0.21 * (1.7 * t).sin()),
            PI - 0.24 * tilt * (1.3 * t).sin(),
        )
    } else {
        (
            Vec3::new(0.04, 1.34, -0.84 + 0.16 * t.sin()),
            0.17 * tilt * t.sin(),
        )
    };
    Transform::from_translation(center).with_rotation(Quat::from_rotation_y(yaw))
}

fn subject_offset(frame: u32) -> Vec3 {
    let t = phase(frame);
    Vec3::new(
        0.35 * (1.2 * t).sin(),
        0.075 * (2.0 * t).sin(),
        0.10 * (0.85 * t).sin(),
    )
}

/// Center of a bright two-sided badge on the subject, also visible after two reflections.
pub fn marker(frame: u32) -> Vec3 {
    MARKER + subject_offset(frame)
}

pub fn camera(frame: u32, second: bool) -> (Vec3, Vec3, f32) {
    let t = phase(frame);
    let x = if second { -0.62 } else { 0.48 };
    let eye = Vec3::new(x + 0.12 * (0.65 * t).sin(), 1.48 + 0.035 * t.sin(), 1.62);
    (eye, Vec3::new(0.01, 1.40, -0.84), 48.0)
}

fn pose(part: MovingPart, frame: u32) -> Transform {
    match part {
        MovingPart::Panel {
            rear,
            frame: is_frame,
        } => {
            let mut p = plane(frame, rear);
            let thickness = if is_frame { FRAME } else { GLASS };
            let recess = if is_frame { GLASS } else { 0.0 };
            p.translation -= (p.rotation * Vec3::Z) * (0.5 * thickness + recess);
            let width = if rear { 3.00 } else { 2.70 };
            let border = if is_frame { 0.10 } else { 0.0 };
            p.with_scale(Vec3::new(width + border, 2.08 + border, thickness))
        }
        MovingPart::Subject(mut p) => {
            p.translation += subject_offset(frame);
            p
        }
    }
}

pub fn animate(world: &mut World, frame: u32) {
    for (motion, mut transform) in world.query::<(&Motion, &mut Transform)>().iter_mut(world) {
        let next = pose(motion.0, frame);
        transform.set_if_neq(next);
    }
}

pub(super) fn setup(world: &mut World) -> Result<()> {
    actor::setup(world, Some(0))?;
    let objects: Vec<_> = world
        .query_filtered::<(
            Entity,
            &Name,
            &Transform,
            &Mesh3d,
            &MeshMaterial3d<StandardMaterial>,
        ), With<SceneObject>>()
        .iter(world)
        .map(|(id, name, transform, mesh, material)| {
            (
                id,
                name.to_string(),
                *transform,
                mesh.0.clone(),
                material.0.clone(),
            )
        })
        .collect();
    for (id, name, transform, mesh, material) in objects {
        match name.as_str() {
            "Mirror" | "Mirror frame" => {
                let frame = name == "Mirror frame";
                world
                    .entity_mut(id)
                    .insert(Motion(MovingPart::Panel { rear: false, frame }));
                let back = place(world, &mesh, &material, Transform::IDENTITY);
                world.entity_mut(back).insert((
                    Name::new(if frame {
                        "Rear mirror frame"
                    } else {
                        "Rear mirror"
                    }),
                    Motion(MovingPart::Panel { rear: true, frame }),
                ));
                if !frame {
                    let paint = make_material(world, [0.98, 0.055, 0.025], 0.72, 0.0);
                    let rest = Transform::from_translation(MARKER)
                        .with_scale(Vec3::new(0.17, 0.105, 0.008));
                    let badge = place(world, &mesh, &paint, rest);
                    world
                        .entity_mut(badge)
                        .insert((Name::new("Copper badge"), Motion(MovingPart::Subject(rest))));
                }
            }
            "Face" | "Nose" | "Left eye" | "Right eye" | "Jacket" | "Collar" | "Left sleeve"
            | "Right sleeve" | "Stand" => {
                world
                    .entity_mut(id)
                    .insert(Motion(MovingPart::Subject(transform)));
            }
            _ => {}
        }
    }
    animate(world, 0);
    Ok(())
}
