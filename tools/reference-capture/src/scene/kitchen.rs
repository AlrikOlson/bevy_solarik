//! A drinking glass with a shared glass–water wall, in metres.
use super::{Result, SceneObject, Subject, emissive, material, place, ray_mesh};
use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};
use std::f32::consts::TAU;

const FLOOR: f32 = 0.006;
const WATERLINE: f32 = 0.086;
const INNER_RADIUS: f32 = 0.041;

#[derive(Component, Clone, Copy)]
enum Movable {
    Tumbler,
    Water,
    Spoon,
}

fn slide(t: f32) -> f32 {
    0.018 * (TAU * t).sin()
}

pub fn camera(t: f32) -> (Vec3, Vec3, f32) {
    let target = Vec3::new(slide(t), 0.083, 0.0);
    let outside = Vec3::new(0.033 + 0.072 * (TAU * t).sin(), 0.116, 0.312);
    let dive = ((t - 0.70) / 0.30).clamp(0.0, 1.0);
    let dive = dive * dive * (3.0 - 2.0 * dive);
    let inside = Vec3::new(slide(t) + 0.018, 0.063, 0.025);
    (
        outside.lerp(inside, dive),
        target.lerp(Vec3::new(slide(t), 0.052, -0.005), dive),
        36.0,
    )
}

/// A stationary view of both the refracted spoon and the light on the counter.
pub fn counter_camera() -> Transform {
    Transform::from_xyz(0.11, 0.25, 0.31).looking_at(Vec3::new(0.05, 0.035, 0.0), Vec3::Y)
}

/// One transform edit each for the glass, the fill level and the spoon.
pub fn set_pose(world: &mut World, t: f32) {
    for (part, mut transform) in world.query::<(&Movable, &mut Transform)>().iter_mut(world) {
        let swing = (TAU * t).sin();
        *transform = match part {
            Movable::Tumbler => Transform::from_xyz(slide(t), 0.0, 0.0),
            Movable::Water => {
                let fill = 1.0 + 0.18 * (t * std::f32::consts::PI).sin();
                Transform::from_xyz(slide(t), FLOOR * (1.0 - fill), 0.0)
                    .with_scale(Vec3::new(1.0, fill, 1.0))
            }
            Movable::Spoon => Transform::from_xyz(slide(t) - 0.012 + 0.006 * swing, 0.010, -0.005)
                .with_rotation(
                    Quat::from_rotation_z(-0.235 + 0.10 * swing)
                        * Quat::from_rotation_y(-0.30 + 0.48 * swing),
                ),
        };
    }
}

/// The public Bevy light and a movable opaque shutter used by the kitchen replay.
#[derive(Resource, Clone, Copy)]
pub struct KitchenSun {
    pub light: Entity,
    shutter: Entity,
    closed_position: Vec3,
}

impl KitchenSun {
    pub fn set_blocked(self, world: &mut World, blocked: bool) {
        let offset = if blocked { Vec3::ZERO } else { Vec3::Z * 0.55 };
        world
            .get_mut::<Transform>(self.shutter)
            .expect("authored kitchen shutter")
            .translation = self.closed_position + offset;
    }

    pub fn set_wide(self, world: &mut World, wide: bool) {
        world
            .get_mut::<bevy::light::SunDisk>(self.light)
            .expect("authored kitchen sun disk")
            .angular_size = if wide { 0.18 } else { 0.025 };
    }
}

pub fn add_sun(world: &mut World) -> Result<KitchenSun> {
    let pose = Transform::from_xyz(-0.82, 0.55, -0.12).looking_at(Vec3::ZERO, Vec3::Y);
    let light = world
        .spawn((
            SceneObject,
            Name::new("Kitchen sun"),
            DirectionalLight {
                illuminance: 7.0,
                ..default()
            },
            bevy::light::SunDisk {
                angular_size: 0.025,
                ..default()
            },
            pose,
        ))
        .id();
    let mesh = ray_mesh(world, Mesh::from(Cuboid::from_size(Vec3::ONE)))?;
    let matte = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: Color::BLACK,
            reflectance: 0.0,
            ..default()
        });
    let closed_position = Vec3::new(0.0, 0.065, 0.0) + pose.back().as_vec3() * 0.28;
    let shutter = place(
        world,
        &mesh,
        &matte,
        Transform {
            translation: closed_position + Vec3::Z * 0.55,
            rotation: pose.rotation,
            scale: Vec3::new(0.32, 0.32, 0.002),
        },
    );
    world.entity_mut(shutter).insert(Name::new("Sun shutter"));
    Ok(KitchenSun {
        light,
        shutter,
        closed_position,
    })
}

/// Switch only the two dielectric materials for a straight-through pane control.
pub fn use_thin_panes(world: &mut World, thin: bool) {
    let handles: Vec<_> = world
        .query::<(&Movable, &MeshMaterial3d<StandardMaterial>)>()
        .iter(world)
        .filter(|(part, _)| matches!(part, Movable::Tumbler | Movable::Water))
        .map(|(_, material)| material.id())
        .collect();
    let mut assets = world.resource_mut::<Assets<StandardMaterial>>();
    for handle in handles {
        if let Some(mut material) = assets.get_mut(handle) {
            material.thickness = if thin { 0.0 } else { 0.004 };
            material.alpha_mode = if thin {
                AlphaMode::Blend
            } else {
                AlphaMode::Opaque
            };
        }
    }
}

// A single vertex at each tip and a shared indexed ring at every other station
// give both the cup and the spoon a closed, outward-wound triangle surface.
// A station repeated with identical values is a sharp edge: the surfaces on
// either side get separate vertices, so each keeps its own normal there.
fn closed_rings(rings: &[(f32, f32, f32, f32)], sides: u32) -> Mesh {
    let mut positions = Vec::new();
    let mut uv = Vec::new();
    let mut indices = Vec::new();
    let mut previous = 0;
    let mut previous_count = 0;
    for (station, &(height, radius, depth, hollow)) in rings.iter().enumerate() {
        let start = positions.len() as u32;
        let count = if radius == 0.0 { 1 } else { sides };
        for side in 0..count {
            let (s, c) = (TAU * side as f32 / sides as f32).sin_cos();
            positions.push([radius * c, height, depth * s - hollow * s * s]);
            uv.push([
                side as f32 / sides as f32,
                station as f32 / (rings.len() - 1) as f32,
            ]);
        }
        let sharp_edge = station > 0 && rings[station - 1] == rings[station];
        if station > 0 && !sharp_edge {
            for side in 0..sides {
                let next = (side + 1) % sides;
                let lo = previous + side % previous_count;
                let hi = start + side % count;
                if previous_count > 1 {
                    indices.extend([lo, hi, previous + next % previous_count]);
                }
                if count > 1 {
                    indices.extend([previous + next % previous_count, hi, start + next]);
                }
            }
        }
        previous = start;
        previous_count = count;
    }
    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uv)
    .with_inserted_indices(Indices::U32(indices));
    // Angle weighting in Bevy rejects the submillimetre triangles at the lip.
    mesh.compute_area_weighted_normals();
    mesh
}

fn vessel(profile: &[(f32, f32)]) -> Mesh {
    let rings: Vec<_> = profile
        .iter()
        .map(|&(radius, height)| (height, radius, radius, 0.0))
        .collect();
    closed_rings(&rings, 128)
}

fn medium(world: &mut World, ior: f32, color: [f32; 3], distance: f32) -> Handle<StandardMaterial> {
    world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            specular_transmission: 1.0,
            thickness: 0.004,
            ior,
            attenuation_color: Color::linear_rgb(color[0], color[1], color[2]),
            attenuation_distance: distance,
            perceptual_roughness: 0.0,
            cull_mode: None,
            ..default()
        })
}

pub(super) fn setup(world: &mut World, subject: Subject) -> Result<()> {
    let glass = medium(world, 1.52, [0.76, 0.96, 0.90], 0.12);
    let water = medium(world, 1.333, [0.77, 0.93, 0.98], 0.18);
    let copper = material(world, [0.82, 0.38, 0.17], 0.22, 0.83);
    // Repeated points are sharp edges: the base edge, both ends of the base
    // bevel, the inside of the floor and both rims of the water. The lip stays
    // rounded.
    let cup = ray_mesh(
        world,
        vessel(&[
            (0.0, 0.0),
            (0.040, 0.0),
            (0.040, 0.0),
            (0.0445, 0.0025),
            (0.0445, 0.0025),
            (0.0445, 0.129),
            (0.0438, 0.131),
            (0.0420, 0.1313),
            (INNER_RADIUS, 0.130),
            (INNER_RADIUS, WATERLINE),
            (INNER_RADIUS, FLOOR),
            (INNER_RADIUS, FLOOR),
            (0.0, FLOOR),
        ]),
    )?;
    let fill = ray_mesh(
        world,
        vessel(&[
            (0.0, FLOOR),
            (INNER_RADIUS, FLOOR),
            (INNER_RADIUS, FLOOR),
            (INNER_RADIUS, WATERLINE),
            (INNER_RADIUS, WATERLINE),
            (0.0, WATERLINE),
        ]),
    )?;
    let spoon = ray_mesh(
        world,
        closed_rings(
            &[
                (0.0, 0.0, 0.0, 0.0),
                (0.003, 0.007, 0.001, 0.002),
                (0.011, 0.012, 0.001, 0.0045),
                (0.023, 0.014, 0.001, 0.0055),
                (0.032, 0.011, 0.001, 0.004),
                (0.042, 0.004, 0.0012, 0.001),
                (0.055, 0.0025, 0.001, 0.0),
                (0.125, 0.0036, 0.001, 0.0),
                (0.156, 0.0058, 0.0012, 0.0),
                (0.166, 0.0058, 0.0012, 0.0),
                (0.171, 0.0038, 0.001, 0.0),
                (0.173, 0.0, 0.0, 0.0),
            ],
            32,
        ),
    )?;
    for (mesh, mat, part, name) in [
        (cup, glass, Movable::Tumbler, "Tumbler"),
        (fill, water, Movable::Water, "Water"),
        (spoon, copper, Movable::Spoon, "Copper spoon"),
    ] {
        if subject == Subject::KitchenCounter && !matches!(part, Movable::Spoon) {
            continue;
        }
        let e = place(world, &mesh, &mat, Transform::IDENTITY);
        world.entity_mut(e).insert((part, Name::new(name)));
    }
    set_pose(world, 0.0);

    let block = ray_mesh(world, Mesh::from(Cuboid::new(1.0, 1.0, 1.0)))?;
    let stone = material(world, [0.32, 0.35, 0.34], 0.55, 0.0);
    let trim = material(world, [0.29, 0.37, 0.34], 0.38, 0.0);
    let daylight = emissive(world, [1.85, 1.65, 1.40]);
    let softbox = emissive(world, [5.5, 6.0, 6.4]);
    let mut place_block = |label, mat, center: Vec3, scale| {
        let e = place(
            world,
            &block,
            mat,
            Transform::from_translation(center).with_scale(scale),
        );
        world.entity_mut(e).insert(Name::new(label));
    };
    place_block(
        "Stone counter",
        &stone,
        Vec3::new(0.0, -0.01, 0.0),
        Vec3::new(2.0, 0.02, 1.3),
    );
    place_block(
        "Kitchen window",
        &daylight,
        Vec3::new(0.0, 0.22, -0.25),
        Vec3::new(1.8, 0.45, 0.012),
    );
    for x in [-0.32, -0.15, 0.09, 0.30] {
        place_block(
            "Window mullion",
            &trim,
            Vec3::new(x, 0.21, -0.238),
            Vec3::new(0.009, 0.45, 0.012),
        );
    }
    place_block(
        "Window rail",
        &trim,
        Vec3::new(0.0, 0.185, -0.237),
        Vec3::new(1.8, 0.008, 0.014),
    );
    place_block(
        "Side window",
        &softbox,
        Vec3::new(-0.245, 0.14, 0.09),
        Vec3::new(0.006, 0.21, 0.11),
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use bevy::mesh::VertexAttributeValues;
    use std::collections::HashMap;

    #[test]
    fn kitchen_bodies_are_closed_and_have_unit_normals_at_real_scale() {
        let mut world = World::new();
        world.init_resource::<Assets<Mesh>>();
        world.init_resource::<Assets<StandardMaterial>>();
        setup(&mut world, Subject::Kitchen).expect("authored kitchen geometry");
        let mut bodies = world.query::<(&Name, &Movable, &Mesh3d)>();
        let meshes = world.resource::<Assets<Mesh>>();
        for (name, _, handle) in bodies.iter(&world) {
            let mesh = meshes.get(handle.id()).expect("kitchen mesh");
            let Some(VertexAttributeValues::Float32x3(normals)) =
                mesh.attribute(Mesh::ATTRIBUTE_NORMAL)
            else {
                panic!("missing normals on {name}");
            };
            assert!(
                normals
                    .iter()
                    .all(|n| (Vec3::from_array(*n).length_squared() - 1.0).abs() < 1e-4),
                "non-unit shading normal on {name}"
            );
            // A sharp edge has two rings of vertices at the same positions,
            // one ring for the surface on each side (`closed_rings`). Vertices
            // at one position count as one vertex of the surface.
            let Some(VertexAttributeValues::Float32x3(positions)) =
                mesh.attribute(Mesh::ATTRIBUTE_POSITION)
            else {
                panic!("missing positions on {name}");
            };
            let mut first_at = HashMap::new();
            let welded: Vec<usize> = positions
                .iter()
                .enumerate()
                .map(|(vertex, position)| {
                    *first_at.entry(position.map(f32::to_bits)).or_insert(vertex)
                })
                .collect();
            let mut edges = HashMap::new();
            let indices: Vec<_> = mesh
                .indices()
                .expect("indexed kitchen body")
                .iter()
                .map(|vertex| welded[vertex])
                .collect();
            let (faces, remainder) = indices.as_chunks::<3>();
            assert!(remainder.is_empty(), "incomplete triangle on {name}");
            for face in faces {
                for (a, b) in [(face[0], face[1]), (face[1], face[2]), (face[2], face[0])] {
                    assert_ne!(a, b, "degenerate triangle on {name}");
                    let counts = edges.entry((a.min(b), a.max(b))).or_insert([0u32; 2]);
                    counts[usize::from(a < b)] += 1;
                }
            }
            assert!(
                edges.values().all(|e| e == &[1, 1]),
                "open edge or inconsistent winding on {name}"
            );
        }
        assert_eq!(bodies.iter(&world).count(), 3);
    }

    #[test]
    fn camera_ends_in_water_and_the_fill_stays_on_the_floor() {
        let mut world = World::new();
        world.init_resource::<Assets<Mesh>>();
        world.init_resource::<Assets<StandardMaterial>>();
        setup(&mut world, Subject::Kitchen).expect("authored kitchen geometry");
        let mut bodies = world.query::<(&Movable, &Transform)>();
        for t in [0.0, 0.25, 0.57, 1.0] {
            set_pose(&mut world, t);
            let (eye, _, _) = camera(t);
            let (_, water) = bodies
                .iter(&world)
                .find(|(part, _)| matches!(part, Movable::Water))
                .expect("fill");
            let inside = water.to_matrix().inverse().transform_point3(eye);
            assert_eq!(
                inside.xz().length() < INNER_RADIUS && (FLOOR..WATERLINE).contains(&inside.y),
                t == 1.0
            );
            assert!((water.transform_point(Vec3::Y * FLOOR).y - FLOOR).abs() < 1e-6);
        }
    }
}
