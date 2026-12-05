//! A glass lens or glass ball above a white diffuse table under the sun, for
//! the comparison with the light tracer in `validation/caustic_lens.py`.
//! Geometry, light and camera come from `validation/caustic_cases.json`,
//! which the light tracer also reads.
//!
//! The table top is the plane y = 0. Each body's centre lies `distance_m`
//! from the origin along the direction to the sun, so its shadow is centred
//! on the origin. A lens axis points at the sun. The sky is black, so the sun
//! is the only light. Lengths are metres.
use super::{SceneObject, ray_mesh};
use crate::Result;
use bevy::{
    asset::RenderAssetUsages,
    light::SunDisk,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};
use bevy_solarik::scene::RaytracingMesh3d;
use serde::Deserialize;
use std::{collections::HashMap, f32::consts::TAU, sync::LazyLock};

#[derive(Deserialize)]
pub struct Spec {
    pub dimensions: [u32; 2],
    pub vertical_fov_degrees: f32,
    camera_distance_m: f32,
    camera_elevation_degrees: f32,
    pub sun: Sun,
    table: Table,
    pub measure: Measure,
    bodies: HashMap<String, BodySpec>,
    pub cases: Vec<Case>,
}

#[derive(Deserialize)]
pub struct Sun {
    pub elevation_degrees: f32,
    pub azimuth_degrees: f32,
    pub angular_diameter_rad: f32,
    pub illuminance_lux: f32,
}

#[derive(Deserialize)]
struct Table {
    base_color: [f32; 3],
    size_m: [f32; 3],
}

#[derive(Deserialize)]
pub struct Measure {
    pub bin_m: f32,
    pub half_window_m: f32,
}

#[derive(Deserialize)]
pub struct Case {
    pub name: String,
    body: String,
    pub distance_m: f32,
    companion: Option<Companion>,
    /// Whether the test requires light at every pixel of the reference patch.
    #[serde(default)]
    pub continuous: bool,
}

#[derive(Deserialize)]
struct Companion {
    body: String,
    position_m: [f32; 3],
}

#[derive(Deserialize)]
struct BodySpec {
    #[serde(flatten)]
    shape: Shape,
    ior: f32,
    attenuation_color: Option<[f32; 3]>,
    attenuation_distance_m: Option<f32>,
}

#[derive(Deserialize)]
#[serde(tag = "shape", rename_all = "lowercase")]
enum Shape {
    Lens {
        aperture_radius_m: f32,
        curvature_radius_m: f32,
        edge_thickness_m: f32,
    },
    Sphere {
        radius_m: f32,
    },
}

pub static SPEC: LazyLock<Spec> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../validation/caustic_cases.json"))
        .expect("validation/caustic_cases.json matches the case schema")
});

impl Spec {
    /// Camera eye, target and vertical field of view in degrees. The camera
    /// looks down at the origin from the side opposite the sun, so neither
    /// body stands between the camera and the measured window.
    #[must_use]
    pub fn camera(&self) -> (Vec3, Vec3, f32) {
        let (sin, cos) = self.camera_elevation_degrees.to_radians().sin_cos();
        let away = -self.horizontal_to_sun();
        let eye = (away * cos + Vec3::Y * sin) * self.camera_distance_m;
        (eye, Vec3::ZERO, self.vertical_fov_degrees)
    }

    fn horizontal_to_sun(&self) -> Vec3 {
        let (sin, cos) = self.sun.azimuth_degrees.to_radians().sin_cos();
        Vec3::new(sin, 0.0, cos)
    }

    /// Unit direction from the table towards the sun.
    #[must_use]
    pub fn to_sun(&self) -> Vec3 {
        let (sin_e, cos_e) = self.sun.elevation_degrees.to_radians().sin_cos();
        self.horizontal_to_sun() * cos_e + Vec3::Y * sin_e
    }

    /// Centre of the body of `case` and the radius of a ball that contains it.
    #[must_use]
    pub fn body_bound(&self, case: usize) -> (Vec3, f32) {
        let selected = &self.cases[case];
        let center = self.to_sun() * selected.distance_m;
        let radius = match self.bodies[&selected.body].shape {
            Shape::Sphere { radius_m } => radius_m,
            Shape::Lens {
                aperture_radius_m,
                curvature_radius_m,
                edge_thickness_m,
            } => {
                let half =
                    lens_half_thickness(aperture_radius_m, curvature_radius_m, edge_thickness_m);
                aperture_radius_m.hypot(half)
            }
        };
        (center, radius)
    }

    /// Radius of the body's outline seen from the sun: the ball radius or the
    /// lens aperture radius.
    #[must_use]
    pub fn shadow_radius(&self, case: usize) -> f32 {
        match self.bodies[&self.cases[case].body].shape {
            Shape::Sphere { radius_m } => radius_m,
            Shape::Lens {
                aperture_radius_m, ..
            } => aperture_radius_m,
        }
    }
}

fn lens_half_thickness(aperture: f32, curvature: f32, edge: f32) -> f32 {
    let sag = curvature - (curvature * curvature - aperture * aperture).sqrt();
    0.5 * edge + sag
}

/// Triangles with analytic vertex normals. Every triangle is wound so that its
/// face normal points to the same side as its vertex normals.
#[derive(Default)]
struct Shell {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    indices: Vec<u32>,
}

impl Shell {
    fn vertex(&mut self, position: Vec3, normal: Vec3) -> u32 {
        self.positions.push(position.to_array());
        self.normals.push(normal.normalize().to_array());
        (self.positions.len() - 1) as u32
    }

    fn triangle(&mut self, a: u32, b: u32, c: u32) {
        let p = |i: u32| Vec3::from_array(self.positions[i as usize]);
        let n = |i: u32| Vec3::from_array(self.normals[i as usize]);
        let face = (p(b) - p(a)).cross(p(c) - p(a));
        if face.dot(n(a) + n(b) + n(c)) >= 0.0 {
            self.indices.extend([a, b, c]);
        } else {
            self.indices.extend([a, c, b]);
        }
    }

    /// Joins two rings of `sides` vertices each, or a single pole vertex to a ring.
    fn band(&mut self, inner: &[u32], outer: &[u32]) {
        let sides = outer.len();
        for side in 0..sides {
            let next = (side + 1) % sides;
            if inner.len() == 1 {
                self.triangle(inner[0], outer[side], outer[next]);
            } else {
                self.triangle(inner[side], outer[side], outer[next]);
                self.triangle(inner[side], outer[next], inner[next]);
            }
        }
    }

    fn into_mesh(self) -> Mesh {
        // Glass ignores texture coordinates; tangent generation needs them.
        let uv: Vec<[f32; 2]> = self
            .positions
            .iter()
            .map(|p| [p[0] + p[1], p[2] + p[1]])
            .collect();
        Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, self.normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uv)
        .with_inserted_indices(Indices::U32(self.indices))
    }
}

/// A biconvex lens with its axis on +Y: two spherical caps of radius
/// `curvature` joined by a cylindrical rim of height `edge`. The caps and the
/// rim have separate vertices along the two seams, at identical positions, so
/// the mesh is closed and the rim edge stays sharp.
fn lens(aperture: f32, curvature: f32, edge: f32) -> Mesh {
    const RINGS: u32 = 96;
    const SIDES: u32 = 256;
    let half = lens_half_thickness(aperture, curvature, edge);
    let directions: Vec<(f32, f32)> = (0..SIDES)
        .map(|side| (TAU * side as f32 / SIDES as f32).sin_cos())
        .collect();
    let mut shell = Shell::default();
    for sign in [1.0f32, -1.0] {
        let center = Vec3::Y * sign * (half - curvature);
        let mut previous = vec![shell.vertex(Vec3::Y * sign * half, Vec3::Y * sign)];
        for ring in 1..=RINGS {
            let radius = aperture * ring as f32 / RINGS as f32;
            // The last ring lies exactly on the rim so both seams match.
            let height = if ring == RINGS {
                sign * 0.5 * edge
            } else {
                center.y + sign * (curvature * curvature - radius * radius).sqrt()
            };
            let current: Vec<u32> = directions
                .iter()
                .map(|&(s, c)| {
                    let p = Vec3::new(radius * c, height, radius * s);
                    shell.vertex(p, p - center)
                })
                .collect();
            shell.band(&previous, &current);
            previous = current;
        }
    }
    let rim = |shell: &mut Shell, height: f32| -> Vec<u32> {
        directions
            .iter()
            .map(|&(s, c)| {
                shell.vertex(
                    Vec3::new(aperture * c, height, aperture * s),
                    Vec3::new(c, 0.0, s),
                )
            })
            .collect()
    };
    let top = rim(&mut shell, 0.5 * edge);
    let bottom = rim(&mut shell, -0.5 * edge);
    shell.band(&top, &bottom);
    shell.into_mesh()
}

fn material(world: &mut World, body: &BodySpec) -> Handle<StandardMaterial> {
    let color = body.attenuation_color.unwrap_or([1.0; 3]);
    world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            specular_transmission: 1.0,
            thickness: 0.01,
            ior: body.ior,
            attenuation_color: Color::linear_rgb(color[0], color[1], color[2]),
            attenuation_distance: body.attenuation_distance_m.unwrap_or(f32::INFINITY),
            perceptual_roughness: 0.0,
            cull_mode: None,
            ..default()
        })
}

/// The entity of the glass body, which a test may hide to measure the open table.
#[derive(Component)]
pub struct CausticBody;

fn spawn_body(world: &mut World, body: &BodySpec, transform: Transform) -> Result<Entity> {
    let mesh = match body.shape {
        Shape::Lens {
            aperture_radius_m,
            curvature_radius_m,
            edge_thickness_m,
        } => lens(aperture_radius_m, curvature_radius_m, edge_thickness_m),
        // 16,812 vertices and 33,620 triangles.
        Shape::Sphere { radius_m } => Sphere::new(radius_m).mesh().ico(40)?,
    };
    let mesh = ray_mesh(world, mesh)?;
    let glass = material(world, body);
    Ok(world
        .spawn((
            SceneObject,
            Name::new("Glass body"),
            Mesh3d(mesh.clone()),
            RaytracingMesh3d(mesh),
            MeshMaterial3d(glass),
            transform,
        ))
        .id())
}

pub fn setup(world: &mut World, case: usize) -> Result<()> {
    let spec = &*SPEC;
    let selected = &spec.cases[case];
    let to_sun = spec.to_sun();
    let body = spawn_body(
        world,
        &spec.bodies[&selected.body],
        Transform::from_translation(to_sun * selected.distance_m)
            .with_rotation(Quat::from_rotation_arc(Vec3::Y, to_sun)),
    )?;
    world.entity_mut(body).insert(CausticBody);
    if let Some(companion) = &selected.companion {
        let position = Vec3::from_array(companion.position_m);
        spawn_body(
            world,
            &spec.bodies[&companion.body],
            Transform::from_translation(position),
        )?;
    }
    let size = Vec3::from_array(spec.table.size_m);
    let table = ray_mesh(world, Cuboid::from_size(size).into())?;
    let [r, g, b] = spec.table.base_color;
    let white = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: Color::linear_rgb(r, g, b),
            perceptual_roughness: 1.0,
            reflectance: 0.0,
            ..default()
        });
    world.spawn((
        SceneObject,
        Name::new("Table"),
        Mesh3d(table.clone()),
        RaytracingMesh3d(table),
        MeshMaterial3d(white),
        Transform::from_xyz(0.0, -0.5 * size.y, 0.0),
    ));
    world.spawn((
        SceneObject,
        Name::new("Sun"),
        DirectionalLight {
            illuminance: spec.sun.illuminance_lux,
            ..default()
        },
        SunDisk {
            angular_size: spec.sun.angular_diameter_rad,
            ..default()
        },
        Transform::IDENTITY.looking_to(-to_sun, Vec3::Z),
    ));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lens_is_closed_and_its_faces_point_outward() {
        let mesh = lens(0.065, 0.2, 0.002);
        let Some(bevy::mesh::VertexAttributeValues::Float32x3(positions)) =
            mesh.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            panic!("lens positions")
        };
        let Some(Indices::U32(indices)) = mesh.indices() else {
            panic!("lens indices")
        };
        // Each edge, keyed by its positions, appears once in each direction.
        let key = |i: u32| positions[i as usize].map(f32::to_bits);
        let mut edges = HashMap::new();
        let mut volume = 0.0f64;
        for t in indices.chunks(3) {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                *edges.entry((key(a), key(b))).or_insert(0) += 1;
            }
            let [a, b, c] =
                [t[0], t[1], t[2]].map(|i| Vec3::from_array(positions[i as usize]).as_dvec3());
            volume += a.dot(b.cross(c)) / 6.0;
        }
        for ((a, b), count) in &edges {
            assert_eq!(*count, 1, "edge used {count} times");
            assert_eq!(edges.get(&(*b, *a)), Some(&1), "open edge");
        }
        // Two spherical caps of sag 10.86 mm plus a 2 mm cylinder: 79.0 cm^3.
        let sag = 0.2 - (0.2f64 * 0.2 - 0.065 * 0.065).sqrt();
        let cap = std::f64::consts::PI * sag * sag * (3.0 * 0.2 - sag) / 3.0;
        let expected = 2.0 * cap + std::f64::consts::PI * 0.065 * 0.065 * 0.002;
        assert!(
            (volume - expected).abs() < 0.002 * expected,
            "{volume} vs {expected}"
        );
    }

    #[test]
    fn the_camera_sees_the_whole_window_past_each_body() {
        let spec = &*SPEC;
        let (eye, _, _) = spec.camera();
        let h = spec.measure.half_window_m;
        for case in 0..spec.cases.len() {
            let (center, radius) = spec.body_bound(case);
            let steps = (-10..=10).map(|k| h * k as f32 / 10.0);
            for corner in steps
                .clone()
                .flat_map(|x| steps.clone().map(move |z| Vec3::new(x, 0.0, z)))
            {
                let ray = (corner - eye).normalize();
                let closest = eye + ray * (center - eye).dot(ray);
                assert!(
                    closest.distance(center) > radius,
                    "{} blocks the view of {corner}",
                    spec.cases[case].name
                );
            }
        }
    }
}
