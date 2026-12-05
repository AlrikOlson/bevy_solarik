//! Slab and wedge cases for the comparison with Blender Cycles Random Walk.
//! Geometry, material, lights and cameras come from
//! `validation/subsurface_cases.json`, which `subsurface_cycles.py` also reads.
//!
//! The slab is lit by a sun from 30 degrees off its normal. A black plate
//! 0.3 m above the slab, outside the camera view, shadows the half x < 0, so
//! the light measured in that half travelled there under the surface. The
//! wedge is lit from behind and viewed from the front.
use super::{SceneObject, ray_mesh};
use crate::Result;
use bevy::{
    asset::RenderAssetUsages,
    light::SunDisk,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};
use bevy_solarik::{
    material::{MaterialModel, MaterialRegistration},
    scene::RaytracingMesh3d,
    subsurface::SubsurfaceScattering,
};
use serde::Deserialize;
use std::sync::LazyLock;

#[derive(Deserialize)]
pub struct Spec {
    pub dimensions: [u32; 2],
    pub vertical_fov_degrees: f32,
    camera_distance_m: f32,
    sun_illuminance_lux: f32,
    material: SpecMaterial,
    slab: Slab,
    wedge: Wedge,
    edge_light: EdgeLight,
    back_light: BackLight,
    pub cases: Vec<Case>,
}

#[derive(Deserialize)]
struct SpecMaterial {
    base_color: [f32; 3],
    mean_free_path_m: [f32; 3],
    anisotropy: f32,
    ior: f32,
    perceptual_roughness: f32,
}

#[derive(Deserialize)]
struct Slab {
    width_m: f32,
    depth_m: f32,
    thickness_m: f32,
}

#[derive(Deserialize)]
struct Wedge {
    width_m: f32,
    depth_m: f32,
    thin_end_m: f32,
    thick_end_m: f32,
}

#[derive(Deserialize)]
struct EdgeLight {
    angle_from_normal_degrees: f32,
    occluder_height_m: f32,
    occluder_thickness_m: f32,
}

#[derive(Deserialize)]
struct BackLight {
    angle_from_normal_degrees: f32,
}

#[derive(Deserialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Body {
    Slab,
    Wedge,
}

#[derive(Deserialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "lowercase")]
enum View {
    Above,
    Below,
}

#[derive(Deserialize)]
pub struct Case {
    pub name: String,
    body: Body,
    view: View,
    specular: bool,
}

pub static SPEC: LazyLock<Spec> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../validation/subsurface_cases.json"))
        .expect("validation/subsurface_cases.json matches the case schema")
});

/// Direction towards a sun tilted from the surface normal `normal` towards `towards`.
fn tilted(normal: Vec3, towards: Vec3, degrees: f32) -> Vec3 {
    let (sin, cos) = degrees.to_radians().sin_cos();
    (normal * cos + towards * sin).normalize()
}

impl Spec {
    /// Camera eye, target and vertical field of view in degrees. The eye is
    /// offset 0.1 mm in z so the view direction is not parallel to +Y, which
    /// keeps the image x axis on world +X in both renderers.
    #[must_use]
    pub fn camera(&self, case: usize) -> (Vec3, Vec3, f32) {
        let sign = match self.cases[case].view {
            View::Above => 1.0,
            View::Below => -1.0,
        };
        (
            Vec3::new(0.0, sign * self.camera_distance_m, 1.0e-4),
            Vec3::ZERO,
            self.vertical_fov_degrees,
        )
    }

    /// Direction towards the sun for a case.
    #[must_use]
    pub fn direction_to_light(&self, case: usize) -> Vec3 {
        match self.cases[case].body {
            // Light arrives from -x, so the plate on the -x side shadows x < 0.
            Body::Slab => tilted(Vec3::Y, -Vec3::X, self.edge_light.angle_from_normal_degrees),
            Body::Wedge => tilted(-Vec3::Y, Vec3::Z, self.back_light.angle_from_normal_degrees),
        }
    }

    /// Linear RGB base colour of the case material.
    #[must_use]
    pub fn base_color(&self) -> Vec3 {
        Vec3::from_array(self.material.base_color)
    }

    /// Mean free path of the case material per channel, in metres.
    #[must_use]
    pub fn mean_free_path(&self) -> Vec3 {
        Vec3::from_array(self.material.mean_free_path_m)
    }

    fn reflectance(&self, specular: bool) -> f32 {
        if !specular {
            return 0.0;
        }
        // Bevy's F0 is 0.16 reflectance²; match the dielectric F0 of the IOR.
        let ior = self.material.ior;
        let f0 = ((ior - 1.0) / (ior + 1.0)).powi(2);
        (f0 / 0.16).sqrt()
    }
}

/// A closed, flat-shaded hexahedron from its eight corners: four on the top
/// face (y = 0) then the four below them, each set ordered (-x,-z), (+x,-z),
/// (+x,+z), (-x,+z).
fn hexahedron(corners: [Vec3; 8]) -> Mesh {
    const FACES: [[usize; 4]; 6] = [
        [0, 3, 2, 1],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [2, 3, 7, 6],
        [3, 0, 4, 7],
        [1, 2, 6, 5],
    ];
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();
    for face in FACES {
        let [a, b, c, d] = face.map(|i| corners[i]);
        let normal = (b - a).cross(d - a).normalize();
        let base = positions.len() as u32;
        for (p, uv) in
            [a, b, c, d]
                .into_iter()
                .zip([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        {
            positions.push(p.to_array());
            normals.push(normal.to_array());
            uvs.push(uv);
        }
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
    .with_inserted_indices(Indices::U32(indices))
}

/// Corners of a body whose top face is y = 0 and whose thickness grows
/// linearly from `left` at -x to `right` at +x.
fn body_corners(width: f32, depth: f32, left: f32, right: f32) -> [Vec3; 8] {
    let (x, z) = (width / 2.0, depth / 2.0);
    [
        Vec3::new(-x, 0.0, -z),
        Vec3::new(x, 0.0, -z),
        Vec3::new(x, 0.0, z),
        Vec3::new(-x, 0.0, z),
        Vec3::new(-x, -left, -z),
        Vec3::new(x, -right, -z),
        Vec3::new(x, -right, z),
        Vec3::new(-x, -left, z),
    ]
}

pub fn setup(world: &mut World, case: usize) -> Result<()> {
    let spec = &*SPEC;
    let selected = &spec.cases[case];
    let corners = match selected.body {
        Body::Slab => body_corners(
            spec.slab.width_m,
            spec.slab.depth_m,
            spec.slab.thickness_m,
            spec.slab.thickness_m,
        ),
        Body::Wedge => body_corners(
            spec.wedge.width_m,
            spec.wedge.depth_m,
            spec.wedge.thin_end_m,
            spec.wedge.thick_end_m,
        ),
    };
    let mesh = ray_mesh(world, hexahedron(corners))?;
    let m = &spec.material;
    let base = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: Color::linear_rgb(m.base_color[0], m.base_color[1], m.base_color[2]),
            perceptual_roughness: m.perceptual_roughness,
            reflectance: spec.reflectance(selected.specular),
            ior: m.ior,
            metallic: 0.0,
            ..default()
        });
    let scattering = SubsurfaceScattering::new(Vec3::from_array(m.mean_free_path_m), m.anisotropy)
        .map_err(|e| format!("subsurface case parameters: {e:?}"))?;
    let registration =
        MaterialRegistration::new(world, base.clone(), MaterialModel::Subsurface(scattering))
            .map_err(|e| format!("subsurface registration: {e:?}"))?;
    let body = world
        .spawn((
            SceneObject,
            Name::new("Subsurface body"),
            Mesh3d(mesh.clone()),
            RaytracingMesh3d(mesh),
            MeshMaterial3d(base),
            Transform::IDENTITY,
        ))
        .id();
    if !registration.bind(world, body) {
        return Err("failed to bind the subsurface material".into());
    }
    let to_light = spec.direction_to_light(case);
    if selected.body == Body::Slab {
        // The plate covers x <= -h tan(angle) at height h, which shadows x < 0 on the top face.
        // The case file puts the sun on the normal. A renderer that starts each shadow ray
        // a distance d above the surface then still places the shadow edge at x = 0; at an
        // angle from the normal it would move the edge by d tan(angle).
        let light = &spec.edge_light;
        let edge = -light.occluder_height_m * light.angle_from_normal_degrees.to_radians().tan();
        let plate = ray_mesh(
            world,
            Cuboid::new(1.0, light.occluder_thickness_m, 1.2).into(),
        )?;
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
            Transform::from_xyz(edge - 0.5, light.occluder_height_m, 0.0),
        ));
    }
    world.spawn((
        SceneObject,
        DirectionalLight {
            color: Color::WHITE,
            illuminance: spec.sun_illuminance_lux,
            ..default()
        },
        SunDisk {
            angular_size: 0.0,
            ..default()
        },
        // A directional light without a disk is symmetric about its direction, so the up
        // vector only has to differ from it: Z is perpendicular to the normal-incidence sun.
        Transform::IDENTITY.looking_to(-to_light, Vec3::Z),
    ));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_case_file_parses_and_the_plate_edge_falls_on_the_slab_centre() {
        let spec = &*SPEC;
        assert_eq!(spec.cases.len(), 6);
        let light = &spec.edge_light;
        let to_light = spec.direction_to_light(0);
        let plate_edge =
            -light.occluder_height_m * light.angle_from_normal_degrees.to_radians().tan();
        // The ray from the slab centre towards the sun crosses the plate height at its edge.
        let crossing = to_light * (light.occluder_height_m / to_light.y);
        assert!(
            (crossing.x - plate_edge).abs() < 1.0e-6,
            "{crossing} vs {plate_edge}"
        );
        // The camera above the slab looks down, so a plate wholly above the eye is out of view.
        // Otherwise the plate edge must lie outside the view width at the plate height.
        let (eye, _, fov) = spec.camera(0);
        let plate_bottom = light.occluder_height_m - light.occluder_thickness_m / 2.0;
        let aspect = spec.dimensions[0] as f32 / spec.dimensions[1] as f32;
        let half_width = (eye.y - plate_bottom) * (fov.to_radians() / 2.0).tan() * aspect;
        assert!(
            plate_bottom > eye.y || plate_edge < -half_width,
            "the plate is inside the camera view"
        );
    }

    #[test]
    fn hexahedron_faces_point_outwards() {
        let corners = body_corners(0.08, 0.06, 0.0005, 0.01);
        let mesh = hexahedron(corners);
        let centre = corners.iter().copied().sum::<Vec3>() / 8.0;
        let Some(bevy::mesh::VertexAttributeValues::Float32x3(positions)) =
            mesh.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            panic!("positions");
        };
        let Some(bevy::mesh::VertexAttributeValues::Float32x3(normals)) =
            mesh.attribute(Mesh::ATTRIBUTE_NORMAL)
        else {
            panic!("normals");
        };
        for (p, n) in positions.iter().zip(normals) {
            assert!((Vec3::from(*p) - centre).dot(Vec3::from(*n)) > 0.0);
        }
        // Winding agrees with the stored normal.
        let indices: Vec<_> = mesh.indices().unwrap().iter().collect();
        for &[i, j, k] in indices.as_chunks::<3>().0 {
            let [a, b, c] = [i, j, k].map(|index| Vec3::from(positions[index]));
            assert!((b - a).cross(c - a).dot(Vec3::from(normals[i])) > 0.0);
        }
    }

    #[test]
    fn specular_cases_match_the_dielectric_f0_of_the_ior() {
        let spec = &*SPEC;
        let r = spec.reflectance(true);
        let f0 = ((spec.material.ior - 1.0) / (spec.material.ior + 1.0)).powi(2);
        assert!((0.16 * r * r - f0).abs() < 1.0e-7);
        assert_eq!(spec.reflectance(false), 0.0);
    }
}
