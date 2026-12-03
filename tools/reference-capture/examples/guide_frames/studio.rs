use super::Result;
use bevy::{
    asset::RenderAssetUsages,
    camera::Exposure,
    light::SunDisk,
    mesh::Indices,
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};
use bevy_solarik::{
    gaussian::GaussianDielectric,
    material::{MaterialModel, MaterialRegistration},
    optics::CameraOptics,
    scene::{
        RaytracingMesh3d,
        collimated::{CollimatedEmission, CollimatedMaterials},
    },
};

// The floor curves up beyond the model so the lowest camera can still see the backdrop.
#[cfg(feature = "showcase")]
pub(super) fn sweep() -> Mesh {
    use bevy::mesh::PrimitiveTopology;
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();
    let sides = 96u32;
    let curve = 12u32;
    for row in 0..=curve + 1 {
        let a = std::f32::consts::FRAC_PI_2 * row.min(curve) as f32 / curve as f32;
        let (slope, vertical) = a.sin_cos();
        let radius = 0.78 + 0.33 * slope;
        let height = 0.33 * (1.0 - vertical) + if row > curve { 0.45 } else { 0.0 };
        for col in 0..=sides {
            let (z, x) = (std::f32::consts::TAU * col as f32 / sides as f32).sin_cos();
            positions.push([radius * x, height, radius * z]);
            normals.push([-slope * x, vertical, -slope * z]);
            uvs.push([col as f32 / sides as f32, row as f32 / (curve + 1) as f32]);
            if row <= curve && col < sides {
                let i = row * (sides + 1) + col;
                indices.extend_from_slice(&[
                    i,
                    i + 1,
                    i + sides + 1,
                    i + 1,
                    i + sides + 2,
                    i + sides + 1,
                ]);
            }
        }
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

#[cfg(feature = "showcase")]
pub(super) fn environment(
    world: &mut World,
    size: u32,
    intensity: f32,
    radiance: impl Fn(Vec3) -> Vec3,
) {
    use bevy::render::render_resource::{TextureViewDescriptor, TextureViewDimension};
    use bevy_solarik::scene::SolarikSkyLight;

    let mut bytes = Vec::new();
    for face in 0..6 {
        for y in 0..size {
            for x in 0..size {
                let u = (2.0 * x as f32 + 1.0) / size as f32 - 1.0;
                let v = (2.0 * y as f32 + 1.0) / size as f32 - 1.0;
                let cube = match face {
                    0 => Vec3::new(1.0, -v, -u),
                    1 => Vec3::new(-1.0, -v, u),
                    2 => Vec3::new(u, 1.0, v),
                    3 => Vec3::new(u, -1.0, -v),
                    4 => Vec3::new(u, -v, 1.0),
                    _ => Vec3::new(-u, -v, -1.0),
                };
                let rgb = radiance((cube * Vec3::new(1.0, 1.0, -1.0)).normalize());
                for value in rgb.extend(1.0).to_array() {
                    bytes.extend_from_slice(&half::f16::from_f32(value).to_le_bytes());
                }
            }
        }
    }
    let mut cube = Image::new(
        Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 6,
        },
        TextureDimension::D2,
        bytes,
        TextureFormat::Rgba16Float,
        RenderAssetUsages::default(),
    );
    cube.texture_view_descriptor = Some(TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        ..default()
    });
    let image = world.resource_mut::<Assets<Image>>().add(cube);
    world.insert_resource(SolarikSkyLight {
        image: Some(image),
        intensity,
    });
}

pub(super) fn prepare_ray_mesh(mesh: &mut Mesh) -> Result<()> {
    if mesh.primitive_topology() != bevy::mesh::PrimitiveTopology::TriangleList {
        return Err("the ray tracer needs triangle-list geometry".into());
    }
    match mesh.indices() {
        Some(Indices::U16(indices)) => mesh.insert_indices(Indices::U32(
            indices.iter().copied().map(u32::from).collect(),
        )),
        None => {
            let count = u32::try_from(mesh.count_vertices())?;
            mesh.insert_indices(Indices::U32((0..count).collect()));
        }
        Some(Indices::U32(_)) => {}
    }
    if !mesh.contains_attribute(Mesh::ATTRIBUTE_TANGENT) {
        mesh.generate_tangents()
            .map_err(|cause| format!("could not build tangents from the first UV set: {cause}"))?;
    }
    if !mesh.attributes().map(|(attribute, _)| attribute.id).eq([
        Mesh::ATTRIBUTE_POSITION.id,
        Mesh::ATTRIBUTE_NORMAL.id,
        Mesh::ATTRIBUTE_UV_0.id,
        Mesh::ATTRIBUTE_TANGENT.id,
    ]) {
        let channels: Vec<_> = mesh.attributes().map(|(a, _)| a.name).collect();
        return Err(format!(
            "the ray tracer expects positions, normals, one UV set and tangents; the mesh contains {channels:?}"
        )
        .into());
    }
    mesh.enable_raytracing = true;
    Ok(())
}

pub(super) fn put(
    world: &mut World,
    mut mesh: Mesh,
    material: StandardMaterial,
    transform: Transform,
) -> Result<(Entity, Handle<StandardMaterial>)> {
    prepare_ray_mesh(&mut mesh)?;
    let mesh = world.resource_mut::<Assets<Mesh>>().add(mesh);
    let base = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(material);
    let entity = world
        .spawn((
            Mesh3d(mesh.clone()),
            RaytracingMesh3d(mesh),
            MeshMaterial3d(base.clone()),
            transform,
        ))
        .id();
    Ok((entity, base))
}

fn paint(rgb: [f32; 3]) -> StandardMaterial {
    StandardMaterial {
        base_color: Color::linear_rgb(rgb[0], rgb[1], rgb[2]),
        perceptual_roughness: 0.8,
        ..default()
    }
}

fn glow(rgb: [f32; 3]) -> StandardMaterial {
    StandardMaterial {
        base_color: Color::BLACK,
        emissive: LinearRgba::rgb(rgb[0], rgb[1], rgb[2]),
        reflectance: 0.0,
        ..default()
    }
}

fn sun(world: &mut World, direction: Vec3, lux: f32, diameter: f32) {
    world.spawn((
        DirectionalLight {
            illuminance: lux,
            ..default()
        },
        SunDisk {
            angular_size: diameter,
            ..default()
        },
        Transform::from_translation(direction).looking_at(Vec3::ZERO, Vec3::Y),
    ));
}

fn panel(
    world: &mut World,
    w: f32,
    h: f32,
    material: StandardMaterial,
    x: f32,
    y: f32,
    z: f32,
) -> Result<(Entity, Handle<StandardMaterial>)> {
    put(
        world,
        Mesh::from(Rectangle::new(w, h)),
        material,
        Transform::from_xyz(x, y, z),
    )
}

fn camera_at(world: &mut World, camera: Entity, eye: Vec3, target: Vec3) {
    world
        .entity_mut(camera)
        .insert(Transform::from_translation(eye).looking_at(target, Vec3::Y));
}

pub fn setup(world: &mut World, camera: Entity, subject: &str, state: &str) -> Result<u32> {
    camera_at(world, camera, Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);
    match (subject, state) {
        ("gaussian", "smooth" | "rough") | ("regolith", "full" | "side") => {
            let gaussian = subject == "gaussian";
            let albedo = if gaussian {
                [0.035, 0.08, 0.12]
            } else {
                [0.12; 3]
            };
            let (ball, base) = put(
                world,
                Sphere::new(1.12).mesh().uv(96, 64),
                paint(albedo),
                Transform::IDENTITY,
            )?;
            let model = if gaussian {
                let mask = Image::new_fill(
                    Extent3d::default(),
                    TextureDimension::D2,
                    &[128, 128, 255, 255],
                    TextureFormat::Rgba8Unorm,
                    RenderAssetUsages::default(),
                );
                let mask = world.resource_mut::<Assets<Image>>().add(mask);
                MaterialModel::Gaussian(
                    GaussianDielectric::new(1.5, if state == "smooth" { 0.06 } else { 0.35 }, mask)
                        .ok_or("invalid finish")?,
                )
            } else {
                MaterialModel::Lommel
            };
            let registration = MaterialRegistration::new(world, base, model)
                .map_err(|e| format!("material registration: {e:?}"))?;
            if !registration.bind(world, ball) {
                return Err("material binding failed".into());
            }
            let direction = if gaussian {
                Vec3::new(-0.7, 0.8, 1.0)
            } else if state == "full" {
                Vec3::Z
            } else {
                Vec3::new(0.94, 0.02, 0.34)
            };
            sun(world, direction, 12.0, if gaussian { 0.24 } else { 0.018 });
            Ok(96)
        }
        ("glass", "clear" | "tint") | ("optics", "manual" | "adapted") => {
            let optics = subject == "optics";
            panel(
                world,
                6.0,
                4.0,
                glow(if optics {
                    [15.0, 12.0, 8.0]
                } else {
                    [0.85, 0.85, 0.85]
                }),
                0.0,
                0.0,
                -1.0,
            )?;
            for x in [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5] {
                panel(world, 0.055, 3.2, glow([0.035, 0.045, 0.06]), x, 0.0, -0.95)?;
            }
            if optics {
                panel(world, 1.45, 2.7, glow([0.16, 0.12, 0.09]), -1.5, 0.0, -0.5)?;
                world.entity_mut(camera).insert((
                    Exposure { ev100: 0.0 },
                    CameraOptics {
                        automatic: state == "adapted",
                        scatter_fraction: 0.0,
                        ..default()
                    },
                ));
            } else {
                let tint = if state == "clear" {
                    [1.0; 3]
                } else {
                    [0.25, 0.5, 0.75]
                };
                let pane = StandardMaterial {
                    base_color: Color::linear_rgb(tint[0], tint[1], tint[2]),
                    alpha_mode: AlphaMode::Blend,
                    specular_transmission: 1.0,
                    cull_mode: None,
                    ..default()
                };
                panel(world, 1.65, 1.8, pane, 0.0, 0.0, 0.0)?;
                // A dark frame makes the edges of the clear pane easy to locate.
                for x in [-0.85, 0.85] {
                    panel(world, 0.055, 1.9, glow([0.07; 3]), x, 0.0, 0.02)?;
                }
                for y in [-0.92, 0.92] {
                    panel(world, 1.75, 0.055, glow([0.07; 3]), 0.0, y, 0.02)?;
                }
            }
            Ok(if optics { 150 } else { 64 })
        }
        ("leaf", "opaque" | "transmitting") => {
            world
                .entity_mut(camera)
                .insert(bevy::core_pipeline::prepass::DeferredPrepass);
            // A small cutout card in front of a broad white emitter. The mask stays fixed.
            let side = 128;
            let mut bytes = Vec::new();
            for y in 0..side {
                for x in 0..side {
                    let v = (y as f32 + 0.5) / side as f32 * 2.0 - 1.0;
                    let u = (x as f32 + 0.5) / side as f32 * 2.0 - 1.0;
                    let offset = u - 0.16 * (1.0 - v * v);
                    let edge = 0.68
                        * (1.0 - v.abs().powf(1.5)).max(0.0)
                        * (1.0 + 0.035 * (45.0 * v).sin());
                    let alive = offset.abs() < edge || (u.abs() < 0.028 && v > 0.65);
                    let vein =
                        offset.abs() < 0.022 || ((v - offset.abs() * 0.62) * 23.0).sin() > 0.98;
                    bytes.extend_from_slice(&[
                        if vein { 100 } else { 66 },
                        if vein { 180 } else { 146 },
                        58,
                        if alive { 255 } else { 0 },
                    ]);
                }
            }
            let tex = Image::new(
                Extent3d {
                    width: side,
                    height: side,
                    depth_or_array_layers: 1,
                },
                TextureDimension::D2,
                bytes,
                TextureFormat::Rgba8UnormSrgb,
                RenderAssetUsages::default(),
            );
            let leaf = world.resource_mut::<Assets<Image>>().add(tex);
            panel(world, 6.0, 4.0, glow([2.0; 3]), 0.0, 0.0, -0.5)?;
            panel(
                world,
                2.3,
                2.55,
                StandardMaterial {
                    base_color_texture: Some(leaf),
                    alpha_mode: AlphaMode::Mask(0.5),
                    diffuse_transmission: if state == "transmitting" { 0.5 } else { 0.0 },
                    double_sided: true,
                    cull_mode: None,
                    opaque_render_method: bevy::material::OpaqueRendererMethod::Deferred,
                    reflectance: 0.0,
                    ..default()
                },
                0.0,
                0.0,
                0.0,
            )?;
            Ok(80)
        }
        ("display", "aimed" | "turned") => {
            panel(world, 3.9, 2.1, glow([0.075, 0.1, 0.13]), 0.0, 0.0, -0.03)?;
            let (_, base) = panel(world, 3.65, 1.86, glow([7.5, 3.5, 0.75]), 0.0, 0.0, 0.0)?;
            let axis = if state == "aimed" {
                Vec3::Z
            } else {
                Vec3::new(0.20, 0.0, 1.0)
            };
            let emission = CollimatedEmission::new(axis, 0.087).ok_or("invalid emission cone")?;
            world
                .resource_mut::<CollimatedMaterials>()
                .0
                .insert(base.id(), emission);
            Ok(32)
        }
        ("lantern", "housing" | "floor") => {
            put(
                world,
                Mesh::from(Cuboid::new(6.0, 0.08, 6.0)),
                paint([0.18; 3]),
                Transform::from_xyz(0.0, -0.04, 0.0),
            )?;
            for (size, pos) in [
                (Vec3::new(0.42, 0.02, 0.42), Vec3::new(0.0, 2.21, 0.0)),
                (Vec3::new(0.02, 0.4, 0.42), Vec3::new(-0.20, 2.0, 0.0)),
                (Vec3::new(0.02, 0.4, 0.42), Vec3::new(0.20, 2.0, 0.0)),
                (Vec3::new(0.42, 0.4, 0.02), Vec3::new(0.0, 2.0, -0.20)),
                (Vec3::new(0.42, 0.4, 0.02), Vec3::new(0.0, 2.0, 0.20)),
            ] {
                put(
                    world,
                    Mesh::from(Cuboid::from_size(size)),
                    paint([0.008; 3]),
                    Transform::from_translation(pos),
                )?;
            }
            world.spawn((
                PointLight {
                    intensity: 800.0,
                    radius: 0.01,
                    ..default()
                },
                Transform::from_xyz(0.0, 2.0, 0.0),
            ));
            if state == "housing" {
                // A dim backdrop makes the black housing visible in the setup view.
                panel(world, 12.0, 6.0, glow([0.09, 0.14, 0.20]), 0.0, 2.0, -3.0)?;
            }
            let (eye, look) = if state == "housing" {
                (Vec3::new(3.0, 1.65, 4.0), Vec3::new(0.0, 0.85, 0.0))
            } else {
                (Vec3::new(2.0, 3.3, 2.5), Vec3::ZERO)
            };
            camera_at(world, camera, eye, look);
            world.entity_mut(camera).insert(Exposure { ev100: 2.0 });
            Ok(72)
        }
        ("emitters", "pair") => {
            panel(world, 1.45, 1.6, glow([0.18; 3]), -0.96, 0.0, 0.0)?;
            panel(world, 1.45, 1.6, glow([1.62; 3]), 0.96, 0.0, 0.0)?;
            Ok(32)
        }
        ("detail", "fine" | "broad") => super::detail::setup(world, state),
        _ => Err(format!("unknown material control {subject}-{state}").into()),
    }
}
