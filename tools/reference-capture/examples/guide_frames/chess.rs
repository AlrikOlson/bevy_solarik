//! Photograph the licensed A Beautiful Game set with Solarik's game and reference cameras.
use super::{Result, studio::put};
use bevy::{
    asset::{LoadState, RenderAssetUsages},
    camera::Exposure,
    gltf::{Gltf, GltfMaterial, GltfMesh, GltfNode},
    light::SunDisk,
    mesh::{Indices, PrimitiveTopology},
    pbr::gltf::standard_material_from_gltf_material,
    prelude::*,
    render::{
        render_resource::{
            Extent3d, TextureDimension, TextureFormat, TextureViewDescriptor, TextureViewDimension,
        },
        view::Tonemapping,
    },
};
use bevy_solarik::{
    optics::CinematicLens,
    scene::{RaytracingMesh3d, SolarikSkyLight},
};
use std::{
    collections::HashMap,
    path::Path,
    time::{Duration, Instant},
};

/// The source puts White on negative Z. Moving to algebraic squares preserves the scale and each piece's height.
fn square(name: &str) -> Option<&'static str> {
    Some(match name {
        "Chessboard" => "",
        "King_B" => "g7",
        "Castle_B1" => "c7",
        "Queen_B" => "e8",
        "Bishop_B1" => "b7",
        "Knight_B1" => "d5",
        "Pawn_Body_B1" => "h6",
        "Pawn_Body_B2" => "b6",
        "Pawn_Body_B3" => "f7",
        "King_W" => "c2",
        "Queen_W" => "f3",
        "Knight_W1" => "e6",
        "Bishop_W1" => "c4",
        "Castle_W1" => "f1",
        "Pawn_Body_W1" => "a3",
        "Pawn_Body_W2" => "g3",
        "Pawn_Body_W3" => "h2",
        _ => return None,
    })
}

fn position(square: &str) -> Vec2 {
    let [file, rank] = square.as_bytes() else {
        unreachable!()
    };
    Vec2::new(3.5 - f32::from(file - b'a'), f32::from(rank - b'1') - 3.5) * 0.063
}

pub fn load(app: &mut App, file: &Path) -> Result<()> {
    let server = app.world().resource::<AssetServer>().clone();
    let model: Handle<Gltf> = server.load(
        file.file_name()
            .and_then(|s| s.to_str())
            .ok_or("GLB filename")?
            .to_owned(),
    );
    let start = Instant::now();
    while !server.is_loaded_with_dependencies(model.id()) {
        if let Some(LoadState::Failed(err)) = server.get_load_state(model.id()) {
            return Err(err.to_string().into());
        }
        if start.elapsed() > Duration::from_secs(90) {
            return Err("GLB dependencies did not finish loading".into());
        }
        app.update();
        std::thread::sleep(Duration::from_millis(2));
    }
    let world = app.world_mut();
    let nodes = world
        .resource::<Assets<Gltf>>()
        .get(&model)
        .ok_or("missing set")?
        .nodes
        .clone();
    let mut materials = HashMap::new();
    let mut mesh_count = 0;
    let mut triangles = 0;
    let asset_nodes = world.resource::<Assets<GltfNode>>();
    let mut placed = Vec::new();
    for handle in &nodes {
        let node = asset_nodes.get(handle).ok_or("missing node")?;
        let Some(square) = square(&node.name) else {
            continue;
        };
        let mut transform = node.transform;
        if !square.is_empty() {
            let centre = position(square);
            let snap = |v: f32| ((v / 0.063 - 0.5).round() + 0.5) * 0.063;
            transform.translation.x += centre.x - snap(transform.translation.x);
            transform.translation.z += centre.y - snap(transform.translation.z);
        }
        placed.push((node, transform));
        for child in &node.children {
            let cap = asset_nodes.get(child).ok_or("missing pawn cap")?;
            placed.push((cap, transform.mul_transform(cap.transform)));
        }
    }
    let pieces: Vec<_> = placed
        .into_iter()
        .map(|(node, t)| {
            let mesh = node.mesh.clone().ok_or("piece has no mesh")?;
            Ok((node.name.clone(), mesh, t))
        })
        .collect::<Result<_>>()?;
    for (name, mesh, t) in pieces {
        let prims = world
            .resource::<Assets<GltfMesh>>()
            .get(&mesh)
            .ok_or("missing glTF mesh")?
            .primitives
            .clone();
        for prim in prims {
            let source = prim.material.ok_or("missing piece material")?;
            let mat = if let Some(h) = materials.get(&source.id()) {
                Handle::clone(h)
            } else {
                let m = world
                    .resource::<Assets<GltfMaterial>>()
                    .get(&source)
                    .ok_or("GLB material did not load")?;
                let mut m = standard_material_from_gltf_material(m);
                if name.starts_with("Pawn_Top_") {
                    // Solid enamel caps keep their rounded highlights with the renderer's surface model.
                    m.specular_transmission = 0.0;
                    m.base_color = if name.contains("_W") {
                        Color::srgb(0.88, 0.76, 0.54)
                    } else {
                        Color::srgb(0.05, 0.26, 0.20)
                    };
                    m.perceptual_roughness = 0.18;
                    m.metallic = 0.12;
                    m.metallic_roughness_texture = None;
                }
                let h = world.resource_mut::<Assets<StandardMaterial>>().add(m);
                materials.insert(source.id(), h.clone());
                h
            };
            {
                let mut meshes = world.resource_mut::<Assets<Mesh>>();
                let mut mesh = meshes
                    .get_mut(&prim.mesh)
                    .ok_or("GLB geometry did not load")?;
                if let Some(Indices::U16(indices)) = mesh.indices() {
                    let wide = indices.iter().copied().map(u32::from).collect();
                    mesh.insert_indices(Indices::U32(wide));
                }
                if !mesh.contains_attribute(Mesh::ATTRIBUTE_TANGENT) {
                    mesh.generate_tangents()?;
                }
                mesh.enable_raytracing = true;
                triangles += mesh.indices().ok_or("unindexed piece")?.len() / 3;
            }
            world.spawn((
                Name::new(name.clone()),
                Mesh3d(prim.mesh.clone()),
                RaytracingMesh3d(prim.mesh),
                MeshMaterial3d(mat),
                t,
            ));
            mesh_count += 1;
        }
    }
    if mesh_count != 23 {
        return Err(format!("expected 23 board and piece instances, got {mesh_count}").into());
    }
    eprintln!(
        "Placed {mesh_count} model instances, {triangles} instanced triangles, {} surface materials",
        materials.len()
    );
    studio(world)
}

fn incident(direction: Vec3) -> Vec3 {
    // Large window, warm strip and blue bounce card. Edges remain visible in polished metal.
    let panel = |axis: Vec3, w: f32, h: f32| {
        let n = axis.normalize();
        let u = Vec3::Y.cross(n).normalize();
        let v = n.cross(u);
        let d = direction.dot(n);
        if d > 0.0 && direction.dot(u).abs() < w * d && direction.dot(v).abs() < h * d {
            1.0
        } else {
            0.0
        }
    };
    let y = direction.y.max(0.0);
    Vec3::new(0.065, 0.095, 0.14) * (0.25 + 0.75 * y)
        + Vec3::new(5.4, 3.0, 1.3) * panel(Vec3::new(-0.8, 0.72, -0.45), 0.38, 0.62)
        + Vec3::new(1.3, 2.4, 4.1) * panel(Vec3::new(0.65, 0.6, 0.7), 0.22, 0.6)
        + Vec3::new(3.8, 3.2, 2.4) * panel(Vec3::new(0.78, 0.5, -0.3), 0.03, 0.66)
}

// The sweep curves up behind the board so a low camera never sees a floor seam.
fn sweep() -> Mesh {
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

fn studio(world: &mut World) -> Result<()> {
    let size = 128;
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
                let rgb = incident((cube * Vec3::new(1.0, 1.0, -1.0)).normalize());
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
        intensity: 0.38,
    });
    let velvet = StandardMaterial {
        base_color: Color::srgb(0.043, 0.115, 0.125),
        perceptual_roughness: 0.85,
        ..default()
    };
    put(
        world,
        Mesh::from(Cuboid::new(2.3, 0.03, 2.3)),
        velvet.clone(),
        Transform::from_xyz(0.0, -0.0151, 0.0),
    )?;
    put(world, sweep(), velvet, Transform::IDENTITY)?;
    for (center, size, radiance) in [
        (
            Vec3::new(0.24, 0.32, 0.26),
            Vec2::new(0.24, 0.33),
            LinearRgba::new(48.0, 25.0, 10.0, 1.0),
        ),
        (
            Vec3::new(-0.36, 0.34, -0.32),
            Vec2::new(0.21, 0.28),
            LinearRgba::new(10.0, 16.0, 22.0, 1.0),
        ),
        (
            Vec3::new(-0.28, 0.28, 0.39),
            Vec2::new(0.050, 0.24),
            LinearRgba::new(36.0, 28.0, 15.0, 1.0),
        ),
    ] {
        put(
            world,
            Mesh::from(Rectangle::from_size(size)),
            StandardMaterial {
                base_color: Color::BLACK,
                emissive: radiance,
                ..default()
            },
            Transform::from_translation(center).looking_at(center * 2.0, Vec3::Y),
        )?;
    }
    for aim in [Vec3::new(0.98, 0.16, 0.37), Vec3::new(-0.70, 0.15, 0.85)] {
        let origin = Vec3::new(0.0, 0.36, 0.0);
        world.spawn((
            SpotLight {
                color: Color::srgb(0.18, 0.75, 1.0),
                intensity: 155.0,
                range: 1.8,
                inner_angle: 0.23,
                outer_angle: 0.59,
                ..default()
            },
            Transform::from_translation(origin).looking_at(aim, Vec3::Y),
        ));
    }
    for (direction, color, lux, diameter) in [
        (
            Vec3::new(-0.78, 0.53, -0.40),
            Color::srgb(1.0, 0.77, 0.55),
            5.5,
            0.12,
        ),
        (
            Vec3::new(0.32, 0.6, 0.8),
            Color::srgb(0.60, 0.77, 1.0),
            2.5,
            0.22,
        ),
    ] {
        world.spawn((
            DirectionalLight {
                color,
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
    Ok(())
}

pub fn camera(world: &mut World, camera: Entity, state: &str) -> Result<()> {
    let (eye, focus, fov) = match state {
        "wide" | "live" => (
            Vec3::new(-0.683, 0.463, 0.028),
            Vec3::new(0.0, 0.050, 0.0),
            28.0_f32,
        ),
        "knight" => (
            Vec3::new(-0.233, 0.124, 0.012),
            Vec3::new(-0.032, 0.074, 0.100),
            30.0_f32,
        ),
        _ => return Err("use chess-wide, chess-live or chess-knight".into()),
    };
    world.entity_mut(camera).insert((
        bevy::camera::ShadowLodOrigin,
        Transform::from_translation(eye).looking_at(focus, Vec3::Y),
        Projection::Perspective(PerspectiveProjection {
            fov: fov.to_radians(),
            near: 0.003,
            ..default()
        }),
        Exposure { ev100: 0.85 },
        Tonemapping::AgX,
    ));
    if state == "knight" {
        world.entity_mut(camera).insert(
            CinematicLens {
                focus_distance_m: (eye - focus).length() - 0.014,
                f_number: 4.0,
                max_blur_pixels: 22.0,
                bloom_fraction: 0.018,
                ..default()
            }
            .components()?,
        );
    }
    Ok(())
}
