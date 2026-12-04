//! Finite smoke columns in front of a panel, behind a mirror and between a lamp and its receiver.
use super::*;
use bevy::{
    asset::RenderAssetUsages,
    image::ImageSampler,
    light::{FogVolume, SunDisk, VolumetricFog},
    render::render_resource::{Extent3d, TextureDimension},
};
use bevy_solarik::scene::RaytracingMesh3d;
use std::{fs, path::PathBuf};

const FIELDS: [f32; 7] = [0.0, 0.25, 1.0, 2.0, 4.0, 8.0, 4.0];
const PATHS: [&str; 4] = ["outside", "inside", "mirror", "shadow"];

fn cubic_texture(reverse: bool) -> Image {
    let n = 64;
    let bytes = (0..n)
        .flat_map(|i| {
            let z = (i as f32 + 0.5) / n as f32;
            let value = if reverse { 1.0 - z } else { z };
            half::f16::from_f32(value.powi(3)).to_le_bytes()
        })
        .collect();
    let mut image = Image::new(
        Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: n,
        },
        TextureDimension::D3,
        bytes,
        TextureFormat::R16Float,
        RenderAssetUsages::default(),
    );
    image.sampler = ImageSampler::linear();
    image
}

fn build(world: &mut World, run: &CameraRun, path: &str) -> Result<(Entity, Handle<Image>)> {
    let panel = world
        .query_filtered::<Entity, With<SceneObject>>()
        .single(world)?;
    world
        .entity_mut(panel)
        .insert(Transform::from_xyz(0., 0., -1.).with_scale(Vec3::splat(6.0)));
    let shadow = path == "shadow";
    if shadow {
        let matte = world
            .resource_mut::<Assets<StandardMaterial>>()
            .add(StandardMaterial {
                base_color: Color::WHITE,
                reflectance: 0.0,
                perceptual_roughness: 1.0,
                ..default()
            });
        world.entity_mut(panel).insert(MeshMaterial3d(matte));
        world.spawn((
            SceneObject,
            DirectionalLight {
                illuminance: 5.0,
                ..default()
            },
            SunDisk {
                angular_size: 0.01,
                ..default()
            },
            Transform::from_xyz(0., 1., 1.).looking_at(Vec3::ZERO, Vec3::X),
        ));
    }
    let pose = if path == "mirror" {
        let mesh = scene::ray_mesh(world, Rectangle::new(8.0, 2.0).into())?;
        let silver = world
            .resource_mut::<Assets<StandardMaterial>>()
            .add(StandardMaterial {
                base_color: Color::WHITE,
                metallic: 1.0,
                perceptual_roughness: 0.0,
                ..default()
            });
        world.spawn((
            SceneObject,
            Mesh3d(mesh.clone()),
            RaytracingMesh3d(mesh),
            MeshMaterial3d(silver),
            Transform::from_xyz(0., 0., 3.).with_rotation(Quat::from_rotation_arc(
                Vec3::Z,
                -(Vec3::Y + Vec3::Z).normalize(),
            )),
        ));
        Transform::from_xyz(0., -4., 3.).looking_to(Vec3::Y, Vec3::Z)
    } else {
        Transform::from_xyz(0., 0., if path == "inside" { 0.5 } else { 3.0 })
    };
    let mut camera = world.entity_mut(run.camera);
    camera.insert((
        pose,
        Projection::Orthographic(OrthographicProjection {
            scaling_mode: bevy::camera::ScalingMode::FixedVertical {
                viewport_height: 0.6,
            },
            near: 0.0001,
            far: 100.0,
            ..OrthographicProjection::default_3d()
        }),
    ));
    camera.insert(VolumetricFog {
        ambient_intensity: 0.0,
        jitter: 0.0,
        step_count: 64,
        ..default()
    });
    let image = world
        .resource_mut::<Assets<Image>>()
        .add(cubic_texture(false));
    let fog = world
        .spawn((
            SceneObject,
            FogVolume {
                density_factor: 0.0,
                absorption: 1.0,
                scattering: 0.0,
                ..default()
            },
            Transform::from_xyz(0., if shadow { 1.5 } else { 0.0 }, 0.5)
                .with_scale(Vec3::new(2.0, 1.6, 1.0)),
        ))
        .id();
    Ok((fog, image))
}

fn mean(pixels: &[[f32; 4]], size: UVec2) -> f32 {
    let mut sum = 0.0;
    for y in size.y / 2 - 4..size.y / 2 + 4 {
        for x in size.x / 2 - 4..size.x / 2 + 4 {
            let p = pixels[(y * size.x + x) as usize];
            sum += p[0] + p[1] + p[2];
        }
    }
    sum / (64.0 * 3.0)
}

#[test]
#[ignore = "reads the actual offscreen camera, mirror, receiver and reference film on a ray-query GPU"]
fn live_fog_transmission_paths() -> Result<()> {
    let out = std::env::var_os("SOLARIK_TRANSMISSION_CAPTURE").map(PathBuf::from);
    if let Some(dir) = &out {
        fs::create_dir_all(dir)?;
    }
    let size = UVec2::splat(48);
    let mut observations = serde_json::Map::new();
    for mode in [Mode::Reference, Mode::Realtime] {
        let mut game = Renderer::new(&[mode])?;
        for path in PATHS {
            let run = game.start(Subject::Calibration, mode, size, 17, Coverage::Fixed)?;
            let (fog, image) = build(game.app.world_mut(), &run, path)?;
            let mut readings = Vec::new();
            let mut clear = 0.0;
            for (index, coefficient) in FIELDS.into_iter().enumerate() {
                let world = game.app.world_mut();
                let mut volume = world.get_mut::<FogVolume>(fog).unwrap();
                volume.density_factor = coefficient;
                volume.density_texture = (index == 6).then(|| image.clone());
                let mut first = None;
                for step in 0..16 {
                    game.frame()?;
                    if step == 0 {
                        first = game.sample_count(&run);
                        if index == 1 && matches!(path, "shadow" | "mirror") {
                            let column = if path == "shadow" {
                                2.0_f32.sqrt()
                            } else {
                                1.0
                            };
                            let first_value =
                                mean(&game.linear_frame(&run, first.unwrap())?, size) / clear;
                            assert!(
                                (first_value - (-coefficient * column).exp()).abs() <= 0.012,
                                "{} {path} retained old light on the first frame after a density edit: {first_value}",
                                mode.name()
                            );
                        }
                    }
                }
                let count = game.sample_count(&run).ok_or("camera has no dispatch")?;
                if index != 0 && mode == Mode::Reference {
                    assert_eq!(
                        count, 16,
                        "edited {path} film retained old light, first {first:?}"
                    );
                }
                let pixels = game.linear_frame(&run, count)?;
                let m = mean(&pixels, size);
                if index == 0 {
                    assert!(
                        m.is_finite() && m > 0.0,
                        "clear {path} panel is dark in {}",
                        mode.name()
                    );
                    clear = m;
                }
                let measured = m / clear;
                let depth = if path == "inside" { 0.5_f32 } else { 1.0 };
                let tau = if index == 6 {
                    depth.powi(4)
                } else {
                    coefficient * depth
                };
                let expected = (-tau
                    * if path == "shadow" {
                        2.0_f32.sqrt()
                    } else {
                        1.0
                    })
                .exp();
                eprintln!(
                    "{} {path} field {index}: {measured:.6} vs {expected:.6}",
                    mode.name()
                );
                readings.push(measured);
                if let Some(dir) = &out {
                    crate::output::write_linear(
                        &dir.join(format!("{}-{path}-{index}.exr", mode.name())),
                        size,
                        &pixels,
                    )?;
                }
                assert!(
                    (measured - expected).abs() <= 0.012
                        && (expected < 0.01 || (measured / expected - 1.0).abs() <= 0.05),
                    "{} {path} field {index}: {measured} vs {expected}",
                    mode.name()
                );
            }
            if path == "inside" {
                game.app
                    .world_mut()
                    .resource_mut::<Assets<Image>>()
                    .insert(image.id(), cubic_texture(true))?;
                game.frame()?;
                let first = game
                    .sample_count(&run)
                    .ok_or("missing frame after image upload")?;
                let changed = mean(&game.linear_frame(&run, first)?, size) / clear;
                assert!(
                    (changed - (-0.9375_f32).exp()).abs() <= 0.012,
                    "{} retained the old density image on the first frame: {changed}",
                    mode.name()
                );
                for _ in 1..4 {
                    game.frame()?;
                }
                let count = game.sample_count(&run).unwrap();
                if mode == Mode::Reference {
                    assert_eq!(count, 4, "same-handle edit must restart the film");
                }
                let reversed = mean(&game.linear_frame(&run, count)?, size) / clear;
                assert!(
                    (reversed - (-0.9375_f32).exp()).abs() <= 0.012,
                    "in-place edit {reversed}"
                );
            }
            if mode == Mode::Reference && path == "outside" {
                let view = game
                    .render_entity(run.camera)
                    .ok_or("missing reference view")?;
                let target = game
                    .app
                    .sub_app(RenderApp)
                    .world()
                    .get::<ViewTarget>(view)
                    .ok_or("missing HDR target")?;
                let pixels = read_texture(&game.device, &game.queue, target.main_texture())?;
                let displayed = mean(&pixels, size) / (EXPOSURE.exposure() * clear);
                assert!(
                    (displayed - readings[6]).abs() < 0.002,
                    "displayed reference applied a second column: {displayed}"
                );
            }
            if mode == Mode::Realtime && path == "outside" {
                game.app
                    .world_mut()
                    .entity_mut(run.camera)
                    .remove::<VolumetricFog>();
                for _ in 0..4 {
                    game.frame()?;
                }
                let restored = mean(
                    &game.linear_frame(&run, game.sample_count(&run).unwrap())?,
                    size,
                ) / clear;
                assert!(
                    (restored - 1.0).abs() < 0.002,
                    "removed camera effect retained fog: {restored}"
                );
            }
            if path == "shadow" {
                game.app.world_mut().despawn(fog);
                for _ in 0..8 {
                    game.frame()?;
                }
                let restored = mean(
                    &game.linear_frame(&run, game.sample_count(&run).unwrap())?,
                    size,
                ) / clear;
                assert!(
                    (restored - 1.0).abs() < 0.002,
                    "removed world medium retained shadow: {restored}"
                );
            }
            observations.insert(format!("{}-{path}", mode.name()), json!(readings));
            game.finish(run)?;
        }
    }
    if let Some(dir) = &out {
        fs::write(
            dir.join("transmission.json"),
            serde_json::to_vec_pretty(&observations)?,
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "times a moving textured shadow or mirror path on a physical GPU"]
fn workshop_fog_surface_frame_cost() -> Result<()> {
    let path = std::env::var("SOLARIK_TRANSMISSION_PATH").unwrap_or_else(|_| "shadow".into());
    assert!(matches!(path.as_str(), "shadow" | "mirror"));
    let width: u32 = std::env::var("SOLARIK_TRANSMISSION_WIDTH")
        .unwrap_or_else(|_| "320".into())
        .parse()?;
    let frames: usize = std::env::var("SOLARIK_TRANSMISSION_FRAMES")
        .unwrap_or_else(|_| "121".into())
        .parse()?;
    assert!((64..=3840).contains(&width) && (3..=501).contains(&frames));
    let size = UVec2::new(width, width * 9 / 16);
    let out = std::env::var_os("SOLARIK_TRANSMISSION_CAPTURE").map(PathBuf::from);
    if let Some(dir) = &out {
        fs::create_dir_all(dir)?;
    }
    let mut game = Renderer::new(&[Mode::Realtime])?;
    let run = game.start(
        Subject::Calibration,
        Mode::Realtime,
        size,
        17,
        Coverage::Fixed,
    )?;
    let world = game.app.world_mut();
    let (fog, _) = build(world, &run, &path)?;
    world
        .entity_mut(run.camera)
        .insert(Projection::Orthographic(OrthographicProjection {
            scaling_mode: bevy::camera::ScalingMode::FixedVertical {
                viewport_height: 1.8,
            },
            near: 0.01,
            far: 100.0,
            ..OrthographicProjection::default_3d()
        }));
    let smoke = world
        .resource_mut::<Assets<Image>>()
        .add(super::volume_tests::smoke_texture(false));
    world.get_mut::<FogVolume>(fog).unwrap().density_texture = Some(smoke);
    let mut measurements = serde_json::Map::new();
    let mut peak = 0;
    let mut clear = Vec::new();
    let mut centroids = Vec::new();
    for phase in ["clear", "static", "moving"] {
        game.app
            .world_mut()
            .get_mut::<FogVolume>(fog)
            .unwrap()
            .density_factor = if phase == "clear" { 0.0 } else { 8.0 };
        for _ in 0..16 {
            game.frame()?;
        }
        let mut times = Vec::with_capacity(frames);
        let mut previous = game.sample_count(&run).ok_or("missing camera")?;
        for frame in 0..frames {
            let start = Instant::now();
            if phase == "moving" {
                let distance = frame as f32 / (frames - 1) as f32;
                game.app
                    .world_mut()
                    .get_mut::<Transform>(fog)
                    .unwrap()
                    .translation
                    .x = 0.8 * distance;
            }
            game.frame()?;
            times.push(start.elapsed().as_secs_f64() * 1000.0);
            let count = game.sample_count(&run).ok_or("lost completed frame")?;
            assert_eq!(count, previous + 1);
            previous = count;
            if let Some((bytes, _)) =
                solarik_reference::device_allocation(game.device.wgpu_device())
            {
                peak = peak.max(bytes);
            }
        }
        let image = game.linear_frame(&run, previous)?;
        if let Some(dir) = &out {
            crate::output::write_linear(&dir.join(format!("{phase}.exr")), size, &image)?;
        }
        if phase == "clear" {
            clear = image;
        } else {
            let mut mass = 0.0_f64;
            let mut moment = 0.0;
            for (i, (a, b)) in clear.iter().zip(&image).enumerate() {
                let loss = f64::from((a[0] - b[0]).max(0.0));
                assert!(loss.is_finite());
                mass += loss;
                moment += loss * (i % width as usize) as f64;
            }
            assert!(mass > 1.0, "{path} has no measurable smoke");
            centroids.push(moment / mass);
        }
        measurements.insert(phase.into(), json!(times));
    }
    assert!(
        (centroids[1] - centroids[0]).abs() > 0.05 * f64::from(width),
        "{path} stayed in place after moving the world field: {centroids:?}"
    );
    let report = json!({"adapter":game.adapter, "path":path, "size":[size.x,size.y],
        "frames":frames, "frame_ms":measurements, "peak_device_bytes":peak,
        "centroid_x":centroids});
    if let Some(dir) = &out {
        fs::write(dir.join("frames.json"), serde_json::to_vec(&report)?)?;
    }
    game.finish(run)
}
