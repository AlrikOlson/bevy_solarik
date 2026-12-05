use super::*;
use crate::output::write_linear;
use bevy::{light::SunDisk, mesh::VertexAttributeValues};
use bevy_solarik::realtime::graphics_debug::{EmptyCausticField, caustic_photons};
use std::{fs, path::PathBuf};

fn assert_casters_outside_view(world: &mut World, camera: Transform, size: UVec2) {
    let mut bodies = world.query::<(&Name, &Mesh3d, &Transform)>();
    let meshes = world.resource::<Assets<Mesh>>();
    let view = camera.to_matrix().inverse();
    let half_width =
        (0.5 * Subject::Kitchen.camera().2.to_radians()).tan() * size.x as f32 / size.y as f32;
    let mut checked = 0;
    for (name, handle, pose) in bodies.iter(world) {
        if !matches!(name.as_str(), "Tumbler" | "Water") {
            continue;
        }
        let Some(VertexAttributeValues::Float32x3(vertices)) = meshes
            .get(handle)
            .unwrap()
            .attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            panic!("missing caster positions")
        };
        let to_view = view * pose.to_matrix();
        for p in vertices {
            let p = to_view.transform_point3(Vec3::from_array(*p));
            assert!(p.x < p.z * half_width, "{name} entered the camera frustum");
        }
        checked += 1;
    }
    assert_eq!(checked, 2);
}

#[test]
#[ignore = "captures light transported through moving glass and water on an offscreen GPU"]
fn sunlight_follows_the_water_glass() -> Result<()> {
    let directory = std::env::var_os("SOLARIK_CAUSTIC_CAPTURE").map(PathBuf::from);
    if let Some(path) = &directory {
        fs::create_dir_all(path)?;
    }
    let width = std::env::var("SOLARIK_CAUSTIC_WIDTH")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(384);
    let size = UVec2::new(width, width * 9 / 16);
    let capture_series = std::env::var_os("SOLARIK_CAUSTIC_ALL_FRAMES").is_some();
    let mut game = Renderer::new(&[Mode::Realtime])?;
    let run = game.start(Subject::Kitchen, Mode::Realtime, size, 17, Coverage::Fixed)?;
    let world = game.app.world_mut();
    let sun = scene::kitchen::add_sun(world)?;
    let sun_pose = *world.get::<Transform>(sun.light).unwrap();
    let surfaces: Vec<_> = world
        .query::<(&Name, &MeshMaterial3d<StandardMaterial>)>()
        .iter(world)
        .map(|(n, m)| (n.to_string(), m.id()))
        .collect();
    let overview = scene::kitchen::counter_camera();
    let close =
        Transform::from_xyz(0.146, 0.064, 0.060).looking_at(Vec3::new(0.146, 0.0, 0.015), Vec3::Y);
    let empty = std::env::var_os("SOLARIK_CAUSTIC_EMPTY_FIELD").is_some();
    if empty {
        game.app
            .sub_app_mut(RenderApp)
            .insert_resource(EmptyCausticField);
    }
    for (i, name) in [
        "open",
        "moved",
        "blocked",
        "unblocked",
        "wide",
        "offscreen",
        "colored",
        "diffuse",
        "neutral",
        "hard_sun",
    ]
    .into_iter()
    .enumerate()
    {
        let world = game.app.world_mut();
        if name == "moved" {
            scene::kitchen::set_pose(world, 0.25);
        }
        if name == "wide" {
            sun.set_wide(world, true);
        }
        if name == "hard_sun" {
            world.get_mut::<SunDisk>(sun.light).unwrap().angular_size = 0.0;
        }
        sun.set_blocked(world, name == "blocked");
        let pose = if matches!(
            name,
            "offscreen" | "colored" | "diffuse" | "neutral" | "hard_sun"
        ) {
            assert_casters_outside_view(world, close, size);
            close
        } else {
            overview
        };
        world.entity_mut(run.camera).insert(pose);
        if matches!(name, "colored" | "diffuse" | "neutral") {
            let mut materials = world.resource_mut::<Assets<StandardMaterial>>();
            for (object, id) in &surfaces {
                let mut m = materials.get_mut(*id).unwrap();
                match (object.as_str(), name) {
                    ("Stone counter", "colored") => {
                        m.base_color = Color::linear_rgb(0.08, 0.39, 0.12)
                    }
                    ("Stone counter", "diffuse") => {
                        m.base_color = Color::WHITE;
                        m.reflectance = 0.0;
                        m.perceptual_roughness = 1.0;
                    }
                    ("Tumbler" | "Water", "neutral") => {
                        m.ior = 1.0;
                        m.attenuation_color = Color::WHITE;
                    }
                    _ => {}
                }
            }
        }
        let mut times = Vec::new();
        // Warm newly requested pipelines once, then retain the very first image after each edit.
        if i == 0 {
            for _ in 0..20 {
                game.frame()?;
            }
        }
        for frame in 0..8 {
            let before = game.sample_count(&run).ok_or("camera not ready")?;
            times.push(game.frame()?);
            let after = game.sample_count(&run).ok_or("missing completed frame")?;
            assert!(
                after > before,
                "{name} frame {frame} never finished lighting"
            );
            if let Some(path) = &directory
                && (capture_series || frame == 0 || frame == 7)
            {
                let image = game.linear_frame(&run, after)?;
                assert!(
                    image.iter().any(|p| p[1] > 0.1),
                    "{name} lost the lit kitchen"
                );
                assert!(
                    image.iter().flatten().all(|value| value.is_finite()),
                    "{name} produced nonfinite radiance"
                );
                write_linear(&path.join(format!("{name}-{frame}.exr")), size, &image)?;
            }
            if frame != 0 && frame != 7 {
                continue;
            }
            let field = caustic_photons(game.app.sub_app(RenderApp).world())
                .ok_or("missing caustic field")?;
            let bytes = game.buffer_bytes(field, 0, field.size())?;
            let occupied = bytes[4..4 + 32768 * 4].iter().any(|&byte| byte != 0);
            if empty || name == "blocked" {
                assert!(!occupied, "{name} frame {frame} leaked stored light");
            } else {
                assert!(
                    occupied,
                    "{name} frame {frame} lost the transmitted sunlight"
                );
            }
            if let Some(path) = &directory {
                let suffix = if frame == 0 { "-first" } else { "" };
                fs::write(path.join(format!("{name}{suffix}.photons")), bytes)?;
            }
        }
        eprintln!("Kitchen {name}, frame times {times:?}");
        if let Some(path) = &directory {
            let world = game.app.world_mut();
            replay::export_scene(
                world,
                Subject::Kitchen,
                pose,
                size,
                i as u32,
                &path.join(format!("{name}.json")),
            )?;
            let light = world.get::<DirectionalLight>(sun.light).unwrap();
            let disk = world.get::<SunDisk>(sun.light).unwrap();
            fs::write(
                path.join(format!("{name}-light.json")),
                serde_json::to_vec(&json!({
                    "direction_to_light":sun_pose.back().as_vec3().to_array(), "illuminance":light.illuminance,
                    "color_rgb": light.color.to_linear().to_vec3().to_array(),
                    "angular_diameter":disk.angular_size, "frame_ms":times, "gpu_bytes":solarik_reference::device_allocation(game.device.wgpu_device()).map(|r| r.0)
                }))?,
            )?;
        }
    }
    Ok(())
}
