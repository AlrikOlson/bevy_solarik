//! Offscreen furnace door, moving figure and swinging lamp. Export the actual scene
//! and density bytes so a second renderer can trace the same frame independently.
#[path = "furnace_admission.rs"]
mod admission;
#[path = "furnace_light_tests.rs"]
mod light_tests;
#[path = "furnace_trace.rs"]
mod trace;

use super::*;
use admission::new_pipelines;
use bevy::{
    camera::{Hdr, ScalingMode, ShadowLodOrigin},
    light::{
        CascadeShadowConfigBuilder, DirectionalLightShadowMap, FogVolume, PointLightShadowMap,
        VolumetricFog, VolumetricLight,
    },
    pbr::{FogPassTimestamps, FogScattering},
};
use std::{fs, path::PathBuf};

const VOLUME: Vec3 = Vec3::new(3.2, 1.9, 1.5);
const SCATTERING: f32 = 0.55;
const ABSORPTION: f32 = 0.45;
const LAMP_POWER: f32 = 42.0;
const LAMP_COLOR: [f32; 3] = [1.0, 0.78, 0.53];
const CAMERA_HEIGHT: f32 = 2.24;

struct Workshop {
    fog: Entity,
    lamp: Entity,
    door: Entity,
    figure: Vec<(Entity, f32)>,
    blocks: Vec<(Entity, [f32; 3])>,
}

fn workshop(world: &mut World, lights: usize, raytraced: bool) -> Result<Workshop> {
    world.insert_resource(DirectionalLightShadowMap { size: 512 });
    world.insert_resource(PointLightShadowMap { size: 512 });
    let mesh = Mesh::from(Cuboid::from_length(1.0));
    let cube = if raytraced {
        scene::ray_mesh(world, mesh)?
    } else {
        world.resource_mut::<Assets<Mesh>>().add(mesh)
    };
    let mut blocks = Vec::new();
    let mut block = |position: Vec3, size: Vec3, rgb: [f32; 3]| {
        let material = world
            .resource_mut::<Assets<StandardMaterial>>()
            .add(StandardMaterial {
                base_color: Color::linear_rgb(rgb[0], rgb[1], rgb[2]),
                unlit: true,
                ..default()
            });
        let id = world
            .spawn((
                Mesh3d(cube.clone()),
                MeshMaterial3d(material),
                Transform::from_translation(position).with_scale(size),
            ))
            .id();
        if raytraced {
            world
                .entity_mut(id)
                .insert(bevy_solarik::scene::RaytracingMesh3d(cube.clone()));
        }
        blocks.push((id, rgb));
        id
    };
    block(
        Vec3::new(0., 0., -1.18),
        Vec3::new(3.7, 2.05, 0.08),
        [0.018, 0.022, 0.027],
    );
    block(
        Vec3::new(0., -0.03, -1.11),
        Vec3::new(2.65, 1.50, 0.05),
        [0.30, 0.094, 0.021],
    );
    for x in [-1.04, -0.70, -0.36, -0.02, 0.32, 0.66, 1.0] {
        block(
            Vec3::new(x, -0.03, -1.02),
            Vec3::new(0.035, 1.50, 0.07),
            [0.035, 0.020, 0.012],
        );
    }
    block(
        Vec3::new(0., -0.52, -0.96),
        Vec3::new(2.64, 0.028, 0.04),
        [1.5, 0.27, 0.035],
    );
    let door = block(
        Vec3::new(0., 0., -0.88),
        Vec3::new(1.02, 1.57, 0.12),
        [0.04, 0.052, 0.055],
    );
    let dark = [0.009, 0.013, 0.016];
    let mut figure = Vec::new();
    for (x, y, w, height) in [
        (0., 0.37, 0.19, 0.22),
        (0., 0.08, 0.28, 0.39),
        (-0.19, 0.055, 0.09, 0.35),
        (0.19, 0.055, 0.09, 0.35),
        (-0.085, -0.31, 0.105, 0.43),
        (0.085, -0.31, 0.105, 0.43),
    ] {
        figure.push((
            block(Vec3::new(x, y, -0.48), Vec3::new(w, height, 0.12), dark),
            x,
        ));
    }
    let lamp = world
        .spawn((
            PointLight {
                intensity: LAMP_POWER,
                color: Color::linear_rgb(LAMP_COLOR[0], LAMP_COLOR[1], LAMP_COLOR[2]),
                range: 128.0,
                radius: 0.002,
                shadow_maps_enabled: true,
                shadow_depth_bias: 0.003,
                ..default()
            },
            VolumetricLight,
            Transform::default(),
        ))
        .id();
    if lights > 1 {
        for (pos, lux, rgb) in fill_lights() {
            world.spawn((
                DirectionalLight {
                    illuminance: lux,
                    color: Color::linear_rgb(rgb[0], rgb[1], rgb[2]),
                    shadow_maps_enabled: true,
                    ..default()
                },
                VolumetricLight,
                CascadeShadowConfigBuilder {
                    num_cascades: 1,
                    maximum_distance: 20.0,
                    ..default()
                }
                .build(),
                Transform::from_translation(pos).looking_at(Vec3::ZERO, Vec3::Y),
            ));
        }
    }
    let texture = world
        .resource_mut::<Assets<Image>>()
        .add(super::volume_tests::smoke_texture(false));
    let fog = world
        .spawn((
            FogVolume {
                density_texture: Some(texture),
                scattering: SCATTERING,
                absorption: ABSORPTION,
                scattering_asymmetry: 0.0,
                ..default()
            },
            Transform::from_scale(VOLUME),
        ))
        .id();
    Ok(Workshop {
        fog,
        lamp,
        door,
        figure,
        blocks,
    })
}

fn fill_lights() -> [(Vec3, f32, [f32; 3]); 2] {
    [
        (Vec3::new(-2., 1.5, 1.5), 0.75, [0.68, 0.78, 1.0]),
        (Vec3::new(1.2, -0.5, 1.3), 0.48, [1.0, 0.62, 0.39]),
    ]
}

impl Workshop {
    fn pose(&self, world: &mut World, t: f32) {
        world.get_mut::<Transform>(self.door).unwrap().translation.x = 0.12 + 1.8 * t;
        for &(entity, offset) in &self.figure {
            world.get_mut::<Transform>(entity).unwrap().translation.x = -0.50 + 0.83 * t + offset;
        }
        world.get_mut::<Transform>(self.lamp).unwrap().translation =
            Vec3::new(-1.48 + 2.78 * t, 0.51 - 0.45 * t, 1.10);
        let mut medium = world.get_mut::<FogVolume>(self.fog).unwrap();
        medium.density_factor = 1.05 + 4.45 * t;
        medium.density_texture_offset.x = 0.09 * t;
    }

    fn manifest(&self, world: &World, eye: Vec3, size: UVec2, lights: usize) -> serde_json::Value {
        let blocks: Vec<_> = self.blocks.iter().map(|&(id, rgb)| {
            let t = world.get::<Transform>(id).unwrap();
            json!({"position": t.translation.to_array(), "size": t.scale.to_array(), "color": rgb})
        }).collect();
        let fog = world.get::<FogVolume>(self.fog).unwrap();
        let fills: Vec<_> = fill_lights().into_iter().take(lights - 1).map(|(p,e,c)|
            json!({"to_light":p.normalize().to_array(), "illuminance":e, "color":c})).collect();
        json!({
            "eye":eye.to_array(), "eye_height":CAMERA_HEIGHT, "size":size.to_array(),
            "blocks":blocks, "volume_size":VOLUME.to_array(), "density_factor":fog.density_factor,
            "offset":fog.density_texture_offset.to_array(), "scattering":SCATTERING, "absorption":ABSORPTION,
            "lamp":{"position":world.get::<Transform>(self.lamp).unwrap().translation.to_array(),
                    "power":LAMP_POWER, "color":LAMP_COLOR, "radius":0.002}, "fills":fills,
            "exposure":EXPOSURE.exposure()
        })
    }
}

fn pixels(game: &Renderer, camera: Entity) -> Result<Vec<[f32; 4]>> {
    let c = game.render_entity(camera).ok_or("missing render camera")?;
    let target = game
        .app
        .sub_app(RenderApp)
        .world()
        .get::<ViewTarget>(c)
        .ok_or("missing HDR")?;
    read_texture(&game.device, &game.queue, target.main_texture())
}

fn furnace_camera(world: &mut World, size: UVec2, eye: Vec3, raytraced: bool) -> Entity {
    let target = world
        .resource_mut::<Assets<Image>>()
        .add(Image::new_target_texture(
            size.x,
            size.y,
            TextureFormat::Rgba8UnormSrgb,
            None,
        ));
    let camera = world
        .spawn((
            Camera3d::default(),
            Camera {
                clear_color: ClearColorConfig::Custom(Color::BLACK),
                ..default()
            },
            Hdr,
            ShadowLodOrigin,
            RenderTarget::Image(target.into()),
            CameraMainTextureUsages::default().with(TextureUsages::COPY_SRC),
            Projection::Orthographic(OrthographicProjection {
                scaling_mode: ScalingMode::FixedVertical {
                    viewport_height: CAMERA_HEIGHT,
                },
                near: 0.001,
                far: 20.0,
                ..OrthographicProjection::default_3d()
            }),
            Msaa::Off,
            EXPOSURE,
            Tonemapping::None,
            DebandDither::Disabled,
            Transform::from_translation(eye),
        ))
        .id();
    if raytraced {
        world.entity_mut(camera).insert(SolarikLighting::default());
    }
    camera
}

#[test]
#[ignore = "offscreen physical GPU furnace playback and optional Cycles scene export"]
fn furnace_smoke_playback() -> Result<()> {
    let env = |key, fallback: &str| std::env::var(key).unwrap_or_else(|_| fallback.to_owned());
    let width: u32 = env("SOLARIK_FURNACE_WIDTH", "160").parse()?;
    let frames: usize = env("SOLARIK_FURNACE_FRAMES", "5").parse()?;
    let lights: usize = env("SOLARIK_FURNACE_LIGHTS", "1").parse()?;
    let inside = env("SOLARIK_FURNACE_EYE", "outside") == "inside";
    let name = env("SOLARIK_FURNACE_MODE", "single");
    let mode = match name.as_str() {
        "fresh" => FogScattering::Raymarched,
        "single" => FogScattering::Single,
        "second" => FogScattering::SecondOrder,
        _ => return Err("unrecognized furnace mode".into()),
    };
    assert!(matches!(lights, 1 | 3) && (3..=501).contains(&frames) && (64..=3840).contains(&width));
    let output = std::env::var_os("SOLARIK_FURNACE_OUTPUT").map(PathBuf::from);
    let images = std::env::var_os("SOLARIK_FURNACE_IMAGES").is_some();
    let profiling = std::env::var_os("SOLARIK_FURNACE_PROFILE").is_some();
    let raytraced = std::env::var_os("SOLARIK_FURNACE_RAY_LIGHTING").is_some();
    let admission = std::env::var("SOLARIK_FURNACE_ADMISSION").ok();
    if let Some(kind) = admission.as_deref()
        && !matches!(kind, "camera" | "density" | "frustum")
    {
        return Err(format!("unknown fog activation {kind}").into());
    }
    let preloaded = matches!(admission.as_deref(), Some("density" | "frustum"));
    let mut game = Renderer::with_pipeline_compilation(
        if raytraced { &[Mode::Realtime] } else { &[] },
        false,
        false,
        admission.is_none(),
    )?;
    let world = game.app.world_mut();
    let scene = workshop(world, lights, raytraced)?;
    let size = UVec2::new(width, width * 9 / 16);
    let eye = Vec3::new(0., 0., if inside { 0.06 } else { 3.0 });
    let camera = furnace_camera(world, size, eye, raytraced);
    let enable_fog = |world: &mut World| {
        world.entity_mut(camera).insert((
            VolumetricFog {
                step_count: 64,
                jitter: 0.0,
                ambient_intensity: 0.0,
                ..default()
            },
            mode,
        ));
    };
    let clear_fog = |world: &mut World| {
        if admission.as_deref() == Some("frustum") {
            world.get_mut::<Transform>(scene.fog).unwrap().translation.x = 50.0;
        } else {
            world
                .get_mut::<FogVolume>(scene.fog)
                .unwrap()
                .density_factor = 0.0;
        }
    };
    scene.pose(world, 0.5);
    if preloaded {
        enable_fog(world);
        clear_fog(world);
    }
    let mut startup = Vec::new();
    let mut startup_pipelines = Vec::new();
    let mut pipeline_count = 0;
    for _ in 0..16 {
        startup.push(game.frame()?);
        if admission.is_some() {
            let added = new_pipelines(&game, pipeline_count);
            pipeline_count += added.len();
            startup_pipelines.push(added);
        }
    }
    if let Some(file) = std::env::var_os("SOLARIK_FURNACE_FOG_SHADER") {
        let mut shaders = game
            .app
            .world_mut()
            .resource_mut::<Assets<bevy::shader::Shader>>();
        let (id, path) = shaders
            .iter()
            .find(|(_, s)| s.path.ends_with("/scene/fog.wesl"))
            .map(|(id, shader)| (id, shader.path.clone()))
            .ok_or("missing world fog shader")?;
        shaders.insert(
            id,
            bevy::shader::Shader::from_wesl(fs::read_to_string(file)?, path),
        )?;
    }
    if let Some(dir) = &output {
        fs::create_dir_all(dir)?;
    }
    let trace = if std::env::var_os("SOLARIK_FURNACE_STAGE_TRACE").is_some() {
        if !raytraced {
            return Err("surface stage tracing requires SOLARIK_FURNACE_RAY_LIGHTING".into());
        }
        Some(trace::FrameTrace::attach(&mut game, camera, mode)?)
    } else {
        None
    };
    let mut stage_times = serde_json::Map::new();
    let mut phases = serde_json::Map::new();
    let mut peak_bytes = None;
    let mut warmups = serde_json::Map::new();
    let mut waits = serde_json::Map::new();
    let mut warmup_waits = serde_json::Map::new();
    let mut allocation = serde_json::Map::new();
    let mut admission_result = serde_json::Value::Null;
    for phase in ["clear", "static", "edited"] {
        let pose = |world: &mut World, t| {
            scene.pose(world, t);
            // Ray-lit surfaces also read the world medium when camera fog is disabled.
            if phase == "clear" {
                clear_fog(world);
            }
        };
        let mut clear_pixels = None;
        if phase == "static" {
            if admission.is_some() {
                scene.pose(game.app.world_mut(), 0.5);
                clear_fog(game.app.world_mut());
                game.frame()?;
                clear_pixels = Some(pixels(&game, camera)?);
            }
            if !preloaded {
                enable_fog(game.app.world_mut());
            }
            game.app
                .world_mut()
                .get_mut::<Transform>(scene.fog)
                .unwrap()
                .translation
                .x = 0.0;
        }
        pose(game.app.world_mut(), 0.5);
        let mut warmup = Vec::new();
        let mut warmup_wait = Vec::new();
        let mut first_pixels = None;
        let mut requests = Vec::new();
        let mut pipeline_count = game
            .app
            .sub_app(RenderApp)
            .world()
            .resource::<PipelineCache>()
            .pipelines()
            .count();
        for i in 0..12 {
            let (ms, wait) = game.frame_with_wait()?;
            warmup.push(ms);
            warmup_wait.push(wait);
            if clear_pixels.is_some() {
                let added = new_pipelines(&game, pipeline_count);
                pipeline_count += added.len();
                requests.push(added);
                if i == 0 {
                    first_pixels = Some(pixels(&game, camera)?);
                }
            }
        }
        if let (Some(clear), Some(first)) = (clear_pixels, first_pixels) {
            let held = pixels(&game, camera)?;
            let delta = |a: &[[f32; 4]], b: &[[f32; 4]]| {
                a.iter()
                    .zip(b)
                    .flat_map(|(a, b)| (0..3).map(|c| f64::from((a[c] - b[c]).abs())))
                    .sum::<f64>()
                    / (a.len() * 3) as f64
            };
            let change = delta(&first, &clear);
            let drift = delta(&first, &held);
            assert!(change.is_finite() && drift.is_finite());
            // On macOS pipelines are synchronous. With fixed lighting and zero jitter the
            // first visible raster image must be the same as the fully settled image.
            if cfg!(target_os = "macos") && !raytraced {
                assert!(
                    change > 1e-4 && drift < 1e-6,
                    "activation delta {change}, drift {drift}"
                );
            }
            if let Some(dir) = &output
                && images
            {
                crate::output::write_linear(&dir.join("activation-first.exr"), size, &first)?;
                crate::output::write_linear(&dir.join("activation-clear.exr"), size, &clear)?;
                crate::output::write_linear(&dir.join("activation-held.exr"), size, &held)?;
            }
            admission_result = json!({"kind":admission,"startup_pipelines":startup_pipelines,"new_pipelines":requests,"first_minus_clear_l1":change,
                                      "first_minus_held_l1":drift});
        }
        warmups.insert(phase.to_owned(), json!(warmup));
        warmup_waits.insert(phase.to_owned(), json!(warmup_wait));
        let mut phase_peak = None;
        let mut times = Vec::new();
        let mut phase_waits = Vec::new();
        let mut stage_rows = Vec::new();
        for i in 0..frames {
            let start = Instant::now();
            if phase != "static" {
                pose(game.app.world_mut(), i as f32 / (frames - 1) as f32);
            }
            let (_, wait) = game.frame_with_wait()?;
            times.push(start.elapsed().as_secs_f64() * 1000.0);
            phase_waits.push(wait);
            if let Some(trace) = &trace {
                // Resolve only after timing the completed frame, before applying the next edit.
                stage_rows.push(trace.read(&game, phase != "clear")?);
            }
            phase_peak = phase_peak
                .max(solarik_reference::device_allocation(game.device.wgpu_device()).map(|x| x.0));
        }
        if trace.is_some() {
            stage_times.insert(phase.to_owned(), json!(stage_rows));
        }
        phases.insert(phase.to_owned(), json!(times));
        waits.insert(phase.to_owned(), json!(phase_waits));
        allocation.insert(phase.to_owned(), json!(phase_peak));
        peak_bytes = peak_bytes.max(phase_peak);
        if (phase == "clear" || phase == "edited")
            && images
            && let Some(dir) = &output
        {
            let density = super::volume_tests::smoke_texture(false).data.unwrap();
            fs::write(dir.join("density.r8"), density)?;
            for (label, t) in [("shut", 0.), ("ajar", 0.5), ("open", 1.)] {
                pose(game.app.world_mut(), t);
                game.frame()?;
                let first = pixels(&game, camera)?;
                for _ in 0..3 {
                    game.frame()?;
                }
                let held = pixels(&game, camera)?;
                assert!(
                    first.iter().flatten().all(|v| v.is_finite()),
                    "non-finite furnace image"
                );
                let delta = first
                    .iter()
                    .zip(&held)
                    .flat_map(|(a, b)| (0..3).map(|i| (a[i] - b[i]).abs()))
                    .fold(0.0f32, f32::max);
                assert!(
                    raytraced || delta <= 0.0001,
                    "{phase} {label} changed after the first completed frame: {delta}"
                );
                crate::output::write_linear(
                    &dir.join(format!("{phase}-{label}.exr")),
                    size,
                    &first,
                )?;
                fs::write(
                    dir.join(format!("scene-{label}.json")),
                    serde_json::to_vec_pretty(&scene.manifest(
                        game.app.world(),
                        eye,
                        size,
                        lights,
                    ))?,
                )?;
            }
        }
    }
    let mut edit_response = serde_json::Map::new();
    if images && !raytraced {
        for change in ["lamp", "density", "door", "figure"] {
            scene.pose(game.app.world_mut(), 0.5);
            game.frame()?;
            let before = pixels(&game, camera)?;
            let world = game.app.world_mut();
            match change {
                "lamp" => {
                    world
                        .get_mut::<Transform>(scene.lamp)
                        .unwrap()
                        .translation
                        .x += 0.75;
                }
                "density" => {
                    world
                        .get_mut::<FogVolume>(scene.fog)
                        .unwrap()
                        .density_factor *= 0.3;
                }
                "door" => {
                    world
                        .get_mut::<Transform>(scene.door)
                        .unwrap()
                        .translation
                        .x -= 0.55;
                }
                _ => {
                    for &(id, _) in &scene.figure {
                        world.get_mut::<Transform>(id).unwrap().translation.x += 0.48;
                    }
                }
            }
            game.frame()?;
            let first = pixels(&game, camera)?;
            for _ in 0..3 {
                game.frame()?;
            }
            let held = pixels(&game, camera)?;
            let mean_delta = |a: &[[f32; 4]], b: &[[f32; 4]]| {
                a.iter()
                    .zip(b)
                    .flat_map(|(a, b)| (0..3).map(|i| (a[i] - b[i]).abs() as f64))
                    .sum::<f64>()
                    / (3 * a.len()) as f64
            };
            let visible = mean_delta(&first, &before);
            let drift = mean_delta(&first, &held);
            assert!(
                visible > 1e-4 && drift < 1e-6,
                "{change} edit change {visible}, drift {drift}"
            );
            edit_response.insert(
                change.to_owned(),
                json!({"first_visible_frame":1, "mean_abs_delta":visible, "held_delta":drift}),
            );
        }
    }
    let mut profile = Vec::new();
    let mut surface_gpu_ms = Vec::new();
    if profiling {
        let clock = crate::gpu_time::LightingGpuTimer::with_pairs(&game.device, &game.queue, 3)
            .ok_or("GPU pass timestamps unavailable")?;
        let render_view = game.render_entity(camera).ok_or("render view missing")?;
        game.app
            .sub_app_mut(RenderApp)
            .world_mut()
            .entity_mut(render_view)
            .insert(FogPassTimestamps(clock.queries.clone()));
        let surface_timer = raytraced
            .then(|| crate::gpu_time::LightingGpuTimer::new(&game.device, &game.queue))
            .flatten();
        if let Some(timer) = &surface_timer {
            game.app
                .sub_app_mut(RenderApp)
                .world_mut()
                .entity_mut(render_view)
                .insert(bevy_solarik::SolarikPassTimestamps(timer.queries.clone()));
        }
        let pairs = match mode {
            FogScattering::Raymarched => 1,
            FogScattering::Single => 2,
            FogScattering::SecondOrder => 3,
        };
        for i in 0..17 {
            scene.pose(game.app.world_mut(), i as f32 / 16.0);
            game.frame()?;
            let samples = clock.durations(&game.device, &game.queue, pairs)?;
            assert!(
                samples.iter().all(Option::is_some),
                "missing fog pass timestamps"
            );
            profile.push(samples);
            if let Some(timer) = &surface_timer {
                surface_gpu_ms.push(timer.milliseconds(&game.device, &game.queue)?);
            }
        }
    }
    if raytraced {
        let render_view = game
            .render_entity(camera)
            .ok_or("missing realtime camera")?;
        let count = completed_frames(game.app.sub_app(RenderApp).world(), render_view).unwrap_or(0);
        assert!(
            count >= frames as u32,
            "realtime lighting never completed this sequence: {count}"
        );
    }
    if let Some(dir) = &output {
        fs::write(
            dir.join("frames.json"),
            serde_json::to_vec_pretty(&json!({
                "mode":name, "ray_lighting":raytraced, "size":size.to_array(), "inside":inside, "lights":lights, "frames":frames,
                "whole_frame_ms":phases, "warmup_ms":warmups, "phase_peak_device_bytes":allocation, "peak_device_bytes":peak_bytes,
                "edit_response":edit_response, "adapter":game.adapter, "startup_ms":startup,
                "admission":admission_result, "post_submit_wait_ms":waits, "warmup_post_submit_wait_ms":warmup_waits,
                "frame_gpu_stage_names":trace::FrameTrace::labels(), "frame_gpu_stage_ms":stage_times,
                "pass_names":["eye_march","light_injection","second_scattering"], "profile_gpu_ms":profile, "surface_lighting_gpu_ms":surface_gpu_ms
            }))?,
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "compares single scattering through a finite slab to its analytic integral on a GPU"]
fn finite_slab_inscattering() -> Result<()> {
    let mut game = Renderer::initialize(&[], false)?;
    let world = game.app.world_mut();
    world.insert_resource(DirectionalLightShadowMap { size: 256 });
    let target = world
        .resource_mut::<Assets<Image>>()
        .add(Image::new_target_texture(
            32,
            32,
            TextureFormat::Rgba8UnormSrgb,
            None,
        ));
    let camera = world
        .spawn((
            Camera3d::default(),
            Camera {
                clear_color: ClearColorConfig::Custom(Color::BLACK),
                ..default()
            },
            Hdr,
            ShadowLodOrigin,
            RenderTarget::Image(target.into()),
            CameraMainTextureUsages::default().with(TextureUsages::COPY_SRC),
            Projection::Orthographic(OrthographicProjection {
                scaling_mode: ScalingMode::FixedVertical {
                    viewport_height: 1.0,
                },
                near: 0.001,
                far: 20.0,
                ..OrthographicProjection::default_3d()
            }),
            VolumetricFog {
                ambient_intensity: 0.0,
                jitter: 0.0,
                step_count: 64,
                ..default()
            },
            Msaa::Off,
            EXPOSURE,
            Tonemapping::None,
            DebandDither::Disabled,
            Transform::from_xyz(0., 0., 2.),
        ))
        .id();
    let light = world
        .spawn((
            DirectionalLight {
                illuminance: 10.0,
                shadow_maps_enabled: true,
                ..default()
            },
            VolumetricLight,
            CascadeShadowConfigBuilder {
                num_cascades: 1,
                maximum_distance: 10.0,
                ..default()
            }
            .build(),
            Transform::default(),
        ))
        .id();
    let g: f32 = 0.35;
    let fog = world
        .spawn((
            FogVolume {
                density_factor: 1.0,
                scattering: 0.65,
                absorption: 0.35,
                scattering_asymmetry: g,
                ..default()
            },
            Transform::from_scale(Vec3::new(3., 2., 1.)),
        ))
        .id();
    let mut report = Vec::new();
    for (name, mode) in [
        ("fresh", FogScattering::Raymarched),
        ("grid", FogScattering::Single),
    ] {
        game.app.world_mut().entity_mut(camera).insert(mode);
        for (side, sign) in [("front", 1.0f32), ("back", -1.0)] {
            *game.app.world_mut().get_mut::<Transform>(light).unwrap() =
                Transform::from_xyz(0., 0., sign * 2.).looking_at(Vec3::ZERO, Vec3::Y);
            for (eye, distance_from_front) in [("outside", 0.0), ("inside", 0.5)] {
                game.app
                    .world_mut()
                    .get_mut::<Transform>(camera)
                    .unwrap()
                    .translation
                    .z = if eye == "outside" { 2.0 } else { 0.0 };
                for k in [0.0f32, 0.25, 1.0, 4.0, 8.0, 16.0] {
                    game.app
                        .world_mut()
                        .get_mut::<FogVolume>(fog)
                        .unwrap()
                        .density_factor = k;
                    for _ in 0..4 {
                        game.frame()?;
                    }
                    let image = pixels(&game, camera)?;
                    let observed = image
                        .as_chunks::<32>()
                        .0
                        .iter()
                        .skip(12)
                        .take(8)
                        .flat_map(|row| &row[12..20])
                        .map(|x| x[0])
                        .sum::<f32>()
                        / 64.0;
                    let tau = k * (1.0 - distance_from_front);
                    let column = if sign > 0.0 {
                        (-k * distance_from_front).exp() * (1.0 - (-2.0 * tau).exp()) / 2.0
                    } else {
                        tau * (-tau).exp()
                    };
                    let phase = (1.0 - g * g)
                        / (4.0 * std::f32::consts::PI * (1.0 + g * g + 2.0 * g * sign).powf(1.5));
                    let expected = 10.0 * EXPOSURE.exposure() * phase * 0.65 * column;
                    assert!(
                        (observed - expected).abs() < 0.00015 + 0.04 * expected,
                        "{name} {side} {eye} k={k}: observed {observed}, analytic {expected}"
                    );
                    report.push(json!({"mode":name,"sun":side,"eye":eye,"optical_depth":k,
                        "analytic":expected,"measured":observed}));
                }
            }
        }
    }
    if let Some(file) = std::env::var_os("SOLARIK_FURNACE_SLAB") {
        fs::write(file, serde_json::to_vec_pretty(&report)?)?;
    }
    Ok(())
}
