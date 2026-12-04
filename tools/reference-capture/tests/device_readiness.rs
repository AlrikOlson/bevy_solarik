//! Compare the same ordinary Bevy camera with hardware rays enabled and disabled on its device.
use bevy::{
    camera::{Exposure, RenderTarget, ShadowLodOrigin},
    core_pipeline::tonemapping::DebandDither,
    prelude::*,
    render::{
        RenderApp, RenderPlugin,
        render_resource::{TextureFormat, TextureUsages},
        renderer::{RenderDevice, try_initialize_headless_renderer},
        settings::WgpuSettings,
        view::{
            Tonemapping,
            screenshot::{Screenshot, ScreenshotCaptured},
        },
    },
    window::ExitCondition,
};
use bevy_solarik::{
    SolarikAvailability, SolarikCameraFrame, SolarikCameraStatus, SolarikCameraTarget,
    SolarikDeviceStatus, SolarikPlugins, SolarikViewState,
    pathtracer::{Pathtracer, PathtracingPlugin},
    realtime::SolarikLighting,
    scene::RaytracingSceneBindings,
};
use solarik_reference::scene::{self, DeskSheet, Subject};
use std::{error::Error, fs::File, path::Path, sync::mpsc};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const WIDTH: u32 = 480;
const HEIGHT: u32 = 270;

fn capture(app: &mut App, device: &RenderDevice, target: &Handle<Image>) -> Result<Image> {
    let (send, received) = mpsc::channel();
    app.world_mut()
        .spawn(Screenshot::image(target.clone()))
        .observe(move |shot: On<ScreenshotCaptured>| {
            let _ = send.send(shot.image.clone());
        });
    for _ in 0..120 {
        app.update();
        device.poll(wgpu::PollType::wait_indefinitely())?;
        if let Ok(image) = received.try_recv() {
            return Ok(image);
        }
    }
    Err("camera produced no screenshot".into())
}

fn write_image(path: &Path, image: &Image) -> Result<()> {
    let mut encoder = png::Encoder::new(File::create(path)?, WIDTH, HEIGHT);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    encoder
        .write_header()?
        .write_image_data(image.data.as_deref().ok_or("empty camera image")?)?;
    Ok(())
}

fn camera_frame(app: &App, camera: Entity) -> Result<SolarikCameraFrame> {
    app.world()
        .get::<SolarikCameraStatus>(camera)
        .and_then(SolarikCameraStatus::latest)
        .ok_or_else(|| "camera has no completed render frame".into())
}

fn advance(app: &mut App, device: &RenderDevice, count: u32) -> Result<()> {
    for _ in 0..count {
        app.update();
        device.poll(wgpu::PollType::wait_indefinitely())?;
    }
    Ok(())
}

/// Exercise ordinary asset loading, a shader edit with a syntax error, and its repair.
fn edit_reference_shader(
    app: &mut App,
    device: &RenderDevice,
    camera: Entity,
    target: &Handle<Image>,
    out: Option<&Path>,
) -> Result<serde_json::Value> {
    let save = |app: &mut App, name: &str| -> Result<()> {
        if let Some(out) = out {
            write_image(&out.join(name), &capture(app, device, target)?)?;
        }
        Ok(())
    };
    let mut assets = app.world_mut().resource_mut::<Assets<Shader>>();
    let id = assets
        .iter()
        .find_map(|(id, s)| s.path.ends_with("/pathtracer.wesl").then_some(id))
        .ok_or("the progressive camera's shader did not load")?;
    let original = assets.remove(id).ok_or("the loaded shader was missing")?;
    advance(app, device, 4)?;
    let waiting = camera_frame(app, camera)?;
    assert_eq!(waiting.reference, SolarikViewState::WaitingForPipeline);
    save(app, "reference-waiting.png")?;
    let edit = Shader::from_wesl(
        "fn unfinished_colour() -> f32 { return 1.0 + ; }",
        original.path.clone(),
    );
    app.world_mut()
        .resource_mut::<Assets<Shader>>()
        .insert(id, edit)?;
    advance(app, device, 4)?;
    let failed = camera_frame(app, camera)?;
    let SolarikViewState::PipelineFailed { label, reason } = &failed.reference else {
        return Err(format!(
            "expected the edited shader's error on {camera:?}, got {:?}",
            failed.reference
        )
        .into());
    };
    assert_eq!(label, "pathtracer_pipeline");
    save(app, "reference-shader-error.png")?;
    assert!(reason.contains("pathtracer.wesl"), "{reason}");
    app.world_mut()
        .resource_mut::<Assets<Shader>>()
        .insert(id, original)?;
    advance(app, device, 8)?;
    let repaired = camera_frame(app, camera)?;
    assert_eq!(repaired.reference, SolarikViewState::Dispatched);
    save(app, "reference-repaired.png")?;
    Ok(
        serde_json::json!({"removed_shader":waiting.reference.to_string(), "failed_pipeline":label,
        "shader_error":reason, "repaired_shader":repaired.reference.to_string()}),
    )
}

#[derive(Clone, Copy, PartialEq)]
enum DeviceCase {
    Enabled,
    DisabledInGame,
    MissingOnAdapter,
}

fn game(case: DeviceCase, out: Option<&Path>) -> Result<serde_json::Value> {
    let ray_queries = case == DeviceCase::Enabled;
    let ray = wgpu::Features::EXPERIMENTAL_RAY_QUERY;
    let mut disabled = wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX;
    if case == DeviceCase::DisabledInGame {
        disabled |= ray;
    }
    let gpu = futures_lite::future::block_on(try_initialize_headless_renderer(&WgpuSettings {
        disabled_features: Some(disabled),
        ..default()
    }))?;
    let device = gpu.0.clone();
    let name = gpu.2.name.clone();
    let backend = format!("{:?}", gpu.2.backend);
    let adapter_has_rays = gpu.3.features().contains(ray);
    assert_eq!(
        adapter_has_rays,
        case != DeviceCase::MissingOnAdapter,
        "unexpected ray-query support on {name} ({backend})"
    );
    assert_eq!(device.features().contains(ray), ray_queries);
    let mut app = App::new();
    // Both apps run in one process. Bevy’s logger can be installed once.
    let plugins = DefaultPlugins.build();
    let plugins = if ray_queries {
        plugins.disable::<bevy::log::LogPlugin>()
    } else {
        plugins
    };
    app.add_plugins(
        plugins
            .set(WindowPlugin {
                primary_window: None,
                exit_condition: ExitCondition::DontExit,
                ..default()
            })
            .set(RenderPlugin {
                render_creation: gpu.into(),
                synchronous_pipeline_compilation: true,
                ..default()
            }),
    );
    app.add_plugins((SolarikPlugins, PathtracingPlugin));
    app.finish();
    app.cleanup();
    let state = *app.world().resource::<SolarikDeviceStatus>();
    if ray_queries {
        assert_eq!(state.realtime, SolarikAvailability::Available, "{state:?}");
        assert_eq!(state.reference, SolarikAvailability::Available, "{state:?}");
    } else {
        if case == DeviceCase::MissingOnAdapter {
            assert!(
                matches!(state.realtime, SolarikAvailability::MissingFeatures { unsupported, disabled }
                if unsupported.contains(ray) && !disabled.contains(ray)),
                "{state:?}"
            );
        } else {
            assert_eq!(
                state.realtime,
                SolarikAvailability::MissingFeatures {
                    unsupported: wgpu::Features::empty(),
                    disabled: ray
                }
            );
        }
        assert_eq!(state.reference, state.realtime);
        assert!(
            !app.sub_app(RenderApp)
                .world()
                .contains_resource::<RaytracingSceneBindings>()
        );
    }
    let world = app.world_mut();
    world.insert_resource(GlobalAmbientLight::NONE);
    world.insert_resource(ClearColor(Color::BLACK));
    let mut image = Image::new_target_texture(WIDTH, HEIGHT, TextureFormat::Rgba8UnormSrgb, None);
    image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
    let target = world.resource_mut::<Assets<Image>>().add(image);
    let (eye, focus, fov) = Subject::Desk.camera();
    let camera = world
        .spawn((
            Camera3d::default(),
            ShadowLodOrigin,
            SolarikLighting::default(),
            RenderTarget::Image(target.clone().into()),
            Exposure { ev100: 1.0 },
            Tonemapping::Reinhard,
            DebandDither::Disabled,
            Projection::Perspective(PerspectiveProjection {
                fov: fov.to_radians(),
                ..default()
            }),
            Transform::from_translation(eye).looking_at(focus, Vec3::Y),
        ))
        .id();
    assert!(
        world
            .get::<SolarikCameraStatus>(camera)
            .unwrap()
            .latest()
            .is_none()
    );
    advance(&mut app, &device, 4)?;
    let empty = camera_frame(&app, camera)?;
    assert_eq!(empty.camera, camera);
    assert_eq!(empty.output, SolarikCameraTarget::Ready);
    assert_eq!(
        *app.world().get::<Msaa>(camera).unwrap(),
        if ray_queries {
            Msaa::Off
        } else {
            Msaa::default()
        }
    );
    assert_eq!(
        app.world()
            .entity(camera)
            .contains::<bevy::core_pipeline::prepass::DeferredPrepass>(),
        ray_queries
    );
    if ray_queries {
        assert_eq!(empty.realtime, SolarikViewState::WaitingForScene);
    } else {
        assert_eq!(
            empty.realtime,
            SolarikViewState::DeviceUnavailable(state.realtime)
        );
    }
    let world = app.world_mut();
    scene::setup(world, Subject::Desk)?;
    // A regular Bevy light illuminates the sheet on both paths.
    world.spawn((
        PointLight {
            intensity: 18.0,
            range: 4.0,
            radius: 0.08,
            ..default()
        },
        Transform::from_xyz(0.6, 1.15, 0.6),
    ));
    advance(&mut app, &device, 36)?;
    let before = capture(&mut app, &device, &target)?;
    let world = app.world_mut();
    let (sheet, pose) = world
        .query_filtered::<(Entity, &GlobalTransform), With<DeskSheet>>()
        .single(world)?;
    let probe = world
        .get::<Camera>(camera)
        .ok_or("camera disappeared")?
        .world_to_viewport(
            world
                .get::<GlobalTransform>(camera)
                .ok_or("missing camera pose")?,
            pose.translation(),
        )?;
    let paint = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: Color::srgb(0.04, 0.67, 0.76),
            perceptual_roughness: 0.88,
            ..default()
        });
    world.entity_mut(sheet).insert(MeshMaterial3d(paint));
    advance(&mut app, &device, 24)?;
    let after = capture(&mut app, &device, &target)?;
    let lit = camera_frame(&app, camera)?;
    assert!(lit.frame > empty.frame);
    assert_eq!(lit.output, SolarikCameraTarget::Ready);
    assert_eq!(lit.reference, SolarikViewState::NotRequested);
    assert_eq!(
        lit.realtime,
        if ray_queries {
            SolarikViewState::Dispatched
        } else {
            SolarikViewState::DeviceUnavailable(state.realtime)
        }
    );
    let rgb = |im: &Image| -> Result<[i32; 3]> {
        let data = im.data.as_deref().ok_or("empty display")?;
        let x = probe.x.round() as usize;
        let y = probe.y.round() as usize;
        assert!(x > 4 && y > 4 && x + 4 < WIDTH as usize && y + 4 < HEIGHT as usize);
        let mut sum = [0; 3];
        for y in y - 4..=y + 4 {
            for x in x - 4..=x + 4 {
                let i = (y * WIDTH as usize + x) * 4;
                for c in 0..3 {
                    sum[c] += i32::from(data[i + c]);
                }
            }
        }
        Ok(sum.map(|n| n / 81))
    };
    let first = rgb(&before)?;
    let edited = rgb(&after)?;
    let path = if ray_queries { "solarik" } else { "raster" };
    if let Some(out) = out {
        write_image(&out.join(format!("{path}-paper.png")), &before)?;
        write_image(&out.join(format!("{path}-turquoise.png")), &after)?;
    }
    assert!(
        first[0] - edited[0] > 10 && edited[1] > edited[0] + 8,
        "the sheet edit did not appear on {name}: {first:?} to {edited:?} at {probe:?}"
    );
    app.world_mut().get_mut::<Camera>(camera).unwrap().is_active = false;
    advance(&mut app, &device, 2)?;
    let inactive = camera_frame(&app, camera)?;
    assert!(inactive.frame > lit.frame);
    assert_eq!(inactive.output, SolarikCameraTarget::Inactive);
    app.world_mut().get_mut::<Camera>(camera).unwrap().is_active = true;
    app.world_mut()
        .entity_mut(camera)
        .remove::<SolarikLighting>()
        .insert(Pathtracer::default());
    advance(&mut app, &device, 8)?;
    let progressive = camera_frame(&app, camera)?;
    assert_eq!(progressive.output, SolarikCameraTarget::Ready);
    assert_eq!(progressive.realtime, SolarikViewState::NotRequested);
    assert_eq!(
        progressive.reference,
        if ray_queries {
            SolarikViewState::Dispatched
        } else {
            SolarikViewState::DeviceUnavailable(state.reference)
        }
    );
    let shader_edit = ray_queries
        .then(|| edit_reference_shader(&mut app, &device, camera, &target, out))
        .transpose()?;
    Ok(
        serde_json::json!({"adapter":name,"backend":backend,"path":path,"device":state.realtime.to_string(),
        "feature_supported_by_adapter":adapter_has_rays,"ray_query_enabled":ray_queries,"sample_pixel":[probe.x,probe.y],
        "paper_rgb":first,"turquoise_rgb":edited,"size":[WIDTH,HEIGHT],
        "shader_edit":shader_edit,"scene_start":empty.realtime.to_string(),"realtime":lit.realtime.to_string(),
        "inactive_output":format!("{:?}",inactive.output),"reference":progressive.reference.to_string()}),
    )
}

#[test]
#[ignore = "compares native adapter features, game device settings and real camera frames"]
fn same_scene_and_edit_on_ray_and_raster_devices() -> Result<()> {
    let output = std::env::var_os("SOLARIK_DEVICE_EVIDENCE").map(std::path::PathBuf::from);
    if let Some(dir) = &output {
        std::fs::create_dir_all(dir)?;
    }
    let results = if std::env::var_os("SOLARIK_EXPECT_NO_RAY_ADAPTER").is_some() {
        vec![game(DeviceCase::MissingOnAdapter, output.as_deref())?]
    } else {
        vec![
            game(DeviceCase::DisabledInGame, output.as_deref())?,
            game(DeviceCase::Enabled, output.as_deref())?,
        ]
    };
    if let Some(dir) = output {
        std::fs::write(
            dir.join("devices.json"),
            serde_json::to_vec_pretty(&results)?,
        )?;
    }
    Ok(())
}
