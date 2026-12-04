//! Compare the same ordinary Bevy camera with hardware rays enabled and disabled on its device.
use bevy::{
    camera::{CameraMainTextureUsages, Exposure, RenderTarget, ShadowLodOrigin},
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
    SolarikAvailability, SolarikDeviceStatus, SolarikPlugins, pathtracer::PathtracingPlugin,
    realtime::SolarikLighting, scene::RaytracingSceneBindings,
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

fn game(ray_queries: bool, out: Option<&Path>) -> Result<serde_json::Value> {
    let ray = wgpu::Features::EXPERIMENTAL_RAY_QUERY;
    let mut disabled = wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX;
    if !ray_queries {
        disabled |= ray;
    }
    let gpu = futures_lite::future::block_on(try_initialize_headless_renderer(&WgpuSettings {
        disabled_features: Some(disabled),
        ..default()
    }))?;
    let device = gpu.0.clone();
    let name = gpu.2.name.clone();
    let backend = format!("{:?}", gpu.2.backend);
    assert!(
        gpu.3.features().contains(ray),
        "this comparison requires a physical ray-query adapter"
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
        assert_eq!(
            state.realtime,
            SolarikAvailability::MissingFeatures {
                unsupported: wgpu::Features::empty(),
                disabled: ray
            }
        );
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
            Msaa::Off,
            CameraMainTextureUsages::default().with(TextureUsages::STORAGE_BINDING),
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
    for _ in 0..36 {
        app.update();
        device.poll(wgpu::PollType::wait_indefinitely())?;
    }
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
    for _ in 0..24 {
        app.update();
        device.poll(wgpu::PollType::wait_indefinitely())?;
    }
    let after = capture(&mut app, &device, &target)?;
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
    Ok(
        serde_json::json!({"adapter":name,"backend":backend,"path":path,"device":state.realtime.to_string(),
        "feature_supported_by_adapter":true,"ray_query_enabled":ray_queries,"sample_pixel":[probe.x,probe.y],
        "paper_rgb":first,"turquoise_rgb":edited,"size":[WIDTH,HEIGHT]}),
    )
}

#[test]
#[ignore = "requires a physical ray-query GPU, display textures and Bevy's native renderer"]
fn same_scene_and_edit_on_ray_and_raster_devices() -> Result<()> {
    let output = std::env::var_os("SOLARIK_DEVICE_EVIDENCE").map(std::path::PathBuf::from);
    if let Some(dir) = &output {
        std::fs::create_dir_all(dir)?;
    }
    let results = [
        game(false, output.as_deref())?,
        game(true, output.as_deref())?,
    ];
    if let Some(dir) = output {
        std::fs::write(
            dir.join("devices.json"),
            serde_json::to_vec_pretty(&results)?,
        )?;
    }
    Ok(())
}
