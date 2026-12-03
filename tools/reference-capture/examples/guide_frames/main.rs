//! Render one documentation control with the same plugins an application installs.
mod detail;
mod skies;
mod studio;

use bevy::{
    camera::{CameraMainTextureUsages, Exposure, Hdr, RenderTarget},
    core_pipeline::{prepass::DepthPrepass, tonemapping::DebandDither},
    prelude::*,
    render::{
        RenderApp, RenderPlugin,
        render_resource::{TextureFormat, TextureUsages},
        renderer::try_initialize_headless_renderer,
        settings::WgpuSettings,
        sync_world::RenderEntity,
        view::{
            Tonemapping,
            screenshot::{Screenshot, ScreenshotCaptured},
        },
    },
    time::TimeUpdateStrategy,
    window::ExitCondition,
};
use bevy_solarik::{
    SolarikSamplingSeed,
    atmosphere::AtmospherePlugin,
    optics::CameraOpticsPlugin,
    pathtracer::{Pathtracer, PathtracingPlugin, reference_film},
    point_sky::PointSkyPlugin,
    radiance_sky::RadianceSkyPlugin,
    scene::RaytracingScenePlugin,
    stellar_disks::StellarDisksPlugin,
    thin_volume::ThinVolumePlugin,
};
use std::{error::Error, fs::File, path::PathBuf, sync::mpsc, time::Duration};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const WIDTH: u32 = 512;
const HEIGHT: u32 = 288;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let name = args
        .next()
        .ok_or("expected a shot name and output directory")?;
    let output = PathBuf::from(args.next().ok_or("expected an output directory")?);
    let (subject, state) = name.rsplit_once('-').ok_or("expected <subject>-<state>")?;
    let settings = WgpuSettings {
        disabled_features: Some(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX),
        ..default()
    };
    let gpu = futures_lite::future::block_on(try_initialize_headless_renderer(&settings))?;
    let device = gpu.0.clone();
    let adapter = format!("{} ({:?})", gpu.2.name, gpu.2.backend);
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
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
    )
    .add_plugins((RaytracingScenePlugin, PathtracingPlugin));
    match subject {
        "atmosphere" => {
            app.add_plugins(AtmospherePlugin);
        }
        "photometry" => {
            app.add_plugins((RadianceSkyPlugin, PointSkyPlugin));
        }
        "star" => {
            app.add_plugins((RadianceSkyPlugin, AtmospherePlugin, StellarDisksPlugin));
        }
        "volume" => {
            app.add_plugins(ThinVolumePlugin);
        }
        "optics" => {
            app.add_plugins(CameraOpticsPlugin);
        }
        _ => {}
    }
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f32(
        1.0 / 30.0,
    )));
    app.finish();
    app.cleanup();

    let world = app.world_mut();
    let mut image = Image::new_target_texture(WIDTH, HEIGHT, TextureFormat::Rgba8UnormSrgb, None);
    image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
    let target = world.resource_mut::<Assets<Image>>().add(image);
    let camera = world
        .spawn((
            Camera3d::default(),
            Camera {
                clear_color: ClearColorConfig::Custom(Color::BLACK),
                ..default()
            },
            RenderTarget::Image(target.clone().into()),
            Hdr,
            DepthPrepass,
            Msaa::Off,
            CameraMainTextureUsages::default().with(TextureUsages::STORAGE_BINDING),
            Exposure { ev100: 0.0 },
            Tonemapping::Reinhard,
            DebandDither::Disabled,
            SolarikSamplingSeed(17),
            Transform::IDENTITY,
            Projection::Perspective(PerspectiveProjection {
                fov: 35.0_f32.to_radians(),
                ..default()
            }),
        ))
        .id();
    let samples = match subject {
        "ring" if matches!(state, "lit" | "shadow") => {
            world.entity_mut(camera).insert(Pathtracer::default());
            skies::setup(world, camera, subject, state)?;
            48
        }
        "atmosphere" | "ring" | "star" | "photometry" | "volume" => {
            skies::setup(world, camera, subject, state)?;
            0
        }
        _ => {
            world.entity_mut(camera).insert(Pathtracer::default());
            studio::setup(world, camera, subject, state)?
        }
    };
    let mut count = 0;
    let mut ready = false;
    for frame in 0..(samples + 250) {
        app.update();
        device.poll(wgpu::PollType::wait_indefinitely())?;
        if samples > 0
            && let Some(view) = app.world().get::<RenderEntity>(camera)
        {
            count = reference_film(app.sub_app(RenderApp).world(), view.id())
                .map_or(0, |(_, samples)| samples);
        }
        if frame >= 16 && count >= samples {
            ready = true;
            break;
        }
    }
    if !ready {
        return Err(format!("{name} accumulated only {count}/{samples} samples").into());
    }

    let (send, receive) = mpsc::channel();
    app.world_mut().spawn(Screenshot::image(target)).observe(
        move |shot: On<ScreenshotCaptured>| {
            let _ = send.send(shot.image.clone());
        },
    );
    for _ in 0..90 {
        app.update();
        device.poll(wgpu::PollType::wait_indefinitely())?;
        if let Ok(image) = receive.try_recv() {
            if image.texture_descriptor.format != TextureFormat::Rgba8UnormSrgb {
                return Err("unexpected display pixel format".into());
            }
            let pixels = image.data.as_deref().ok_or("empty screenshot")?;
            if !pixels
                .as_chunks::<4>()
                .0
                .iter()
                .any(|px| px[..3] != pixels[..3])
            {
                return Err(format!("{name} produced a flat frame").into());
            }
            std::fs::create_dir_all(&output)?;
            let file = File::create(output.join(format!("{name}.png")))?;
            let mut encoder = png::Encoder::new(file, WIDTH, HEIGHT);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
            encoder.write_header()?.write_image_data(pixels)?;
            println!(
                "{name} | {adapter} | {WIDTH} × {HEIGHT} | {count} reference samples before capture"
            );
            return Ok(());
        }
    }
    Err("timed out waiting for Bevy's display screenshot".into())
}
