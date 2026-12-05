//! Record a showcase video from a JSON scene description: load openly licensed
//! glTF assets or one complete benchmark scene, light and animate them with
//! Solarik's realtime renderer offscreen, and write an MP4, a still frame and
//! a caption file.
//!
//! ```sh
//! cargo run --release --locked -p solarik-reference --features showcase --example showcase -- \
//!     tools/reference-capture/showcase/marble-bust.json target/showcase/assets target/showcase
//! ```
//!
//! `tools/reference-capture/showcase/record.py` downloads the assets and runs this command.
mod description;
mod stage;
mod tone;

use bevy::{
    camera::CameraMainTextureUsages,
    prelude::*,
    render::{
        RenderApp, RenderPlugin,
        render_asset::RenderAssets,
        render_resource::{TextureFormat, TextureUsages},
        renderer::try_initialize_headless_renderer,
        settings::WgpuSettings,
        sync_world::RenderEntity,
        texture::GpuImage,
    },
    time::TimeUpdateStrategy,
    window::ExitCondition,
};
use bevy_solarik::{
    SolarikCameraStatus, SolarikViewState,
    realtime::{SolarikLightingPlugin, graphics_debug::completed_frames},
    scene::{RaytracingMesh3d, RaytracingSceneBindings, RaytracingScenePlugin},
};
use description::{Description, ToneCurve};
use serde_json::json;
use solarik_reference::media::{encode_video, frame_file, read_rows, write_rgba_png};
use stage::Stage;
use std::{
    borrow::Cow,
    error::Error,
    fmt::Write as _,
    fs,
    path::PathBuf,
    sync::mpsc,
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

struct Options {
    description: PathBuf,
    assets: PathBuf,
    output: PathBuf,
    width: u32,
    /// Record only this many frames, for a quick preview.
    frames: Option<u32>,
    /// Render one still image at this time in seconds instead of a video.
    at: Option<f32>,
    /// Offset of the camera's random sample sequence. Two stills that differ
    /// only in this value differ only by sampling noise.
    seed: Option<u32>,
}

fn options() -> Result<Options> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: showcase <description.json> <asset directory> <output directory> [--width W] [--frames N] [--at SECONDS] [--seed N]";
    let description = PathBuf::from(args.next().ok_or(usage)?);
    let assets = PathBuf::from(args.next().ok_or(usage)?).canonicalize()?;
    let output = PathBuf::from(args.next().ok_or(usage)?);
    let mut width = 1920;
    let mut frames = None;
    let mut at = None;
    let mut seed = None;
    while let Some(flag) = args.next() {
        let value = args.next().ok_or(usage)?;
        match flag.as_str() {
            "--width" => width = value.parse()?,
            "--frames" => frames = Some(value.parse()?),
            "--at" => at = Some(value.parse()?),
            "--seed" => seed = Some(value.parse()?),
            _ => return Err(usage.into()),
        }
    }
    if !(256..=3840).contains(&width) || width % 16 != 0 {
        return Err("width must be a multiple of 16 from 256 to 3840".into());
    }
    Ok(Options {
        description,
        assets,
        output,
        width,
        frames,
        at,
        seed,
    })
}

/// The value below which `fraction` of the sorted `values` lie.
fn quantile(sorted: &[f64], fraction: f64) -> f64 {
    let index = ((fraction * sorted.len() as f64).ceil() as usize).clamp(1, sorted.len()) - 1;
    sorted[index]
}

fn vtt_time(seconds: f32) -> String {
    let millis = (seconds * 1000.0).round() as u64;
    format!(
        "{:02}:{:02}:{:02}.{:03}",
        millis / 3_600_000,
        millis / 60_000 % 60,
        millis / 1000 % 60,
        millis % 1000
    )
}

/// The video target's texture format and its bytes per pixel. An AgX frame
/// arrives as display values. A frame with a curve that the recorder applies
/// arrives as scene-linear half floats, and [`display_pixels`] applies the
/// curve.
fn target_format(curve: ToneCurve) -> (TextureFormat, u32) {
    match curve.recorder_curve() {
        None => (TextureFormat::Rgba8UnormSrgb, 4),
        Some(_) => (TextureFormat::Rgba16Float, 8),
    }
}

/// 8-bit RGBA display values of the rows read from the video target.
fn display_pixels(curve: ToneCurve, rows: &[u8], width: u32) -> Cow<'_, [u8]> {
    match curve.recorder_curve() {
        None => Cow::Borrowed(rows),
        Some(curve) => Cow::Owned(tone::rgba8(curve, rows, width)),
    }
}

/// A WebVTT caption shown for the whole video.
fn caption(description: &Description, adapter: &str, size: UVec2, p50: f64, p99: f64) -> String {
    let mut text = String::from("WEBVTT\n\n");
    let _ = writeln!(text, "00:00:00.000 --> {}", vtt_time(description.seconds));
    let _ = writeln!(text, "{}", description.title);
    let _ = writeln!(text, "Shows: {}", description.features.join("; "));
    for credit in description.credits() {
        let _ = writeln!(
            text,
            "Asset: {} by {}, {} ({})",
            credit.name, credit.author, credit.licence, credit.source
        );
    }
    let _ = writeln!(
        text,
        "Lighting rays: {}",
        description.camera.lighting_rate.statement()
    );
    let _ = writeln!(
        text,
        "Tone curve: {}",
        description.camera.tone_curve.statement()
    );
    let _ = writeln!(
        text,
        "Frame time at {} × {} on {adapter}: median {p50:.2} ms, 99th percentile {p99:.2} ms",
        size.x, size.y
    );
    text
}

fn main() -> Result<()> {
    let options = options()?;
    let description = Description::parse(&fs::read_to_string(&options.description)?)?;
    let stem = options
        .description
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or("description file name")?
        .to_owned();
    let size = UVec2::new(options.width, options.width * 9 / 16);
    let frames = options.frames.unwrap_or(u32::MAX).min(description.frames());

    let settings = WgpuSettings {
        disabled_features: Some(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX),
        ..default()
    };
    let gpu = futures_lite::future::block_on(try_initialize_headless_renderer(&settings))?;
    let (device, queue) = (gpu.0.clone(), gpu.1.clone());
    let adapter = format!("{} ({:?})", gpu.2.name, gpu.2.backend);
    eprintln!("Rendering {stem} on {adapter}");
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(AssetPlugin {
                file_path: options.assets.to_string_lossy().into_owned(),
                ..default()
            })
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
    .add_plugins((RaytracingScenePlugin, SolarikLightingPlugin));
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
        1.0 / f64::from(description.fps),
    )));
    app.finish();
    app.cleanup();

    let curve = description.camera.tone_curve;
    let (format, pixel_size) = target_format(curve);
    let mut image = Image::new_target_texture(size.x, size.y, format, None);
    image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
    let target = app.world_mut().resource_mut::<Assets<Image>>().add(image);
    let stage = Stage::build(&mut app, &description, target.clone())?;
    app.world_mut().entity_mut(stage.camera).insert((
        CameraMainTextureUsages::default().with(TextureUsages::STORAGE_BINDING),
        SolarikCameraStatus::default(),
    ));
    if let Some(seed) = options.seed {
        app.world_mut()
            .entity_mut(stage.camera)
            .insert(bevy_solarik::SolarikSamplingSeed(seed));
    }
    let world = app.world_mut();
    let instances = world.query::<&RaytracingMesh3d>().iter(world).count();
    eprintln!("Scene has {instances} ray-traced mesh instances");

    // Wait until every instance is in the acceleration structure and the
    // realtime renderer has completed a frame, then fill its histories.
    let mut ready = 0;
    for frame in 0.. {
        if frame == 900 {
            let why = lighting_state(&app, stage.camera).err().unwrap_or_default();
            return Err(format!("the ray scene did not become ready in 900 frames. {why}").into());
        }
        app.update();
        device.poll(wgpu::PollType::wait_indefinitely())?;
        let render = app.sub_app(RenderApp).world();
        let scene = render.resource::<RaytracingSceneBindings>();
        let completed = app
            .world()
            .get::<RenderEntity>(stage.camera)
            .and_then(|view| completed_frames(render, view.id()))
            .unwrap_or(0);
        if scene.bind_group.is_some()
            && scene.debug.tlas_active == instances
            && completed > 0
            && lighting_state(&app, stage.camera).is_ok()
        {
            ready += 1;
            if ready == 2 {
                break;
            }
        } else {
            ready = 0;
        }
    }
    let start = options.at.unwrap_or(0.0);
    stage.pose(app.world_mut(), &description, start)?;
    for _ in 0..description.warmup_frames {
        app.update();
        device.poll(wgpu::PollType::wait_indefinitely())?;
    }
    lighting_state(&app, stage.camera)?;

    fs::create_dir_all(&options.output)?;
    if let Some(at) = options.at {
        let render = app.sub_app(RenderApp).world();
        let gpu_image = render
            .resource::<RenderAssets<GpuImage>>()
            .get(&target)
            .ok_or("the video target is not on the GPU")?;
        let rows = read_rows(&device, &queue, &gpu_image.texture, pixel_size)?;
        let path = options.output.join(format!("{stem}-at-{at:.2}s.png"));
        write_rgba_png(&path, size.x, size.y, &display_pixels(curve, &rows, size.x))?;
        println!("{}", path.display());
        return Ok(());
    }
    let frame_dir = options.output.join(format!("{stem}-frames"));
    if frame_dir.exists() {
        fs::remove_dir_all(&frame_dir)?;
    }
    fs::create_dir(&frame_dir)?;
    // PNG compression runs on worker threads while the GPU renders the next frame.
    let (send, receive) = mpsc::sync_channel::<(PathBuf, Vec<u8>)>(8);
    let receive = std::sync::Arc::new(std::sync::Mutex::new(receive));
    let workers = (0..6)
        .map(|_| {
            let receive = receive.clone();
            std::thread::spawn(move || -> std::result::Result<(), String> {
                loop {
                    let job = receive.lock().map_err(|e| e.to_string())?.recv();
                    let Ok((path, rows)) = job else {
                        return Ok(());
                    };
                    let pixels = display_pixels(curve, &rows, size.x);
                    write_rgba_png(&path, size.x, size.y, &pixels).map_err(|e| e.to_string())?;
                }
            })
        })
        .collect::<Vec<_>>();
    let still_frame = ((description.still_seconds * description.fps as f32).round() as u32)
        .min(frames.saturating_sub(1));
    let mut frame_ms = Vec::with_capacity(frames as usize);
    let started = Instant::now();
    for frame in 0..frames {
        let t = frame as f32 / description.fps as f32;
        let begin = Instant::now();
        stage.pose(app.world_mut(), &description, t)?;
        app.update();
        device.poll(wgpu::PollType::wait_indefinitely())?;
        frame_ms.push(begin.elapsed().as_secs_f64() * 1000.0);
        lighting_state(&app, stage.camera).map_err(|why| format!("frame {frame}: {why}"))?;
        let render = app.sub_app(RenderApp).world();
        let gpu_image = render
            .resource::<RenderAssets<GpuImage>>()
            .get(&target)
            .ok_or("the video target is not on the GPU")?;
        let rows = read_rows(&device, &queue, &gpu_image.texture, pixel_size)?;
        if frame == still_frame {
            write_rgba_png(
                &options.output.join(format!("{stem}-still.png")),
                size.x,
                size.y,
                &display_pixels(curve, &rows, size.x),
            )?;
        }
        send.send((frame_dir.join(frame_file(frame)), rows))?;
        if frame % 60 == 0 {
            eprintln!(
                "Frame {frame}/{frames}: {:.2} ms, {:.0} s elapsed",
                frame_ms[frame as usize],
                started.elapsed().as_secs_f64()
            );
        }
    }
    drop(send);
    for worker in workers {
        worker.join().map_err(|_| "a PNG worker panicked")??;
    }

    let mut sorted = frame_ms.clone();
    sorted.sort_by(f64::total_cmp);
    let (p50, p99) = (quantile(&sorted, 0.5), quantile(&sorted, 0.99));
    eprintln!("Frame time: median {p50:.2} ms, 99th percentile {p99:.2} ms");
    let video = options.output.join(&stem);
    encode_video(&frame_dir, description.fps, &video)?;
    fs::remove_dir_all(&frame_dir)?;
    fs::write(
        video.with_extension("vtt"),
        caption(&description, &adapter, size, p50, p99),
    )?;
    let scene = description.benchmark.as_ref().map(|scene| {
        let credit = &description.credits()[0];
        json!({"benchmark": scene.id, "name": credit.name, "author": credit.author, "licence": credit.licence, "source": credit.source})
    });
    let assets = description.assets.iter().map(|a| {
        let files = a
            .files
            .iter()
            .map(|f| json!({"url": f.url, "sha256": f.sha256}))
            .collect::<Vec<_>>();
        json!({"name": a.name, "author": a.author, "licence": a.licence, "source": a.source, "files": files})
    });
    let assets = scene.into_iter().chain(assets).collect::<Vec<_>>();
    fs::write(
        video.with_extension("json"),
        serde_json::to_string_pretty(&json!({
            "title": description.title,
            "features": description.features,
            "assets": assets,
            "adapter": adapter,
            "size": [size.x, size.y],
            "fps": description.fps,
            "frames": frames,
            "lighting_rays": description.camera.lighting_rate.statement(),
            "tone_curve": description.camera.tone_curve.statement(),
            "frame_ms_p50": p50,
            "frame_ms_p99": p99,
            "frame_ms": frame_ms,
            "timing": "Each frame time covers the pose update, the Bevy app update and the wait for GPU completion; readback and encoding are outside it.",
        }))?,
    )?;
    println!(
        "{} | {} × {} | {frames} frames | median {p50:.2} ms | p99 {p99:.2} ms",
        video.with_extension("mp4").display(),
        size.x,
        size.y
    );
    Ok(())
}

/// Ok when the realtime lighting pass ran for the camera's last frame. A frame
/// without it shows Bevy's raster image, which is not a Solarik render.
fn lighting_state(app: &App, camera: Entity) -> core::result::Result<(), String> {
    let state = app
        .world()
        .get::<SolarikCameraStatus>(camera)
        .and_then(SolarikCameraStatus::latest)
        .map(|frame| frame.realtime);
    match state {
        Some(SolarikViewState::Dispatched) => Ok(()),
        Some(state) => Err(format!("the lighting pass did not run: {state}")),
        None => Err("the camera has no lighting status yet".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn quantiles_take_the_value_at_the_rank() {
        let values: Vec<f64> = (1..=100).map(f64::from).collect();
        assert_eq!(quantile(&values, 0.5), 50.0);
        assert_eq!(quantile(&values, 0.99), 99.0);
        assert_eq!(quantile(&values[..1], 0.99), 1.0);
    }

    #[test]
    fn caption_times_use_webvtt_format() {
        assert_eq!(vtt_time(8.0), "00:00:08.000");
        assert_eq!(vtt_time(75.25), "00:01:15.250");
    }

    /// The caption of a small benchmark description whose camera has the
    /// extra JSON `fields`.
    fn caption_with_camera(fields: &str) -> String {
        let scene = format!(
            r#"{{
                "title": "Test", "features": ["reflections"], "seconds": 2, "still_seconds": 1,
                "benchmark": {{"id": "car2"}},
                "camera": {{
                    "eye": [0, 1, 2], "target": [0, 0.5, 0], "fov_deg": 30, "exposure_ev100": 0{fields}
                }}
            }}"#
        );
        let description = Description::parse(&scene).expect("valid description");
        caption(&description, "GPU", UVec2::new(1920, 1080), 1.0, 2.0)
    }

    #[test]
    fn the_caption_states_how_many_pixels_trace_lighting_rays() {
        let text = caption_with_camera("");
        assert!(
            text.contains("Lighting rays: pixels share them in cells 1 to 4 pixels wide"),
            "{text}"
        );
        let text = caption_with_camera(r#", "lighting_rate": "every_pixel""#);
        assert!(
            text.contains("Lighting rays: every pixel traces its own"),
            "{text}"
        );
    }

    #[test]
    fn the_caption_states_the_tone_curve() {
        for (fields, statement) in [
            ("", "AgX"),
            (
                r#", "tone_curve": "filmic""#,
                "filmic (Hejl and Burgess-Dawson), the tone map that Tungsten names filmic",
            ),
            (
                r#", "tone_curve": "gamma""#,
                "gamma 2.2 with values above 1 clipped, the tone map that Tungsten names gamma",
            ),
        ] {
            let text = caption_with_camera(fields);
            assert!(
                text.contains(&format!("Tone curve: {statement}\n")),
                "{text}"
            );
        }
    }

    #[test]
    fn every_showcase_description_parses() {
        let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("showcase");
        let mut count = 0;
        for entry in fs::read_dir(&directory).expect("showcase directory") {
            let path = entry.expect("entry").path();
            if path.extension().is_some_and(|e| e == "json") {
                let text = fs::read_to_string(&path).expect("read");
                Description::parse(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
                count += 1;
            }
        }
        assert!(count >= 4, "found {count} descriptions");
    }
}
