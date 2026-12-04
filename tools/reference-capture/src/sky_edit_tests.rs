//! Offscreen environment edits on a diffuse calibration card. Both cameras consume the game scene.
use super::*;
use bevy::{
    asset::RenderAssetUsages,
    image::ImageSampler,
    render::{
        diagnostic::RenderDiagnosticFrames,
        render_resource::{
            Extent3d, TextureDimension, TextureViewDescriptor, TextureViewDimension,
        },
    },
};
use bevy_solarik::{realtime::graphics_debug, scene::SolarikSkyLight};
use std::path::{Path, PathBuf};

const WARM: [u8; 3] = [200, 58, 18];
const COOL: [u8; 3] = [18, 78, 200];
const DIM: [u8; 3] = [12, 12, 12];
const FRAMES: usize = 242;

fn faces(hot: usize, color: [u8; 3]) -> [[u8; 3]; 6] {
    let mut faces = [DIM; 6];
    faces[hot] = color;
    faces
}

fn texels(colors: [[u8; 3]; 6], side: u32) -> Vec<u8> {
    let mut pixels = Vec::with_capacity((6 * side * side * 4) as usize);
    for rgb in colors {
        for _ in 0..side * side {
            pixels.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
        }
    }
    pixels
}

fn cube(colors: [[u8; 3]; 6], side: u32) -> Image {
    let mut image = Image::new(
        Extent3d {
            width: side,
            height: side,
            depth_or_array_layers: 6,
        },
        TextureDimension::D2,
        texels(colors, side),
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::default(),
    );
    image.sampler = ImageSampler::nearest();
    image.texture_view_descriptor = Some(TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        ..default()
    });
    image
}

fn second_camera(renderer: &mut Renderer, first: &CameraRun, size: UVec2, seed: u32) -> CameraRun {
    let mut image = Image::new_target_texture(size.x, size.y, TextureFormat::Rgba8UnormSrgb, None);
    image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
    let world = renderer.app.world_mut();
    let display = world.resource_mut::<Assets<Image>>().add(image);
    let camera = spawn_camera(
        world,
        Subject::Calibration,
        Mode::Realtime,
        display.clone(),
        seed,
        Coverage::Fixed,
    );
    world.entity_mut(camera).insert(renderer.denoising);
    world.entity_mut(camera).get_mut::<Camera>().unwrap().order = if seed == 17 { 1 } else { -1 };
    CameraRun {
        subject: first.subject,
        camera,
        mode: first.mode,
        mesh_count: first.mesh_count,
        warmup_frame_ms: Vec::new(),
        display,
        coverage: Coverage::Fixed,
    }
}

fn write_gpu(renderer: &Renderer, handle: &Handle<Image>, colors: [[u8; 3]; 6]) -> Result<()> {
    let render = renderer.app.sub_app(RenderApp).world();
    let image = render
        .resource::<RenderAssets<GpuImage>>()
        .get(handle)
        .ok_or("sky is not resident")?;
    let side = image.texture.width();
    renderer.queue.write_texture(
        image.texture.as_image_copy(),
        &texels(colors, side),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * side),
            rows_per_image: Some(side),
        },
        image.texture.size(),
    );
    Ok(())
}

fn crop_mean(pixels: &[[f32; 4]], size: UVec2) -> [f32; 3] {
    let mut sum = Vec3::ZERO;
    // A fixed central patch is well inside the card for every camera size.
    let radius = (size.y / 12).max(1);
    for y in size.y / 2 - radius..size.y / 2 + radius {
        for x in size.x / 2 - radius..size.x / 2 + radius {
            let p = pixels[(y * size.x + x) as usize];
            sum += Vec3::new(p[0], p[1], p[2]);
        }
    }
    (sum / (4 * radius * radius) as f32).to_array()
}

#[derive(serde::Serialize)]
struct ViewSample {
    mass: Vec<f32>,
    total: f32,
    revision: u32,
    mean: [f32; 3],
    history_samples: f32,
    buffer: String,
    history: String,
}

#[derive(serde::Serialize)]
struct Observation {
    frame: usize,
    event: &'static str,
    faces: [[u8; 3]; 6],
    views: Vec<ViewSample>,
}

impl Observation {
    fn verify(&self) {
        // Projected cosine integral over the front face of the unit cube.
        let front = 4.0 * (1.0 / 2.0_f32.sqrt()).atan() / (std::f32::consts::PI * 2.0_f32.sqrt());
        let side = (1.0 - front) / 4.0;
        let rgb = self
            .faces
            .map(|c| Vec3::from_array(c.map(|x| f32::from(x) / 255.0)));
        let radiance = 0.5 * (front * rgb[5] + side * (rgb[0] + rgb[1] + rgb[2] + rgb[3]));
        let face_light = rgb.map(|c| c.dot(Vec3::new(0.2126, 0.7152, 0.0722)));
        let total: f32 = face_light.iter().sum();
        assert_eq!(self.views.len(), if self.frame >= 121 { 2 } else { 1 });
        for view in &self.views {
            for (mass, light) in view.mass.iter().zip(face_light) {
                let expected = if total > 0.0 { light / total } else { 0.0 };
                assert!(
                    (mass - expected).abs() < 0.001,
                    "frame {}: {mass} vs {expected}",
                    self.frame
                );
            }
            for (actual, expected) in view.mean.into_iter().zip(radiance.to_array()) {
                let tolerance = 0.01 + 0.05 * expected;
                assert!(
                    (actual - expected).abs() <= tolerance,
                    "frame {}: {actual} vs {expected}",
                    self.frame
                );
            }
            if self.event != "hold" {
                assert_eq!(
                    view.history_samples, 1.0,
                    "old lighting survived edit at {}",
                    self.frame
                );
            } else if [48, 73, 96, 146, 170, 194, 210, 241].contains(&self.frame) {
                assert!(
                    view.history_samples > 8.0,
                    "stable history repeatedly lost at {}",
                    self.frame
                );
            }
        }
        if let [a, b] = self.views.as_slice() {
            assert_eq!(a.buffer, b.buffer, "one distribution per scene");
            assert_ne!(a.history, b.history, "one reconstruction per camera");
        }
    }
}

fn sample(
    renderer: &Renderer,
    run: &CameraRun,
    size: UVec2,
    directory: Option<&Path>,
    label: &str,
) -> Result<ViewSample> {
    let view = renderer
        .render_entity(run.camera)
        .ok_or("camera lacks render entity")?;
    let world = renderer.app.sub_app(RenderApp).world();
    let (buffer, counter) =
        graphics_debug::sky_distribution(world).ok_or("scene lacks sky distribution")?;
    let revision = u32::from_le_bytes(renderer.buffer_bytes(counter, 4, 4)?.try_into().unwrap());
    let rows = renderer.buffer_bytes(buffer, 6 * 128 * 128 * 4, 6 * 128 * 4)?;
    let ends: Vec<_> = rows
        .as_chunks::<{ 128 * 4 }>()
        .0
        .iter()
        .map(|face| f32::from_le_bytes(face[127 * 4..].try_into().unwrap()))
        .collect();
    let total = ends[5];
    let mut previous = 0.0;
    let mass: Vec<_> = ends
        .iter()
        .map(|&end| {
            let value = if total > 0.0 {
                (end - previous) / total
            } else {
                0.0
            };
            previous = end;
            value
        })
        .collect();
    let hdr = renderer.linear_frame(run, 1)?;
    let mean = crop_mean(&hdr, size);
    let history =
        graphics_debug::denoised_signal(world, view).ok_or("camera lacks denoiser history")?;
    let signals = read_texture(&renderer.device, &renderer.queue, history.texture())?;
    let center_history = signals[(size.y / 2 * size.x + size.x / 2) as usize][3];
    if let Some(path) = directory {
        crate::output::save(
            path,
            label,
            size,
            &Film {
                pixels: hdr,
                frame_ms: vec![],
                lighting_gpu_ms: None,
                last_realtime: None,
                display_rgba: renderer.display_frame(run)?,
            },
        )?;
    }
    Ok(ViewSample {
        mass,
        total,
        revision,
        mean,
        history_samples: center_history,
        buffer: format!("{:?}", buffer.id()),
        history: format!("{:?}", history.id()),
    })
}

fn verify_resident_upload(renderer: &mut Renderer, run: &CameraRun, size: UVec2) -> Result<()> {
    let mut source = cube([WARM; 6], 8);
    source.sampler = ImageSampler::Default;
    let world = renderer.app.world_mut();
    let handle = world.resource_mut::<Assets<Image>>().add(source);
    world.insert_resource(SolarikSkyLight {
        image: Some(handle.clone()),
        intensity: 1.0,
    });
    for _ in 0..18 {
        renderer.frame()?;
    }
    let ids = |renderer: &Renderer| {
        let images = renderer
            .app
            .sub_app(RenderApp)
            .world()
            .resource::<RenderAssets<GpuImage>>();
        let image = images.get(&handle).unwrap();
        (
            image.texture.id(),
            image.texture_view.id(),
            image.sampler.id(),
        )
    };
    let original = ids(renderer);
    let read = |renderer: &Renderer| sample(renderer, run, size, None, "");
    assert!(read(renderer)?.history_samples > 8.0);
    for (color, changed) in [(WARM, false), (COOL, true)] {
        renderer
            .app
            .world_mut()
            .resource_mut::<Assets<Image>>()
            .get_mut(&handle)
            .unwrap()
            .data = Some(texels([color; 6], 8));
        renderer.frame()?;
        assert_eq!(
            ids(renderer),
            original,
            "upload replaced a resident binding"
        );
        let current = read(renderer)?;
        if changed {
            assert_eq!(current.history_samples, 1.0);
            for (actual, channel) in current.mean.into_iter().zip(color) {
                let expected = 0.5 * f32::from(channel) / 255.0;
                assert!((actual - expected).abs() < 0.01 + 0.05 * expected);
            }
        } else {
            assert!(
                current.history_samples > 8.0,
                "identical resident upload reset history"
            );
        }
    }
    Ok(())
}

fn capture_paths() -> Result<(Option<PathBuf>, UVec2, u32)> {
    let size = std::env::var("SOLARIK_SKY_SIZE").unwrap_or_else(|_| "320x180".into());
    let (w, h) = size.split_once('x').ok_or("expected WIDTHxHEIGHT")?;
    let seed = std::env::var("SOLARIK_SKY_SEED")
        .unwrap_or_else(|_| "17".into())
        .parse()?;
    let directory = std::env::var_os("SOLARIK_SKY_CAPTURE").map(PathBuf::from);
    if let Some(path) = &directory {
        std::fs::create_dir_all(path)?;
    }
    Ok((directory, UVec2::new(w.parse()?, h.parse()?), seed))
}

#[test]
#[ignore = "runs two game cameras and reads completed GPU results on a ray-query adapter"]
fn two_cameras_observe_live_environment_edits() -> Result<()> {
    let (directory, size, seed) = capture_paths()?;
    let side: u32 = std::env::var("SOLARIK_SKY_FACE_SIZE")
        .unwrap_or_else(|_| "8".into())
        .parse()?;
    let diagnostics = std::env::var_os("SOLARIK_SKY_STAGES").is_some();
    let mut renderer = Renderer::initialize(&[Mode::Realtime], diagnostics)?;
    let first = renderer.start(
        Subject::Calibration,
        Mode::Realtime,
        size,
        seed,
        Coverage::Fixed,
    )?;
    let warm = faces(5, WARM);
    let cool = faces(2, COOL);
    let direct = faces(5, COOL);
    let world = renderer.app.world_mut();
    let card = world
        .query_filtered::<&MeshMaterial3d<StandardMaterial>, With<SceneObject>>()
        .single(world)?
        .0
        .clone();
    *world
        .resource_mut::<Assets<StandardMaterial>>()
        .get_mut(&card)
        .unwrap() = StandardMaterial {
        base_color: Color::linear_rgb(0.5, 0.5, 0.5),
        perceptual_roughness: 1.0,
        reflectance: 0.0,
        ..default()
    };
    let sky = world.resource_mut::<Assets<Image>>().add(cube(warm, side));
    for _ in 0..8 {
        renderer.frame()?;
    }
    let timer = diagnostics
        .then(|| crate::gpu_time::LightingGpuTimer::new(&renderer.device, &renderer.queue))
        .flatten();
    if let Some(timer) = &timer {
        renderer
            .app
            .sub_app_mut(RenderApp)
            .insert_resource(graphics_debug::SkyPassTimer::new(timer.queries.clone()));
    }
    let mut second = None;
    let mut frames = Vec::new();
    let mut samples = Vec::new();
    let mut stages = Vec::new();
    let mut active_faces = [[0; 3]; 6];
    let mut sky_enabled = false;
    for frame in 0..FRAMES + 4 {
        let start = Instant::now();
        let event = match frame {
            24 | 121 => {
                if frame == 121 {
                    renderer
                        .app
                        .world_mut()
                        .resource_mut::<Assets<Image>>()
                        .get_mut(&sky)
                        .unwrap()
                        .data = Some(texels(warm, side));
                    second = Some(second_camera(&mut renderer, &first, size, seed));
                }
                renderer.app.world_mut().insert_resource(SolarikSkyLight {
                    image: Some(sky.clone()),
                    intensity: 1.0,
                });
                active_faces = warm;
                sky_enabled = true;
                "enable"
            }
            49 | 147 => {
                renderer
                    .app
                    .world_mut()
                    .resource_mut::<Assets<Image>>()
                    .get_mut(&sky)
                    .unwrap()
                    .data = Some(texels(cool, side));
                active_faces = cool;
                "asset edit"
            }
            74 | 171 => {
                write_gpu(&renderer, &sky, direct)?;
                active_faces = direct;
                "queue write"
            }
            97 | 195 => {
                renderer
                    .app
                    .world_mut()
                    .resource_mut::<SolarikSkyLight>()
                    .intensity = 0.0;
                sky_enabled = false;
                "zero"
            }
            211 => {
                renderer
                    .app
                    .world_mut()
                    .resource_mut::<SolarikSkyLight>()
                    .intensity = 1.0;
                sky_enabled = true;
                "restore"
            }
            227 => {
                renderer
                    .app
                    .world_mut()
                    .resource_mut::<SolarikSkyLight>()
                    .image = None;
                sky_enabled = false;
                "remove"
            }
            _ => "hold",
        };
        renderer.frame()?;
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        let world = renderer.app.world();
        let source = world.resource::<bevy::diagnostic::FrameCount>().0;
        if let Some(batches) = world.get_resource::<RenderDiagnosticFrames>() {
            for batch in &batches.0 {
                for d in &batch.diagnostics {
                    let name = d.path.as_str();
                    if name.contains("solarik_lighting/") && name.ends_with("elapsed_gpu")
                        || name.contains("sky_distribution")
                    {
                        stages.push(json!([batch.source_render_frame, name, d.value]));
                    }
                }
            }
        }
        if frame >= FRAMES {
            continue;
        }
        let render = renderer.app.sub_app(RenderApp).world();
        let gpu_frame = render.resource::<bevy::diagnostic::FrameCount>().0;
        let sky_ms = if let Some(timer) = &timer
            && render
                .resource::<graphics_debug::SkyPassTimer>()
                .recorded(gpu_frame)
        {
            timer.milliseconds(&renderer.device, &renderer.queue)?
        } else {
            None
        };
        let bytes =
            solarik_reference::device_allocation(renderer.device.wgpu_device()).map(|x| x.0);
        frames.push(json!({"frame":frame,"render_frame":source,"event":event,"views":1+usize::from(second.is_some()),"ms":elapsed,"bytes":bytes,"sky_gpu_ms":sky_ms}));
        let edits: [usize; 10] = [24, 49, 74, 97, 121, 147, 171, 195, 211, 227];
        if size.x <= 320
            && (frame == 10
                || frame == FRAMES - 1
                || edits.iter().any(|edit| frame.abs_diff(*edit) <= 1))
        {
            let mut views = Vec::new();
            for (i, run) in std::iter::once(&first).chain(second.iter()).enumerate() {
                // A just-added camera may first dispatch on the following frame.
                if renderer.sample_count(run).unwrap_or(0) == 0 {
                    continue;
                }
                views.push(sample(
                    &renderer,
                    run,
                    size,
                    directory.as_deref(),
                    &format!("frame-{frame:03}-view-{i}"),
                )?);
            }
            samples.push(Observation {
                frame,
                event,
                faces: if sky_enabled {
                    active_faces
                } else {
                    [[0; 3]; 6]
                },
                views,
            });
        }
    }
    if let Some(path) = &directory {
        let report = json!({"adapter":renderer.adapter,"size":size.to_array(),"seed":seed,"face_size":side,"warmup":first.warmup_frame_ms,
            "frames":frames,"samples":samples,"stages":stages,"features":format!("{:?}",renderer.device.features())});
        std::fs::write(
            path.join("trajectory.json"),
            serde_json::to_vec_pretty(&report)?,
        )?;
    }
    let mut version = 0;
    for sample in &samples {
        sample.verify();
        if matches!(
            sample.event,
            "enable" | "asset edit" | "queue write" | "restore"
        ) {
            version += 1;
        }
        for view in &sample.views {
            assert_eq!(
                view.revision, version,
                "unexpected rebuild at {}",
                sample.frame
            );
        }
    }
    if !samples.is_empty() && side == 8 {
        verify_resident_upload(&mut renderer, &first, size)?;
    }
    Ok(())
}
