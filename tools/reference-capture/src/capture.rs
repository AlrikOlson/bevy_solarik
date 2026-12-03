use super::{
    Result,
    scene::{self, SceneObject, Subject},
};
use bevy::{
    camera::{CameraMainTextureUsages, Exposure, RenderTarget},
    core_pipeline::tonemapping::DebandDither,
    prelude::*,
    render::{
        RenderApp, RenderPlugin,
        render_asset::RenderAssets,
        render_resource::{
            CachedPipelineState, PipelineCache, PipelineDescriptor, TextureFormat, TextureUsages,
        },
        renderer::{RenderDevice, RenderQueue, try_initialize_headless_renderer},
        settings::WgpuSettings,
        sync_world::RenderEntity,
        texture::GpuImage,
        view::{Tonemapping, ViewTarget},
    },
    window::ExitCondition,
};
use bevy_solarik::{
    SolarikPlugins, SolarikSamplingSeed,
    pathtracer::{Pathtracer, PathtracingPlugin, reference_film},
    realtime::{SolarikLighting, graphics_debug::completed_frames},
    scene::RaytracingSceneBindings,
};
use serde_json::{Value, json};
use std::{sync::mpsc, time::Instant};

#[derive(Clone, Copy, PartialEq)]
pub enum Mode {
    Reference,
    Realtime,
}
impl Mode {
    pub fn name(self) -> &'static str {
        match self {
            Self::Reference => "reference",
            Self::Realtime => "realtime",
        }
    }
}

pub const EXPOSURE: Exposure = Exposure { ev100: 0.0 };

pub struct Renderer {
    app: App,
    device: RenderDevice,
    queue: RenderQueue,
    pub adapter: Value,
    errors: mpsc::Receiver<String>,
}
pub struct CameraRun {
    camera: Entity,
    mode: Mode,
    mesh_count: usize,
    display: Handle<Image>,
}

pub struct Film {
    pub pixels: Vec<[f32; 4]>,
    pub frame_ms: Vec<f64>,
    pub display_rgba: Vec<u8>,
}

impl Renderer {
    pub fn new(modes: &[Mode]) -> Result<Self> {
        // Neither renderer uses cooperative matrices. Some Vulkan drivers expose
        // the extension name without support for the optional matrix feature.
        let settings = WgpuSettings {
            disabled_features: Some(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX),
            ..WgpuSettings::default()
        };
        let resources =
            futures_lite::future::block_on(try_initialize_headless_renderer(&settings))?;
        let device = resources.0.clone();
        let queue = resources.1.clone();
        let info = &resources.2;
        let missing = SolarikPlugins::required_wgpu_features() - device.features();
        if !missing.is_empty() {
            return Err(format!(
                "{} ({:?}) cannot run Solarik. Missing features: {missing:?}",
                info.name, info.backend
            )
            .into());
        }
        let adapter = json!({
            "name": info.name,
            "backend": format!("{:?}", info.backend),
            "device_type": format!("{:?}", info.device_type),
            "driver": info.driver,
            "driver_info": info.driver_info,
            "vendor": info.vendor,
            "device": info.device
        });
        eprintln!("Rendering on {} ({:?})", info.name, info.backend);
        let mut app = App::new();
        app.add_plugins(
            DefaultPlugins
                .set(WindowPlugin {
                    primary_window: None,
                    exit_condition: ExitCondition::DontExit,
                    ..default()
                })
                .set(RenderPlugin {
                    render_creation: resources.into(),
                    synchronous_pipeline_compilation: true,
                    ..default()
                }),
        )
        .add_plugins(bevy_solarik::scene::RaytracingScenePlugin);
        if modes.contains(&Mode::Realtime) {
            app.add_plugins(bevy_solarik::realtime::SolarikLightingPlugin);
        }
        if modes.contains(&Mode::Reference) {
            app.add_plugins(PathtracingPlugin);
        }
        app.finish();
        app.cleanup();
        let (send, errors) = mpsc::channel();
        device
            .wgpu_device()
            .on_uncaptured_error(std::sync::Arc::new(move |err: wgpu::Error| {
                let _ = send.send(err.to_string());
            }));
        Ok(Self {
            app,
            device,
            queue,
            adapter,
            errors,
        })
    }

    fn frame(&mut self) -> Result<f64> {
        let start = Instant::now();
        self.app.update();
        self.device.poll(wgpu::PollType::wait_indefinitely())?;
        if let Ok(error) = self.errors.try_recv() {
            return Err(format!(
                "{} ({}) failed GPU validation: {error}",
                self.adapter["name"], self.adapter["backend"]
            )
            .into());
        }
        Ok(start.elapsed().as_secs_f64() * 1000.0)
    }

    pub fn start(
        &mut self,
        subject: Subject,
        mode: Mode,
        size: UVec2,
        warm_seed: u32,
    ) -> Result<CameraRun> {
        let world = self.app.world_mut();
        let mesh_count = scene::setup(world, subject)?;
        // An ordinary SDR camera target provides a same-frame display comparison.
        // Bevy still allocates the separate HDR main target required by both renderers.
        let mut target =
            Image::new_target_texture(size.x, size.y, TextureFormat::Rgba8UnormSrgb, None);
        target.texture_descriptor.usage |= TextureUsages::COPY_SRC;
        let target = world.resource_mut::<Assets<Image>>().add(target);
        let (eye, target_point, fov) = subject.camera();
        let mut entity = world.spawn((
            Camera3d::default(),
            Camera {
                clear_color: ClearColorConfig::Custom(Color::BLACK),
                ..default()
            },
            RenderTarget::Image(target.clone().into()),
            Transform::from_translation(eye).looking_at(target_point, Vec3::Y),
            Projection::Perspective(PerspectiveProjection {
                fov: fov.to_radians(),
                ..default()
            }),
            Msaa::Off,
            CameraMainTextureUsages::default()
                .with(TextureUsages::STORAGE_BINDING | TextureUsages::COPY_SRC),
            EXPOSURE,
            Tonemapping::None,
            DebandDither::Disabled,
            SolarikSamplingSeed(warm_seed),
        ));
        if mode == Mode::Reference {
            entity.insert(Pathtracer::default());
        } else {
            entity.insert(SolarikLighting::default());
        }
        let run = CameraRun {
            camera: entity.id(),
            mode,
            mesh_count,
            display: target,
        };
        eprintln!(
            "Warming {} {} ({} ray instances)",
            subject.name(),
            mode.name(),
            mesh_count
        );
        let mut ready_frames = 0;
        for frame in 0..240 {
            let elapsed = self.frame()?;
            let world = self.app.sub_app(RenderApp).world();
            let scene = world.resource::<RaytracingSceneBindings>();
            if frame < 3 || frame == 30 || frame == 120 {
                eprintln!(
                    "Warm-up frame {frame}: {}/{} published, bound={}, completed={:?}, {:.1} ms",
                    scene.debug.tlas_active,
                    mesh_count,
                    scene.bind_group.is_some(),
                    self.sample_count(&run),
                    elapsed
                );
            }
            if scene.bind_group.is_some()
                && scene.debug.tlas_active == mesh_count
                && self.sample_count(&run).unwrap_or(0) > 0
            {
                ready_frames += 1;
                if ready_frames == 2 {
                    return Ok(run);
                }
            } else {
                ready_frames = 0;
            }
        }
        let world = self.app.sub_app(RenderApp).world();
        let bindings = world.resource::<RaytracingSceneBindings>();
        let mut unavailable = Vec::new();
        for p in world.resource::<PipelineCache>().pipelines() {
            if let PipelineDescriptor::ComputePipelineDescriptor(d) = &p.descriptor
                && !matches!(p.state, CachedPipelineState::Ok(_))
            {
                unavailable.push(format!(
                    "{}: {:?}",
                    d.label.as_deref().unwrap_or("compute"),
                    p.state
                ));
            }
        }
        Err(format!("{} startup did not settle: {}/{} ray instances, bound={}, {:?} completed samples, unavailable pipelines: {}",
            mode.name(),bindings.debug.tlas_active,mesh_count,bindings.bind_group.is_some(),self.sample_count(&run),unavailable.join(", ")).into())
    }

    fn render_entity(&self, camera: Entity) -> Option<Entity> {
        self.app
            .world()
            .get::<RenderEntity>(camera)
            .map(RenderEntity::id)
    }

    fn sample_count(&self, run: &CameraRun) -> Option<u32> {
        let view = self.render_entity(run.camera)?;
        let world = self.app.sub_app(RenderApp).world();
        match run.mode {
            Mode::Reference => reference_film(world, view).map(|(_, n)| n),
            Mode::Realtime => completed_frames(world, view),
        }
    }

    pub fn measure(&mut self, run: &CameraRun, seed: u32, samples: u32) -> Result<Film> {
        self.app
            .world_mut()
            .entity_mut(run.camera)
            .insert(SolarikSamplingSeed(seed));
        let mut frame_ms = Vec::new();
        let mut pixels = Vec::<[f32; 4]>::new();
        let mut count = 0;
        for _ in 0..samples + 240 {
            let elapsed = self.frame()?;
            let world = self.app.sub_app(RenderApp).world();
            if world
                .resource::<RaytracingSceneBindings>()
                .debug
                .tlas_active
                != run.mesh_count
            {
                return Err("scene changed during the measurement".into());
            }
            let Some(n) = self.sample_count(run) else {
                continue;
            };
            if n == count {
                continue;
            }
            if n != count + 1 {
                return Err(
                    format!("{} skipped a sample ({} to {})", run.mode.name(), count, n).into(),
                );
            }
            frame_ms.push(elapsed);
            count = n;
            let view = self
                .render_entity(run.camera)
                .ok_or("camera lost its render entity")?;
            match run.mode {
                Mode::Reference if count == samples => {
                    let (texture, _) =
                        reference_film(world, view).ok_or("missing reference film")?;
                    pixels = read_texture(&self.device, &self.queue, texture.texture())?;
                    if pixels.iter().any(|p| p[3] != samples as f32) {
                        return Err("GPU film count disagrees with completed dispatch count".into());
                    }
                }
                Mode::Realtime => {
                    let texture = world
                        .get::<ViewTarget>(view)
                        .ok_or("missing HDR color target")?
                        .main_texture();
                    let frame = read_texture(&self.device, &self.queue, texture)?;
                    if pixels.is_empty() {
                        pixels.resize(frame.len(), [0.0; 4]);
                    }
                    for (mean, sample) in pixels.iter_mut().zip(frame) {
                        for c in 0..3 {
                            mean[c] += (sample[c] / EXPOSURE.exposure() - mean[c]) / (count as f32);
                        }
                        mean[3] = count as f32;
                    }
                }
                _ => {}
            }
            if count == samples {
                let target = world
                    .resource::<RenderAssets<GpuImage>>()
                    .get(&run.display)
                    .ok_or("missing SDR camera target")?;
                let display_rgba = read_rows(&self.device, &self.queue, &target.texture, 4)?;
                return Ok(Film {
                    pixels,
                    frame_ms,
                    display_rgba,
                });
            }
        }
        Err(format!("{} recorded {count}/{samples} samples", run.mode.name()).into())
    }

    pub fn finish(&mut self, run: CameraRun) -> Result<()> {
        let world = self.app.world_mut();
        world.despawn(run.camera);
        let objects: Vec<_> = world
            .query_filtered::<Entity, With<SceneObject>>()
            .iter(world)
            .collect();
        for entity in objects {
            world.despawn(entity);
        }
        self.frame()?;
        Ok(())
    }
}

fn read_texture(
    device: &RenderDevice,
    queue: &RenderQueue,
    texture: &wgpu::Texture,
) -> Result<Vec<[f32; 4]>> {
    let float32 = match texture.format() {
        TextureFormat::Rgba32Float => true,
        TextureFormat::Rgba16Float => false,
        other => return Err(format!("unexpected HDR texture format {other:?}").into()),
    };
    let pixel_size = if float32 { 16 } else { 8 };
    let bytes = read_rows(device, queue, texture, pixel_size)?;
    let mut pixels = Vec::with_capacity(bytes.len() / pixel_size as usize);
    for px in bytes.chunks_exact(pixel_size as usize) {
        let values = std::array::from_fn(|c| {
            if float32 {
                f32::from_le_bytes(px[c * 4..c * 4 + 4].try_into().unwrap())
            } else {
                half::f16::from_bits(u16::from_le_bytes(px[c * 2..c * 2 + 2].try_into().unwrap()))
                    .to_f32()
            }
        });
        if values.iter().any(|v| !v.is_finite()) {
            return Err(format!("non-finite radiance at pixel {}", pixels.len()).into());
        }
        pixels.push(values);
    }
    Ok(pixels)
}

fn read_rows(
    device: &RenderDevice,
    queue: &RenderQueue,
    texture: &wgpu::Texture,
    pixel_size: u32,
) -> Result<Vec<u8>> {
    let extent = texture.size();
    let row = extent.width * pixel_size;
    let stride =
        row.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("reference capture readback"),
        size: u64::from(stride) * u64::from(extent.height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: None,
            },
        },
        extent,
    );
    queue.submit([encoder.finish()]);
    let (tx, rx) = mpsc::channel();
    buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device.poll(wgpu::PollType::wait_indefinitely())?;
    rx.recv()??;
    let bytes = buffer.slice(..).get_mapped_range()?;
    let mut packed = Vec::with_capacity((row * extent.height) as usize);
    for line in bytes.chunks_exact(stride as usize) {
        packed.extend_from_slice(&line[..row as usize]);
    }
    Ok(packed)
}
