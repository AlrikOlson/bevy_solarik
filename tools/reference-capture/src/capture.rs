mod actor_validation;
mod replay;
use super::{
    Result, SamplingBudget,
    coverage::Coverage,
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
    SolarikSamplingSeed,
    pathtracer::{Pathtracer, PathtracingPlugin, reference_film},
    realtime::{SolarikLighting, graphics_debug::completed_frames},
    scene::RaytracingSceneBindings,
};
pub(crate) use replay::{ReplayRequest, export_poses};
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

#[cfg(test)]
#[path = "caustics_tests.rs"]
mod caustics_tests;

#[cfg(test)]
#[path = "shader_compile_tests.rs"]
mod shader_compile_tests;

#[cfg(test)]
#[path = "denoising_tests.rs"]
mod denoising_tests;

#[cfg(test)]
#[path = "sky_edit_tests.rs"]
mod sky_edit_tests;

#[cfg(test)]
#[path = "motion_tests.rs"]
mod motion_tests;

#[cfg(test)]
#[path = "projection_tests.rs"]
mod projection_tests;

#[cfg(test)]
#[path = "viewport_tests.rs"]
mod viewport_tests;

#[cfg(test)]
#[path = "material_stream_tests.rs"]
mod material_stream_tests;

#[cfg(test)]
#[path = "volume_tests.rs"]
mod volume_tests;

#[cfg(test)]
#[path = "fog_transport_tests.rs"]
mod fog_transport_tests;

#[cfg(test)]
#[path = "furnace_playback.rs"]
mod furnace_playback;

#[cfg(test)]
#[path = "mirror_tests.rs"]
mod mirror_tests;

#[cfg(test)]
#[path = "material_approach_tests.rs"]
mod material_approach_tests;

#[cfg(test)]
#[path = "live_scene_tests.rs"]
mod live_scene_tests;

#[cfg(all(test, feature = "meshlet-capture"))]
#[path = "arcade_tests.rs"]
mod arcade_tests;

#[cfg(test)]
/// Pipeline-cache entries appended since the previous completed frame.
fn new_pipelines(game: &Renderer, previous: usize) -> Vec<serde_json::Value> {
    let cache = game
        .app
        .sub_app(RenderApp)
        .world()
        .resource::<PipelineCache>();
    cache
        .pipelines()
        .skip(previous)
        .map(|p| {
            let label = match &p.descriptor {
                PipelineDescriptor::RenderPipelineDescriptor(d) => &d.label,
                PipelineDescriptor::ComputePipelineDescriptor(d) => &d.label,
                PipelineDescriptor::MeshPipelineDescriptor(d) => &d.label,
            };
            let state = match &p.state {
                CachedPipelineState::Ok(_) => "ready",
                CachedPipelineState::Queued => "queued",
                CachedPipelineState::Creating(_) => "creating",
                CachedPipelineState::Err(_) => "error",
            };
            json!({"label":label.as_deref(), "state":state})
        })
        .collect()
}

#[cfg(test)]
fn second_camera(renderer: &mut Renderer, first: &CameraRun, size: UVec2, seed: u32) -> CameraRun {
    let mut image = Image::new_target_texture(size.x, size.y, TextureFormat::Rgba8UnormSrgb, None);
    image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
    let world = renderer.app.world_mut();
    let display = world.resource_mut::<Assets<Image>>().add(image);
    let camera = spawn_camera(
        world,
        first.subject,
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

pub const EXPOSURE: Exposure = Exposure { ev100: 0.0 };

pub struct Renderer {
    app: App,
    device: RenderDevice,
    queue: RenderQueue,
    pub adapter: Value,
    pub denoising: bevy_solarik::realtime::SolarikDenoising,
    errors: mpsc::Receiver<String>,
    timer: Option<crate::gpu_time::LightingGpuTimer>,
}
pub struct CameraRun {
    subject: Subject,
    camera: Entity,
    mode: Mode,
    mesh_count: usize,
    pub(crate) warmup_frame_ms: Vec<f64>,
    display: Handle<Image>,
    coverage: Coverage,
}

pub struct Film {
    pub pixels: Vec<[f32; 4]>,
    pub frame_ms: Vec<f64>,
    pub lighting_gpu_ms: Option<Vec<f64>>,
    pub display_rgba: Vec<u8>,
    pub last_realtime: Option<Vec<[f32; 4]>>,
}

fn spawn_camera(
    world: &mut World,
    subject: Subject,
    mode: Mode,
    target: Handle<Image>,
    warm_seed: u32,
    coverage: Coverage,
) -> Entity {
    let (eye, target_point, fov) = subject.camera();
    let mut entity = world.spawn((
        Camera3d::default(),
        Camera {
            clear_color: ClearColorConfig::Custom(Color::BLACK),
            ..default()
        },
        RenderTarget::Image(target.into()),
        Transform::from_translation(eye).looking_at(target_point, Vec3::Y),
        Projection::Perspective(PerspectiveProjection {
            near: if matches!(
                subject,
                Subject::Kitchen | Subject::KitchenPanes | Subject::KitchenCounter
            ) {
                0.001
            } else {
                PerspectiveProjection::default().near
            },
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
        coverage.install(&mut entity);
    }
    entity.id()
}

impl Renderer {
    pub fn new(modes: &[Mode]) -> Result<Self> {
        Self::initialize(modes, false)
    }

    fn initialize(modes: &[Mode], diagnostics: bool) -> Result<Self> {
        Self::with_geometry(modes, diagnostics, false)
    }

    fn with_geometry(modes: &[Mode], diagnostics: bool, meshlets: bool) -> Result<Self> {
        Self::with_pipeline_compilation(modes, diagnostics, meshlets, true)
    }

    fn with_pipeline_compilation(
        modes: &[Mode],
        diagnostics: bool,
        meshlets: bool,
        synchronous: bool,
    ) -> Result<Self> {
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
        let availability = bevy_solarik::SolarikDeviceStatus::from_device(&resources.3, &device);
        for mode in modes {
            let path = match mode {
                Mode::Reference => availability.reference,
                Mode::Realtime => availability.realtime,
            };
            if !path.is_available() {
                return Err(format!(
                    "{} ({:?}), {}: {path}",
                    info.name,
                    info.backend,
                    mode.name()
                )
                .into());
            }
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
                    synchronous_pipeline_compilation: synchronous,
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
        if meshlets {
            #[cfg(feature = "meshlet-capture")]
            {
                use bevy::pbr::experimental::meshlet::MeshletPlugin;
                let missing = MeshletPlugin::required_wgpu_features().difference(device.features());
                if !missing.is_empty() {
                    return Err(format!("meshlet capture needs {missing:?}").into());
                }
                let slots = 65_536;
                MeshletPlugin::validate_queue_capacity(slots, &device.limits())?;
                app.add_plugins(MeshletPlugin {
                    cluster_buffer_slots: slots,
                });
            }
            #[cfg(not(feature = "meshlet-capture"))]
            return Err("build the capture tool with meshlet-capture".into());
        }
        if diagnostics {
            app.add_plugins(bevy::render::diagnostic::RenderDiagnosticsPlugin);
        }
        let timer = crate::gpu_time::LightingGpuTimer::new(&device, &queue);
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
            denoising: Default::default(),
            errors,
            timer,
        })
    }

    fn frame(&mut self) -> Result<f64> {
        Ok(self.frame_with_wait()?.0)
    }

    /// Elapsed frame time and the part spent waiting after command submission, in milliseconds.
    fn frame_with_wait(&mut self) -> Result<(f64, f64)> {
        let start = Instant::now();
        self.app.update();
        let submitted = Instant::now();
        self.device.poll(wgpu::PollType::wait_indefinitely())?;
        let complete = Instant::now();
        if let Ok(error) = self.errors.try_recv() {
            return Err(format!(
                "{} ({}) failed GPU validation: {error}",
                self.adapter["name"], self.adapter["backend"]
            )
            .into());
        }
        Ok((
            (complete - start).as_secs_f64() * 1000.0,
            (complete - submitted).as_secs_f64() * 1000.0,
        ))
    }

    fn buffer_bytes(&self, buffer: &wgpu::Buffer, offset: u64, size: u64) -> Result<Vec<u8>> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("renderer buffer readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, offset, &staging, 0, size);
        self.queue.submit([encoder.finish()]);
        let (tx, rx) = mpsc::channel();
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
        self.device.poll(wgpu::PollType::wait_indefinitely())?;
        rx.recv()??;
        Ok(staging.slice(..).get_mapped_range()?.to_vec())
    }
    fn primary_ready(&self, run: &CameraRun) -> bool {
        use bevy_solarik::realtime::{
            SolarikDenoising,
            graphics_debug::{denoised_signal, primary_glass_ready},
        };
        run.mode == Mode::Reference
            || self.render_entity(run.camera).is_some_and(|view| {
                let world = self.app.sub_app(RenderApp).world();
                primary_glass_ready(world, view)
                    && (self.denoising == SolarikDenoising::Raw
                        || denoised_signal(world, view).is_some())
            })
    }

    pub fn start(
        &mut self,
        subject: Subject,
        mode: Mode,
        size: UVec2,
        warm_seed: u32,
        coverage: Coverage,
    ) -> Result<CameraRun> {
        let world = self.app.world_mut();
        let mesh_count = scene::setup(world, subject)?;
        // An ordinary SDR camera target provides a same-frame display comparison.
        // Bevy still allocates the separate HDR main target required by both renderers.
        let mut target =
            Image::new_target_texture(size.x, size.y, TextureFormat::Rgba8UnormSrgb, None);
        target.texture_descriptor.usage |= TextureUsages::COPY_SRC;
        let target = world.resource_mut::<Assets<Image>>().add(target);
        let camera = spawn_camera(world, subject, mode, target.clone(), warm_seed, coverage);
        if mode == Mode::Realtime {
            world.entity_mut(camera).insert(self.denoising);
        }
        let mut run = CameraRun {
            subject,
            camera,
            mode,
            mesh_count,
            warmup_frame_ms: Vec::new(),
            display: target,
            coverage,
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
            run.warmup_frame_ms.push(elapsed);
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
            let optical_ready = subject != Subject::Kitchen
                || mode != Mode::Realtime
                || self.denoising == bevy_solarik::realtime::SolarikDenoising::Raw
                || self
                    .render_entity(camera)
                    .and_then(|view| {
                        bevy_solarik::realtime::graphics_debug::optical_shading(world, view)
                    })
                    .is_some_and(|(_, separate)| separate);
            if scene.bind_group.is_some()
                && optical_ready
                && (subject != Subject::ActorBaked || scene::actor::baked_ready(self.app.world()))
                && self.primary_ready(&run)
                && scene.debug.tlas_active == mesh_count
                && self.sample_count(&run).unwrap_or(0) > 0
            {
                ready_frames += 1;
                if ready_frames == 2 {
                    if let (Some(timer), Some(view)) = (&self.timer, self.render_entity(run.camera))
                    {
                        self.app
                            .sub_app_mut(RenderApp)
                            .world_mut()
                            .entity_mut(view)
                            .insert(bevy_solarik::SolarikPassTimestamps(timer.queries.clone()));
                    }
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

    fn linear_frame(&self, run: &CameraRun, count: u32) -> Result<Vec<[f32; 4]>> {
        let world = self.app.sub_app(RenderApp).world();
        let view = self
            .render_entity(run.camera)
            .ok_or("camera lost its render entity")?;
        match run.mode {
            Mode::Reference => {
                let (film, _) = reference_film(world, view).ok_or("missing reference film")?;
                let pixels = read_texture(&self.device, &self.queue, film.texture())?;
                if pixels.iter().any(|p| p[3] != count as f32) {
                    return Err("GPU film count disagrees with completed dispatch count".into());
                }
                Ok(pixels)
            }
            Mode::Realtime => {
                let target = world
                    .get::<ViewTarget>(view)
                    .ok_or("missing HDR color target")?;
                let mut pixels = read_texture(&self.device, &self.queue, target.main_texture())?;
                for pixel in &mut pixels {
                    for channel in &mut pixel[..3] {
                        *channel /= EXPOSURE.exposure();
                    }
                    pixel[3] = 1.0;
                }
                Ok(pixels)
            }
        }
    }

    fn display_frame(&self, run: &CameraRun) -> Result<Vec<u8>> {
        let target = self
            .app
            .sub_app(RenderApp)
            .world()
            .resource::<RenderAssets<GpuImage>>()
            .get(&run.display)
            .ok_or("missing SDR camera target")?;
        read_rows(&self.device, &self.queue, &target.texture, 4)
    }

    pub fn measure(&mut self, run: &CameraRun, seed: u32, budget: SamplingBudget) -> Result<Film> {
        if matches!(budget, SamplingBudget::LightingMilliseconds(_)) && self.timer.is_none() {
            return Err("a GPU-time budget requires pass-boundary timestamp support".into());
        }
        self.app
            .world_mut()
            .entity_mut(run.camera)
            .insert(SolarikSamplingSeed(seed));
        let mut last_realtime = None;
        let mut frame_ms = Vec::new();
        let mut lighting_gpu_ms = self.timer.as_ref().map(|_| Vec::new());
        let mut pixels = Vec::<[f32; 4]>::new();
        let mut count = 0;
        let mut elapsed_gpu_ms = 0.0;
        let mut elapsed_frame_ms = 0.0;
        let mut idle_frames = 0;
        while idle_frames < 240 {
            if run.mode == Mode::Realtime {
                run.coverage
                    .prepare_frame(&mut self.app.world_mut().entity_mut(run.camera), count);
            }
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
            idle_frames += 1;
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
            idle_frames = 0;
            count = n;
            elapsed_frame_ms += elapsed;
            frame_ms.push(elapsed);
            if let (Some(timer), Some(times)) = (&self.timer, &mut lighting_gpu_ms) {
                if let Some(ms) = timer.milliseconds(&self.device, &self.queue)? {
                    elapsed_gpu_ms += ms;
                    times.push(ms);
                } else if matches!(budget, SamplingBudget::LightingMilliseconds(_)) {
                    return Err("the adapter returned an unusable lighting pass timestamp".into());
                } else {
                    lighting_gpu_ms = None;
                }
            }
            let complete = match budget {
                SamplingBudget::Samples(target) => count == target,
                SamplingBudget::LightingMilliseconds(target) => elapsed_gpu_ms >= target,
                SamplingBudget::FrameMilliseconds(target) => elapsed_frame_ms >= target,
            };
            if !complete && count == 65_536 {
                return Err("time budget exceeds 65,536 samples per seed".into());
            }
            match run.mode {
                Mode::Reference if complete => pixels = self.linear_frame(run, count)?,
                Mode::Realtime => {
                    let frame = self.linear_frame(run, count)?;
                    if pixels.is_empty() {
                        pixels.resize(frame.len(), [0.0; 4]);
                    }
                    for (mean, sample) in pixels.iter_mut().zip(&frame) {
                        for c in 0..3 {
                            mean[c] += (sample[c] - mean[c]) / (count as f32);
                        }
                        mean[3] = count as f32;
                    }
                    if complete {
                        last_realtime = Some(frame);
                    }
                }
                _ => {}
            }
            if complete {
                let display_rgba = self.display_frame(run)?;
                return Ok(Film {
                    pixels,
                    frame_ms,
                    lighting_gpu_ms,
                    display_rgba,
                    last_realtime,
                });
            }
        }
        Err(format!(
            "{} stalled after {count} completed samples",
            run.mode.name()
        )
        .into())
    }

    pub fn finish(&mut self, run: CameraRun) -> Result<()> {
        let world = self.app.world_mut();
        world.despawn(run.camera);
        if matches!(run.subject, Subject::Actor | Subject::ActorBaked) {
            scene::actor::release(world);
        }
        if matches!(run.subject, Subject::Studio | Subject::StudioOpaque) {
            scene::studio::release(world);
        }
        if run.subject == Subject::SunFence {
            scene::sun_fence::release(world);
        }
        let objects: Vec<_> = world
            .query_filtered::<Entity, With<SceneObject>>()
            .iter(world)
            .collect();
        for entity in objects {
            if let Ok(entity) = world.get_entity_mut(entity) {
                entity.despawn();
            }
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
            return Err(format!(
                "non-finite {values:?} at pixel {} of {:?} readback",
                pixels.len(),
                texture.format()
            )
            .into());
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
    read_mip_rows(device, queue, texture, pixel_size, 0, 0)
}

fn read_mip_rows(
    device: &RenderDevice,
    queue: &RenderQueue,
    texture: &wgpu::Texture,
    pixel_size: u32,
    mip: u32,
    layer: u32,
) -> Result<Vec<u8>> {
    let mut extent = texture.size().mip_level_size(mip, texture.dimension());
    extent.depth_or_array_layers = 1;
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
        wgpu::TexelCopyTextureInfo {
            mip_level: mip,
            origin: wgpu::Origin3d {
                x: 0,
                y: 0,
                z: layer,
            },
            ..texture.as_image_copy()
        },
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
