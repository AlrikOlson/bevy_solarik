//! GPU regression for two retained reference views sharing a split-screen target.
mod glossy_transport;
#[path = "reference_view_gpu.rs"]
mod gpu;
mod preprocess;

use super::{
    Pathtracer,
    prepare::{PathtracerHistory, prepare_pathtracer_history},
};
use bevy_app::App;
use bevy_camera::{
    Camera, CameraMainTextureUsages, CameraProjection, PerspectiveProjection, RenderTargetInfo,
};
use bevy_core_pipeline::schedule::Core3d;
use bevy_ecs::{prelude::*, schedule::ScheduleLabel};
use bevy_math::{Mat4, UVec2, UVec4};
use bevy_render::{
    Render, RenderApp, RenderSystems,
    extract_component::ExtractComponentPlugin,
    extract_plugin::ExtractPlugin,
    sync_world::{MainEntity, RenderEntity},
};
use bevy_render::{
    camera::ExtractedCamera,
    renderer::RenderDevice,
    view::{ExtractedView, RetainedViewEntity},
};

const RED: [f32; 3] = [0.5, 0.125, 0.0];
const BLUE: [f32; 3] = [0.0, 0.25, 0.75];

#[derive(Component)]
struct Reordered;

struct Rig {
    gpu: gpu::Scene,
    app: App,
    evidence: Vec<serde_json::Value>,
    failures: Vec<String>,
}

impl Rig {
    fn new(gpu: gpu::Scene) -> Self {
        let mut app = App::new();
        app.add_plugins(ExtractPlugin::<RenderApp>::new(
            |_, _| {},
            Render::base_schedule,
            Render.intern(),
            RenderSystems::ExtractCommands.intern(),
            RenderSystems::PostCleanup.intern(),
        ));
        app.add_plugins((
            ExtractComponentPlugin::<Pathtracer>::default(),
            ExtractComponentPlugin::<super::PathtracerSamplesPerFrame>::default(),
            ExtractComponentPlugin::<crate::SolarikSamplingSeed>::default(),
            ExtractComponentPlugin::<CameraMainTextureUsages>::default(),
        ));
        let render = app.sub_app_mut(RenderApp);
        render.update_schedule = Some(Render.intern());
        render
            .insert_resource(RenderDevice::from(gpu.device.clone()))
            .add_systems(
                Render,
                prepare_pathtracer_history
                    .in_set(RenderSystems::CreateViews)
                    .before(bevy_render::view::ResolveCompositingSpaces),
            );
        Self {
            gpu,
            app,
            evidence: Vec::new(),
            failures: Vec::new(),
        }
    }
    fn camera(&mut self, x: u32) -> Entity {
        let [width, height] = self.gpu.size;
        let viewport = UVec4::new(x, 0, width / 2, height);
        let mut camera = Camera::default();
        camera.computed.target_info = Some(RenderTargetInfo {
            physical_size: UVec2::new(width, height),
            scale_factor: 1.0,
        });
        let main = self
            .app
            .world_mut()
            .spawn((Pathtracer::default(), camera))
            .id();
        self.app.update();
        let entity = self.app.world().get::<RenderEntity>(main).unwrap().id();
        self.render().entity_mut(entity).insert((
            ExtractedCamera {
                physical_viewport_size: Some(UVec2::new(width / 2, height)),
                physical_target_size: Some(UVec2::new(width, height)),
                target: None,
                viewport: None,
                schedule: Core3d.intern(),
                order: x as isize,
                output_mode: Default::default(),
                msaa_writeback: Default::default(),
                clear_color: Default::default(),
                sorted_camera_index_for_target: 0,
                exposure: 1.0,
                hdr: true,
            },
            ExtractedView {
                retained_view_entity: RetainedViewEntity::new(main.into(), None, 0),
                clip_from_view: Mat4::IDENTITY,
                world_from_view: Default::default(),
                clip_from_world: None,
                target_format: wgpu::TextureFormat::Rgba16Float,
                viewport,
                color_grading: Default::default(),
                invert_culling: false,
            },
        ));
        entity
    }

    fn render(&mut self) -> &mut World {
        self.app.sub_app_mut(RenderApp).world_mut()
    }
    fn main(&self, render: Entity) -> Entity {
        self.app
            .sub_app(RenderApp)
            .world()
            .get::<MainEntity>(render)
            .unwrap()
            .id()
    }
    fn prepare(&mut self) {
        self.app.update();
    }

    fn sample(&mut self, entity: Entity, sky: [f32; 3]) {
        let sky = self.gpu.sky_buffer(&vec![
            [sky[0], sky[1], sky[2], 0.0];
            self.gpu.size[1] as usize
        ]);
        self.sample_sky(entity, &sky);
    }
    fn sample_sky(&mut self, entity: Entity, sky: &wgpu::Buffer) {
        let render = self.app.sub_app_mut(RenderApp).world_mut();
        let view = render.get::<ExtractedView>(entity).unwrap();
        let viewport = view.viewport.to_array();
        let eye = view.world_from_view.translation();
        let world_from_clip = view.world_from_view.to_matrix() * view.clip_from_view.inverse();
        let exposure = render.get::<ExtractedCamera>(entity).unwrap().exposure;
        let mut history = render.get_mut::<PathtracerHistory>(entity).unwrap();
        self.gpu
            .sample(&mut history, viewport, world_from_clip, eye, sky, exposure);
    }

    fn expect(&mut self, label: &str, entity: Entity, sky: [f32; 3], samples: f32) {
        let entity = self.app.sub_app(RenderApp).world().entity(entity);
        let viewport = entity.get::<ExtractedView>().unwrap().viewport;
        let exposure = entity.get::<ExtractedCamera>().unwrap().exposure;
        let film = &entity.get::<PathtracerHistory>().unwrap().view;
        let pixels = self.gpu.pixels(film);
        let film_expected = [sky[0], sky[1], sky[2], samples];
        let hdr_expected = [sky[0] * exposure, sky[1] * exposure, sky[2] * exposure, 1.0];
        let mut wrong = 0;
        for y in 0..viewport.w {
            for x in 0..viewport.z {
                let film = pixels[(x + y * self.gpu.size[0]) as usize][0];
                let hdr =
                    pixels[(viewport.x + x + (viewport.y + y) * self.gpu.size[0]) as usize][1];
                wrong += usize::from(film != film_expected || hdr != hdr_expected);
            }
        }
        let hdr = pixels[(viewport.x + viewport.y * self.gpu.size[0]) as usize][1];
        if wrong != 0 {
            self.failures.push(format!("{label}: {wrong} pixels, film {:?} expected {film_expected:?}, HDR {hdr:?} expected {hdr_expected:?}",pixels[0][0]));
        }
        self.evidence.push(serde_json::json!({"case":label,"size":[self.gpu.size[0],self.gpu.size[1]],"viewport":viewport.to_array(),"film":pixels[0][0],"hdr":hdr,"expected_film":film_expected,"expected_hdr":hdr_expected,"pixels":pixels,"wrong":wrong}));
    }
}

#[test]
#[ignore = "requires a compute adapter with read-write RGBA32Float storage"]
fn independent_camera_films() {
    let gpu = futures_lite::future::block_on(gpu::Scene::new([16, 5], gpu::KERNEL, &[], None));
    let mut rig = Rig::new(gpu);
    let a = rig.camera(0);
    let b = rig.camera(8);
    for n in 1..=2 {
        rig.prepare();
        rig.sample(a, RED);
        rig.sample(b, BLUE);
        rig.expect(&format!("stationary A {n}"), a, RED, n as f32);
        rig.expect(&format!("stationary B {n}"), b, BLUE, n as f32);
    }
    let main_a = rig.main(a);
    rig.app
        .world_mut()
        .get_mut::<CameraMainTextureUsages>(main_a)
        .unwrap()
        .0
        .insert(wgpu::TextureUsages::COPY_DST);
    // Moving A to a new archetype reverses prepare traversal. Drawing B first also reverses render order.
    rig.render().entity_mut(a).insert(Reordered);
    rig.prepare();
    rig.sample(b, BLUE);
    rig.sample(a, RED);
    assert!(
        rig.render()
            .get::<CameraMainTextureUsages>(a)
            .unwrap()
            .0
            .contains(wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_DST)
    );
    rig.expect("reordered A", a, RED, 3.0);
    rig.expect("reordered B", b, BLUE, 3.0);
    rig.render().get_mut::<ExtractedCamera>(a).unwrap().exposure = 4.0;
    rig.prepare();
    rig.sample(a, RED);
    rig.expect("exposure A", a, RED, 4.0);
    let main = rig.main(a);
    let green = [0.125, 0.75, 0.25];
    rig.render()
        .get_mut::<ExtractedView>(a)
        .unwrap()
        .clip_from_view = PerspectiveProjection {
        fov: 0.8,
        aspect_ratio: 1.6,
        near: 0.1,
        ..Default::default()
    }
    .get_clip_from_view();
    rig.prepare();
    rig.sample(a, green);
    rig.expect("changed lens", a, green, 1.0);
    rig.prepare();
    rig.sample(a, green);
    rig.expect("stationary lens", a, green, 2.0);
    rig.app
        .world_mut()
        .entity_mut(main)
        .insert(crate::SolarikSamplingSeed(73));
    rig.prepare();
    rig.sample(a, green);
    rig.expect("new sampling seed", a, green, 1.0);
    rig.prepare();
    rig.sample(a, green);
    rig.expect("same sampling seed", a, green, 2.0);
    rig.app
        .world_mut()
        .entity_mut(main)
        .insert(super::PathtracerSamplesPerFrame(
            core::num::NonZeroU32::new(4).unwrap(),
        ));
    rig.prepare();
    rig.sample(a, green);
    rig.expect(
        "four paths in one frame preserve earlier samples",
        a,
        green,
        6.0,
    );
    rig.app
        .world_mut()
        .entity_mut(main)
        .remove::<super::PathtracerSamplesPerFrame>();
    rig.prepare();

    // Pipeline or scene bindings can miss several frames. Run extraction and preparation normally without recording a dispatch.
    rig.app
        .world_mut()
        .get_mut::<Pathtracer>(main)
        .unwrap()
        .reset = true;
    rig.prepare();
    rig.app
        .world_mut()
        .get_mut::<Pathtracer>(main)
        .unwrap()
        .reset = false;
    rig.prepare();
    rig.expect("dispatch unavailable", a, green, 6.0);
    rig.sample(a, BLUE);
    rig.expect("first dispatch after reset pulse", a, BLUE, 1.0);
    rig.render()
        .get_mut::<ExtractedView>(a)
        .unwrap()
        .world_from_view = bevy_transform::components::GlobalTransform::from_xyz(0.5, 0.0, 0.0);
    rig.prepare();
    rig.prepare();
    rig.sample(a, RED);
    rig.expect("first dispatch after motion", a, RED, 1.0);

    rig.render().get_mut::<ExtractedView>(a).unwrap().viewport = UVec4::new(1, 1, 5, 3);
    rig.render()
        .get_mut::<ExtractedCamera>(a)
        .unwrap()
        .physical_viewport_size = Some(UVec2::new(5, 3));
    rig.prepare();
    rig.sample(a, BLUE);
    rig.expect("resized viewport", a, BLUE, 1.0);
    rig.render().get_mut::<ExtractedView>(a).unwrap().viewport.x = 2;
    rig.prepare();
    rig.sample(a, BLUE);
    rig.expect("moved viewport", a, BLUE, 2.0);

    rig.app
        .world_mut()
        .get_mut::<Camera>(main)
        .unwrap()
        .is_active = false;
    rig.prepare();
    assert!(rig.render().get::<PathtracerHistory>(a).is_none());
    rig.app
        .world_mut()
        .get_mut::<Camera>(main)
        .unwrap()
        .is_active = true;
    rig.prepare();
    rig.sample(a, green);
    rig.expect("reactivated camera", a, green, 1.0);
    rig.app.world_mut().entity_mut(main).remove::<Pathtracer>();
    rig.prepare();
    assert!(rig.render().get::<PathtracerHistory>(a).is_none());
    rig.app
        .world_mut()
        .entity_mut(main)
        .insert(Pathtracer::default());
    rig.prepare();
    rig.sample(a, RED);
    rig.expect("reinserted pathtracer", a, RED, 1.0);
    rig.app.world_mut().despawn(main);
    rig.prepare();
    assert!(rig.render().get_entity(a).is_err());
    let replacement = rig.camera(0);
    rig.prepare();
    rig.sample(replacement, green);
    rig.sample(b, BLUE);
    rig.expect("replacement camera", replacement, green, 1.0);
    rig.expect("surviving camera", b, BLUE, 4.0);

    // A replacement RenderDevice invalidates every allocation, including equal-sized films.
    let recovered_device = RenderDevice::from(rig.gpu.device.clone());
    rig.render().insert_resource(recovered_device);
    rig.prepare();
    rig.sample(b, RED);
    rig.expect("render device recovery", b, RED, 1.0);
    if let Some(path) = std::env::var_os("SOLARIK_VIEW_CAPTURE") {
        std::fs::write(path, serde_json::to_vec(&rig.evidence).unwrap()).unwrap();
    }
    assert!(rig.failures.is_empty(), "{}", rig.failures.join("\n"));
}
#[test]
#[ignore = "renders a supplied Radiance HDR panorama through two reference cameras"]
fn photographed_workshop_views() {
    use bevy_math::Quat;
    use bevy_transform::components::GlobalTransform;
    let panorama = image::open(
        std::env::var_os("SOLARIK_PANORAMA").expect("path to a Radiance .hdr panorama"),
    )
    .unwrap()
    .into_rgb32f();
    let archive =
        std::env::var_os("SOLARIK_COMPARISON_SHADER").map(|p| std::fs::read_to_string(p).unwrap());
    let size = [960, 300];
    let mut rig = Rig::new(futures_lite::future::block_on(gpu::Scene::new(
        size,
        archive.as_deref().unwrap_or(gpu::KERNEL),
        &[],
        Some([panorama.width(), panorama.height()]),
    )));
    let texels: Vec<_> = panorama.pixels().map(|p| [p[0], p[1], p[2], 0.0]).collect();
    let sky = rig.gpu.sky_buffer(&texels);
    let a = rig.camera(0);
    let b = rig.camera(size[0] / 2);
    for (camera, yaw) in [(a, 0.45), (b, -1.35)] {
        let mut view = rig.render().get_mut::<ExtractedView>(camera).unwrap();
        view.clip_from_view = PerspectiveProjection {
            fov: 1.08,
            aspect_ratio: 1.6,
            near: 0.1,
            ..Default::default()
        }
        .get_clip_from_view();
        view.world_from_view = GlobalTransform::from_rotation(Quat::from_rotation_y(yaw));
    }
    for frame in 1..=8 {
        if frame == 8 {
            rig.render().get_mut::<ExtractedCamera>(a).unwrap().exposure = 4.0;
        }
        rig.prepare();
        rig.sample_sky(b, &sky);
        rig.sample_sky(a, &sky);
    }
    let film = &rig
        .app
        .sub_app(RenderApp)
        .world()
        .get::<PathtracerHistory>(a)
        .unwrap()
        .view;
    let pixels = rig.gpu.pixels(film);
    let display = image::RgbImage::from_fn(size[0], size[1], |x, y| {
        let hdr = pixels[(x + size[0] * y) as usize][1];
        image::Rgb([hdr[0], hdr[1], hdr[2]].map(|channel| {
            let mapped = channel / (1.0 + channel);
            let srgb = if mapped <= 0.0031308 {
                12.92 * mapped
            } else {
                1.055 * mapped.powf(1.0 / 2.4) - 0.055
            };
            (srgb * 255.0).round() as u8
        }))
    });
    use std::io::Write;
    let mut file = std::io::BufWriter::new(
        std::fs::File::create(std::env::var_os("SOLARIK_VIEW_IMAGE").expect("output .ppm path"))
            .unwrap(),
    );
    write!(file, "P6\n{} {}\n255\n", size[0], size[1]).unwrap();
    file.write_all(display.as_raw()).unwrap();
    file.flush().unwrap();
}

#[test]
#[ignore = "requires a compute adapter with read-write RGBA32Float storage"]
fn sample_count_uses_each_viewport_origin() {
    let mut rig = Rig::new(futures_lite::future::block_on(gpu::Scene::new(
        [16, 5],
        gpu::KERNEL,
        &["PATHTRACER_DEBUG_SAMPLE_COUNT"],
        None,
    )));
    let a = rig.camera(0);
    let b = rig.camera(8);
    rig.prepare();
    rig.sample(a, RED);
    rig.sample(b, BLUE);
    rig.prepare();
    rig.sample(b, BLUE);
    let film = &rig
        .app
        .sub_app(RenderApp)
        .world()
        .get::<PathtracerHistory>(b)
        .unwrap()
        .view;
    let pixels = rig.gpu.pixels(film);
    for (index, pixel) in pixels.iter().enumerate() {
        let count = (pixel[1][0] * 12.92 * 255.0).round() as u32;
        assert_eq!(count, if index % 16 < 8 { 1 } else { 2 });
    }
}
