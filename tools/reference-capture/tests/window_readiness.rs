//! Hide and restore a single game window while its scene stays resident.
use bevy::{
    anti_alias::taa::TemporalAntiAliasing,
    app::AppExit,
    camera::Exposure,
    prelude::*,
    render::{
        RenderPlugin,
        pipelined_rendering::PipelinedRenderingPlugin,
        renderer::RenderAdapterInfo,
        settings::WgpuSettings,
        view::{
            Tonemapping,
            screenshot::{Screenshot, ScreenshotCaptured},
        },
    },
    window::{PrimaryWindow, WindowResolution},
    winit::WinitSettings,
};
use bevy_solarik::prelude::*;
use solarik_reference::scene::{self, DeskSheet, Subject};
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Warming,
    BeforePhoto,
    Hide,
    Hidden,
    Restoring,
    AfterPhoto,
    Finished,
}

#[derive(Resource)]
struct Run {
    phase: Phase,
    output: PathBuf,
    start: Instant,
    ready_frames: u32,
    observations: Vec<Observation>,
    completed: Arc<AtomicBool>,
}

#[derive(serde::Serialize)]
struct Observation {
    phase: &'static str,
    frame: u32,
    camera: u64,
    window: u64,
    scene_ready: bool,
    output: String,
    lighting: String,
    paper_rgb: Option<[i32; 3]>,
    screenshot_frame: Option<u32>,
}

impl Run {
    fn observe(&mut self, phase: &'static str, frame: &SolarikCameraFrame, window: Entity) {
        self.observations.push(Observation {
            phase,
            frame: frame.frame,
            camera: frame.camera.to_bits(),
            window: window.to_bits(),
            scene_ready: frame.scene_ready,
            output: format!("{:?}", frame.output),
            lighting: frame.realtime.to_string(),
            paper_rgb: None,
            screenshot_frame: None,
        });
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if !std::env::args().any(|arg| arg == "--ignored") {
        println!(
            "Window restoration test skipped. Run explicitly with --ignored on physical hardware."
        );
        return Ok(());
    }
    let temp = tempfile::tempdir()?;
    let output = std::env::var_os("SOLARIK_WINDOW_EVIDENCE")
        .map_or_else(|| temp.path().to_owned(), PathBuf::from);
    std::fs::create_dir_all(&output)?;
    let settings = WgpuSettings {
        disabled_features: Some(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX),
        ..default()
    };
    let mut app = App::new();
    let completed = Arc::new(AtomicBool::new(false));
    app.insert_resource(Run {
        phase: Phase::Warming,
        output,
        start: Instant::now(),
        ready_frames: 0,
        observations: Vec::new(),
        completed: completed.clone(),
    })
    .insert_resource(WinitSettings::continuous())
    .add_plugins(
        DefaultPlugins
            .build()
            .set(WindowPlugin {
                primary_window: Some(Window {
                    title: "Solarik window restoration test".into(),
                    // A paired display capture needs a visible drawable on a busy desktop.
                    window_level: bevy::window::WindowLevel::AlwaysOnTop,
                    resolution: WindowResolution::new(640, 360).with_scale_factor_override(1.0),
                    ..default()
                }),
                ..default()
            })
            .set(RenderPlugin {
                render_creation: settings.into(),
                synchronous_pipeline_compilation: true,
                ..default()
            })
            .disable::<PipelinedRenderingPlugin>(),
    )
    .add_plugins(SolarikPlugins)
    .add_systems(Startup, setup)
    .add_systems(Update, (exercise, finish).chain());
    if app.run().is_error() || !completed.load(Ordering::Acquire) {
        return Err("window restoration failed".into());
    }
    Ok(())
}

fn setup(world: &mut World) {
    assert!(
        world
            .resource::<SolarikDeviceStatus>()
            .realtime
            .is_available(),
        "this device must admit realtime lighting"
    );
    assert_eq!(scene::setup(world, Subject::Desk).unwrap(), 43);
    let (eye, aim, fov) = Subject::Desk.camera();
    world.spawn((
        Camera3d::default(),
        SolarikLighting::default(),
        TemporalAntiAliasing::default(),
        Projection::Perspective(PerspectiveProjection {
            fov: fov.to_radians(),
            ..default()
        }),
        Transform::from_translation(eye).looking_at(aim, Vec3::Y),
        Exposure { ev100: 0.0 },
        Tonemapping::Reinhard,
    ));
}

fn exercise(
    mut commands: Commands,
    mut run: ResMut<Run>,
    cameras: Query<(&SolarikCameraStatus, &Camera, &GlobalTransform)>,
    mut windows: Query<(Entity, &mut Window), With<PrimaryWindow>>,
    sheets: Query<(Entity, &GlobalTransform), With<DeskSheet>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    assert!(
        run.start.elapsed() < Duration::from_secs(75),
        "window test timed out in {:?}. Last camera report: {:?}",
        run.phase,
        cameras
            .single()
            .ok()
            .and_then(|(status, _, _)| status.latest())
    );
    let Ok((window_entity, mut window)) = windows.single_mut() else {
        return;
    };
    let Ok((camera_status, camera, pose)) = cameras.single() else {
        return;
    };
    let Some(frame) = camera_status.latest() else {
        return;
    };
    match run.phase {
        Phase::Warming | Phase::Restoring => {
            if frame.output != SolarikCameraTarget::Ready
                || frame.realtime != SolarikViewState::Dispatched
            {
                run.ready_frames = 0;
                return;
            }
            run.ready_frames += 1;
            if run.ready_frames < 32 {
                return;
            }
            assert!(frame.scene_ready);
            let before = run.phase == Phase::Warming;
            run.observe(
                if before { "before" } else { "restored" },
                &frame,
                window_entity,
            );
            let center = camera
                .world_to_viewport(pose, sheets.single().unwrap().1.translation())
                .unwrap()
                .round()
                .as_uvec2();
            run.phase = if before {
                Phase::BeforePhoto
            } else {
                Phase::AfterPhoto
            };
            commands.spawn(Screenshot::primary_window()).observe(
                move |shot: On<ScreenshotCaptured>, mut run: ResMut<Run>| {
                    let p = shot.image.clone().try_into_dynamic().unwrap().to_rgb8();
                    let mut sum = [0_i32; 3];
                    assert!(
                        center.x >= 4
                            && center.x + 4 < p.width()
                            && center.y >= 4
                            && center.y + 4 < p.height()
                    );
                    for y in center.y - 4..=center.y + 4 {
                        for x in center.x - 4..=center.x + 4 {
                            for (channel, sample) in sum.iter_mut().zip(p.get_pixel(x, y).0) {
                                *channel += i32::from(sample);
                            }
                        }
                    }
                    let row = run.observations.last_mut().unwrap();
                    row.paper_rgb = Some(sum.map(|value| value / 81));
                    row.screenshot_frame = Some(shot.source_render_frame);
                    let filename = if before {
                        "window-before.png"
                    } else {
                        "window-restored.png"
                    };
                    let mut encoder = png::Encoder::new(
                        std::fs::File::create(run.output.join(filename)).unwrap(),
                        p.width(),
                        p.height(),
                    );
                    encoder.set_color(png::ColorType::Rgb);
                    encoder.set_depth(png::BitDepth::Eight);
                    encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
                    encoder
                        .write_header()
                        .unwrap()
                        .write_image_data(p.as_raw())
                        .unwrap();
                    run.phase = if before { Phase::Hide } else { Phase::Finished };
                },
            );
        }
        Phase::Hide => {
            window.visible = false;
            run.phase = Phase::Hidden;
            run.ready_frames = 0;
        }
        Phase::Hidden => {
            if frame.output != SolarikCameraTarget::WindowWithoutDrawable(Some(window_entity)) {
                return;
            }
            assert!(
                frame.scene_ready,
                "the desk lost its scene bindings when the window was hidden"
            );
            run.observe("hidden", &frame, window_entity);
            let paint = materials.add(StandardMaterial {
                base_color: Color::srgb(0.04, 0.67, 0.76),
                perceptual_roughness: 0.88,
                ..default()
            });
            commands
                .entity(sheets.single().unwrap().0)
                .insert(MeshMaterial3d(paint));
            window.visible = true;
            window.focused = true;
            run.phase = Phase::Restoring;
        }
        Phase::BeforePhoto | Phase::AfterPhoto | Phase::Finished => {}
    }
}

fn finish(run: Res<Run>, adapter: Res<RenderAdapterInfo>, mut exit: MessageWriter<AppExit>) {
    if run.phase != Phase::Finished {
        return;
    }
    assert_eq!(run.observations.len(), 3);
    let seen = &run.observations;
    assert!(
        seen.iter()
            .all(|v| v.camera == seen[0].camera && v.window == seen[0].window)
    );
    assert!(seen[0].frame < seen[1].frame && seen[1].frame < seen[2].frame);
    let paper = seen[0].paper_rgb.unwrap();
    let paint = seen[2].paper_rgb.unwrap();
    assert!(
        paper[0] - paint[0] > 10 && paint[1] > paint[0] + 8,
        "paper stayed {paper:?} -> {paint:?}"
    );
    let evidence = serde_json::json!({
        "adapter": adapter.name,
        "backend": format!("{:?}", adapter.backend),
        "observations": seen,
    });
    std::fs::write(
        run.output.join("window.json"),
        serde_json::to_vec_pretty(&evidence).unwrap(),
    )
    .unwrap();
    run.completed.store(true, Ordering::Release);
    exit.write(AppExit::Success);
}
