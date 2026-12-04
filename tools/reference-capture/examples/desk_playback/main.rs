//! Play a recorded camera move and paper edit in a normal Bevy window.
mod frames;
mod replay;
mod report;
mod timing;

use bevy::{
    anti_alias::taa::TemporalAntiAliasing,
    app::AppExit,
    camera::{CameraMainTextureUsages, Exposure},
    core_pipeline::tonemapping::DebandDither,
    input::InputSystems,
    prelude::*,
    render::{
        Render, RenderApp, RenderPlugin, RenderStartup, RenderSystems,
        pipelined_rendering::PipelinedRenderingPlugin, render_resource::TextureUsages,
        settings::WgpuSettings, view::Tonemapping,
    },
    window::{PresentMode, WindowResolution},
    winit::WinitSettings,
};
use bevy_solarik::{SolarikSamplingSeed, prelude::*};
use replay::{CUT, EDIT, FOV, FRAMES, Options};
use report::{Recorder, Result, elapsed};
use solarik_reference::scene::{self, DeskSheet, Subject};
use std::{
    fs,
    time::{Duration, Instant},
};

fn main() -> Result<()> {
    let entered = Instant::now();
    let Some(options) = Options::parse()? else {
        println!("{}", replay::USAGE);
        return Ok(());
    };
    if let Some(parent) = options.out.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(&options.out).map_err(|e| {
        format!(
            "create new playback directory {}: {e}",
            options.out.display()
        )
    })?;
    let (width, height) = options.profile.dimensions();
    let recorder = Recorder::new(options, entered);
    let mut app = App::new();
    let mut settings = WgpuSettings::default();
    settings.features |= SolarikPlugins::required_wgpu_features() | wgpu::Features::TIMESTAMP_QUERY;
    settings.disabled_features = Some(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX);
    app.insert_resource(recorder.clone())
        .insert_resource(WinitSettings::continuous())
        .add_plugins(
            DefaultPlugins
                .build()
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: "Solarik · Drafting desk".into(),
                        resolution: WindowResolution::new(width, height)
                            .with_scale_factor_override(1.0),
                        focused: false,
                        resizable: false,
                        decorations: false,
                        position: bevy::window::WindowPosition::Centered(
                            bevy::window::MonitorSelection::Primary,
                        ),
                        present_mode: PresentMode::AutoNoVsync,
                        ..default()
                    }),
                    ..default()
                })
                .set(RenderPlugin {
                    render_creation: settings.into(),
                    ..default()
                })
                // The CPU interval spans the game update and its own render submission.
                .disable::<PipelinedRenderingPlugin>(),
        )
        .add_plugins(SolarikPlugins)
        .add_systems(Startup, setup)
        .add_systems(First, begin_frame)
        .add_systems(
            PreUpdate,
            (restore_requested_size, replay_input.after(InputSystems)),
        )
        .add_systems(Update, (move_camera, tint_paper, frames::request).chain())
        .add_systems(Last, exit_after_readbacks);
    app.sub_app_mut(RenderApp)
        .insert_resource(recorder.clone())
        .add_systems(RenderStartup, timing::initialize)
        .add_systems(Render, timing::open.before(RenderSystems::ExtractCommands))
        .add_systems(Render, timing::close.after(RenderSystems::PostCleanup));
    let _exit = app.run();
    recorder.lock().write()
}

fn setup(world: &mut World) {
    let recorder = world.resource::<Recorder>().clone();
    match scene::setup(world, Subject::Desk) {
        Ok(count) => recorder.lock().expected_instances = count,
        Err(e) => {
            recorder.lock().error = Some(e.to_string());
            return;
        }
    }
    let path = recorder.lock().options.path;
    world.spawn((
        Camera3d::default(),
        Camera {
            clear_color: ClearColorConfig::Custom(Color::BLACK),
            ..default()
        },
        path.pose(0),
        Projection::Perspective(PerspectiveProjection {
            fov: FOV.to_radians(),
            ..default()
        }),
        SolarikLighting::default(),
        SolarikSamplingSeed(path.seed()),
        TemporalAntiAliasing::default(),
        Msaa::Off,
        CameraMainTextureUsages::default().with(TextureUsages::STORAGE_BINDING),
        Tonemapping::None,
        DebandDither::Disabled,
        Exposure { ev100: 0.0 },
    ));
}

fn begin_frame(recorder: Res<Recorder>) {
    let mut run = recorder.lock();
    run.frame_started = Instant::now();
    let (w, h) = run.options.profile.dimensions();
    let ready = run.last_dispatch >= 16 && run.sizes == Some(([w, h], [w, h]));
    run.current = ((ready || !run.rows.is_empty()) && run.rows.len() < FRAMES as usize)
        .then_some(run.rows.len() as u32);
}

fn restore_requested_size(
    recorder: Res<Recorder>,
    mut windows: Query<&mut Window, With<bevy::window::PrimaryWindow>>,
) {
    let run = recorder.lock();
    if !run.rows.is_empty() {
        return;
    }
    let (width, height) = run.options.profile.dimensions();
    if let Ok(mut window) = windows.single_mut()
        && (window.physical_width(), window.physical_height()) != (width, height)
    {
        window.resolution.set_physical_resolution(width, height);
    }
}

fn replay_input(mut keys: ResMut<ButtonInput<KeyCode>>, recorder: Res<Recorder>) {
    let mut run = recorder.lock();
    match run.current {
        Some(EDIT) => {
            run.edit_ms = Some(elapsed(run.entered));
            keys.press(KeyCode::Space);
        }
        Some(frame) if frame == EDIT + 1 => {
            keys.release(KeyCode::Space);
        }
        _ => {}
    }
}

fn move_camera(
    recorder: Res<Recorder>,
    mut cameras: Query<(
        &mut Transform,
        &mut SolarikLighting,
        &mut TemporalAntiAliasing,
    )>,
) {
    let run = recorder.lock();
    let Some(frame) = run.current else { return };
    for (mut pose, mut lighting, mut taa) in &mut cameras {
        *pose = run.options.path.pose(frame);
        if frame == CUT {
            lighting.reset = true;
            taa.reset = true;
        }
    }
}

fn tint_paper(
    keys: Res<ButtonInput<KeyCode>>,
    recorder: Res<Recorder>,
    mut sheets: Query<&mut MeshMaterial3d<StandardMaterial>, With<DeskSheet>>,
    mut assets: ResMut<Assets<StandardMaterial>>,
) {
    if !keys.just_pressed(KeyCode::Space) {
        return;
    }
    let Ok(mut sheet) = sheets.single_mut() else {
        return;
    };
    let Some(mut blue) = assets.get(&sheet.0).cloned() else {
        return;
    };
    // The notebook pages still use the original stock.
    blue.base_color = Color::srgb(0.06, 0.22, 1.0);
    sheet.0 = assets.add(blue);
    let mut run = recorder.lock();
    if run.edit_ms.is_none() {
        run.edit_ms = Some(elapsed(run.entered));
    }
}

fn exit_after_readbacks(recorder: Res<Recorder>, mut exit: MessageWriter<AppExit>) {
    let mut run = recorder.lock();
    let missing_images = run.rows.last().is_some_and(|row| {
        row.frame + 1 == FRAMES && elapsed(run.entered) - row.present_submit_ms > 10_000.0
    });
    let no_surface = run.rows.is_empty()
        && run.sizes.is_none()
        && run.entered.elapsed() > Duration::from_secs(30);
    if no_surface && run.error.is_none() {
        run.error=Some("The camera did not receive a window surface. Keep the game window visible while the replay runs.".into());
    }
    if (run.entered.elapsed() > Duration::from_secs(300) || missing_images) && run.error.is_none() {
        run.error = Some(format!(
            "playback timed out after {} CPU frames, {} GPU samples and {} screenshots, last complete lighting frame {}",
            run.rows.len(),
            run.gpu_ms.len(),
            run.shots.len(),
            run.last_dispatch
        ));
    }
    if run.error.is_some() || run.complete() {
        exit.write(if run.error.is_some() {
            AppExit::error()
        } else {
            AppExit::Success
        });
    }
}
