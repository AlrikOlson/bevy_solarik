//! The last moving-camera frame and first newly exposed frame share a known static reference pose.
use super::*;
use crate::output;
use bevy::{anti_alias::taa::TemporalAntiAliasing, diagnostic::FrameCount};
use bevy_solarik::{realtime::SolarikReflectionAntialiasing, scene::RaytracingMesh3d};
use std::path::PathBuf;

const SIZE: UVec2 = UVec2::new(600, 384);
const SNAPSHOTS: [(u32, &str); 5] = [
    (12, "pan"),
    (21, "covered"),
    (22, "reveal"),
    (28, "reset"),
    (29, "dark"),
];
type ImagePixels = Vec<[f32; 4]>;

struct MotionCapture {
    frames: Vec<ImagePixels>,
    jitter: Vec<Option<Vec2>>,
}

fn capture_motion(
    renderer: &mut Renderer,
    profile: Coverage,
    add_spatial: bool,
    label: &str,
) -> Result<MotionCapture> {
    let run = renderer.start(Subject::Vanity, Mode::Realtime, SIZE, 811, profile)?;
    let world = renderer.app.world_mut();
    if add_spatial {
        world
            .entity_mut(run.camera)
            .insert(SolarikReflectionAntialiasing);
    }
    let mesh = scene::ray_mesh(world, Cuboid::new(0.65, 0.42, 0.028).into())?;
    let black = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: Color::BLACK,
            reflectance: 0.0,
            perceptual_roughness: 1.0,
            ..default()
        });
    let parked = Vec3::new(250.0, 1.23, 1.50);
    let palette = world
        .spawn((
            SceneObject,
            Mesh3d(mesh.clone()),
            RaytracingMesh3d(mesh),
            MeshMaterial3d(black),
            Transform::from_translation(parked),
        ))
        .id();
    for _ in 0..5 {
        renderer.frame()?;
    }
    let view = renderer
        .render_entity(run.camera)
        .ok_or("camera was not extracted")?;
    assert_eq!(
        renderer
            .app
            .sub_app(RenderApp)
            .world()
            .resource::<RaytracingSceneBindings>()
            .debug
            .tlas_active,
        75
    );
    renderer
        .app
        .world_mut()
        .entity_mut(run.camera)
        .insert(SolarikSamplingSeed(17));
    let (eye, look, _) = Subject::Vanity.camera();
    let mut frames = Vec::new();
    let mut jitter = Vec::new();
    for frame in 0..=29 {
        let world = renderer.app.world_mut();
        world.resource_mut::<FrameCount>().0 = 1000 + frame;
        let pan = 0.018 * (frame.min(12) as f32 - 12.0);
        let position = eye + Vec3::X * pan;
        *world.get_mut::<Transform>(run.camera).unwrap() =
            Transform::from_translation(position).looking_at(look, Vec3::Y);
        if frame == 16 || frame == 22 {
            world.get_mut::<Transform>(palette).unwrap().translation = if frame == 16 {
                Vec3::new(0.29, 1.23, 1.50)
            } else {
                parked
            };
        }
        if frame == 28 {
            let mut materials = world.resource_mut::<Assets<StandardMaterial>>();
            let lamps: Vec<_> = materials
                .iter()
                .filter(|(_, m)| m.emissive.red > 0.0)
                .map(|(id, _)| id)
                .collect();
            assert_eq!(lamps.len(), 2);
            for lamp in lamps {
                materials.get_mut(lamp).unwrap().emissive = LinearRgba::BLACK;
            }
            for mut light in world.query::<&mut DirectionalLight>().iter_mut(world) {
                light.illuminance = 0.0;
            }
            world.get_mut::<SolarikLighting>(run.camera).unwrap().reset = true;
        }
        renderer.frame()?;
        let world = renderer.app.sub_app(RenderApp).world();
        let count = bevy_solarik::realtime::graphics_debug::reflection_samples(world, view);
        assert_eq!(
            count,
            Some(if profile == Coverage::Spatial { 4 } else { 1 })
        );
        jitter.push(
            world
                .get::<bevy::render::camera::TemporalJitter>(view)
                .map(|j| j.offset),
        );
        if frame >= 28 && profile == Coverage::Taa {
            let taa = world
                .get::<TemporalAntiAliasing>(view)
                .ok_or("missing TAA")?;
            assert_eq!(
                taa.reset,
                frame == 28,
                "Solarik scene reset must reach the active reconstruction on the same frame"
            );
        }
        if let Some((_, name)) = SNAPSHOTS.iter().find(|(n, _)| *n == frame) {
            let target = world.get::<ViewTarget>(view).ok_or("missing view target")?;
            let mut pixels =
                read_texture(&renderer.device, &renderer.queue, target.main_texture())?;
            for p in &mut pixels {
                for c in &mut p[..3] {
                    *c /= EXPOSURE.exposure();
                }
                p[3] = 1.0;
            }
            if let Some(directory) = std::env::var_os("SOLARIK_COVERAGE_MOTION") {
                let dir = PathBuf::from(directory);
                std::fs::create_dir_all(&dir)?;
                output::write_linear(&dir.join(format!("{label}-{name}.exr")), SIZE, &pixels)?;
            }
            frames.push(pixels);
        }
    }
    renderer.finish(run)?;
    Ok(MotionCapture { frames, jitter })
}

fn errors(image: &ImagePixels, reference: &ImagePixels) -> (f64, f64) {
    let mut squared = 0.0;
    let mut energy = 0.0;
    let mut count = 0.0;
    for y in 126..177 {
        for x in 289..398 {
            let i = y * SIZE.x as usize + x;
            for c in 0..3 {
                squared += f64::from(image[i][c] - reference[i][c]).powi(2);
            }
            energy += f64::from(image[i][0] * 0.2126 + image[i][1] * 0.7152 + image[i][2] * 0.0722);
            count += 1.0;
        }
    }
    ((squared / (3.0 * count)).sqrt(), energy / count)
}

#[test]
#[ignore = "requires a full production ray-query adapter"]
fn spatial_coverage_survives_motion_disocclusion_and_history_resets() -> Result<()> {
    let mut renderer = Renderer::new(&[Mode::Reference, Mode::Realtime])?;
    let run = renderer.start(
        Subject::Vanity,
        Mode::Reference,
        SIZE,
        2027,
        Coverage::Fixed,
    )?;
    let reference = renderer
        .measure(&run, 1019, SamplingBudget::Samples(512))?
        .pixels;
    renderer.finish(run)?;
    let fixed = capture_motion(&mut renderer, Coverage::Fixed, false, "fixed")?;
    let spatial = capture_motion(&mut renderer, Coverage::Spatial, false, "spatial")?;
    for index in [0, 2] {
        let (baseline, _) = errors(&fixed.frames[index], &reference);
        let (actual, energy) = errors(&spatial.frames[index], &reference);
        eprintln!(
            "{}: fixed {baseline:.5}, spatial {actual:.5}, spatial luminance {energy:.5}",
            SNAPSHOTS[index].1
        );
        assert!(actual < baseline * 0.8 && (0.075..0.13).contains(&energy));
    }
    assert!(errors(&spatial.frames[1], &reference).1 < 0.002);
    for frames in [&fixed, &spatial] {
        for index in [3, 4] {
            assert!(errors(&frames.frames[index], &reference).1 < 0.001);
        }
    }
    let taa = capture_motion(&mut renderer, Coverage::Taa, false, "taa")?;
    let repeat = capture_motion(&mut renderer, Coverage::Taa, false, "taa-repeat")?;
    let delegated = capture_motion(&mut renderer, Coverage::Taa, true, "taa-with-spatial")?;
    assert!(
        taa.jitter
            .iter()
            .flatten()
            .any(|j| j.length_squared() > 0.0)
    );
    assert_eq!(taa.jitter, delegated.jitter);
    assert_eq!(taa.jitter, repeat.jitter);
    for (i, (a, b)) in taa.frames.iter().zip(&delegated.frames).enumerate() {
        let (difference, _) = errors(a, b);
        eprintln!(
            "{}: TAA delegation difference {difference:.6}",
            SNAPSHOTS[i].1
        );
        let (repeat_difference, _) = errors(a, &repeat.frames[i]);
        assert!(
            difference <= repeat_difference * 2.0 + 0.003,
            "delegated difference {difference}, repeated TAA {repeat_difference}"
        );
    }
    assert!(errors(&delegated.frames[3], &reference).1 < 0.001);
    Ok(())
}
