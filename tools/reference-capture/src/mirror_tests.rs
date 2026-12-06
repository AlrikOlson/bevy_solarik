//! Two independently posed views share scene motion and render to separate image targets.
use super::*;
use scene::mirrors;
use std::{fs, path::PathBuf};

#[test]
#[ignore = "measures two offscreen views on a physical ray-query device"]
fn two_moving_mirrors() -> Result<()> {
    let out = std::env::var_os("SOLARIK_MIRROR_CAPTURE").map(PathBuf::from);
    let width: u32 = std::env::var("SOLARIK_MIRROR_WIDTH")
        .unwrap_or_else(|_| "320".into())
        .parse()?;
    let seed: u32 = std::env::var("SOLARIK_MIRROR_SEED")
        .unwrap_or_else(|_| "17".into())
        .parse()?;
    let coverage = Coverage::parse(
        &std::env::var("SOLARIK_MIRROR_COVERAGE").unwrap_or_else(|_| "fixed".into()),
    )?;
    let image_frame = std::env::var("SOLARIK_MIRROR_IMAGE_FRAME")
        .ok()
        .map(|v| v.parse::<u32>())
        .transpose()?;
    let size = UVec2::new(width, width * 9 / 16);
    let mut game = Renderer::new(&[Mode::Realtime])?;
    if std::env::var("SOLARIK_MIRROR_DENOISING").as_deref() == Ok("raw") {
        game.denoising = bevy_solarik::realtime::SolarikDenoising::Raw;
    }
    let front = game.start(Subject::Mirrors, Mode::Realtime, size, seed, coverage)?;
    let other = second_camera(&mut game, &front, size, seed);
    coverage.install(&mut game.app.world_mut().entity_mut(other.camera));
    if let Some(dir) = &out {
        fs::create_dir_all(dir)?;
    }
    let mut frames = Vec::new();
    let mut previous_counts: Option<[u32; 2]> = None;
    for sequence in 0u32..145 {
        let frame = sequence.saturating_sub(24);
        let start = Instant::now();
        let world = game.app.world_mut();
        mirrors::animate(world, frame);
        let views = [&front, &other];
        for (index, run) in views.iter().enumerate() {
            let (eye, target, _) = mirrors::camera(frame, index == 1);
            let mut camera = world.entity_mut(run.camera);
            camera.insert(Transform::from_translation(eye).looking_at(target, Vec3::Y));
            coverage.prepare_frame(&mut camera, frame);
        }
        game.frame()?;
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        if sequence < 24 {
            continue;
        }
        let device_bytes =
            solarik_reference::device_allocation(game.device.wgpu_device()).map(|value| value.0);
        let counts = views.map(|run| {
            let view = game.render_entity(run.camera).unwrap();
            completed_frames(game.app.sub_app(RenderApp).world(), view).unwrap()
        });
        assert!(counts.iter().all(|&n| n > frame));
        if let Some(old) = previous_counts.replace(counts) {
            assert_eq!(
                counts,
                old.map(|count| count + 1),
                "both image targets must finish every frame"
            );
        }
        let world = game.app.world();
        let camera_matrices = views.map(|run| {
            let transform = world.get::<Transform>(run.camera).unwrap();
            let projection = world.get::<Projection>(run.camera).unwrap();
            let mut clip = projection.get_clip_from_view();
            if let Some(jitter) = world.get::<bevy::render::camera::TemporalJitter>(run.camera) {
                jitter.jitter_projection(&mut clip, size.as_vec2());
            }
            (clip * transform.to_matrix().inverse()).to_cols_array_2d()
        });
        let planes = [mirrors::plane(frame, false), mirrors::plane(frame, true)]
            .map(|p| [p.translation.to_array(), (p.rotation * Vec3::Z).to_array()]);
        frames.push(
            json!({"frame":frame, "ms":ms, "completed":counts, "device_bytes":device_bytes,
            "clip_from_world":camera_matrices, "mirror_planes":planes,
            "badge":mirrors::marker(frame).to_array()}),
        );
        if let Some(dir) = &out
            && ((width == 320 && [0, 29, 30, 59, 60, 89, 90, 120].contains(&frame))
                || image_frame == Some(frame))
        {
            for (index, run) in views.iter().enumerate() {
                let pose = *game.app.world().get::<Transform>(run.camera).unwrap();
                let stem = format!("frame-{frame:03}-{index}");
                crate::output::write_linear(
                    &dir.join(format!("{stem}.exr")),
                    size,
                    &game.linear_frame(run, counts[index])?,
                )?;
                if game.denoising == bevy_solarik::realtime::SolarikDenoising::Spatiotemporal {
                    let view = game.render_entity(run.camera).unwrap();
                    let world = game.app.sub_app(RenderApp).world();
                    let guides =
                        bevy_solarik::realtime::graphics_debug::denoising_guides(world, view)
                            .unwrap();
                    let values = read_rows(&game.device, &game.queue, guides.texture(), 16)?;
                    fs::write(dir.join(format!("{stem}.guides")), values)?;
                    // A mirror pixel's reflected light and the number of
                    // frames it averages are in the specular texture.
                    let specular =
                        bevy_solarik::realtime::graphics_debug::denoised_specular(world, view)
                            .unwrap();
                    let values = read_rows(&game.device, &game.queue, specular.texture(), 8)?;
                    fs::write(dir.join(format!("{stem}.specular")), values)?;
                }
                if matches!(frame, 0 | 30 | 60 | 90) {
                    replay::export_scene(
                        game.app.world_mut(),
                        Subject::Mirrors,
                        pose,
                        size,
                        frame,
                        &dir.join(format!("{stem}.json")),
                    )?;
                }
            }
        }
    }
    if let Some(dir) = out {
        fs::write(
            dir.join("frames.json"),
            serde_json::to_vec(&json!({"adapter":game.adapter,
            "size":size.to_array(), "seed":seed, "coverage":coverage.name(), "frames":frames}))?,
        )?;
    }
    Ok(())
}
