//! Measure the image of a known rectangle after a game edits its ordinary Bevy transform.
use super::*;
use bevy_solarik::scene::RaytracingMesh3d;
use std::path::PathBuf;

const SIZE: UVec2 = UVec2::new(320, 200);

/// Pixel boundaries around the half-radiance crossings on one centre line.
fn lit_span(values: impl Iterator<Item = f32>) -> Result<(f32, f32)> {
    let mut lit = values
        .enumerate()
        .filter_map(|(i, red)| (red >= scene::RADIANCE[0] * 0.5).then_some(i));
    let first = lit.next().ok_or("no lit pixels across the panel")?;
    Ok((first as f32, (lit.last().unwrap_or(first) + 1) as f32))
}

#[test]
#[ignore = "requires a physical ray-query renderer"]
fn scaling_with_depth_preserves_size_and_changes_parallax() -> Result<()> {
    let mut renderer = Renderer::new(&[Mode::Reference, Mode::Realtime])?;
    let (eye, _, fov) = Subject::Calibration.camera();
    let focal_px = 0.5 * SIZE.y as f32 / (fov.to_radians() * 0.5).tan();
    let directory = std::env::var_os("SOLARIK_PROJECTION_CAPTURE").map(PathBuf::from);
    if let Some(dir) = &directory {
        std::fs::create_dir_all(dir)?;
    }
    for mode in [Mode::Reference, Mode::Realtime] {
        let run = renderer.start(Subject::Calibration, mode, SIZE, 101, Coverage::Fixed)?;
        let world = renderer.app.world_mut();
        let panel = world
            .query_filtered::<Entity, With<RaytracingMesh3d>>()
            .single(world)?;
        // At twice the distance, matching the two silhouettes requires twice the world size.
        // A sideways step then separates the two placements even with the same apparent width.
        for (index, (name, depth, scale, sidestep)) in [
            ("near", 3.0, 1.0, 0.0),
            ("far-fixed", 6.0, 1.0, 0.0),
            ("far-scaled", 6.0, 2.0, 0.0),
            ("far-side", 6.0, 2.0, 0.45),
            ("near-side", 3.0, 1.0, 0.45),
        ]
        .into_iter()
        .enumerate()
        {
            let world = renderer.app.world_mut();
            *world.get_mut::<Transform>(panel).unwrap() =
                Transform::from_xyz(0.0, 0.0, eye.z - depth).with_scale(Vec3::splat(scale));
            world.get_mut::<Transform>(run.camera).unwrap().translation = eye + Vec3::X * sidestep;
            let film = renderer.measure(&run, 103 + index as u32, SamplingBudget::Samples(16))?;
            let (rows, remainder) = film.pixels.as_chunks::<{ SIZE.x as usize }>();
            assert!(remainder.is_empty() && rows.len() == SIZE.y as usize);
            let middle = &rows[(SIZE.y / 2) as usize];
            let (left, right) = lit_span(middle.iter().map(|p| p[0]))?;
            let (top, bottom) = lit_span(rows.iter().map(|row| row[(SIZE.x / 2) as usize][0]))?;
            let centre_x = 0.5 * SIZE.x as f32 - sidestep * focal_px / depth;
            let centre_y = 0.5 * SIZE.y as f32;
            let half_size = scene::PANEL * (scale * focal_px / (2.0 * depth));
            let edges = [left, right, top, bottom];
            let expected = [
                centre_x - half_size.x,
                centre_x + half_size.x,
                centre_y - half_size.y,
                centre_y + half_size.y,
            ];
            eprintln!(
                "{} {name}: {edges:?} px, predicted {expected:?}",
                mode.name()
            );
            for (measured, predicted) in edges.into_iter().zip(expected) {
                assert!(
                    (measured - predicted).abs() <= 1.0,
                    "{} {name}: edge {measured}, expected {predicted}",
                    mode.name()
                );
            }
            if let Some(dir) = &directory {
                crate::output::save(dir, &format!("{}-{name}", mode.name()), SIZE, &film)?;
            }
        }
        renderer.finish(run)?;
    }
    Ok(())
}
