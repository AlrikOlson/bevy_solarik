use crate::{
    replay::{PAPER_EDGE, PAPER_PROBE, SHOTS},
    report::{Recorder, Result, Shot},
};
use bevy::{
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
};

pub fn request(
    mut commands: Commands,
    recorder: Res<Recorder>,
    cameras: Query<&Camera, With<bevy_solarik::prelude::SolarikLighting>>,
) {
    let mut run = recorder.lock();
    let Some(index) = run
        .current
        .filter(|i| run.options.capture && SHOTS.contains(i))
    else {
        return;
    };
    let Ok(camera) = cameras.single() else {
        run.error = Some(format!(
            "expected one Solarik camera for screenshot {index}"
        ));
        return;
    };
    let pose = GlobalTransform::from(run.options.path.pose(index));
    let probe = camera.world_to_viewport(&pose, PAPER_PROBE);
    let edge = camera.world_to_viewport(&pose, PAPER_EDGE);
    let (probe, edge) = match (probe, edge) {
        (Ok(probe), Ok(edge)) => (probe, edge),
        (probe, edge) => {
            run.error = Some(format!(
                "cannot project paper at game frame {index}: center {probe:?}, edge {edge:?}"
            ));
            return;
        }
    };
    if index == 0 {
        info!("Capturing the window at paper pixel {probe}");
    }
    let name = format!("desk-{index:03}.png");
    commands.spawn(Screenshot::primary_window()).observe(
        move |ev: On<ScreenshotCaptured>, recorder: Res<Recorder>| {
            if index == 0 {
                info!(
                    "Received the window image for render frame {}",
                    ev.source_render_frame
                );
            }
            let result = (|| -> Result<Shot> {
                let pixels = ev.image.clone().try_into_dynamic()?.to_rgb8();
                let (w, h) = pixels.dimensions();
                let center = probe.round().as_ivec2();
                let boundary = edge.round().as_ivec2();
                if boundary.x < 18
                    || boundary.x + 18 >= w as i32
                    || boundary.y < 3
                    || boundary.y + 3 >= h as i32
                    || center.x < 5
                    || center.x + 5 >= w as i32
                    || center.y < 5
                    || center.y + 5 >= h as i32
                {
                    return Err("projected paper sample fell outside the captured window".into());
                }
                let mut sum = [0_u32; 3];
                for y in center.y - 5..=center.y + 5 {
                    for x in center.x - 5..=center.x + 5 {
                        let rgb = pixels.get_pixel(x as u32, y as u32).0;
                        for (channel, v) in sum.iter_mut().zip(rgb) {
                            *channel += u32::from(v);
                        }
                    }
                }
                // The blue page meets the dark pad here. Average several scanlines so one bright sample cannot move the edge.
                let chroma = |x: i32| -> i32 {
                    (boundary.y - 3..=boundary.y + 3)
                        .map(|y| {
                            let rgb = pixels.get_pixel(x as u32, y as u32).0;
                            i32::from(rgb[2]) - i32::from(rgb[0])
                        })
                        .sum::<i32>()
                };
                let mut best = (0, 0);
                for x in boundary.x - 14..=boundary.x + 14 {
                    let difference =
                        (chroma(x + 2) + chroma(x + 1) - chroma(x - 1) - chroma(x - 2)).abs();
                    if difference > best.0 {
                        best = (difference, x);
                    }
                }
                Ok(Shot {
                    requested: index,
                    source_render_frame: ev.source_render_frame,
                    file: name.clone(),
                    dimensions: [w, h],
                    pixels: pixels.into_raw(),
                    paper_rgb: sum.map(|v| f64::from(v) / 121.0),
                    edge_x: (best.0 >= 14 * 15).then_some(best.1),
                })
            })();
            let mut run = recorder.lock();
            match result {
                Ok(shot) => run.shots.push(shot),
                Err(e) => run.error = Some(e.to_string()),
            }
        },
    );
}
