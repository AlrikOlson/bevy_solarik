//! The floor under a bed or a cabinet is dark a few centimetres behind the
//! furniture's edge, and the floor in front of it is lit. The opaque denoiser
//! averages the diffuse light of a pixel over nearby pixels of the same
//! surface, and both parts of the floor are one surface. The denoiser
//! therefore averages two pixels only when each lies within half of the
//! other's occluder distance, which is short under the furniture
//! (`opaque_filter.wesl`).
//!
//! This test renders a board 8 cm above a floor under a uniform sky
//! (`Subject::LowBoard`) from 4 m. It measures the mean luminance of three
//! bands of the floor between x = -1 m and x = 1 m, in the realtime image
//! with the denoiser, in the realtime image without it
//! (`SolarikDenoising::Raw`), each the mean of 120 frames, and in the
//! reference path tracer at 2,048 samples per pixel:
//!
//! - 8 cm to 30 cm behind the board's front edge, the denoised image is
//!   between 0.85 and 1.2 times the image without the denoiser;
//! - 15 cm to 45 cm in front of the edge, it is between 0.95 and 1.05 times
//!   the image without the denoiser;
//! - 1 m to 2 m in front of the edge, it is between 0.95 and 1.05 times the
//!   reference.
//!
//! Measured in four runs: 1.06 to 1.08 behind the edge, 0.99 in front of it
//! and 0.99 of the reference at 1 m to 2 m. A denoiser that limits only the
//! radius of each pixel's own average measures 1.06 behind the edge and 0.92
//! in front of it. A denoiser without a limit measures 2.63 and 0.91.
//!
//! The test also prints the image without the denoiser against the
//! reference. It is 0.88 to 0.90 of the reference behind the edge and 0.87 at
//! 15 cm to 45 cm in front of it: the lighting passes render the floor within
//! 0.5 m of the board darker than the reference. This test sets no limit on
//! that difference.
use super::kitchen_sun::luminance;
use super::*;
use bevy_solarik::realtime::SolarikDenoising;
use std::ops::Range;

const SIZE: UVec2 = UVec2::new(640, 360);
/// Realtime frames rendered before the first measured frame and after each
/// change of the denoising mode.
const SETTLE: usize = 300;
/// Consecutive realtime frames averaged.
const FRAMES: usize = 120;

/// The position in the image, in pixels, of world point `point`.
fn pixel_of(view: &scene::View, point: Vec3) -> Vec2 {
    let local = view.transform.to_matrix().inverse().transform_point3(point);
    let half_height = (0.5 * view.fov_degrees.to_radians()).tan();
    let half = half_height * Vec2::new(SIZE.x as f32 / SIZE.y as f32, 1.0);
    let ndc = Vec2::new(local.x, local.y) / (-local.z * half);
    Vec2::new(0.5 + 0.5 * ndc.x, 0.5 - 0.5 * ndc.y) * SIZE.as_vec2()
}

/// Image columns and rows of the floor between x = -1 m and x = 1 m and
/// between z = `far` and z = `near`, in metres. The board's front edge is at
/// z = 0 and the floor under the board has a negative z.
fn floor_band(view: &scene::View, far: f32, near: f32) -> (Range<usize>, Range<usize>) {
    let corner = |x: f32, z: f32| pixel_of(view, Vec3::new(x, 0.0, z));
    let left = corner(-1.0, far).x.max(corner(-1.0, near).x);
    let right = corner(1.0, far).x.min(corner(1.0, near).x);
    (
        left.ceil() as usize..right.floor() as usize,
        corner(0.0, far).y.ceil() as usize..corner(0.0, near).y.floor() as usize,
    )
}

fn band_mean(image: &[f64], (columns, rows): &(Range<usize>, Range<usize>)) -> f64 {
    let count = rows.len() * columns.len();
    rows.clone()
        .flat_map(|row| {
            columns
                .clone()
                .map(move |column| row * SIZE.x as usize + column)
        })
        .map(|pixel| image[pixel])
        .sum::<f64>()
        / count as f64
}

/// Luminance of every pixel in the reference path tracer after `samples`
/// samples per pixel.
fn reference_luminance(samples: u32) -> Result<Vec<f64>> {
    let mut game = Renderer::new(&[Mode::Reference])?;
    let run = game.start(
        Subject::LowBoard,
        Mode::Reference,
        SIZE,
        17,
        Coverage::Fixed,
    )?;
    while game.sample_count(&run).unwrap_or(0) < samples {
        game.frame()?;
    }
    let count = game.sample_count(&run).ok_or("missing reference film")?;
    Ok(game
        .linear_frame(&run, count)?
        .iter()
        .map(luminance)
        .collect())
}

/// Luminance of every pixel in the realtime renderer with `denoising`: the
/// mean of `FRAMES` consecutive frames after `SETTLE` frames.
fn realtime_luminance(
    game: &mut Renderer,
    run: &CameraRun,
    denoising: SolarikDenoising,
) -> Result<Vec<f64>> {
    game.app
        .world_mut()
        .entity_mut(run.camera)
        .insert(denoising);
    for _ in 0..SETTLE {
        game.frame()?;
    }
    let mut mean = vec![0.0; (SIZE.x * SIZE.y) as usize];
    for _ in 0..FRAMES {
        game.frame()?;
        let count = game.sample_count(run).ok_or("camera not ready")?;
        for (sum, pixel) in mean.iter_mut().zip(game.linear_frame(run, count)?.iter()) {
            *sum += luminance(pixel) / FRAMES as f64;
        }
    }
    Ok(mean)
}

/// The image that a band's limits apply to as a divisor of the denoised image.
enum Base {
    WithoutDenoiser,
    Reference,
}

#[test]
#[ignore = "renders on an offscreen GPU"]
fn the_denoiser_keeps_the_floor_under_a_low_board_dark() -> Result<()> {
    let view = Subject::LowBoard.view()?;
    let reference = reference_luminance(2048)?;
    let mut game = Renderer::new(&[Mode::Realtime])?;
    let run = game.start(Subject::LowBoard, Mode::Realtime, SIZE, 17, Coverage::Fixed)?;
    let raw = realtime_luminance(&mut game, &run, SolarikDenoising::Raw)?;
    let denoised = realtime_luminance(&mut game, &run, SolarikDenoising::Spatiotemporal)?;
    game.finish(run)?;

    let bands = [
        (
            "8 cm to 30 cm behind the board's front edge",
            floor_band(&view, -0.30, -0.08),
            Base::WithoutDenoiser,
            0.85,
            1.2,
        ),
        (
            "15 cm to 45 cm in front of the board's front edge",
            floor_band(&view, 0.15, 0.45),
            Base::WithoutDenoiser,
            0.95,
            1.05,
        ),
        (
            "1 m to 2 m in front of the board's front edge",
            floor_band(&view, 1.0, 2.0),
            Base::Reference,
            0.95,
            1.05,
        ),
    ];
    let mut failures = Vec::new();
    for (name, band, base, least, most) in &bands {
        let [expected, raw, denoised] =
            [&reference, &raw, &denoised].map(|image| band_mean(image, band));
        let (ratio, base_name) = match base {
            Base::WithoutDenoiser => (denoised / raw, "the image without the denoiser"),
            Base::Reference => (denoised / expected, "the reference"),
        };
        eprintln!(
            "floor {name}: columns {:?}, rows {:?}; reference {expected:.5}, without the denoiser {raw:.5} ({:.3} of the reference), denoised {denoised:.5} ({:.3} of the reference, {:.3} of the image without the denoiser)",
            band.0,
            band.1,
            raw / expected,
            denoised / expected,
            denoised / raw
        );
        if !(*least..=*most).contains(&ratio) {
            failures.push(format!(
                "floor {name}: the denoised image is {ratio:.3} of {base_name}; the limits are {least} and {most}"
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}
