//! When one pixel covers at most 0.00125 radians, the realtime renderer
//! traces lighting rays for one pixel of each 2 x 2, 3 x 3 or 4 x 4 pixel
//! cell. The traced position in the cell changes every frame, and the other
//! pixels copy the lighting of a traced pixel. The denoiser blends each
//! traced pixel with the lighting stored in the previous frame. This test
//! renders the reflection of a light on rough metal at the three cell widths
//! and requires the denoised reflection to be centred within 1 pixel of the
//! reflection rendered without the denoiser, where every pixel traces its
//! own rays. Before this test the denoised reflection lay 4 to 6 pixels to
//! one side.
use super::kitchen_sun::luminance;
use super::*;
use bevy::math::DVec2;
use bevy_solarik::realtime::SolarikDenoising;

const SIZE: UVec2 = UVec2::new(640, 360);
/// Realtime frames averaged after 30 frames to settle. The traced position
/// in a cell repeats every 4, 9 or 16 frames; 288 frames hold a whole number
/// of each period, so every pixel is traced equally often.
const FRAMES: usize = 288;

/// Mean luminance, and the luminance-weighted mean pixel position, of the
/// mean of `FRAMES` realtime frames.
fn reflection(index: usize, denoising: SolarikDenoising) -> Result<(f64, DVec2)> {
    let mut game = Renderer::new(&[Mode::Realtime])?;
    game.denoising = denoising;
    let run = game.start(
        Subject::GlossyFloor(index),
        Mode::Realtime,
        SIZE,
        17,
        Coverage::Fixed,
    )?;
    for _ in 0..30 {
        game.frame()?;
    }
    let mut image = vec![0.0f64; (SIZE.x * SIZE.y) as usize];
    for _ in 0..FRAMES {
        game.frame()?;
        let count = game.sample_count(&run).ok_or("camera not ready")?;
        for (total, pixel) in image.iter_mut().zip(game.linear_frame(&run, count)?) {
            *total += luminance(&pixel) / FRAMES as f64;
        }
    }
    let total: f64 = image.iter().sum();
    let centre = image
        .iter()
        .enumerate()
        .map(|(i, value)| {
            let (x, y) = (i % SIZE.x as usize, i / SIZE.x as usize);
            DVec2::new(x as f64, y as f64) * *value
        })
        .sum::<DVec2>()
        / total;
    Ok((total / image.len() as f64, centre))
}

#[test]
#[ignore = "renders on an offscreen GPU"]
fn denoised_lighting_stays_in_place_when_one_pixel_per_cell_is_traced() -> Result<()> {
    let mut failures = Vec::new();
    for (index, fov) in scene::GLOSSY_FLOOR_FOVS.iter().enumerate() {
        let (raw_mean, raw_centre) = reflection(index, SolarikDenoising::Raw)?;
        let (mean, centre) = reflection(index, SolarikDenoising::Spatiotemporal)?;
        let shift = centre - raw_centre;
        eprintln!(
            "{fov} degrees: raw mean {raw_mean:.4} centre ({:.2}, {:.2}); denoised mean {mean:.4} \
             centre ({:.2}, {:.2}); shift ({:.2}, {:.2}) pixels",
            raw_centre.x, raw_centre.y, centre.x, centre.y, shift.x, shift.y
        );
        if raw_mean < 0.01 {
            failures.push(format!("{fov} degrees: the reflection is missing"));
        }
        if shift.abs().max_element() > 1.0 {
            failures.push(format!(
                "{fov} degrees: the denoised reflection is ({:.2}, {:.2}) pixels from the raw one",
                shift.x, shift.y
            ));
        }
        if (mean / raw_mean - 1.0).abs() > 0.03 {
            failures.push(format!(
                "{fov} degrees: denoised mean luminance is {:.3} of the raw mean",
                mean / raw_mean
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}
