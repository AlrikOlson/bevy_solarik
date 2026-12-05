//! Shared setup for GPU tests of the kitchen lit by its sun alone.
use super::*;

/// Image size of the sun-only kitchen tests.
pub const SIZE: UVec2 = UVec2::new(384, 216);

/// Rec. 709 luminance of a linear RGBA pixel.
pub fn luminance(pixel: &[f32; 4]) -> f64 {
    f64::from(0.2126 * pixel[0] + 0.7152 * pixel[1] + 0.0722 * pixel[2])
}

pub fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// Mean of `image` over a rectangle of pixel rows and columns of a `SIZE` image.
pub fn region_mean(
    image: &[f64],
    rows: std::ops::Range<usize>,
    columns: std::ops::Range<usize>,
) -> f64 {
    let width = SIZE.x as usize;
    let values: Vec<f64> = rows
        .flat_map(|row| {
            columns
                .clone()
                .map(move |column| image[row * width + column])
        })
        .collect();
    mean(&values)
}

/// Adds the kitchen sun and switches off every emissive material, so the sun
/// is the only light and direct light takes the analytic path.
pub fn light_with_sun_only(world: &mut World) -> Result<()> {
    scene::kitchen::add_sun(world)?;
    for (_, material) in world.resource_mut::<Assets<StandardMaterial>>().iter_mut() {
        material.emissive = LinearRgba::BLACK;
    }
    Ok(())
}

/// Luminance image of the sun-only kitchen in the reference path tracer after
/// `samples` samples per pixel, and the linear RGBA image.
pub fn reference_image(samples: u32) -> Result<(Vec<f64>, Vec<[f32; 4]>)> {
    let mut game = Renderer::new(&[Mode::Reference])?;
    let run = game.start(Subject::Kitchen, Mode::Reference, SIZE, 17, Coverage::Fixed)?;
    light_with_sun_only(game.app.world_mut())?;
    while game.sample_count(&run).unwrap_or(0) < samples {
        game.frame()?;
    }
    let count = game.sample_count(&run).ok_or("missing reference film")?;
    let image = game.linear_frame(&run, count)?;
    Ok((image.iter().map(luminance).collect(), image))
}
