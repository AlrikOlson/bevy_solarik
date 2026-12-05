use super::*;
use bevy::{
    asset::RenderAssetUsages,
    render::render_resource::{Extent3d, TextureDimension},
};
use std::ops::Range;

const SIZE: UVec2 = UVec2::new(384, 216);
/// Frames whose per-pixel median forms one measurement. In the kitchen, about
/// one realtime frame in five has a single pixel inside the water glass that is
/// 100 to 1,000 times brighter than the mean; one such pixel raises the mean of
/// a 384 x 216 frame by up to 39%. A median over 9 frames removes a bright
/// pixel that appears in at most 4 of them.
const MEDIAN_FRAMES: usize = 9;
/// The lit counter left of the glass, in pixels of the 384 x 216 image. Direct
/// sunlight and diffuse bounce light reach it; light focused by the glass does not.
const COUNTER_ROWS: Range<usize> = 150..216;
const COUNTER_COLUMNS: Range<usize> = 0..140;
/// Reference samples per pixel. The counter's mean luminance at 1,024 samples
/// differs from its mean at 16,384 samples by 0.2%.
const REFERENCE_SAMPLES: u32 = 1024;

fn luminance(pixel: &[f32; 4]) -> f64 {
    f64::from(0.2126 * pixel[0] + 0.7152 * pixel[1] + 0.0722 * pixel[2])
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// Mean luminance of the counter region of a luminance image.
fn counter_mean(image: &[f64]) -> f64 {
    let width = SIZE.x as usize;
    let counter: Vec<f64> = COUNTER_ROWS
        .flat_map(|row| COUNTER_COLUMNS.map(move |column| image[row * width + column]))
        .collect();
    mean(&counter)
}

/// Per-pixel median Rec. 709 luminance of the linear camera image over
/// `MEDIAN_FRAMES` frames, after 30 frames to settle.
fn median_luminance(game: &mut Renderer, run: &CameraRun) -> Result<Vec<f64>> {
    for _ in 0..30 {
        game.frame()?;
    }
    let mut frames = Vec::with_capacity(MEDIAN_FRAMES);
    for _ in 0..MEDIAN_FRAMES {
        game.frame()?;
        let count = game.sample_count(run).ok_or("camera not ready")?;
        let image = game.linear_frame(run, count)?;
        frames.push(image.iter().map(luminance).collect::<Vec<_>>());
    }
    let mut column = Vec::with_capacity(MEDIAN_FRAMES);
    Ok((0..frames[0].len())
        .map(|i| {
            column.clear();
            column.extend(frames.iter().map(|frame| frame[i]));
            column.sort_by(f64::total_cmp);
            column[MEDIAN_FRAMES / 2]
        })
        .collect())
}

/// Lights the kitchen with its sun only.
fn light_with_sun_only(world: &mut World) -> Result<()> {
    scene::kitchen::add_sun(world)?;
    for (_, material) in world.resource_mut::<Assets<StandardMaterial>>().iter_mut() {
        material.emissive = LinearRgba::BLACK;
    }
    Ok(())
}

/// Mean luminance of the counter region in the reference path tracer.
fn reference_counter_luminance() -> Result<f64> {
    let mut game = Renderer::new(&[Mode::Reference])?;
    let run = game.start(Subject::Kitchen, Mode::Reference, SIZE, 17, Coverage::Fixed)?;
    light_with_sun_only(game.app.world_mut())?;
    while game.sample_count(&run).unwrap_or(0) < REFERENCE_SAMPLES {
        game.frame()?;
    }
    let count = game.sample_count(&run).ok_or("missing reference film")?;
    let image = game.linear_frame(&run, count)?;
    Ok(counter_mean(
        &image.iter().map(luminance).collect::<Vec<_>>(),
    ))
}

/// The kitchen has solid glass and water and untextured materials. With its
/// emissive panels switched off, its sun is the only light, so direct light
/// takes the analytic path (at most three lights, no emissive meshes). A 1x1
/// white base-colour texture on the counter multiplies its colour by 1, but it
/// selects the textured shader variant. On Metal that variant, compiled without
/// loop bounding, returned zero energy for every direct-light sample.
///
/// The test compares the per-pixel median images before and after the texture
/// is added, and the textured counter with the reference path tracer.
#[test]
#[ignore = "renders the kitchen twice on an offscreen GPU and once in the reference path tracer"]
fn a_white_texture_keeps_the_kitchen_direct_light() -> Result<()> {
    let mut game = Renderer::new(&[Mode::Realtime])?;
    let run = game.start(Subject::Kitchen, Mode::Realtime, SIZE, 17, Coverage::Fixed)?;
    light_with_sun_only(game.app.world_mut())?;
    let untextured = median_luminance(&mut game, &run)?;

    let world = game.app.world_mut();
    let white = world.resource_mut::<Assets<Image>>().add(Image::new_fill(
        Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        &[255, 255, 255, 255],
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    ));
    let counter = world
        .query::<(&Name, &MeshMaterial3d<StandardMaterial>)>()
        .iter(world)
        .find(|(name, _)| name.as_str() == "Stone counter")
        .map(|(_, material)| material.id())
        .ok_or("the kitchen has no stone counter")?;
    world
        .resource_mut::<Assets<StandardMaterial>>()
        .get_mut(counter)
        .ok_or("the counter material is missing")?
        .base_color_texture = Some(white);
    let textured = median_luminance(&mut game, &run)?;
    drop(game);
    let reference = reference_counter_luminance()?;

    let ratio = mean(&textured) / mean(&untextured);
    let counter_ratio = counter_mean(&textured) / reference;
    eprintln!(
        "Kitchen median luminance: untextured {:.5}, textured {:.5}, ratio {ratio:.3}; textured counter {:.5}, reference {reference:.5}, ratio {counter_ratio:.3}",
        mean(&untextured),
        mean(&textured),
        counter_mean(&textured),
    );
    assert!(
        (0.95..1.05).contains(&ratio),
        "a white counter texture changed the median luminance by a factor of {ratio:.3}"
    );
    assert!(
        (0.95..1.05).contains(&counter_ratio),
        "the textured counter is {counter_ratio:.3} times the reference path tracer"
    );
    Ok(())
}
