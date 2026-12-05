use super::*;
use bevy::{
    asset::RenderAssetUsages,
    render::render_resource::{Extent3d, TextureDimension},
};

/// Mean Rec. 709 luminance of the linear camera image after 30 settled frames.
fn settled_luminance(game: &mut Renderer, run: &CameraRun) -> Result<f64> {
    for _ in 0..30 {
        game.frame()?;
    }
    let count = game.sample_count(run).ok_or("camera not ready")?;
    let image = game.linear_frame(run, count)?;
    let total: f64 = image
        .iter()
        .map(|p| f64::from(0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]))
        .sum();
    Ok(total / image.len() as f64)
}

/// The kitchen has solid glass and water and untextured materials. With its
/// emissive panels switched off, its sun is the only light, so direct light
/// takes the analytic path (at most three lights, no emissive meshes). A 1x1
/// white base-colour texture on the counter multiplies its colour by 1, but it
/// selects the textured shader variant. On Metal that variant, compiled without
/// loop bounding, returned zero energy for every direct-light sample.
#[test]
#[ignore = "renders the kitchen twice on an offscreen GPU"]
fn a_white_texture_keeps_the_kitchen_direct_light() -> Result<()> {
    let size = UVec2::new(384, 216);
    let mut game = Renderer::new(&[Mode::Realtime])?;
    let run = game.start(Subject::Kitchen, Mode::Realtime, size, 17, Coverage::Fixed)?;
    let world = game.app.world_mut();
    scene::kitchen::add_sun(world)?;
    for (_, material) in world.resource_mut::<Assets<StandardMaterial>>().iter_mut() {
        material.emissive = LinearRgba::BLACK;
    }
    let untextured = settled_luminance(&mut game, &run)?;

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
    let textured = settled_luminance(&mut game, &run)?;

    let ratio = textured / untextured;
    eprintln!(
        "Kitchen mean luminance: untextured {untextured:.5}, textured {textured:.5}, ratio {ratio:.3}"
    );
    assert!(
        (0.9..1.1).contains(&ratio),
        "a white counter texture changed the mean luminance by a factor of {ratio:.3}"
    );
    Ok(())
}
