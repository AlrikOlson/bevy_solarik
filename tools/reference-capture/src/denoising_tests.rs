//! Exercise the game's camera path, including switches that leave its target allocation intact.
use super::*;
use bevy_solarik::realtime::{SolarikDenoising, graphics_debug::denoised_diffuse};

/// The view of the denoiser's filtered diffuse light and the largest number
/// of frames that one of its pixels averages.
fn history(
    renderer: &Renderer,
    camera: Entity,
) -> Result<(bevy::render::render_resource::TextureViewId, f32)> {
    let view = renderer.render_entity(camera).ok_or("missing camera")?;
    let signal = denoised_diffuse(renderer.app.sub_app(RenderApp).world(), view)
        .ok_or("missing denoised diffuse light")?;
    let pixels = read_texture(&renderer.device, &renderer.queue, signal.texture())
        .map_err(|e| format!("denoiser history readback: {e}"))?;
    let count = pixels.iter().map(|p| p[3]).fold(0.0, f32::max);
    Ok((signal.id(), count))
}

#[test]
#[ignore = "requires a full offscreen ray-query adapter"]
fn denoising_follows_the_camera_and_rejects_stale_radiance() -> Result<()> {
    let mut renderer = Renderer::new(&[Mode::Realtime])?;
    let run = renderer.start(
        Subject::KitchenCounter,
        Mode::Realtime,
        UVec2::new(160, 90),
        17,
        Coverage::Fixed,
    )?;
    let view = renderer.render_entity(run.camera).ok_or("missing camera")?;
    let settle = |renderer: &mut Renderer| -> Result<()> {
        for _ in 0..12 {
            renderer.frame()?;
        }
        Ok(())
    };
    settle(&mut renderer)?;
    assert!(
        history(&renderer, run.camera)?.1 > 2.0,
        "stationary geometry retains accepted histories"
    );

    renderer
        .app
        .world_mut()
        .entity_mut(run.camera)
        .insert(SolarikDenoising::Raw);
    renderer.frame()?;
    assert!(denoised_diffuse(renderer.app.sub_app(RenderApp).world(), view).is_none());
    renderer
        .app
        .world_mut()
        .entity_mut(run.camera)
        .insert(SolarikDenoising::Spatiotemporal);
    renderer.frame()?;
    let (restored, first) = history(&renderer, run.camera)?;
    assert_eq!(first, 1.0, "new filtering starts with the current frame");
    renderer.frame()?;
    let (alternate, _) = history(&renderer, run.camera)?;
    assert_ne!(restored, alternate);
    settle(&mut renderer)?;
    renderer
        .app
        .world_mut()
        .entity_mut(run.camera)
        .insert(SolarikSamplingSeed(811));
    renderer.frame()?;
    let (reseeded, count) = history(&renderer, run.camera)?;
    assert_eq!(count, 1.0);
    renderer.frame()?;
    let (following, _) = history(&renderer, run.camera)?;
    assert_ne!(reseeded, following);
    assert!(
        [reseeded, following]
            .iter()
            .all(|view| [restored, alternate].contains(view)),
        "both history allocations survive a seed change"
    );

    settle(&mut renderer)?;
    // A scene lighting edit and a camera cut after a bright history.
    {
        let mut materials = renderer
            .app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>();
        for (_, m) in materials.iter_mut() {
            m.emissive = LinearRgba::BLACK;
        }
    }
    renderer
        .app
        .world_mut()
        .get_mut::<SolarikLighting>(run.camera)
        .ok_or("missing camera lighting")?
        .reset = true;
    renderer.frame()?;
    assert_eq!(history(&renderer, run.camera)?.1, 1.0);
    let image = renderer
        .linear_frame(&run, 1)
        .map_err(|e| format!("lights-out camera readback: {e}"))?;
    let mean: f32 =
        image.iter().map(|p| p[0] + p[1] + p[2]).sum::<f32>() / (3 * image.len()) as f32;
    assert!(mean < 1e-4, "lights-out revealed stale radiance {mean}");
    renderer.finish(run)?;
    Ok(())
}
