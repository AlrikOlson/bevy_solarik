use super::*;

fn mean_light(game: &mut Renderer, camera: Entity, frames: usize) -> Result<Vec3> {
    let mut total = Vec3::ZERO;
    for _ in 0..frames {
        game.frame()?;
        let image = pixels(game, camera)?;
        let sum: Vec3 = image.iter().map(|p| Vec3::new(p[0], p[1], p[2])).sum();
        total += sum / image.len() as f32;
    }
    Ok(total / frames as f32)
}

#[test]
#[ignore = "offscreen ray-lit game switching between analytic lights and mesh emitters"]
fn switching_direct_light_sources() -> Result<()> {
    let mut game = Renderer::initialize(&[Mode::Realtime], false)?;
    let world = game.app.world_mut();
    let scene = workshop(world, 3, true)?;
    scene.pose(world, 0.5);
    world
        .get_mut::<FogVolume>(scene.fog)
        .unwrap()
        .density_factor = 0.0;
    let camera = furnace_camera(world, UVec2::new(160, 90), Vec3::Z * 3.0, true);
    let finish_startup = |game: &mut Renderer| -> Result<()> {
        for _ in 0..20 {
            game.frame()?;
        }
        Ok(())
    };
    finish_startup(&mut game)?;
    let original = mean_light(&mut game, camera, 8)?;
    let same_energy = |sample: Vec3, tolerance: f32| {
        let relative = ((sample - original) / original).abs().max_element();
        assert!(
            relative < tolerance,
            "visible energy changed by {relative}, {original:?} to {sample:?}"
        );
    };
    // A nearly dark fourth lamp switches to general resampling with the same illumination.
    let fourth = game
        .app
        .world_mut()
        .spawn((
            PointLight {
                intensity: 1e-6,
                color: Color::linear_rgb(0.0, 0.0, 1.0),
                radius: 0.04,
                ..default()
            },
            Transform::from_xyz(-0.6, 0.35, 0.75),
        ))
        .id();
    same_energy(mean_light(&mut game, camera, 1)?, 0.035);
    same_energy(mean_light(&mut game, camera, 8)?, 0.025);
    game.app
        .world_mut()
        .get_mut::<PointLight>(fourth)
        .unwrap()
        .intensity = 2000.0;
    let lit = mean_light(&mut game, camera, 4)?;
    assert!(
        lit.z > original.z * 1.2,
        "fourth light did not reach the receiver: {lit:?}"
    );
    game.app.world_mut().despawn(fourth);
    same_energy(mean_light(&mut game, camera, 1)?, 0.035);
    // A mesh emitter must also select the general path, even with the same three lamps.
    let material = game
        .app
        .world()
        .get::<MeshMaterial3d<StandardMaterial>>(scene.door)
        .unwrap()
        .0
        .clone();
    game.app
        .world_mut()
        .resource_mut::<Assets<StandardMaterial>>()
        .get_mut(&material)
        .unwrap()
        .emissive = LinearRgba::rgb(1e-6, 0.0, 0.0);
    same_energy(mean_light(&mut game, camera, 8)?, 0.025);
    game.app
        .world_mut()
        .resource_mut::<Assets<StandardMaterial>>()
        .get_mut(&material)
        .unwrap()
        .emissive = LinearRgba::BLACK;
    same_energy(mean_light(&mut game, camera, 1)?, 0.035);
    let view = game.render_entity(camera).unwrap();
    assert!(completed_frames(game.app.sub_app(RenderApp).world(), view).unwrap_or(0) >= 48);
    Ok(())
}
