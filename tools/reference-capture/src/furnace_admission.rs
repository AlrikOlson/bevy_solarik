//! GPU pipeline inventory and texture lifetime checks for the offscreen furnace.
use super::*;
use crate::capture::volume_tests::smoke_texture;

/// Pipeline-cache entries appended since the previous completed frame.
pub(super) fn new_pipelines(game: &Renderer, previous: usize) -> Vec<serde_json::Value> {
    let cache = game
        .app
        .sub_app(RenderApp)
        .world()
        .resource::<PipelineCache>();
    cache
        .pipelines()
        .skip(previous)
        .map(|p| {
            let label = match &p.descriptor {
                PipelineDescriptor::RenderPipelineDescriptor(d) => &d.label,
                PipelineDescriptor::ComputePipelineDescriptor(d) => &d.label,
                PipelineDescriptor::MeshPipelineDescriptor(d) => &d.label,
            };
            let state = match &p.state {
                CachedPipelineState::Ok(_) => "ready",
                CachedPipelineState::Queued => "queued",
                CachedPipelineState::Creating(_) => "creating",
                CachedPipelineState::Err(_) => "error",
            };
            json!({"label":label.as_deref(), "state":state})
        })
        .collect()
}

#[test]
#[ignore = "offscreen GPU check for two cameras and late density textures"]
fn fog_pipeline_residency() -> Result<()> {
    let mut game = Renderer::initialize(&[], false)?;
    let world = game.app.world_mut();
    let scene = workshop(world, 1, false)?;
    let size = UVec2::new(96, 54);
    let eye = Vec3::new(0.0, 0.0, 3.0);
    let main = furnace_camera(world, size, eye, false);
    let spectator = furnace_camera(world, size, eye, false);
    scene.pose(world, 0.5);
    let handle = world.resource::<Assets<Image>>().reserve_handle();
    world
        .get_mut::<FogVolume>(scene.fog)
        .unwrap()
        .density_texture = Some(handle.clone());
    let settle = |game: &mut Renderer| -> Result<()> {
        for _ in 0..8 {
            game.frame()?;
        }
        Ok(())
    };
    settle(&mut game)?;
    let clear = pixels(&game, spectator)?;
    let sampled_depth = |game: &Renderer, camera| -> bool {
        let view = game.render_entity(camera).unwrap();
        let camera = game
            .app
            .sub_app(RenderApp)
            .world()
            .get::<Camera3d>(view)
            .unwrap();
        camera.depth_texture_usages.0 & TextureUsages::TEXTURE_BINDING.bits() != 0
    };
    let spectator_depth = sampled_depth(&game, spectator);
    let fog = VolumetricFog {
        jitter: 0.0,
        ambient_intensity: 0.0,
        ..default()
    };
    game.app
        .world_mut()
        .entity_mut(main)
        .insert((fog, FogScattering::Single));
    settle(&mut game)?;
    let pending = pixels(&game, main)?;
    assert_ne!(pending, clear, "the pending image must draw uniform fog");
    assert_eq!(clear, pixels(&game, spectator)?);
    assert!(sampled_depth(&game, main));
    assert_eq!(sampled_depth(&game, spectator), spectator_depth);

    let fog_pipelines = |game: &Renderer| {
        new_pipelines(game, 0)
            .into_iter()
            .filter(|p| {
                p["label"]
                    .as_str()
                    .is_some_and(|l| l.starts_with("volumetric fog "))
            })
            .count()
    };
    assert_eq!(fog_pipelines(&game), 2);
    game.app
        .world_mut()
        .get_mut::<FogVolume>(scene.fog)
        .unwrap()
        .density_texture = None;
    game.frame()?;
    assert_eq!(pending, pixels(&game, main)?);
    game.app
        .world_mut()
        .get_mut::<FogVolume>(scene.fog)
        .unwrap()
        .density_texture = Some(handle.clone());
    game.app
        .world_mut()
        .resource_mut::<Assets<Image>>()
        .insert(handle.id(), smoke_texture(true))?;
    settle(&mut game)?;
    let dense = pixels(&game, main)?;
    assert_ne!(pending, dense);
    assert_eq!(fog_pipelines(&game), 4);

    game.app
        .world_mut()
        .resource_mut::<Assets<Image>>()
        .insert(handle.id(), smoke_texture(false))?;
    settle(&mut game)?;
    assert_ne!(dense, pixels(&game, main)?);
    assert_eq!(
        fog_pipelines(&game),
        5,
        "the sparse eye march reuses the textured injection pass"
    );

    let absorber = game
        .app
        .world_mut()
        .spawn((
            FogVolume {
                scattering: 0.0,
                absorption: 1.0,
                ..default()
            },
            Transform::from_scale(VOLUME),
        ))
        .id();
    settle(&mut game)?;
    let mixed = pixels(&game, main)?;
    assert_eq!(fog_pipelines(&game), 6);
    game.app
        .world_mut()
        .get_mut::<FogVolume>(scene.fog)
        .unwrap()
        .density_factor = 0.0;
    game.frame()?;
    let absorbing = pixels(&game, main)?;
    assert_ne!(mixed, absorbing);
    assert_ne!(absorbing, clear);
    assert_eq!(clear, pixels(&game, spectator)?);

    game.app
        .world_mut()
        .entity_mut(main)
        .remove::<VolumetricFog>();
    game.app
        .world_mut()
        .entity_mut(spectator)
        .insert((fog, FogScattering::SecondOrder));
    game.app.world_mut().despawn(absorber);
    scene.pose(game.app.world_mut(), 0.5);
    settle(&mut game)?;
    assert_eq!(clear, pixels(&game, main)?);
    assert_ne!(clear, pixels(&game, spectator)?);
    Ok(())
}
