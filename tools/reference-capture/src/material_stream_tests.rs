//! A visible painted prop competes with a streamed material library.
use super::*;
use bevy::{
    asset::RenderAssetUsages,
    math::Affine3A,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};
use bevy_solarik::{
    SolarikCameraStatus,
    scene::{
        MaterialTextureCapacity, RaytracingAssembly3d, RaytracingAssemblyPart, RaytracingMesh3d,
        SceneMaterialResidency,
    },
};

fn chip(rgba: [u8; 4]) -> Image {
    Image::new_fill(
        Extent3d::default(),
        TextureDimension::D2,
        &rgba,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    )
}

fn residency(game: &Renderer, camera: Entity) -> SceneMaterialResidency {
    game.app
        .world()
        .get::<SolarikCameraStatus>(camera)
        .unwrap()
        .latest()
        .unwrap()
        .material_residency
}

#[test]
#[ignore = "requires a headless ray-query device with the game's full descriptor layout"]
fn active_materials_survive_streaming_and_device_capacity() -> Result<()> {
    let mut game = Renderer::new(&[Mode::Realtime])?;
    let size = UVec2::new(320, 180);
    let run = game.start(
        Subject::ActorBaked,
        Mode::Realtime,
        size,
        17,
        Coverage::Fixed,
    )?;
    let world = game.app.world_mut();
    let head = world.resource::<scene::actor::ActorRig>().head;
    let mesh = world.get::<RaytracingMesh3d>(head).unwrap().0.clone();
    let material = world
        .get::<MeshMaterial3d<StandardMaterial>>(head)
        .unwrap()
        .0
        .clone();
    let paint = world
        .resource_mut::<Assets<Image>>()
        .add(chip([242, 180, 100, 255]));
    world
        .resource_mut::<Assets<StandardMaterial>>()
        .get_mut(&material)
        .unwrap()
        .base_color_texture = Some(paint.clone());
    game.frame()?;
    game.frame()?;
    let camera = run.camera;
    let live = residency(&game, camera);
    assert_eq!(live.textures, 1);
    let mask = game.actor_visibility(&run)?;
    let mut parts = Vec::new();
    for i in 0..5001 {
        let world = game.app.world_mut();
        let image =
            world
                .resource_mut::<Assets<Image>>()
                .add(chip([i as u8, (i >> 8) as u8, 90, 255]));
        let material = world
            .resource_mut::<Assets<StandardMaterial>>()
            .add(StandardMaterial {
                base_color_texture: Some(image),
                ..default()
            });
        parts.push(RaytracingAssemblyPart {
            mesh: mesh.clone(),
            material,
            transform: Affine3A::from_translation(Vec3::new(
                100.0 + (i % 100) as f32,
                1.0,
                -5.0 - (i / 100) as f32,
            )),
        });
    }
    game.frame()?;
    assert_eq!(
        residency(&game, camera),
        live,
        "unreferenced library entered the ray scene"
    );
    let assembly = RaytracingAssembly3d::new(parts);
    let entity = game.app.world_mut().spawn(assembly.clone()).id();
    game.frame()?;
    let full = residency(&game, camera);
    assert_eq!(full.textures, 5000);
    assert_eq!(full.deferred_materials, 2);
    assert_eq!(
        full.capacity,
        Some(MaterialTextureCapacity::Textures {
            requested: 5002,
            limit: 5000
        })
    );
    assert!(
        game.actor_visibility(&run)? == mask,
        "overload changed an already published prop"
    );
    game.app
        .world_mut()
        .entity_mut(entity)
        .insert(Visibility::Hidden);
    game.frame()?;
    assert_eq!(residency(&game, camera), live);
    assert!(game.actor_visibility(&run)? == mask);
    game.app
        .world_mut()
        .entity_mut(entity)
        .insert(Visibility::Inherited);
    game.frame()?;
    assert_eq!(residency(&game, camera), full);
    assert_eq!(
        game.app
            .world()
            .get::<MeshMaterial3d<StandardMaterial>>(head)
            .unwrap()
            .id(),
        material.id()
    );
    assert_eq!(
        game.app
            .world()
            .resource::<Assets<StandardMaterial>>()
            .get(&material)
            .unwrap()
            .base_color_texture
            .as_ref()
            .unwrap()
            .id(),
        paint.id()
    );
    // A resize needs a new texture view even when every raster binding slab is in use.
    let world = game.app.world_mut();
    world.entity_mut(entity).insert(Visibility::Hidden);
    {
        let mut materials = world.resource_mut::<Assets<StandardMaterial>>();
        let mut face = materials.get_mut(&material).unwrap();
        face.emissive_texture = Some(paint.clone());
        face.emissive = LinearRgba::rgb(2.0, 2.0, 2.0);
    }
    game.frame()?;
    game.app
        .world_mut()
        .resource_mut::<Assets<Image>>()
        .insert(
            paint.id(),
            authored_paint(32, [8, 14, 250, 255], [8, 14, 250, 255]),
        )?;
    game.frame()?;
    let pixels = game.linear_frame(&run, 0)?;
    for path in [0, 1] {
        let rgb = mean_face(&pixels, &mask, path);
        assert!(
            rgb[2] > 2.0 * rgb[0],
            "resized paint under descriptor pressure on path {path}: {rgb:?}"
        );
    }
    Ok(())
}

fn authored_paint(edge: u32, near: [u8; 4], far: [u8; 4]) -> Image {
    let mut image = chip(near);
    image.texture_descriptor.size.width = edge;
    image.texture_descriptor.size.height = edge;
    image.texture_descriptor.mip_level_count = edge.ilog2() + 1;
    let data = image.data.as_mut().unwrap();
    data.clear();
    for level in 0..=edge.ilog2() {
        let width = edge >> level;
        let color = if width > 16 { near } else { far };
        for _ in 0..width * width {
            data.extend_from_slice(&color);
        }
    }
    image
}

fn resident_image<'a>(game: &'a Renderer, paint: &Handle<Image>) -> &'a GpuImage {
    game.app
        .sub_app(RenderApp)
        .world()
        .resource::<RenderAssets<GpuImage>>()
        .get(paint)
        .unwrap()
}

fn streamed_bytes(game: &Renderer) -> usize {
    game.app
        .sub_app(RenderApp)
        .world()
        .resource::<bevy::render::texture::ImageUploads>()
        .streamed_bytes
}

fn mean_face(pixels: &[[f32; 4]], masks: &[u8], path: usize) -> [f32; 3] {
    let mut sum = Vec3::ZERO;
    let mut n = 0;
    for (p, mask) in pixels.iter().zip(masks.as_chunks::<4>().0) {
        if mask[path] == 1 {
            sum += Vec3::new(p[0], p[1], p[2]);
            n += 1;
        }
    }
    assert!(n > 50, "missing face on path {path}");
    (sum / n as f32).to_array()
}

#[test]
#[ignore = "requires offscreen Metal or Vulkan ray queries"]
fn coarse_paint_survives_partial_uploads_edits_and_eviction() -> Result<()> {
    use bevy::render::render_asset::RenderAssetBytesPerFrame;
    use bevy_solarik::scene::StreamedImageAssets;
    let mut game = Renderer::new(&[Mode::Realtime])?;
    let run = game.start(
        Subject::ActorBaked,
        Mode::Realtime,
        UVec2::new(320, 180),
        17,
        Coverage::Fixed,
    )?;
    let masks = game.actor_visibility(&run)?;
    let red = [254, 1, 1, 255];
    let green = [1, 254, 1, 255];
    let blue = [1, 1, 254, 255];
    let world = game.app.world_mut();
    let head = world.resource::<scene::actor::ActorRig>().head;
    let face = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial::default());
    world.entity_mut(head).insert(MeshMaterial3d(face.clone()));
    let paint = world
        .resource_mut::<Assets<Image>>()
        .add(authored_paint(256, red, green));
    world
        .resource_mut::<StreamedImageAssets>()
        .0
        .insert(paint.id());
    const BUDGET: usize = 8192;
    world.insert_resource(RenderAssetBytesPerFrame::new(BUDGET));
    game.frame()?;
    assert_eq!(resident_image(&game, &paint).size_2d(), UVec2::splat(16));
    assert_eq!(streamed_bytes(&game), 1364);
    assert_eq!(
        &read_mip_rows(
            &game.device,
            &game.queue,
            &resident_image(&game, &paint).texture,
            4,
            0,
            0
        )?[..4],
        &green
    );
    game.frame()?;
    assert_eq!(streamed_bytes(&game), 0);
    {
        let world = game.app.world_mut();
        let mut materials = world.resource_mut::<Assets<StandardMaterial>>();
        let mut mat = materials.get_mut(&face).unwrap();
        mat.emissive = LinearRgba::rgb(4.0, 4.0, 4.0);
        mat.emissive_texture = Some(paint.clone());
        mat.base_color = Color::BLACK;
    }
    let mut written = 0;
    let mut coarse_rgb = [0.0; 3];
    for _ in 0..48 {
        game.frame()?;
        let sent = streamed_bytes(&game);
        assert!(sent <= BUDGET);
        written += sent;
        if resident_image(&game, &paint).size_2d().x == 256 {
            break;
        }
        if game.sample_count(&run).is_some() {
            coarse_rgb = mean_face(&game.linear_frame(&run, 0)?, &masks, 0);
        }
    }
    assert_eq!(written, 349_524);
    assert_eq!(resident_image(&game, &paint).size_2d().x, 256);
    assert!(
        coarse_rgb[1] > 2.0 * coarse_rgb[0],
        "coarse raster paint {coarse_rgb:?}"
    );
    let rgb = mean_face(&game.linear_frame(&run, 0)?, &masks, 0);
    assert!(
        rgb[0] > rgb[1] * 2.0,
        "full raster paint on publication frame {rgb:?}"
    );
    for (level, expected) in [(0, red), (4, green), (8, green)] {
        let bytes = read_mip_rows(
            &game.device,
            &game.queue,
            &resident_image(&game, &paint).texture,
            4,
            level,
            0,
        )?;
        assert!(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .all(|pixel| pixel == &expected)
        );
    }
    let world = game.app.world_mut();
    world.insert_resource(RenderAssetBytesPerFrame::new(0));
    world
        .resource_mut::<Assets<Image>>()
        .insert(paint.id(), authored_paint(256, green, blue))?;
    game.frame()?;
    assert_eq!(streamed_bytes(&game), 0);
    assert_eq!(resident_image(&game, &paint).size_2d().x, 256);
    game.app
        .world_mut()
        .insert_resource(RenderAssetBytesPerFrame::new(BUDGET));
    game.frame()?;
    let pixels = game.linear_frame(&run, 0)?;
    for path in [0, 1] {
        let edited = mean_face(&pixels, &masks, path);
        assert!(
            edited[2] > edited[0] * 2.0,
            "first edited paint on path {path}: {edited:?}"
        );
    }
    let view = game.render_entity(run.camera).unwrap();
    let signal = bevy_solarik::realtime::graphics_debug::denoised_signal(
        game.app.sub_app(RenderApp).world(),
        view,
    )
    .unwrap();
    let history = read_texture(&game.device, &game.queue, signal.texture())?;
    let max_history = history
        .iter()
        .zip(masks.as_chunks::<4>().0)
        .filter(|(_, m)| m[0] == 1)
        .map(|(p, _)| p[3])
        .fold(0.0_f32, f32::max);
    assert_eq!(
        max_history, 0.0,
        "emissive paint must keep its native texture"
    );
    let sleeve = history
        .iter()
        .zip(masks.as_chunks::<4>().0)
        .filter(|(_, m)| m[0] == 2)
        .map(|(p, _)| p[3])
        .fold(0.0_f32, f32::max);
    assert_eq!(
        sleeve, 1.0,
        "the diffuse receiver inherited lighting from the previous emitter"
    );
    game.frame()?;
    assert_eq!(streamed_bytes(&game), BUDGET);
    // A second save supersedes the private transfer, keeping the same game material and image handle.
    game.app
        .world_mut()
        .resource_mut::<Assets<Image>>()
        .insert(paint.id(), authored_paint(64, blue, red))?;
    for _ in 0..5 {
        game.frame()?;
    }
    assert_eq!(resident_image(&game, &paint).size_2d().x, 64);
    let last = read_mip_rows(
        &game.device,
        &game.queue,
        &resident_image(&game, &paint).texture,
        4,
        0,
        0,
    )?;
    assert!(last.as_chunks::<4>().0.iter().all(|pixel| pixel == &blue));
    game.app
        .world_mut()
        .entity_mut(head)
        .insert(Visibility::Hidden);
    game.frame()?;
    assert_eq!(resident_image(&game, &paint).size_2d().x, 16);
    assert_eq!(streamed_bytes(&game), 0);
    assert_eq!(
        game.app
            .world()
            .resource::<Assets<StandardMaterial>>()
            .get(&face)
            .unwrap()
            .emissive_texture
            .as_ref()
            .unwrap()
            .id(),
        paint.id()
    );
    let world = game.app.world_mut();
    world
        .resource_mut::<StreamedImageAssets>()
        .0
        .remove(&paint.id());
    world.insert_resource(RenderAssetBytesPerFrame::default());
    game.frame()?;
    assert_eq!(resident_image(&game, &paint).size_2d().x, 64);
    let old_revision = resident_image(&game, &paint).content_revision;
    game.app
        .world_mut()
        .resource_mut::<Assets<Image>>()
        .insert(paint.id(), authored_paint(64, red, blue))?;
    game.frame()?;
    assert!(resident_image(&game, &paint).content_revision > old_revision);
    for (mip, expected) in [(0, red), (2, blue), (6, blue)] {
        let bytes = read_mip_rows(
            &game.device,
            &game.queue,
            &resident_image(&game, &paint).texture,
            4,
            mip,
            0,
        )?;
        assert!(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .all(|pixel| pixel == &expected),
            "ordinary hot reload mip {mip}"
        );
    }
    Ok(())
}
