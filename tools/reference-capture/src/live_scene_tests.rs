//! A game edits the fitting-room actor through ordinary Bevy inputs.
use super::*;
use bevy_solarik::scene::{RaytracingMesh3d, RaytracingShadowOnly};
use scene::actor;

fn counts(masks: &[u8], part: u8) -> [usize; 3] {
    [0, 1, 2].map(|lane| {
        masks
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|pixel| pixel[lane] == part)
            .count()
    })
}

#[test]
#[ignore = "requires a headless ray-query adapter"]
fn hierarchy_and_shadow_only_edits_reach_both_views() -> Result<()> {
    let mut game = Renderer::new(&[Mode::Realtime])?;
    let size = UVec2::new(320, 180);
    let first = game.start(
        Subject::ActorBaked,
        Mode::Realtime,
        size,
        17,
        Coverage::Fixed,
    )?;
    let world = game.app.world_mut();
    let (head, sleeve) = {
        let rig = world.resource::<actor::ActorRig>();
        (rig.head, rig.sleeve)
    };
    let parent = world
        .spawn((Visibility::Inherited, Transform::IDENTITY))
        .id();
    world.entity_mut(head).insert(ChildOf(parent));
    game.frame()?;
    let ordinary = game.actor_visibility(&first)?;
    let face = counts(&ordinary, 1);
    let arm = counts(&ordinary, 2);
    assert!(face[0] > 100 && face[1] > 100);
    assert!(arm.into_iter().all(|n| n > 10));
    let world = game.app.world_mut();
    world
        .entity_mut(sleeve)
        .remove::<Mesh3d>()
        .insert(RaytracingShadowOnly);
    world.entity_mut(parent).insert(Visibility::Hidden);
    let second = second_camera(&mut game, &first, size, 811);
    game.frame()?;
    for view in [&first, &second] {
        let masks = game.actor_visibility(view)?;
        assert_eq!(
            counts(&masks, 1),
            [0; 3],
            "hidden face still entered the ray scene"
        );
        let shadow = counts(&masks, 2);
        assert_eq!(
            &shadow[..2],
            &[0, 0],
            "invisible caster in camera or mirror"
        );
        assert!(shadow[2] >= arm[2], "the caster lost its shadow");
    }
    game.app
        .world_mut()
        .entity_mut(head)
        .insert(Visibility::Visible);
    game.frame()?;
    let masks = game.actor_visibility(&second)?;
    assert_eq!(
        counts(&masks, 1),
        face,
        "Bevy visible child overrides a hidden parent"
    );
    let world = game.app.world_mut();
    world.entity_mut(head).insert(Visibility::Inherited);
    world.entity_mut(parent).insert(Visibility::Inherited);
    let handle = world.get::<RaytracingMesh3d>(sleeve).unwrap().0.clone();
    world
        .entity_mut(sleeve)
        .remove::<RaytracingShadowOnly>()
        .insert(Mesh3d(handle));
    game.frame()?;
    for view in [&first, &second] {
        let masks = game.actor_visibility(view)?;
        assert!(
            masks == ordinary,
            "restored camera, mirror and light rays must match the immutable control"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires a headless ray-query adapter"]
fn consecutive_mesh_saves_match_resident_actor_poses() -> Result<()> {
    let mut game = Renderer::new(&[Mode::Realtime])?;
    let size = UVec2::new(320, 180);
    let run = game.start(
        Subject::ActorBaked,
        Mode::Realtime,
        size,
        17,
        Coverage::Fixed,
    )?;
    let frames = [0, 1, 18, 30, 31, 52, 60, 61, 72, 89, 90, 91, 105, 119, 120];
    let mut expected = Vec::new();
    for frame in frames {
        actor::seek(game.app.world_mut(), frame)?;
        game.frame()?;
        let masks = game.actor_visibility(&run)?;
        assert!(
            counts(&masks, 1)[0] > 100 && counts(&masks, 2)[0] > 100,
            "immutable control lost geometry on {frame}"
        );
        expected.push(masks);
    }
    let world = game.app.world_mut();
    let (head, sleeve) = {
        let rig = world.resource::<actor::ActorRig>();
        (rig.head, rig.sleeve)
    };
    let handles =
        actor::control(world, 0)?.map(|mesh| world.resource_mut::<Assets<Mesh>>().add(mesh));
    for (entity, handle) in [head, sleeve].into_iter().zip(&handles) {
        world
            .entity_mut(entity)
            .insert((Mesh3d(handle.clone()), RaytracingMesh3d(handle.clone())));
    }
    game.frame()?;
    let mut mismatches = Vec::new();
    for (frame, reference) in frames.into_iter().zip(&expected) {
        let world = game.app.world_mut();
        for (handle, mesh) in handles.iter().zip(actor::control(world, frame)?) {
            world
                .resource_mut::<Assets<Mesh>>()
                .insert(handle.id(), mesh)?;
        }
        game.frame()?;
        let actual = game.actor_visibility(&run)?;
        let difference = actual
            .as_chunks::<4>()
            .0
            .iter()
            .zip(reference.as_chunks::<4>().0.iter())
            .filter(|(a, b)| a != b)
            .count();
        if difference > 0 {
            let render = game.app.sub_app(RenderApp).world();
            let allocator = render.resource::<bevy::render::mesh::allocator::MeshAllocator>();
            for (handle, source) in handles.iter().zip(actor::control(game.app.world(), frame)?) {
                let verts = allocator.mesh_vertex_slice(&handle.id()).unwrap();
                let expected = source.create_packed_vertex_buffer_data();
                let stride = expected.len() / source.count_vertices();
                let actual = game.buffer_bytes(
                    verts.buffer,
                    u64::from(verts.range.start) * stride as u64,
                    expected.len() as u64,
                )?;
                assert!(
                    actual == expected,
                    "uploaded vertex bytes differ on pose {frame}, mesh {:?}",
                    handle.id()
                );
                let indices = allocator.mesh_index_slice(&handle.id()).unwrap();
                let expected = source.get_index_buffer_bytes().unwrap();
                let actual = game.buffer_bytes(
                    indices.buffer,
                    u64::from(indices.range.start) * 4,
                    expected.len() as u64,
                )?;
                assert!(
                    actual == expected,
                    "uploaded index bytes differ on pose {frame}, mesh {:?}",
                    handle.id()
                );
            }
            mismatches.push((
                frame,
                difference,
                [counts(&actual, 1), counts(&actual, 2)],
                [counts(reference, 1), counts(reference, 2)],
            ));
        }
    }
    assert!(
        mismatches.is_empty(),
        "changed pixels with same-ID geometry: {mismatches:?}"
    );
    let last = game.actor_visibility(&run)?;
    let id = handles[0].id();
    let status = |game: &Renderer| {
        game.app
            .world()
            .resource::<bevy_solarik::scene::SolarikMeshRevisions>()
            .get(id)
            .unwrap()
    };
    let accepted = status(&game).accepted;
    assert!(accepted >= frames.len() as u64);
    let [mut broken, _] = actor::control(game.app.world(), 120)?;
    broken.remove_attribute(Mesh::ATTRIBUTE_UV_0);
    game.app
        .world_mut()
        .resource_mut::<Assets<Mesh>>()
        .insert(id, broken)?;
    game.frame()?;
    assert!(
        game.actor_visibility(&run)? == last,
        "a rejected edit removed the previous silhouette"
    );
    assert_eq!(status(&game).accepted, accepted);
    assert!(
        status(&game)
            .error
            .unwrap()
            .to_string()
            .contains("TEXCOORD_0")
    );
    let [repaired, _] = actor::control(game.app.world(), 30)?;
    game.app
        .world_mut()
        .resource_mut::<Assets<Mesh>>()
        .insert(id, repaired)?;
    game.frame()?;
    let repaired = game.actor_visibility(&run)?;
    assert!(repaired != last);
    assert_eq!(status(&game).accepted, accepted + 1);
    assert!(status(&game).error.is_none());
    assert!(
        repaired == expected[3],
        "the repaired pose must be drawable"
    );

    // Two more saves arrive while mesh uploads are suspended. The latest save wins.
    use bevy::render::render_asset::RenderAssetBytesPerFrame;
    game.app
        .world_mut()
        .resource_mut::<RenderAssetBytesPerFrame>()
        .max_bytes = Some(0);
    for frame in [1, 18] {
        let [mesh, _] = actor::control(game.app.world(), frame)?;
        game.app
            .world_mut()
            .resource_mut::<Assets<Mesh>>()
            .insert(id, mesh)?;
        game.frame()?;
        assert!(game.actor_visibility(&run)? == repaired);
        assert_eq!(status(&game).accepted, accepted + 1);
    }
    game.app
        .world_mut()
        .resource_mut::<RenderAssetBytesPerFrame>()
        .max_bytes = None;
    game.frame()?;
    assert!(
        game.actor_visibility(&run)? == expected[2],
        "the newest queued pose must replace the resident pose"
    );
    assert_eq!(status(&game).accepted, accepted + 2);
    Ok(())
}

#[test]
#[ignore = "measures edits through GPU completion on a headless ray-query adapter"]
fn measure_visible_scene_edits() -> Result<()> {
    use bevy::render::diagnostic::take_cpu_profile;
    use bevy_solarik::SolarikCameraStatus;
    let width: u32 = std::env::var("SOLARIK_EDIT_WIDTH")
        .unwrap_or_else(|_| "320".into())
        .parse()?;
    let size = UVec2::new(width, width * 9 / 16);
    let seed: u32 = std::env::var("SOLARIK_EDIT_SEED")
        .unwrap_or_else(|_| "17".into())
        .parse()?;
    let path = std::env::var_os("SOLARIK_EDIT_CAPTURE").map(std::path::PathBuf::from);
    let mut game = Renderer::new(&[Mode::Realtime])?;
    let first = game.start(
        Subject::ActorBaked,
        Mode::Realtime,
        size,
        seed,
        Coverage::Fixed,
    )?;
    let world = game.app.world_mut();
    let rig = world.resource::<actor::ActorRig>();
    let (head, sleeve) = (rig.head, rig.sleeve);
    if size.x == 320 {
        world
            .entity_mut(sleeve)
            .remove::<Mesh3d>()
            .insert(RaytracingShadowOnly);
    }
    let parent = world
        .spawn((Transform::IDENTITY, Visibility::Inherited))
        .id();
    world.entity_mut(head).insert(ChildOf(parent));
    let paint = world
        .get::<MeshMaterial3d<StandardMaterial>>(head)
        .unwrap()
        .0
        .clone();
    let original = world
        .resource::<Assets<StandardMaterial>>()
        .get(&paint)
        .unwrap()
        .base_color;
    let key = world
        .query::<(Entity, &Name)>()
        .iter(world)
        .find(|(_, name)| name.as_str() == "Key light")
        .unwrap()
        .0;
    let light = *world.get::<Transform>(key).unwrap();
    let images = std::env::var_os("SOLARIK_EDIT_IMAGES").map(std::path::PathBuf::from);
    if let Some(directory) = &images {
        std::fs::create_dir_all(directory)?;
    }
    let mut second = None;
    let mut frames = Vec::new();
    let mut samples = Vec::new();
    for _ in 0..15 {
        game.frame()?;
    }
    take_cpu_profile();
    for frame in 0..242 {
        let start = Instant::now();
        let event = match frame {
            24 | 121 => {
                if frame == 121 {
                    second = Some(second_camera(&mut game, &first, size, seed));
                }
                game.app
                    .world_mut()
                    .resource_mut::<Assets<StandardMaterial>>()
                    .get_mut(&paint)
                    .unwrap()
                    .base_color = Color::linear_rgb(0.015, 0.05, 0.95);
                "blue"
            }
            48 | 146 => {
                game.app
                    .world_mut()
                    .entity_mut(parent)
                    .insert(Visibility::Hidden);
                "hide"
            }
            64 | 170 => {
                game.app
                    .world_mut()
                    .entity_mut(parent)
                    .insert(Visibility::Inherited);
                "show"
            }
            80 | 192 => {
                game.app.world_mut().entity_mut(key).insert(Transform {
                    translation: Vec3::new(-60.0, 40.0, 35.0),
                    ..light
                });
                "move light"
            }
            96 | 211 => {
                game.app.world_mut().entity_mut(key).insert(light);
                "restore light"
            }
            110 | 228 => {
                game.app
                    .world_mut()
                    .resource_mut::<Assets<StandardMaterial>>()
                    .get_mut(&paint)
                    .unwrap()
                    .base_color = original;
                "restore paint"
            }
            _ => "hold",
        };
        game.frame()?;
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        let counters: std::collections::BTreeMap<_, _> = take_cpu_profile()
            .into_iter()
            .filter(|s| {
                matches!(
                    s.name,
                    "scene.reused"
                        | "scene.prepare"
                        | "scene.dependencies_changed"
                        | "scene.delta_publication"
                        | "scene.extract"
                        | "scene.publication_rows"
                        | "scene.prepare_dependencies"
                )
            })
            .map(|s| (s.name, s.value))
            .collect();
        let bytes = solarik_reference::device_allocation(game.device.wgpu_device()).map(|p| p.0);
        let views = std::iter::once(&first).chain(second.iter());
        let mut revision = None;
        for (index, view) in views.enumerate() {
            let status = game
                .app
                .world()
                .get::<SolarikCameraStatus>(view.camera)
                .and_then(SolarikCameraStatus::latest)
                .ok_or("game camera has no frame")?;
            assert!(status.scene_ready);
            if let Some(previous) = revision {
                assert_eq!(Some(previous), status.scene_revision);
            }
            revision = status.scene_revision;
            if size.x == 320
                && (event != "hold"
                    || [23, 40, 78, 93, 108, 120, 122, 140, 187, 207, 226, 241].contains(&frame))
                && game.sample_count(view).unwrap_or(0) > 0
            {
                samples.push(check_edit_image(
                    &game,
                    view,
                    frame,
                    event,
                    index,
                    size,
                    images.as_deref(),
                )?);
            }
        }
        frames.push(json!({"frame":frame,"event":event,"views":1+usize::from(second.is_some()),"ms":ms,"bytes":bytes,"revision":revision,"cpu":counters}));
    }
    if let Some(path) = path {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(
            path,
            serde_json::to_vec_pretty(
                &json!({"adapter":game.adapter,"size":size.to_array(),"seed":seed,"warmup":first.warmup_frame_ms,"frames":frames,"samples":samples}),
            )?,
        )?;
    }
    Ok(())
}

fn check_edit_image(
    game: &Renderer,
    view: &CameraRun,
    frame: usize,
    event: &str,
    index: usize,
    size: UVec2,
    directory: Option<&std::path::Path>,
) -> Result<serde_json::Value> {
    use bevy_solarik::realtime::graphics_debug::denoised_diffuse;

    let masks = game.actor_visibility(view)?;
    let hdr = game.linear_frame(view, 1)?;
    let render_view = game
        .render_entity(view.camera)
        .ok_or("missing render view")?;
    let signal = denoised_diffuse(game.app.sub_app(RenderApp).world(), render_view)
        .ok_or("missing denoised diffuse light")?;
    let history = read_texture(&game.device, &game.queue, signal.texture())?;
    let shadow = counts(&masks, 2);
    assert_eq!(&shadow[..2], &[0, 0]);
    assert!(
        shadow[2] > 10,
        "invisible sleeve must keep casting a shadow"
    );
    let hidden = (48..64).contains(&frame) || (146..170).contains(&frame);
    let blue = (24..110).contains(&frame) || (121..228).contains(&frame);
    let far = (80..96).contains(&frame) || (192..211).contains(&frame);
    let mut lanes = Vec::new();
    for lane in [0, 1] {
        let mut sum = Vec3::ZERO;
        let mut count = 0;
        let mut max_history = 0.0_f32;
        for ((mask, pixel), signal) in masks.as_chunks::<4>().0.iter().zip(&hdr).zip(&history) {
            if mask[lane] == 1 {
                sum += Vec3::from_slice(pixel);
                count += 1;
                max_history = max_history.max(signal[3]);
            }
        }
        let rgb = sum / (count as f32).max(1.0);
        if hidden {
            assert_eq!(
                count, 0,
                "hidden face visible on frame {frame}, lane {lane}"
            );
        } else {
            assert!(count > 100);
            assert!(
                if blue {
                    rgb.z > 2.0 * rgb.x
                } else {
                    rgb.x > 2.0 * rgb.z
                },
                "paint at frame {frame}, view {index}, lane {lane}: {rgb}"
            );
            if lane == 0 {
                // The denoiser stores light without the surface's own base
                // colour, so it keeps its history through a paint edit, and
                // the frame of the edit must show the new paint alone. With
                // settled lighting, red is 0.06 of blue under the blue paint
                // and blue is 0.15 of red under the original paint. A share of
                // 6% of the previous frame's colour would raise the first
                // ratio above 0.1 and a share of 5% the second above 0.2.
                // Every other edit changes the light that reaches the face or
                // the surface that the pixels show, and must clear the history.
                let paint_edit = matches!(event, "blue" | "restore paint");
                if paint_edit {
                    assert!(
                        if blue {
                            rgb.x < 0.1 * rgb.z
                        } else {
                            rgb.z < 0.2 * rgb.x
                        },
                        "the colour before the paint edit remains on frame {frame}, view {index}: {rgb}"
                    );
                }
                if event != "hold" && !paint_edit {
                    assert_eq!(
                        max_history, 1.0,
                        "denoiser retained pre-edit light on frame {frame}, view {index}"
                    );
                } else if [23, 40, 78, 93, 108, 120, 140, 187, 207, 226, 241].contains(&frame) {
                    assert!(
                        max_history > 2.0,
                        "stationary history failed to accumulate on frame {frame}, view {index}"
                    );
                }
            }
            if lane == 0 && blue {
                assert!(
                    if far { rgb.z < 0.08 } else { rgb.z > 0.09 },
                    "key light at frame {frame}, view {index}: {rgb}"
                );
            }
        }
        lanes.push(json!({"count":count,"rgb":rgb.to_array(),"max_history":max_history}));
    }
    if let Some(directory) = directory
        && (event != "hold" || frame == 23)
    {
        let stem = format!("frame-{frame:03}-view-{index}");
        std::fs::write(directory.join(format!("{stem}-visibility.rgba")), &masks)?;
        crate::output::save(
            directory,
            &stem,
            size,
            &Film {
                pixels: hdr,
                frame_ms: vec![],
                lighting_gpu_ms: None,
                last_realtime: None,
                display_rgba: game.display_frame(view)?,
            },
        )?;
    }
    Ok(
        json!({"frame":frame,"event":event,"camera":view.camera.to_bits(),"lanes":lanes,"shadow":shadow}),
    )
}
