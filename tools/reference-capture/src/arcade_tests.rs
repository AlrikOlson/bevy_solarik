//! Headless playback of the same architecture, occluder and camera on each geometry path.
use super::*;
use bevy::pbr::experimental::meshlet::{MeshletMesh, MeshletMesh3d};
use bevy::{
    mesh::Indices,
    render::{mesh::RenderMesh, render_asset::RenderAsset},
};
use bevy_solarik::scene::{
    RaytracingMesh3d,
    paging::{GeometryPage, GeometryPageBudget, GeometryPageUsage, PagedMesh3d},
};
use scene::arcade::{self, ArcadeColumn};
use std::{env, fs, path::PathBuf};

enum ColumnGeometry {
    Paged(GeometryPage),
    Resident(Box<Mesh>, Option<MeshletMesh>),
}

fn prepare_column(
    index: usize,
    mode: &str,
    meshlets: bool,
) -> Result<(ColumnGeometry, usize, usize)> {
    let mut mesh = arcade::column(index, mode != "coarse");
    bevy_solarik::scene::prepare_raytracing_mesh(&mut mesh)?;
    let packed = meshlets
        .then(|| MeshletMesh::from_mesh(&mesh, 4))
        .transpose()?;
    let bytes = RenderMesh::byte_len(&mesh).ok_or("missing vertex payload")?
        + packed.as_ref().map_or(0, MeshletMesh::storage_bytes);
    let triangles = mesh.indices().map(Indices::len).unwrap_or_default() / 3;
    let source = if mode == "paged" {
        let page = GeometryPage::new(mesh)?;
        ColumnGeometry::Paged(if let Some(packed) = packed {
            page.with_meshlets(packed)
        } else {
            page
        })
    } else {
        ColumnGeometry::Resident(
            Box::new(mesh),
            packed.map(|p| {
                if mode == "exact" {
                    p.finest_lod_only()
                } else {
                    p
                }
            }),
        )
    };
    Ok((source, bytes, triangles))
}

fn publish_columns(
    world: &mut World,
    columns: &[(usize, Entity)],
    sources: Vec<ColumnGeometry>,
    roots: &[GeometryPage],
) -> Result<()> {
    for ((index, entity), source) in columns.iter().zip(sources) {
        match source {
            ColumnGeometry::Paged(page) => {
                world.entity_mut(*entity).insert(PagedMesh3d::new(
                    roots[arcade::root_index(*index)].clone(),
                    page,
                    0.021,
                )?);
            }
            ColumnGeometry::Resident(mesh, packed) => {
                let handle = world.resource_mut::<Assets<Mesh>>().add(*mesh);
                world
                    .entity_mut(*entity)
                    .remove::<PagedMesh3d>()
                    .insert(RaytracingMesh3d(handle.clone()));
                if let Some(packed) = packed {
                    let packed = world.resource_mut::<Assets<MeshletMesh>>().add(packed);
                    world
                        .entity_mut(*entity)
                        .remove::<Mesh3d>()
                        .insert(MeshletMesh3d(packed));
                } else {
                    world.entity_mut(*entity).insert(Mesh3d(handle));
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an offscreen ray-query device"]
fn arcade_walkthrough() -> Result<()> {
    let mode = env::var("SOLARIK_ARCADE_MODE").unwrap_or_else(|_| "exact".into());
    let meshlets = mode.ends_with("-meshlet");
    let base = mode.strip_suffix("-meshlet").unwrap_or(&mode);
    assert!(matches!(base, "exact" | "resident" | "coarse" | "paged"));
    let width = env::var("SOLARIK_ARCADE_WIDTH")
        .ok()
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(640);
    let size = UVec2::new(width, width * 9 / 16);
    let out = env::var_os("SOLARIK_ARCADE_OUT").map(PathBuf::from);
    if let Some(out) = &out {
        fs::create_dir_all(out)?;
    }
    // Finish offline BVH compilation before the game starts. Every path begins
    // the timed pickup from the same resident parents and the same warmed camera.
    let mut game = Renderer::with_geometry(&[Mode::Realtime], false, meshlets)?;
    let bake = Instant::now();
    let mut roots = Vec::new();
    for group in 0..arcade::ROOTS {
        let mesh = arcade::root(group);
        let packed = meshlets
            .then(|| MeshletMesh::from_mesh(&mesh, 4))
            .transpose()?;
        let root = GeometryPage::new(mesh)?;
        roots.push(if let Some(packed) = packed {
            root.with_meshlets(packed)
        } else {
            root
        });
    }
    let mut source = Vec::new();
    let mut total_bytes = 0usize;
    let mut triangles = 0usize;
    let mut max_page = 0usize;
    for index in 0..arcade::ROWS * arcade::LANES {
        let (page, bytes, tris) = prepare_column(index, base, meshlets)?;
        source.push(page);
        total_bytes += bytes;
        max_page = max_page.max(bytes);
        triangles += tris;
    }
    let bake_ms = bake.elapsed().as_secs_f64() * 1000.0;
    game.app.world_mut().insert_resource(arcade::Detail::Root);
    let run = game.start(Subject::Arcade, Mode::Realtime, size, 17, Coverage::Fixed)?;
    let world = game.app.world_mut();
    let mut columns: Vec<_> = world
        .query::<(Entity, &ArcadeColumn)>()
        .iter(world)
        .map(|(entity, c)| (c.0, entity))
        .collect();
    columns.sort_by_key(|(index, _)| *index);
    for (index, entity) in &columns {
        let root = &roots[arcade::root_index(*index)];
        world
            .entity_mut(*entity)
            .insert(PagedMesh3d::new(root.clone(), root.clone(), 0.0)?);
    }
    let mut root_frames = Vec::new();
    for _ in 0..28 {
        root_frames.push(game.frame()?);
    }
    let mut source = Some(source);
    let mut times = Vec::new();
    let mut allocations = Vec::new();
    let mut residency = Vec::new();
    let mut samples = Vec::new();
    let probes = env::var_os("SOLARIK_ARCADE_PROBES").is_some();
    let pictures = probes || env::var_os("SOLARIK_ARCADE_IMAGES").is_some();
    for frame in 0..120 {
        let start = Instant::now();
        let world = game.app.world_mut();
        if let Some(source) = source.take() {
            publish_columns(world, &columns, source, &roots)?;
        }
        world.entity_mut(run.camera).insert(arcade::camera(frame));
        arcade::move_shutter(world, frame);
        game.frame()?;
        times.push(start.elapsed().as_secs_f64() * 1000.0);
        if base == "paged" {
            let usage = game.app.world().resource::<GeometryPageUsage>();
            let budget = game.app.world().resource::<GeometryPageBudget>();
            assert!(usage.admitted_bytes <= budget.upload_bytes_per_frame);
            assert!(usage.resident_bytes <= budget.resident_bytes);
            assert_eq!(
                usage.waiting_instances, 0,
                "a pinned root lost coverage at frame {frame}"
            );
            assert_eq!(
                usage.coarse_instances + usage.detailed_instances,
                arcade::ROWS * arcade::LANES
            );
            let drawn = game
                .app
                .sub_app(RenderApp)
                .world()
                .resource::<RaytracingSceneBindings>()
                .debug
                .tlas_active;
            assert_eq!(
                drawn, run.mesh_count,
                "ray scene lost a column at frame {frame}"
            );
            residency.push(json!({"bytes":usage.resident_bytes,"retiring":usage.retiring_bytes,
                "upload":usage.admitted_bytes,"root":usage.root_bytes,"fine":usage.detailed_instances,
                "coarse":usage.coarse_instances,"coarse_error_px":usage.max_coarse_error_pixels}));
        }
        if let Some((bytes, _)) = solarik_reference::device_allocation(game.device.wgpu_device()) {
            allocations.push(bytes);
        }
        if pictures
            && [0, 42, 55, 75, 101, 119].contains(&frame)
            && let Some(out) = &out
        {
            crate::output::write_png(
                &out.join(format!("frame-{frame:03}.png")),
                size,
                png::ColorType::Rgba,
                &game.display_frame(&run)?,
            )?;
            if probes {
                samples.push(sample_geometry(
                    &mut game, &run, size, frame, out, meshlets,
                )?);
            }
        }
    }
    let mut sorted = times.clone();
    sorted.sort_by(f64::total_cmp);
    let report = json!({"mode":mode,"size":[size.x,size.y],"adapter":game.adapter,
        "column_triangles":triangles,"column_payload_bytes":total_bytes,"largest_page_bytes":max_page,
        "scene_warmup_ms":run.warmup_frame_ms, "root_warmup_ms":root_frames, "offline_source_ms":bake_ms,"first_detail_frame_ms":times[0],
        "geometry_samples":samples,"page_frames":residency,"frame_ms":times,"p50_ms":sorted[59],"p95_ms":sorted[113],"p99_ms":sorted[118],
        "physical_device_peak_bytes":allocations.iter().max()});
    if let Some(out) = &out {
        fs::write(out.join("walk.json"), serde_json::to_vec_pretty(&report)?)?;
    }
    eprintln!(
        "arcade {mode} {width}px, {triangles} column triangles, {total_bytes} bytes. First {:.2}, p95 {:.2}, p99 {:.2} ms",
        times[0], sorted[113], sorted[118]
    );
    assert!(total_bytes > 0 && triangles > 0);
    if base == "paged" {
        assert!(
            residency.iter().any(|f| f["fine"].as_u64().unwrap() > 0),
            "no detail reached the renderer"
        );
        assert!(
            residency
                .iter()
                .any(|f| f["retiring"].as_u64().unwrap() > 0),
            "the turn did not retire any detail"
        );
    }
    Ok(())
}
fn sample_geometry(
    game: &mut Renderer,
    run: &CameraRun,
    size: UVec2,
    frame: u32,
    out: &std::path::Path,
    _meshlets: bool,
) -> Result<Value> {
    use std::collections::HashSet;
    let image =
        game.trace_visibility(run, include_str!("capture/arcade_visibility.wgsl"), size, 8)?;
    let mut seen = HashSet::new();
    let mut layers = 0u64;
    let mut mask = Vec::with_capacity((size.x * size.y * 3) as usize);
    for pixel in image.as_chunks::<8>().0 {
        if (1..=72).contains(&pixel[0]) {
            seen.insert((pixel[0], u32::from_le_bytes(pixel[4..].try_into()?)));
        }
        layers += u64::from(pixel[2]);
        mask.extend(&pixel[..3]);
    }
    crate::output::write_png(
        &out.join(format!("surfaces-{frame:03}.png")),
        size,
        png::ColorType::Rgb,
        &mask,
    )?;
    let depth = game.prepass_motion_depth(run)?;
    let mut bytes = Vec::with_capacity((size.x * size.y * 2) as usize);
    let near = match game.app.world().get::<Projection>(run.camera) {
        Some(Projection::Perspective(p)) => p.near,
        _ => return Err("arcade capture needs its authored perspective camera".into()),
    };
    for pixel in depth.as_chunks::<16>().0 {
        let raw = f32::from_le_bytes(pixel[8..12].try_into()?);
        let mm = if raw > 0.0 {
            (1000.0 * near / raw).round().clamp(1.0, 65535.0) as u16
        } else {
            0
        };
        bytes.extend(mm.to_be_bytes());
    }
    let file =
        std::io::BufWriter::new(fs::File::create(out.join(format!("depth-{frame:03}.png")))?);
    let mut png = png::Encoder::new(file, size.x, size.y);
    png.set_color(png::ColorType::Grayscale);
    png.set_depth(png::BitDepth::Sixteen);
    png.write_header()?.write_image_data(&bytes)?;
    let gpu_counts = serde_json::Map::new();
    let gpu_counts = if _meshlets {
        let mut counts = gpu_counts;
        let buffers = bevy::pbr::experimental::meshlet::graphics_debug::buffers(
            game.app.sub_app_mut(RenderApp).world_mut(),
        );
        for (name, buffer) in buffers {
            if matches!(
                name,
                "vg_raster_previous_counts"
                    | "vg_front_cluster_count"
                    | "vg_back_cluster_count"
                    | "vg_second_instance_count"
                    | "vg_hardware_draw"
                    | "vg_software_dispatch"
            ) {
                let data = game.buffer_bytes(&buffer, 0, buffer.size().min(16))?;
                counts.insert(
                    name.to_owned(),
                    json!(
                        data.as_chunks::<4>()
                            .0
                            .iter()
                            .copied()
                            .map(u32::from_le_bytes)
                            .collect::<Vec<_>>()
                    ),
                );
            }
        }
        counts
    } else {
        gpu_counts
    };
    Ok(json!({"frame":frame,"visible_column_triangles":seen.len(),
        "mean_triangle_intersections":layers as f64/(f64::from(size.x)*f64::from(size.y)),
        "meshlet_gpu":gpu_counts}))
}
#[test]
#[ignore = "suspends and resumes real offscreen mesh and BLAS uploads"]
fn cancel_detail_while_the_parent_is_drawing() -> Result<()> {
    use bevy::render::render_asset::RenderAssetBytesPerFrame;
    let mut game = Renderer::new(&[Mode::Realtime])?;
    game.app.world_mut().insert_resource(arcade::Detail::Root);
    let run = game.start(
        Subject::Arcade,
        Mode::Realtime,
        UVec2::new(320, 180),
        17,
        Coverage::Fixed,
    )?;
    let root = GeometryPage::new(arcade::column(0, false))?;
    let first = GeometryPage::new(arcade::column(1, true))?;
    let second = GeometryPage::new(arcade::column(2, true))?;
    let world = game.app.world_mut();
    let entity = world
        .query::<(Entity, &ArcadeColumn)>()
        .iter(world)
        .find(|(_, c)| c.0 == 1)
        .ok_or("missing front pier")?
        .0;
    let original = world.get::<Mesh3d>(entity).unwrap().0.clone();
    world.resource_mut::<GeometryPageBudget>().pixel_error = 0.0;
    world
        .entity_mut(entity)
        .insert(PagedMesh3d::new(root.clone(), root.clone(), 0.0)?);
    for _ in 0..4 {
        game.frame()?;
    }
    let parent = game.app.world().get::<Mesh3d>(entity).unwrap().0.clone();
    assert_ne!(parent.id(), original.id());
    let assert_parent = |game: &Renderer| {
        let world = game.app.world();
        assert_eq!(world.get::<Mesh3d>(entity).unwrap().0.id(), parent.id());
        assert_eq!(
            world.get::<RaytracingMesh3d>(entity).unwrap().0.id(),
            parent.id()
        );
        assert_eq!(
            game.app
                .sub_app(RenderApp)
                .world()
                .resource::<RaytracingSceneBindings>()
                .debug
                .tlas_active,
            run.mesh_count
        );
    };
    let world = game.app.world_mut();
    world.insert_resource(RenderAssetBytesPerFrame::new(0));
    world
        .entity_mut(entity)
        .insert(PagedMesh3d::new(root.clone(), first, 0.021)?);
    game.frame()?;
    assert_parent(&game);
    let pending_bytes = game
        .app
        .world()
        .resource::<GeometryPageUsage>()
        .admitted_bytes;
    assert!(pending_bytes > 0);
    game.app
        .world_mut()
        .entity_mut(entity)
        .insert(PagedMesh3d::new(root, second, 0.021)?);
    game.frame()?;
    assert_parent(&game);
    assert_eq!(
        game.app
            .world()
            .resource::<GeometryPageUsage>()
            .retiring_bytes,
        pending_bytes
    );
    game.app
        .world_mut()
        .insert_resource(RenderAssetBytesPerFrame::default());
    let mut changed = false;
    for _ in 0..10 {
        game.frame()?;
        let world = game.app.world();
        let raster = &world.get::<Mesh3d>(entity).unwrap().0;
        assert_eq!(
            raster.id(),
            world.get::<RaytracingMesh3d>(entity).unwrap().0.id()
        );
        if raster.id() != parent.id() {
            changed = true;
            break;
        }
    }
    assert!(
        changed,
        "latest page failed to become drawable after resuming uploads"
    );
    game.app
        .world_mut()
        .entity_mut(entity)
        .remove::<PagedMesh3d>()
        .insert((Mesh3d(original.clone()), RaytracingMesh3d(original.clone())));
    for _ in 0..3 {
        game.frame()?;
    }
    assert_eq!(
        game.app.world().get::<Mesh3d>(entity).unwrap().0.id(),
        original.id()
    );
    assert_eq!(
        game.app
            .world()
            .resource::<GeometryPageUsage>()
            .resident_bytes,
        0
    );
    Ok(())
}
