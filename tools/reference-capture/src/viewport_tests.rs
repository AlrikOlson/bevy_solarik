//! Two game cameras share one display. Independently rendered views supply the per-pixel oracle.
use super::*;
use crate::{gpu_time::LightingGpuTimer, output};
use bevy::camera::{MainPassResolutionOverride, Viewport};
use std::path::Path;

const TARGET: UVec2 = UVec2::new(512, 320);
const VIEW: UVec2 = UVec2::new(235, 151);
const INTERNAL: UVec2 = UVec2::new(131, 83);
const SAMPLES: u32 = 16;
const GUARD: Color = Color::linear_rgb(0.015625, 0.03125, 0.0625);

#[derive(Clone, Copy)]
struct Layout {
    name: &'static str,
    origins: [Option<UVec2>; 2],
    last: usize,
    reduced: bool,
}

struct Snapshot {
    hdr: Vec<[f32; 4]>,
    display: Vec<[f32; 3]>,
}

fn capture(
    renderer: &mut Renderer,
    cameras: [Entity; 2],
    target: &Handle<Image>,
    layout: Layout,
    directory: Option<&Path>,
) -> Result<Snapshot> {
    for (i, camera) in cameras.into_iter().enumerate() {
        let mut entity = renderer.app.world_mut().entity_mut(camera);
        let mut settings = entity.get_mut::<Camera>().unwrap();
        settings.is_active = layout.origins[i].is_some();
        settings.order = isize::from(i == layout.last);
        settings.clear_color = ClearColorConfig::Custom(GUARD);
        settings.viewport = layout.origins[i].map(|physical_position| Viewport {
            physical_position,
            physical_size: VIEW,
            ..default()
        });
        entity.insert(SolarikSamplingSeed(811));
    }
    // Resolution providers install this component in the render world.
    renderer.frame()?;
    let mut timers = Vec::new();
    for (i, camera) in cameras.into_iter().enumerate() {
        if layout.origins[i].is_none() {
            continue;
        }
        let view = renderer
            .render_entity(camera)
            .ok_or("missing extracted camera")?;
        let mut entity = renderer
            .app
            .sub_app_mut(RenderApp)
            .world_mut()
            .entity_mut(view);
        if i == 1 && layout.reduced {
            entity.insert(MainPassResolutionOverride(INTERNAL));
        } else {
            entity.remove::<MainPassResolutionOverride>();
        }
        if let Some(timer) = LightingGpuTimer::new(&renderer.device, &renderer.queue) {
            entity.insert(bevy_solarik::SolarikPassTimestamps(timer.queries.clone()));
            timers.push((i, timer, Vec::new()));
        }
    }
    for _ in 0..4 {
        renderer.frame()?;
    }
    for camera in cameras {
        renderer
            .app
            .world_mut()
            .entity_mut(camera)
            .insert(SolarikSamplingSeed(109));
    }

    let n = (TARGET.x * TARGET.y) as usize;
    let mut hdr = vec![[0.0; 4]; n];
    let mut display = vec![[0.0; 3]; n];
    for count in 1..=SAMPLES {
        renderer.frame()?;
        let world = renderer.app.sub_app(RenderApp).world();
        for (i, camera) in cameras.iter().enumerate() {
            if layout.origins[i].is_some() {
                assert_eq!(
                    completed_frames(world, renderer.render_entity(*camera).unwrap()),
                    Some(count),
                    "{} camera {i}",
                    layout.name
                );
            }
        }
        for (_, timer, observed) in &mut timers {
            if let Some(ms) = timer.milliseconds(&renderer.device, &renderer.queue)? {
                observed.push(ms);
            }
        }
        let view = renderer.render_entity(cameras[layout.last]).unwrap();
        let main = world
            .get::<ViewTarget>(view)
            .ok_or("missing HDR")?
            .main_texture();
        let raw = read_texture(&renderer.device, &renderer.queue, main)?;
        let presented = world
            .resource::<RenderAssets<GpuImage>>()
            .get(target)
            .ok_or("missing display")?;
        let bytes = read_rows(&renderer.device, &renderer.queue, &presented.texture, 4)?;
        let (display_pixels, remainder) = bytes.as_chunks::<4>();
        assert!(remainder.is_empty());
        assert_eq!(display_pixels.len(), n);
        assert_eq!(raw.len(), n);
        for (((mean, rgb), p), d) in hdr
            .iter_mut()
            .zip(&mut display)
            .zip(raw)
            .zip(display_pixels)
        {
            for c in 0..3 {
                mean[c] += p[c] / (EXPOSURE.exposure() * SAMPLES as f32);
                rgb[c] += f32::from(d[c]) / SAMPLES as f32;
            }
            mean[3] = SAMPLES as f32;
        }
    }
    assert!(
        hdr.iter().flatten().all(|v| v.is_finite()),
        "{} contains nonfinite HDR samples",
        layout.name
    );
    if let Some(dir) = directory {
        let times: Vec<_> = timers
            .iter()
            .map(|(i, _, ms)| json!({"camera":i, "base_gpu_ms":ms}))
            .collect();
        std::fs::write(
            dir.join(format!("{}.json", layout.name)),
            serde_json::to_vec_pretty(&json!({
                "adapter": renderer.adapter, "target": TARGET.to_array(),
                "origins": layout.origins.map(|p| p.map(|v| v.to_array())), "view": VIEW.to_array(),
                "last": layout.last, "camera_b_internal": if layout.reduced { INTERNAL } else { VIEW }.to_array(),
                "seed":109, "frames":SAMPLES, "timings":times,
            }))?,
        )?;
        let rgba = display
            .iter()
            .flat_map(|rgb| {
                [
                    rgb[0].round() as u8,
                    rgb[1].round() as u8,
                    rgb[2].round() as u8,
                    255,
                ]
            })
            .collect();
        let film = Film {
            pixels: hdr.clone(),
            display_rgba: rgba,
            frame_ms: vec![],
            lighting_gpu_ms: None,
            last_realtime: None,
        };
        output::save(dir, layout.name, TARGET, &film)?;
    }
    Ok(Snapshot { hdr, display })
}

fn index(p: UVec2) -> usize {
    (p.y * TARGET.x + p.x) as usize
}

fn local(p: UVec2, origin: Option<UVec2>, size: UVec2) -> Option<UVec2> {
    let origin = origin?;
    (p.cmpge(origin).all() && p.cmplt(origin + size).all()).then(|| p - origin)
}

#[test]
#[ignore = "requires a ray-query adapter; set SOLARIK_VIEWPORT_CAPTURE to retain images and timestamps"]
fn game_cameras_own_their_viewport_pixels() -> Result<()> {
    let directory = std::env::var_os("SOLARIK_VIEWPORT_CAPTURE").map(std::path::PathBuf::from);
    if let Some(dir) = &directory {
        std::fs::create_dir_all(dir)?;
    }
    let mut renderer = Renderer::new(&[Mode::Realtime])?;
    let run = renderer.start(Subject::Desk, Mode::Realtime, TARGET, 811, Coverage::Fixed)?;
    let world = renderer.app.world_mut();
    world.insert_resource(ClearColor(GUARD));
    let b = spawn_camera(
        world,
        Subject::Desk,
        Mode::Realtime,
        run.display.clone(),
        811,
        Coverage::Fixed,
    )?;
    let (_, look, _) = Subject::Desk.camera();
    *world.get_mut::<Transform>(b).unwrap() =
        Transform::from_xyz(-1.65, 1.51, 2.91).looking_at(look, Vec3::Y);
    let cameras = [run.camera, b];
    let mut take = |name, origins, last, reduced| {
        capture(
            &mut renderer,
            cameras,
            &run.display,
            Layout {
                name,
                origins,
                last,
                reduced,
            },
            directory.as_deref(),
        )
    };
    let zero = Some(UVec2::ZERO);
    let a_control = take("a-origin", [zero, None], 0, false)?;
    let b_control = take("b-origin", [None, zero], 1, false)?;
    let b_reduced = take("b-origin-reduced", [None, zero], 1, true)?;
    // Check the clear color independently. A black control and a black test image
    // could otherwise agree even after a failed lighting pass.
    let guard = index(TARGET - UVec2::ONE);
    let guard_hdr = a_control.hdr[guard];
    let guard_display = a_control.display[guard];
    let clear = GUARD.to_linear();
    let srgb = GUARD.to_srgba();
    for (channel, (linear, encoded)) in [
        (clear.red, srgb.red),
        (clear.green, srgb.green),
        (clear.blue, srgb.blue),
    ]
    .into_iter()
    .enumerate()
    {
        assert!((guard_hdr[channel] * EXPOSURE.exposure() - linear).abs() < 1e-6);
        assert!((guard_display[channel] - (encoded * 255.0).round()).abs() <= 1.0);
    }
    for control in [&a_control, &b_control, &b_reduced] {
        assert!(
            control.hdr.iter().any(|pixel| pixel[0] > 1.0),
            "the lamp must produce a highlight above display white"
        );
    }

    let mut errors = Vec::new();
    let mut measurements = Vec::new();
    let first = Some(UVec2::new(9, 11));
    for (case, position, last, reduced) in [
        ("disjoint-ab", UVec2::new(265, 155), 1, false),
        ("disjoint-ba", UVec2::new(265, 155), 0, false),
        ("overlap-ab", UVec2::new(128, 68), 1, false),
        ("overlap-ba", UVec2::new(128, 68), 0, false),
        ("overlap-reduced", UVec2::new(128, 68), 1, true),
        ("overlap-reduced-ba", UVec2::new(128, 68), 0, true),
    ] {
        let origins = [first, Some(position)];
        let snapshot = take(case, origins, last, reduced)?;
        let controls = [&a_control, if reduced { &b_reduced } else { &b_control }];
        let last_size = if reduced && last == 1 { INTERNAL } else { VIEW };
        let mut hdr_guard_changes = 0;
        let mut display_guard_changes = 0;
        let mut display_error = [0.0; 2];
        let mut display_count = [0; 2];
        let mut hdr_error = 0.0;
        let mut hdr_energy = 0.0;
        for y in 0..TARGET.y {
            for x in 0..TARGET.x {
                let p = UVec2::new(x, y);
                let i = index(p);
                let owner = [last, 1 - last]
                    .into_iter()
                    .find_map(|id| local(p, origins[id], VIEW).map(|q| (id, index(q))));
                if let Some((id, j)) = owner {
                    for c in 0..3 {
                        display_error[id] +=
                            f64::from((snapshot.display[i][c] - controls[id].display[j][c]).abs());
                    }
                    display_count[id] += 3;
                    if reduced
                        && id == 1
                        && local(p, origins[id], INTERNAL).is_none()
                        && snapshot.display[i] != guard_display
                    {
                        display_guard_changes += 1;
                    }
                } else if snapshot.display[i] != guard_display {
                    display_guard_changes += 1;
                }
                // Bevy retains both cameras on the display. This HDR intermediate
                // belongs to the camera that just finished its main pass.
                if let Some(q) = local(p, origins[last], last_size) {
                    for c in 0..3 {
                        let expected = controls[last].hdr[index(q)][c];
                        hdr_error += f64::from((snapshot.hdr[i][c] - expected).abs());
                        hdr_energy += f64::from(expected.abs());
                    }
                } else if snapshot.hdr[i] != guard_hdr {
                    hdr_guard_changes += 1;
                }
            }
        }
        let display_mae = [0, 1].map(|i| display_error[i] / f64::from(display_count[i]));
        let relative_hdr = hdr_error / hdr_energy;
        eprintln!(
            "{case}: display MAE {display_mae:?} / 255, relative HDR error {relative_hdr:.5}, changed guard pixels HDR {hdr_guard_changes}, display {display_guard_changes}"
        );
        measurements.push(json!({
            "case": case, "relative_hdr_error": relative_hdr, "display_mae_u8": display_mae,
            "changed_hdr_guard_pixels": hdr_guard_changes, "changed_display_guard_pixels": display_guard_changes,
        }));
        if !(relative_hdr < 0.035 && display_mae.iter().all(|e| *e < 2.5))
            || hdr_guard_changes != 0
            || display_guard_changes != 0
        {
            errors.push(case);
        }
    }
    if let Some(dir) = directory {
        std::fs::write(
            dir.join("comparison.json"),
            serde_json::to_vec_pretty(&measurements)?,
        )?;
    }
    assert!(
        errors.is_empty(),
        "viewport ownership failed for {errors:?}"
    );
    Ok(())
}
#[test]
#[ignore = "requires a full offscreen ray-query adapter"]
fn reconstructed_glass_uses_local_cells_at_an_odd_viewport_offset() -> Result<()> {
    let mut renderer = Renderer::new(&[Mode::Realtime])?;
    let run = renderer.start(
        Subject::Kitchen,
        Mode::Realtime,
        TARGET,
        811,
        Coverage::Fixed,
    )?;
    let world = renderer.app.world_mut();
    world.insert_resource(ClearColor(GUARD));
    let second = spawn_camera(
        world,
        Subject::Kitchen,
        Mode::Realtime,
        run.display.clone(),
        811,
        Coverage::Fixed,
    )?;
    let cameras = [run.camera, second];
    for camera in cameras {
        let mut projection = world.get_mut::<Projection>(camera).unwrap();
        let Projection::Perspective(lens) = &mut *projection else {
            unreachable!()
        };
        // A narrow lens activates four-pixel cells even in this small test target.
        lens.fov = 5.0_f32.to_radians();
    }
    let control = capture(
        &mut renderer,
        cameras,
        &run.display,
        Layout {
            name: "optical-origin",
            origins: [Some(UVec2::ZERO), None],
            last: 0,
            reduced: false,
        },
        None,
    )?;
    // The preceding camera must publish a different set of optical hits while
    // the last camera keeps the pose used for its independent reference.
    renderer
        .app
        .world_mut()
        .get_mut::<Transform>(run.camera)
        .unwrap()
        .rotate_local_y(0.13);
    let offset = UVec2::new(265, 155);
    let layout = Layout {
        name: "optical-offset",
        origins: [Some(UVec2::new(9, 11)), Some(offset)],
        last: 1,
        reduced: false,
    };
    let split = capture(&mut renderer, cameras, &run.display, layout, None)?;
    for camera in cameras {
        let view = renderer
            .render_entity(camera)
            .ok_or("missing optical camera")?;
        assert_eq!(
            bevy_solarik::realtime::graphics_debug::optical_shading(
                renderer.app.sub_app(RenderApp).world(),
                view
            ),
            Some((4, true))
        );
    }
    let guard = control.hdr[index(TARGET - UVec2::ONE)];
    let mut difference = 0.0;
    let mut energy = 0.0;
    for y in 0..TARGET.y {
        for x in 0..TARGET.x {
            let p = UVec2::new(x, y);
            let observed = split.hdr[index(p)];
            if let Some(q) = local(p, Some(offset), VIEW) {
                let reference = control.hdr[index(q)];
                for channel in 0..3 {
                    difference += f64::from((observed[channel] - reference[channel]).abs());
                    energy += f64::from(reference[channel].abs());
                }
            } else {
                assert_eq!(
                    observed, guard,
                    "optical dispatch wrote outside its camera at {p}"
                );
            }
        }
    }
    assert!(
        energy > 0.0 && difference / energy < 0.035,
        "split glass error {}",
        difference / energy
    );
    renderer.finish(run)?;
    Ok(())
}

#[test]
#[ignore = "requires two offscreen camera targets and a ray-query device"]
fn geometry_pages_follow_each_active_camera() -> Result<()> {
    use bevy::camera::visibility::RenderLayers;
    use bevy_solarik::scene::{
        RaytracingMesh3d,
        paging::{GeometryPage, GeometryPageBudget, GeometryPageUsage, PagedMesh3d},
    };
    use scene::arcade::{self, ArcadeColumn};
    let mut renderer = Renderer::new(&[Mode::Realtime])?;
    renderer
        .app
        .world_mut()
        .insert_resource(arcade::Detail::Root);
    let size = UVec2::new(320, 180);
    let first = renderer.start(Subject::Arcade, Mode::Realtime, size, 17, Coverage::Fixed)?;
    let second = second_camera(&mut renderer, &first, size, 811);
    let world = renderer.app.world_mut();
    world
        .entity_mut(second.camera)
        .insert(RenderLayers::layer(1));
    world.get_mut::<Camera>(second.camera).unwrap().is_active = false;
    let root = GeometryPage::new(arcade::column(0, false))?;
    let mut columns: Vec<_> = world
        .query::<(Entity, &ArcadeColumn)>()
        .iter(world)
        .filter(|(_, c)| c.0 < 2)
        .map(|(entity, c)| (c.0, entity))
        .collect();
    columns.sort_by_key(|(index, _)| *index);
    assert_eq!(columns.len(), 2);
    world.resource_mut::<GeometryPageBudget>().pixel_error = 0.0;
    for (layer, entity) in &columns {
        world.entity_mut(*entity).insert((
            RenderLayers::layer(*layer),
            PagedMesh3d::new(
                root.clone(),
                GeometryPage::new(arcade::column(*layer, true))?,
                0.021,
            )?,
        ));
    }
    let levels = |r: &mut Renderer, coarse, fine| -> Result<()> {
        for _ in 0..12 {
            r.frame()?;
        }
        let world = r.app.world();
        let stats = world.resource::<GeometryPageUsage>();
        assert_eq!(
            (stats.coarse_instances, stats.detailed_instances),
            (coarse, fine)
        );
        for (_, entity) in &columns {
            assert_eq!(
                world.get::<Mesh3d>(*entity).unwrap().id(),
                world.get::<RaytracingMesh3d>(*entity).unwrap().0.id()
            );
        }
        Ok(())
    };
    levels(&mut renderer, 1, 1)?;
    renderer
        .app
        .world_mut()
        .get_mut::<Camera>(second.camera)
        .unwrap()
        .is_active = true;
    levels(&mut renderer, 0, 2)?;
    renderer
        .app
        .world_mut()
        .get_mut::<Camera>(first.camera)
        .unwrap()
        .is_active = false;
    levels(&mut renderer, 1, 1)?;
    Ok(())
}
