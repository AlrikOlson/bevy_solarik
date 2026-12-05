//! A fast approach to painted clay, a cutout leaf and a scanned-fabric swatch in a fitting-room mirror.
use super::*;
use crate::gpu_time::{LightingGpuTimer, lighting_stage_intervals};
use bevy::{
    asset::RenderAssetUsages,
    image::{ImageAddressMode, ImageSampler, ImageSamplerDescriptor},
    math::{Affine3A, DVec3},
    render::{
        render_asset::RenderAssetBytesPerFrame,
        render_resource::{
            Extent3d, TextureDimension, TextureViewDescriptor, TextureViewDimension,
        },
        texture::ImageUploads,
    },
};
use bevy_solarik::{
    SolarikCameraStatus,
    material::{MaterialModel, MaterialRegistration},
    scene::{
        MaterialTextureCapacity, RaytracingAssembly3d, RaytracingAssemblyPart, RaytracingMesh3d,
        StreamedImageAssets,
    },
    surface_detail::{DetailCoordinates, SurfaceDetail},
};
use bevy_solarik::{SolarikLightingStageTrace, SolarikPassTimestamps};
use std::{fs, path::Path};

/// Extract the clock before the first draw, including a camera spawned during play.
#[derive(Component)]
struct MaterialViewClock(wgpu::QuerySet);

fn extract_material_clocks(
    mut commands: Commands,
    cameras: bevy::render::Extract<
        Query<(RenderEntity, &MaterialViewClock), Changed<MaterialViewClock>>,
    >,
) {
    for (entity, clock) in &cameras {
        commands.entity(entity).insert((
            SolarikPassTimestamps(clock.0.clone()),
            SolarikLightingStageTrace,
        ));
    }
}

fn image(size: u32, pixel: [u8; 4]) -> Image {
    Image::new_fill(
        Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        &pixel,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    )
}

fn atlas(world: &mut World, edge: u32, pixels: impl Fn(u32, u32) -> [u8; 4]) -> Handle<Image> {
    let mut img = image(edge, [0; 4]);
    img.texture_descriptor.size.depth_or_array_layers = 8;
    img.texture_descriptor.format = TextureFormat::Rgba8Unorm;
    img.texture_descriptor.mip_level_count = edge.ilog2() + 1;
    img.texture_view_descriptor = Some(TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        ..default()
    });
    img.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        ..ImageSamplerDescriptor::linear()
    });
    let mut data = Vec::new();
    for _ in 0..8 {
        for mip in 0..=edge.ilog2() {
            let n = edge >> mip;
            for y in 0..n {
                for x in 0..n {
                    let mut sum = [0u32; 4];
                    let step = 1 << mip;
                    for j in 0..step {
                        for i in 0..step {
                            for (sum, c) in sum.iter_mut().zip(pixels(x * step + i, y * step + j)) {
                                *sum += u32::from(c);
                            }
                        }
                    }
                    data.extend(sum.map(|v| (v / (step * step)) as u8));
                }
            }
        }
    }
    img.data = Some(data);
    world.resource_mut::<Assets<Image>>().add(img)
}

fn detail_material(
    world: &mut World,
    edge: u32,
    coverage: &Handle<Image>,
) -> Result<MaterialRegistration> {
    let colour = atlas(world, edge, |x, y| {
        let t = if (x / 2 + y / 4) % 2 == 0 { 38 } else { 216 };
        [t, t, t, 255]
    });
    let detail = atlas(world, edge, |x, _| {
        [if x % 4 < 2 { 108 } else { 148 }, 128, 128, 255]
    });
    let meso_colour = atlas(world, 1, |_, _| [128; 4]);
    let meso_detail = atlas(world, 1, |_, _| [128; 4]);
    let base = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: Color::linear_rgb(0.055, 0.18, 0.21),
            perceptual_roughness: 0.76,
            ..default()
        });
    Ok(MaterialRegistration::new(
        world,
        base,
        MaterialModel::Detailed(Box::new(SurfaceDetail {
            coordinates: DetailCoordinates::new(DVec3::ZERO, [0.16; 8]).unwrap(),
            colour,
            detail,
            meso_colour,
            meso_detail,
            coverage0: coverage.clone(),
            coverage1: coverage.clone(),
            gaussian_parameters: Vec4::ZERO,
            gaussian_mask: None,
            lommel: Vec4::ZERO,
        })),
    )?)
}

#[test]
#[ignore = "crosses the hardware scan-array descriptor limit on an offscreen ray-query device"]
fn active_scan_atlases_keep_the_previous_resident_at_capacity() -> Result<()> {
    let mut game = Renderer::new(&[Mode::Realtime])?;
    let run = game.start(
        Subject::ActorBaked,
        Mode::Realtime,
        UVec2::new(320, 180),
        17,
        Coverage::Fixed,
    )?;
    let world = game.app.world_mut();
    let head = world.resource::<scene::actor::ActorRig>().head;
    let mesh = world.get::<RaytracingMesh3d>(head).unwrap().0.clone();
    let coverage = world
        .resource_mut::<Assets<Image>>()
        .add(image(1, [255, 0, 0, 0]));
    let first = detail_material(world, 1, &coverage)?;
    assert!(first.bind(world, head));
    game.frame()?;
    let get = |game: &Renderer| {
        game.app
            .world()
            .get::<SolarikCameraStatus>(run.camera)
            .unwrap()
            .latest()
            .unwrap()
            .material_residency
    };
    assert_eq!(get(&game).scan_atlases, 4);
    let mut registrations = Vec::new();
    let mut parts = Vec::new();
    let world = game.app.world_mut();
    for i in 0..16 {
        let registration = detail_material(world, 1, &coverage)?;
        parts.push(RaytracingAssemblyPart {
            mesh: mesh.clone(),
            material: registration.base().clone(),
            transform: Affine3A::from_translation(Vec3::new(90. + i as f32, 0., 0.)),
        });
        registrations.push(registration);
    }
    let entity = world.spawn(RaytracingAssembly3d::new(parts)).id();
    game.frame()?;
    let full = get(&game);
    assert_eq!(
        full.capacity,
        Some(MaterialTextureCapacity::ScanAtlases {
            requested: 68,
            limit: 64
        })
    );
    assert_eq!((full.scan_atlases, full.deferred_materials), (64, 1));
    assert_eq!(
        game.app
            .world()
            .get::<MaterialRegistration>(head)
            .unwrap()
            .base()
            .id(),
        first.base().id()
    );
    game.app
        .world_mut()
        .entity_mut(entity)
        .insert(Visibility::Hidden);
    game.frame()?;
    assert_eq!(get(&game).scan_atlases, 4);
    assert!(get(&game).capacity.is_none());

    // Both source orders are used by real array loaders. Give each layer and mip an independent sentinel.
    let world = game.app.world_mut();
    let handle = world
        .resource::<Assets<bevy_solarik::surface_detail::DetailedMaterial>>()
        .get(first.detailed().unwrap())
        .unwrap()
        .extension
        .colour
        .clone();
    let mut source = world
        .resource::<Assets<Image>>()
        .get(&handle)
        .unwrap()
        .clone();
    source.texture_descriptor.size.width = 32;
    source.texture_descriptor.size.height = 32;
    source.texture_descriptor.mip_level_count = 6;
    source.data_order = wgpu::util::TextureDataOrder::MipMajor;
    let mut bytes = Vec::new();
    for mip in 0..6u8 {
        for layer in 0..8u8 {
            for _ in 0..(32 >> mip) * (32 >> mip) {
                bytes.extend_from_slice(&[mip, layer, 127, 255]);
            }
        }
    }
    source.data = Some(bytes);
    world
        .resource_mut::<StreamedImageAssets>()
        .0
        .insert(handle.id());
    world.insert_resource(RenderAssetBytesPerFrame::new(16_384));
    world
        .resource_mut::<Assets<Image>>()
        .insert(handle.id(), source)?;
    for _ in 0..6 {
        game.frame()?;
    }
    let gpu = game
        .app
        .sub_app(RenderApp)
        .world()
        .resource::<RenderAssets<GpuImage>>()
        .get(&handle)
        .unwrap();
    assert_eq!(gpu.size_2d().x, 32);
    for (mip, layer) in [(0, 7), (2, 4), (5, 0)] {
        let row = read_mip_rows(&game.device, &game.queue, &gpu.texture, 4, mip, layer)?;
        assert!(
            row.as_chunks::<4>()
                .0
                .iter()
                .all(|p| *p == [mip as u8, layer as u8, 127, 255])
        );
    }
    Ok(())
}

fn patterned(edge: u32, leaf: bool, edit: bool) -> Image {
    let mut img = image(edge, [0; 4]);
    img.texture_descriptor.mip_level_count = edge.ilog2() + 1;
    img.sampler = ImageSampler::linear();
    let mut base = Vec::new();
    for y in 0..edge {
        for x in 0..edge {
            let uv = (Vec2::new(x as f32, y as f32) + 0.5) / edge as f32;
            let t = uv * 2.0 - 1.0;
            let line = (x / 3 + y / 7) % 2 == 0;
            let rgba = if leaf {
                let envelope = 0.72 * (1.0 - t.y.abs().powf(1.35)).max(0.0);
                let teeth = ((t.y * 48.0).sin() * 0.06 + 0.94) * envelope;
                let vein = (t.y * 21.0 - t.x.abs() * 15.0).sin() > 0.91 || t.x.abs() < 0.025;
                [
                    if vein { 145 } else { 40 },
                    if vein { 192 } else { 116 },
                    if vein { 63 } else { 28 },
                    if t.x.abs() < teeth { 255 } else { 0 },
                ]
            } else if edit {
                if line {
                    [27, 108, 218, 255]
                } else {
                    [12, 46, 113, 255]
                }
            } else if line {
                [236, 106, 31, 255]
            } else {
                [135, 44, 17, 255]
            };
            base.push(rgba);
        }
    }
    let linear = |v: u8| {
        let v = v as f32 / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    let encode = |v: f32| {
        let s = if v <= 0.0031308 {
            12.92 * v
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        };
        (s * 255.0).round() as u8
    };
    let mut levels = Vec::new();
    let mut rgba = base;
    let mut width = edge as usize;
    let coverage = rgba.iter().filter(|p| p[3] >= 128).count() as f32 / rgba.len() as f32;
    loop {
        // Preserve cutout coverage at the authored threshold. Retain unscaled area means for downsampling.
        let scale = if leaf && width != edge as usize && width > 1 {
            let mut alpha: Vec<_> = rgba.iter().map(|p| p[3]).collect();
            let rank = ((1.0 - coverage) * alpha.len() as f32).floor() as usize;
            let cutoff = *alpha.select_nth_unstable(rank.min(rgba.len() - 1)).1;
            128.0 / f32::from(cutoff.max(1))
        } else {
            1.0
        };
        for &[r, g, b, a] in &rgba {
            levels.extend([r, g, b, (f32::from(a) * scale).round() as u8]);
        }
        if width == 1 {
            break;
        }
        let mut next = Vec::new();
        for y in 0..width / 2 {
            for x in 0..width / 2 {
                let i = 2 * y * width + 2 * x;
                let mut sum = Vec3::ZERO;
                let mut weight = 0.0;
                for k in [i, i + 1, i + width, i + width + 1] {
                    let [r, g, b, a] = rgba[k];
                    let w = f32::from(a) / 255.0;
                    weight += w;
                    sum += Vec3::new(linear(r), linear(g), linear(b)) * w;
                }
                let rgb = sum / weight.max(0.000001);
                next.push([
                    encode(rgb.x),
                    encode(rgb.y),
                    encode(rgb.z),
                    (weight * 63.75).round() as u8,
                ]);
            }
        }
        rgba = next;
        width /= 2;
    }
    img.data = Some(levels);
    img
}

enum PaintEdit {
    Upload(Box<Image>),
    Bind(Handle<Image>),
}

struct Props {
    face: Handle<StandardMaterial>,
    paint: Handle<Image>,
    leaf: Handle<Image>,
    cloth: MaterialRegistration,
}

fn install(game: &mut Renderer, managed: bool) -> Result<Props> {
    let world = game.app.world_mut();
    let paint = world
        .resource_mut::<Assets<Image>>()
        .add(patterned(512, false, false));
    let mut leaf_source = patterned(256, true, false);
    if std::env::var_os("SOLARIK_MATERIAL_NO_LEAF").is_some() {
        for alpha in leaf_source
            .data
            .as_mut()
            .unwrap()
            .iter_mut()
            .skip(3)
            .step_by(4)
        {
            *alpha = 0;
        }
    }
    let leaf = world.resource_mut::<Assets<Image>>().add(leaf_source);
    let head = world.resource::<scene::actor::ActorRig>().head;
    let face = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: Color::WHITE,
            base_color_texture: Some(paint.clone()),
            emissive: LinearRgba::rgb(0.22, 0.22, 0.22),
            emissive_texture: Some(paint.clone()),
            perceptual_roughness: 0.48,
            ..default()
        });
    world.entity_mut(head).insert(MeshMaterial3d(face.clone()));
    let card = scene::ray_mesh(world, Rectangle::new(0.46, 0.59).into())?;
    // A constant emission identifies covered intersections even on the unlit back of the leaf.
    // The ordinary capture measures the original lighting; this pass measures only the silhouette.
    let leaf_guide = std::env::var_os("SOLARIK_MATERIAL_LEAF_GUIDE").is_some();
    let surface = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: if leaf_guide {
                Color::BLACK
            } else {
                Color::WHITE
            },
            emissive: if leaf_guide {
                LinearRgba::rgb(0.0, 0.0, 4.0)
            } else {
                LinearRgba::BLACK
            },
            base_color_texture: Some(leaf.clone()),
            perceptual_roughness: 0.74,
            double_sided: true,
            cull_mode: None,
            alpha_mode: AlphaMode::Mask(0.5),
            ..default()
        });
    world.spawn((
        Name::new("Cutout leaf"),
        SceneObject,
        Mesh3d(card.clone()),
        RaytracingMesh3d(card),
        MeshMaterial3d(surface),
        Transform::from_xyz(-0.25, 1.03, 0.33).with_rotation(Quat::from_rotation_z(-0.31)),
    ));
    let coverage = world
        .resource_mut::<Assets<Image>>()
        .add(image(1, [255, 0, 0, 0]));
    let cloth = detail_material(world, 32, &coverage)?;
    let sleeve = world.resource::<scene::actor::ActorRig>().sleeve;
    cloth.bind(world, sleeve);
    if managed {
        let detailed = world
            .resource::<Assets<bevy_solarik::surface_detail::DetailedMaterial>>()
            .get(cloth.detailed().unwrap())
            .unwrap();
        let ids = [
            paint.id(),
            leaf.id(),
            detailed.extension.colour.id(),
            detailed.extension.detail.id(),
        ];
        world.resource_mut::<StreamedImageAssets>().0.extend(ids);
    }
    Ok(Props {
        face,
        paint,
        leaf,
        cloth,
    })
}

fn approach(frame: usize) -> Transform {
    let t = match frame {
        0..24 => 0.0,
        24..56 => (frame - 24) as f32 / 32.0,
        56..95 => 1.0,
        95..121 => (121 - frame) as f32 / 26.0,
        121..153 => (frame - 121) as f32 / 32.0,
        _ => 1.0,
    };
    let (eye, target, _) = scene::actor::camera();
    Transform::from_translation(eye.lerp(Vec3::new(0.01, 1.41, 1.95), t))
        .looking_at(target.lerp(Vec3::new(-0.025, 1.24, 0.0), t), Vec3::Y)
}

// A rapid reveal of a 48 m gallery with several hundred curved diffuse receivers.
fn install_cache_gallery(world: &mut World, polished: bool) -> Result<()> {
    let origin = Vec3::new(128.0, 0.0, 0.0);
    let cube = scene::ray_mesh(world, Cuboid::from_size(Vec3::ONE).into())?;
    let sphere = scene::ray_mesh(world, Sphere::new(1.0).mesh().uv(12, 8))?;
    let mut materials = world.resource_mut::<Assets<StandardMaterial>>();
    let stone = materials.add(StandardMaterial {
        base_color: Color::linear_rgb(0.47, 0.46, 0.42),
        perceptual_roughness: if polished { 0.1 } else { 0.74 },
        ..default()
    });
    let lamp = materials.add(StandardMaterial {
        emissive: LinearRgba::rgb(15.0, 13.0, 11.0),
        ..default()
    });
    let mut place = |name: &'static str,
                     mesh: &Handle<Mesh>,
                     material: &Handle<StandardMaterial>,
                     position: Vec3,
                     scale: Vec3| {
        world.spawn((
            Name::new(name),
            SceneObject,
            Mesh3d(mesh.clone()),
            RaytracingMesh3d(mesh.clone()),
            MeshMaterial3d(material.clone()),
            Transform::from_translation(origin + position).with_scale(scale),
        ));
    };
    for (pos, scale) in [
        (Vec3::new(0.0, -0.25, 0.0), Vec3::new(48.0, 0.5, 48.0)),
        (Vec3::new(0.0, 14.0, 0.0), Vec3::new(48.0, 0.5, 48.0)),
        (Vec3::new(0.0, 7.0, -24.0), Vec3::new(48.0, 14.0, 0.5)),
        (Vec3::new(0.0, 7.0, 24.0), Vec3::new(48.0, 14.0, 0.5)),
        (Vec3::new(-24.0, 7.0, 0.0), Vec3::new(0.5, 14.0, 48.0)),
        (Vec3::new(24.0, 7.0, 0.0), Vec3::new(0.5, 14.0, 48.0)),
    ] {
        place("Gallery wall", &cube, &stone, pos, scale);
    }
    for x in -8..=8 {
        for z in -8..=8 {
            let height = 0.8 + ((x * x + z * z + x * z) % 9) as f32 * 0.28;
            place(
                "Gallery sphere",
                &sphere,
                &stone,
                Vec3::new(x as f32 * 2.6, height, z as f32 * 2.6),
                Vec3::new(1.03, height, 1.03),
            );
        }
    }
    place(
        "Gallery light",
        &cube,
        &lamp,
        Vec3::new(0.0, 13.6, 0.0),
        Vec3::new(18., 0.16, 12.),
    );
    Ok(())
}

#[test]
#[ignore = "times completed offscreen GPU frames while game textures stream past a moving camera"]
fn measure_material_approach() -> Result<()> {
    let out = std::env::var_os("SOLARIK_MATERIAL_CAPTURE").map(std::path::PathBuf::from);
    let width: u32 = std::env::var("SOLARIK_MATERIAL_WIDTH")
        .unwrap_or_else(|_| "320".into())
        .parse()?;
    let seed: u32 = std::env::var("SOLARIK_MATERIAL_SEED")
        .unwrap_or_else(|_| "17".into())
        .parse()?;
    let managed = std::env::var("SOLARIK_MATERIAL_MODE").as_deref() != Ok("full");
    let size = UVec2::new(width, width * 9 / 16);
    if let Some(dir) = &out {
        fs::create_dir_all(dir)?;
    }
    let image_frame = std::env::var("SOLARIK_MATERIAL_IMAGE_FRAME")
        .ok()
        .map(|v| v.parse::<usize>())
        .transpose()?;
    let profile = std::env::var_os("SOLARIK_MATERIAL_PROFILE").is_some();
    let wall_start = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?;
    let startup = Instant::now();
    let mut game = Renderer::with_pipeline_compilation(&[Mode::Realtime], profile, false, false)?;
    let init_ms = startup.elapsed().as_secs_f64() * 1000.0;
    let first = game.start(
        Subject::ActorBaked,
        Mode::Realtime,
        size,
        seed,
        Coverage::Fixed,
    )?;
    let camera_ready_ms = startup.elapsed().as_secs_f64() * 1000.0;
    let clocks = if profile {
        game.app
            .sub_app_mut(RenderApp)
            .add_systems(bevy::render::ExtractSchedule, extract_material_clocks);
        let clock = || {
            LightingGpuTimer::with_pairs(
                &game.device,
                &game.queue,
                SolarikLightingStageTrace::QUERY_COUNT / 2,
            )
            .ok_or("GPU timestamps unavailable")
        };
        let clocks = [clock()?, clock()?];
        game.app
            .world_mut()
            .entity_mut(first.camera)
            .insert(MaterialViewClock(clocks[0].queries.clone()));
        Some(clocks)
    } else {
        None
    };
    let (labels, intervals): (Vec<_>, Vec<_>) = lighting_stage_intervals().unzip();
    let mut props = install(&mut game, managed)?;
    let gallery = std::env::var("SOLARIK_MATERIAL_CACHE_GALLERY").ok();
    if let Some(finish) = &gallery {
        install_cache_gallery(game.app.world_mut(), finish == "polished")?;
    }
    let resident_paint = std::env::var_os("SOLARIK_MATERIAL_RESIDENT_PAINT").is_some();
    let second_frame: usize = std::env::var("SOLARIK_MATERIAL_SECOND_FRAME")
        .unwrap_or_else(|_| "121".into())
        .parse()?;
    // Exercise the public camera lifecycle on two moving perspectives, including a fresh entity
    // after a previous camera with the same extent has gone away.
    let cycle = std::env::var_os("SOLARIK_MATERIAL_CAMERA_CYCLE").is_some();
    const CLOSE_FRAME: usize = 162;
    const REOPEN_FRAME: usize = 178;
    assert!(second_frame < if cycle { CLOSE_FRAME } else { 242 });
    const BUDGET: usize = 65_536;
    game.app
        .world_mut()
        .insert_resource(RenderAssetBytesPerFrame {
            max_bytes: managed.then_some(BUDGET),
        });
    let edits = [patterned(512, false, true), patterned(512, false, false)];
    let edits = edits.map(|image| {
        if resident_paint {
            PaintEdit::Bind(
                game.app
                    .world_mut()
                    .resource_mut::<Assets<Image>>()
                    .add(image),
            )
        } else {
            PaintEdit::Upload(Box::new(image))
        }
    });
    for _ in 0..52 {
        game.frame()?;
    }
    let images = game
        .app
        .sub_app(RenderApp)
        .world()
        .resource::<RenderAssets<GpuImage>>();
    for edit in &edits {
        if let PaintEdit::Bind(handle) = edit {
            assert_eq!(images.get(handle).unwrap().size_2d().x, 512);
        }
    }
    let mut edits = edits.into_iter();
    let warmed_ms = startup.elapsed().as_secs_f64() * 1000.0;
    let library_source = patterned(64, false, false);
    let mut library = Vec::new();
    let mut second: Option<CameraRun> = None;
    let mut stages = Vec::new();
    let mut pipeline_count = game
        .app
        .sub_app(RenderApp)
        .world()
        .resource::<PipelineCache>()
        .pipelines()
        .count();
    let warm_gpu_bytes =
        solarik_reference::device_allocation(game.device.wgpu_device()).map(|r| r.0);
    let mut frames = Vec::new();
    let mut cache_populations =
        std::env::var_os("SOLARIK_MATERIAL_CACHE_COUNTS").map(|_| Vec::new());
    let mut pressure = Vec::new();
    let mut shading_blocks = Vec::new();
    let mut previous_counts: Vec<u32> = Vec::new();
    for frame in 0..242 {
        let start = Instant::now();
        if cycle && frame == CLOSE_FRAME {
            let removed = second.take().expect("second camera was active");
            assert!(game.app.world_mut().despawn(removed.camera));
        }
        let opening = frame == second_frame || (cycle && frame == REOPEN_FRAME);
        if opening {
            let next = second_camera(&mut game, &first, size, seed);
            if let Some(clocks) = &clocks {
                game.app
                    .world_mut()
                    .entity_mut(next.camera)
                    .insert(MaterialViewClock(clocks[1].queries.clone()));
            }
            second = Some(next);
        }
        let world = game.app.world_mut();
        let primary_pose = if gallery.is_some() && (64..192).contains(&frame) {
            let t = (frame - 64) as f32 * 0.018;
            let origin = Vec3::new(128., 0., 0.);
            Transform::from_translation(origin + Vec3::new(16. * t.sin(), 5.6, 16. * t.cos()))
                .looking_at(origin + Vec3::new(0., 2.5, 0.), Vec3::Y)
        } else {
            approach(frame)
        };
        world.entity_mut(first.camera).insert(primary_pose);
        if gallery.is_some() && frame == 224 {
            for view in std::iter::once(&first).chain(second.iter()) {
                world
                    .get_mut::<bevy_solarik::prelude::SolarikLighting>(view.camera)
                    .unwrap()
                    .reset = true;
            }
        }
        if let Some(view) = &second {
            let mut pose = primary_pose;
            if cycle {
                let phase = frame as f32 * 0.047;
                pose.translation += Vec3::new(0.14 + 0.08 * phase.sin(), 0.025 * phase.cos(), 0.0);
                pose.rotate_local_y(-0.035);
            }
            world.entity_mut(view.camera).insert(pose);
        }
        if matches!(frame, 24 | 121) {
            match edits.next().unwrap() {
                PaintEdit::Upload(image) => {
                    world
                        .resource_mut::<Assets<Image>>()
                        .insert(props.paint.id(), *image)?;
                }
                PaintEdit::Bind(handle) => {
                    let mut materials = world.resource_mut::<Assets<StandardMaterial>>();
                    let mut face = materials.get_mut(&props.face).unwrap();
                    face.base_color_texture = Some(handle.clone());
                    face.emissive_texture = Some(handle.clone());
                    props.paint = handle;
                }
            }
        }
        if (16..56).contains(&frame) {
            let count = (5001 - library.len()).min(128);
            for i in library.len()..library.len() + count {
                let mut source = library_source.clone();
                source.data.as_mut().unwrap()[0..2].copy_from_slice(&(i as u16).to_le_bytes());
                let image = world.resource_mut::<Assets<Image>>().add(source);
                if managed {
                    world
                        .resource_mut::<StreamedImageAssets>()
                        .0
                        .insert(image.id());
                }
                library.push(world.resource_mut::<Assets<StandardMaterial>>().add(
                    StandardMaterial {
                        base_color_texture: Some(image),
                        ..default()
                    },
                ));
            }
        }
        let edits_ms = start.elapsed().as_secs_f64() * 1000.0;
        let (update_ms, wait_ms) = game.frame_with_wait()?;
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        let render = game.app.sub_app(RenderApp).world();
        let mesh_instances = render.resource::<bevy::pbr::RenderMeshInstances>();
        let bindings = render.resource::<bevy::pbr::RenderMaterialBindings>();
        for (entity, instance) in render
            .resource::<bevy::pbr::RenderMaterialInstances>()
            .instances
            .iter()
        {
            if let (Some(mesh), Some(binding)) = (
                mesh_instances.render_mesh_queue_data(*entity),
                bindings.get(&instance.asset_id),
            ) {
                let mesh_binding = mesh.material_bindings_index();
                assert_eq!(
                    (mesh_binding.group.0, mesh_binding.slot.0),
                    (binding.group.0, binding.slot.0),
                    "frame {frame}, raster material {:?} moved under {entity:?}",
                    instance.asset_id
                );
            }
        }
        let images = render.resource::<RenderAssets<GpuImage>>();
        let uploads = render.resource::<ImageUploads>();
        let paint_width = images.get(&props.paint).unwrap().size_2d().x;
        let status = game
            .app
            .world()
            .get::<SolarikCameraStatus>(first.camera)
            .unwrap()
            .latest()
            .unwrap();
        assert!(status.scene_ready && status.material_residency.capacity.is_none());
        if managed {
            assert!(uploads.streamed_bytes <= BUDGET);
        }
        if let Some(second) = &second {
            let other = game
                .app
                .world()
                .get::<SolarikCameraStatus>(second.camera)
                .unwrap()
                .latest()
                .unwrap();
            assert_eq!(status.scene_revision, other.scene_revision);
        }
        let live = solarik_reference::device_allocation(game.device.wgpu_device()).map(|r| r.0);
        let completed: Vec<_> = std::iter::once(&first)
            .chain(second.iter())
            .map(|run| {
                let view = game.render_entity(run.camera).unwrap();
                completed_frames(game.app.sub_app(RenderApp).world(), view).unwrap_or(0)
            })
            .collect();
        if !previous_counts.is_empty() {
            assert!(
                completed
                    .iter()
                    .zip(&previous_counts)
                    .all(|(now, old)| *now == old + 1),
                "stalled lighting at frame {frame}: {completed:?}"
            );
        }
        assert!(
            completed.iter().all(|n| *n > 0),
            "unlit view at frame {frame}"
        );
        if opening {
            assert_eq!(completed, [completed[0], 1], "new view inherited history");
        }
        previous_counts.clone_from(&completed);
        let mut view_stages_ms = Vec::new();
        if let Some(clocks) = &clocks {
            for (clock, draws) in clocks.iter().zip(&completed) {
                let mut times = clock.intervals(&game.device, &game.queue, &intervals)?;
                for (&label, time) in labels.iter().zip(&mut times) {
                    if *draws == 1 && label == "world_cache" {
                        // A cold camera has no cache update. A reused query set may hold an older timestamp.
                        *time = None;
                    } else {
                        assert!(time.is_some(), "missing {label} time on frame {frame}");
                    }
                }
                view_stages_ms.push(times);
            }
        }
        let lighting_ms = view_stages_ms.first().and_then(|row| row[0]);
        let added = new_pipelines(&game, pipeline_count);
        pipeline_count += added.len();
        if let Some(batches) = game
            .app
            .world()
            .get_resource::<bevy::render::diagnostic::RenderDiagnosticFrames>()
        {
            for batch in &batches.0 {
                for diagnostic in &batch.diagnostics {
                    let name = diagnostic.path.as_str();
                    if name.contains("solarik_lighting/") && name.ends_with("elapsed_gpu") {
                        stages.push(json!([batch.source_render_frame, name, diagnostic.value]));
                    }
                }
            }
        }
        let render_frame = game
            .app
            .world()
            .resource::<bevy::diagnostic::FrameCount>()
            .0;
        frames.push(json!({
            "frame": frame,
            "start_ms": start.duration_since(startup).as_secs_f64() * 1000.0,
            "render_frame": render_frame,
            "views": completed.len(),
            "completed": completed,
            "ms": ms,
            "edits_ms": edits_ms,
            "before_submit_ms": update_ms - wait_ms,
            "queue_wait_ms": wait_ms,
            "lighting_ms": lighting_ms,
            "view_stages_ms": view_stages_ms,
            "new_pipelines": added,
            "gpu_bytes": live,
            "uploaded": uploads.bytes,
            "streamed": uploads.streamed_bytes,
            "paint_width": paint_width,
            "textures": status.material_residency.textures,
            "atlases": status.material_residency.scan_atlases,
            "revision": status.scene_revision,
            "library": library.len(),
        }));
        if let Some(populations) = &mut cache_populations {
            // Read only after GPU completion in a separate diagnostic replay.
            let counters = bevy_solarik::realtime::graphics_debug::buffers(
                game.app.sub_app_mut(RenderApp).world_mut(),
            );
            let mut counts = Vec::new();
            for (_, buffer) in counters
                .iter()
                .filter(|(name, _)| *name == "cache_active_count")
            {
                counts.push(u32::from_le_bytes(
                    game.buffer_bytes(buffer, 0, 4)?.try_into().unwrap(),
                ));
            }
            counts.sort_unstable();
            populations.push(counts);
            let mut views = Vec::new();
            for run in std::iter::once(&first).chain(second.iter()) {
                let entity = game.render_entity(run.camera).unwrap();
                let (cache, offset, capacity) = bevy_solarik::realtime::graphics_debug::cache_pool(
                    game.app.sub_app(RenderApp).world(),
                    entity,
                )
                .unwrap();
                let counters = game.buffer_bytes(&cache, offset, 12)?;
                let words: &[[u8; 4]; 3] = counters.as_chunks::<4>().0.try_into()?;
                let [occupied, pending, probe_misses] = words.map(u32::from_le_bytes);
                assert!(occupied <= capacity);
                views.push([capacity, occupied, pending, probe_misses]);
            }
            pressure.push(views);
            let extent_view = game.render_entity(first.camera).unwrap();
            let dispatch = bevy_solarik::realtime::graphics_debug::last_shading_dispatch(
                game.app.sub_app(RenderApp).world(),
                extent_view,
            )
            .cloned();
            let blocks = if let Some(buffer) = dispatch {
                Some(u32::from_le_bytes(
                    game.buffer_bytes(&buffer, 12, 4)?.try_into().unwrap(),
                ))
            } else {
                None
            };
            shading_blocks.push(blocks);
        }
        if let Some(out) = out.as_deref()
            && ((width == 320 && [23, 24, 34, 55, 83, 120, 121, 143, 180, 241].contains(&frame))
                || image_frame == Some(frame))
        {
            for (i, view) in std::iter::once(&first).chain(second.iter()).enumerate() {
                crate::output::write_linear(
                    &out.join(format!("frame-{frame:03}-{i}.exr")),
                    size,
                    &game.linear_frame(view, 0)?,
                )?;
                if cycle && opening && i == 1 {
                    fs::write(
                        out.join(format!("mask-{frame:03}-{i}.rgba")),
                        game.actor_visibility_at(view, size)?,
                    )?;
                }
            }
            if image_frame == Some(frame) {
                let view = game.render_entity(first.camera).unwrap();
                let world = game.app.sub_app(RenderApp).world();
                let guides =
                    bevy_solarik::realtime::graphics_debug::denoising_guides(world, view).unwrap();
                fs::write(
                    out.join(format!("guides-{frame:03}")),
                    read_rows(&game.device, &game.queue, guides.texture(), 16)?,
                )?;
            }
            let masks = game.actor_visibility_at(&first, size)?;
            fs::write(out.join(format!("mask-{frame:03}.rgba")), masks)?;
            if [23, 55, 180].contains(&frame) || image_frame == Some(frame) {
                export_approach(&mut game, &props, out, size, frame, primary_pose)?;
                if gallery.is_some()
                    && let Some(run) = &second
                {
                    let pose = *game.app.world().get::<Transform>(run.camera).unwrap();
                    replay::export_scene(
                        game.app.world_mut(),
                        Subject::ActorBaked,
                        pose,
                        size,
                        0,
                        &out.join(format!("pose-{frame:03}-1.json")),
                    )?;
                }
            }
        }
    }
    assert_eq!(library.len(), 5001);
    if let Some(out) = out {
        fs::write(
            out.join("frames.json"),
            serde_json::to_vec(&json!({
                "startup": {
                    "unix_ms": wall_start.as_secs_f64() * 1000.0,
                    "device_init_ms": init_ms,
                    "camera_ready_ms": camera_ready_ms,
                    "scene_warmed_ms": warmed_ms,
                    "gpu_bytes": warm_gpu_bytes,
                },
                "cache_active_cells_sorted": cache_populations,
                "cache_pool_capacity_occupied_pending_probe_misses": pressure,
                "last_view_shading_blocks_at_extent": shading_blocks,
                "stage_labels": labels,
                "managed": managed,
                "resident_paint": resident_paint,
                "second_frame": second_frame,
                "camera_cycle": cycle.then_some([CLOSE_FRAME, REOPEN_FRAME]),
                "size": size.to_array(),
                "seed": seed,
                "adapter": game.adapter,
                "frames": frames,
                "stages": stages,
            }))?,
        )?;
    }
    Ok(())
}

fn export_approach(
    game: &mut Renderer,
    props: &Props,
    out: &Path,
    size: UVec2,
    frame: usize,
    camera: Transform,
) -> Result<()> {
    let world = game.app.world_mut();
    let pose = out.join(format!("pose-{frame:03}.json"));
    replay::export_scene(world, Subject::ActorBaked, camera, size, 0, &pose)?;
    let images = world.resource::<Assets<Image>>();
    for (name, handle) in [("paint", &props.paint), ("leaf", &props.leaf)] {
        let source = images.get(handle).unwrap();
        let n = source.width();
        crate::output::write_png(
            &out.join(format!("{name}-{frame:03}.png")),
            UVec2::splat(n),
            png::ColorType::Rgba,
            &source.data.as_ref().unwrap()[..(n * n * 4) as usize],
        )?;
    }
    assert!(
        world
            .resource::<Assets<bevy_solarik::surface_detail::DetailedMaterial>>()
            .get(props.cloth.detailed().unwrap())
            .is_some()
    );
    Ok(())
}
