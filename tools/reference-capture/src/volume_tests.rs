//! Time the ordinary fog and light components against a GPU-completed, fog-off control.
use super::*;
use bevy::{
    asset::RenderAssetUsages,
    camera::{Hdr, ShadowLodOrigin},
    diagnostic::DiagnosticsStore,
    image::ImageSampler,
    light::{
        CascadeShadowConfigBuilder, DirectionalLightShadowMap, FogVolume, VolumetricFog,
        VolumetricLight,
    },
    render::render_resource::{Extent3d, TextureDimension},
    shader::Shader,
};
use std::{fs, path::PathBuf};

pub(super) fn smoke_texture(dense: bool) -> Image {
    let side = 32;
    let mut voxels = Vec::with_capacity((side as usize).pow(3));
    for z in 0..side {
        for y in 0..side {
            for x in 0..side {
                let p = (Vec3::new(x as f32, y as f32, z as f32) + 0.5) / side as f32;
                let centre = 0.46 + 0.15 * (11.0 * p.y + 2.0 * p.z).sin();
                let radius = 0.10 + 0.18 * p.y;
                let distance = Vec2::new(p.x - centre, p.z - 0.53).length_squared();
                let plume = (-distance / (radius * radius)).exp();
                let density = if dense { 0.2 + 0.8 * plume } else { plume };
                voxels.push((255.0 * density) as u8);
            }
        }
    }
    let mut image = Image::new(
        Extent3d {
            width: side,
            height: side,
            depth_or_array_layers: side,
        },
        TextureDimension::D3,
        voxels,
        TextureFormat::R8Unorm,
        RenderAssetUsages::default(),
    );
    image.sampler = ImageSampler::linear();
    image
}

fn install_workshop(world: &mut World, lights: usize, field: &str) -> Entity {
    world.insert_resource(DirectionalLightShadowMap { size: 512 });
    let cube = world
        .resource_mut::<Assets<Mesh>>()
        .add(Cuboid::new(1.0, 1.0, 1.0));
    let mut block = |position: Vec3, size: Vec3, color: Color| {
        let material = world
            .resource_mut::<Assets<StandardMaterial>>()
            .add(StandardMaterial {
                base_color: color,
                unlit: true,
                ..default()
            });
        world.spawn((
            Mesh3d(cube.clone()),
            MeshMaterial3d(material),
            Transform::from_translation(position).with_scale(size),
        ));
    };
    block(
        Vec3::new(0.0, 0.0, -2.4),
        Vec3::new(9.0, 5.0, 0.1),
        Color::srgb(0.16, 0.19, 0.20),
    );
    block(
        Vec3::new(-0.25, -0.14, -2.0),
        Vec3::new(2.4, 1.65, 0.18),
        Color::srgb(0.92, 0.46, 0.12),
    );
    for x in [-0.85, -0.4, 0.05, 0.5] {
        block(
            Vec3::new(x, -0.14, -1.75),
            Vec3::new(0.075, 1.7, 0.15),
            Color::srgb(0.11, 0.09, 0.08),
        );
    }
    for (index, position) in [
        Vec3::new(2., 3., 1.),
        Vec3::new(-2., 1., -1.),
        Vec3::new(1., 2., -2.),
    ]
    .into_iter()
    .take(lights)
    .enumerate()
    {
        world.spawn((
            DirectionalLight {
                illuminance: 6.0 + index as f32 * 2.0,
                shadow_maps_enabled: true,
                ..default()
            },
            VolumetricLight,
            CascadeShadowConfigBuilder {
                num_cascades: 1,
                maximum_distance: 20.0,
                ..default()
            }
            .build(),
            Transform::from_translation(position).looking_at(Vec3::ZERO, Vec3::Y),
        ));
    }
    world.spawn((
        PointLight {
            color: Color::srgb(1.0, 0.55, 0.24),
            intensity: 22.0,
            range: 6.0,
            ..default()
        },
        VolumetricLight,
        Transform::from_xyz(-0.7, -0.5, -0.4),
    ));
    let texture = (field != "uniform").then(|| {
        world
            .resource_mut::<Assets<Image>>()
            .add(smoke_texture(field == "dense"))
    });
    world
        .spawn((
            FogVolume {
                density_texture: texture,
                density_factor: 2.5,
                absorption: 0.7,
                scattering: 0.35,
                scattering_asymmetry: 0.15,
                ..default()
            },
            Transform::from_scale(Vec3::new(5.5, 3.5, 2.0)),
        ))
        .id()
}

#[test]
#[ignore = "times and reads back offscreen volumetric lighting on a physical GPU"]
fn workshop_fog_frame_cost() -> Result<()> {
    let output = std::env::var_os("SOLARIK_FOG_CAPTURE").map(PathBuf::from);
    let width: u32 = std::env::var("SOLARIK_FOG_WIDTH")
        .unwrap_or_else(|_| "320".into())
        .parse()?;
    let frames: u32 = std::env::var("SOLARIK_FOG_FRAMES")
        .unwrap_or_else(|_| "31".into())
        .parse()?;
    let lights: usize = std::env::var("SOLARIK_FOG_LIGHTS")
        .unwrap_or_else(|_| "3".into())
        .parse()?;
    assert!((64..=3840).contains(&width) && (3..=501).contains(&frames) && lights <= 3);
    let size = UVec2::new(width, width * 9 / 16);
    let field = std::env::var("SOLARIK_FOG_FIELD").unwrap_or_else(|_| "plume".into());
    assert!(matches!(field.as_str(), "plume" | "dense" | "uniform"));
    let profile = std::env::var_os("SOLARIK_FOG_DIAGNOSTICS").is_some();
    let mut game = Renderer::initialize(&[], profile)?;
    let world = game.app.world_mut();
    let fog_entity = install_workshop(world, lights, &field);
    let target = world
        .resource_mut::<Assets<Image>>()
        .add(Image::new_target_texture(
            size.x,
            size.y,
            TextureFormat::Rgba8UnormSrgb,
            None,
        ));
    let camera = world
        .spawn((
            Camera3d::default(),
            Hdr,
            ShadowLodOrigin,
            RenderTarget::Image(target.into()),
            CameraMainTextureUsages::default().with(TextureUsages::COPY_SRC),
            Msaa::Off,
            EXPOSURE,
            Tonemapping::None,
            DebandDither::Disabled,
            Transform::from_xyz(0., 0., 3.5),
        ))
        .id();
    for _ in 0..16 {
        game.frame()?;
    }
    if let Some(file) = std::env::var_os("SOLARIK_FOG_SHADER") {
        let mut assets = game.app.world_mut().resource_mut::<Assets<Shader>>();
        let (id, path) = assets
            .iter()
            .find(|(_, shader)| shader.path.ends_with("/volumetric_fog.wesl"))
            .map(|(id, shader)| (id, shader.path.clone()))
            .ok_or("fog shader missing")?;
        assets.insert(id, Shader::from_wesl(fs::read_to_string(file)?, path))?;
    }

    let capture = |game: &Renderer, name: &str| -> Result<Vec<[f32; 4]>> {
        let view = game.render_entity(camera).ok_or("fog view missing")?;
        let target = game
            .app
            .sub_app(RenderApp)
            .world()
            .get::<ViewTarget>(view)
            .ok_or("HDR target missing")?;
        let pixels = read_texture(&game.device, &game.queue, target.main_texture())?;
        if let Some(dir) = &output {
            fs::create_dir_all(dir)?;
            crate::output::write_linear(&dir.join(format!("{name}.exr")), size, &pixels)?;
        }
        Ok(pixels)
    };
    let density_image = game
        .app
        .world()
        .get::<FogVolume>(fog_entity)
        .unwrap()
        .density_texture
        .clone();
    let sparsity = |game: &Renderer, handle: &Handle<Image>| -> Result<bool> {
        let images = game
            .app
            .sub_app(RenderApp)
            .world()
            .resource::<RenderAssets<GpuImage>>();
        Ok(images
            .get(handle.id())
            .ok_or("missing resident fog texture")?
            .sparse_red_volume)
    };
    if let Some(handle) = &density_image {
        assert_eq!(sparsity(&game, handle)?, field == "plume");
    }

    let mut clear = Vec::new();
    for _ in 0..frames {
        clear.push(game.frame()?);
    }
    let clear_image = capture(&game, "clear")?;
    game.app
        .world_mut()
        .entity_mut(camera)
        .insert(VolumetricFog {
            step_count: 64,
            jitter: 0.0,
            ambient_intensity: 0.0,
            ..default()
        });
    for _ in 0..16 {
        game.frame()?;
    }
    let mut times = Vec::new();
    let mut peak_bytes = None;
    let mut first = Vec::new();
    let mut fog_gpu_ms = Vec::new();
    let mut last_gpu_sample = None;
    for frame in 0..frames {
        let start = Instant::now();
        let t = frame as f32 / (frames - 1) as f32;
        let mut fog = game
            .app
            .world_mut()
            .get_mut::<FogVolume>(fog_entity)
            .unwrap();
        if field == "uniform" {
            fog.density_factor = 2.5 - t;
        } else {
            fog.density_texture_offset.x = 0.12 * t;
        }
        game.frame()?;
        times.push(start.elapsed().as_secs_f64() * 1000.0);
        peak_bytes = peak_bytes
            .max(solarik_reference::device_allocation(game.device.wgpu_device()).map(|x| x.0));
        if profile
            && let Some(measurement) = game
                .app
                .world()
                .resource::<DiagnosticsStore>()
                .iter()
                .find(|d| {
                    d.path()
                        .as_str()
                        .ends_with("volumetric_lighting/elapsed_gpu")
                })
                .and_then(|d| d.measurement())
            && last_gpu_sample != Some(measurement.time)
        {
            fog_gpu_ms.push(measurement.value);
            last_gpu_sample = Some(measurement.time);
        }
        if frame == 0 {
            first = capture(&game, "start")?;
        }
    }
    let last = capture(&game, "end")?;
    let difference = |a: &[[f32; 4]], b: &[[f32; 4]]| -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x[0] - y[0]).abs() as f64)
            .sum::<f64>()
            / a.len() as f64
    };
    let visible = difference(&clear_image, &first);
    let edited = difference(&first, &last);
    assert!(
        visible > 0.001 && edited > 0.001,
        "fog or density edit missing: {visible}, {edited}"
    );
    if let Some(handle) = &density_image {
        // Reusing the same texture handle must publish its new sparsity with the uploaded pixels.
        game.app
            .world_mut()
            .resource_mut::<Assets<Image>>()
            .get_mut(handle)
            .unwrap()
            .data = smoke_texture(field == "plume").data;
        for _ in 0..6 {
            game.frame()?;
        }
        assert_eq!(sparsity(&game, handle)?, field != "plume");
    }
    if let Some(dir) = output {
        fs::write(
            dir.join("frames.json"),
            serde_json::to_vec_pretty(&json!({
                "adapter": game.adapter, "size": size.to_array(), "directional_lights": lights,
                "point_lights": 1, "steps": 64, "field": field, "frames": frames, "clear_frame_ms": clear,
                "fog_pass_gpu_ms": fog_gpu_ms,
                "fog_frame_ms": times, "peak_device_bytes": peak_bytes,
                "mean_abs_red_change_with_fog": visible, "mean_abs_red_change_after_edit": edited
            }))?,
        )?;
    }
    Ok(())
}
