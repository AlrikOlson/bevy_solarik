use super::{Result, studio::put};
use bevy::{
    asset::RenderAssetUsages,
    image::{ImageAddressMode, ImageSampler, ImageSamplerDescriptor},
    light::SunDisk,
    math::DVec3,
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};
use bevy_solarik::{
    material::{MaterialModel, MaterialRegistration},
    surface_detail::{DetailCoordinates, SurfaceDetail},
};

/// Each mip filters a periodic calibration swatch. The same eight-layer input is used in both shots.
fn swatch(world: &mut World, colour: bool) -> Handle<Image> {
    let width = 32_u32;
    let mut bytes = Vec::new();
    for _ in 0..8 {
        for mip in 0..=width.ilog2() {
            let side = width >> mip;
            for y in 0..side {
                for x in 0..side {
                    let value = if side > 2 {
                        let u = (x as f32 + 0.5) / side as f32;
                        let v = (y as f32 + 0.5) / side as f32;
                        0.5 + 0.45
                            * (std::f32::consts::TAU
                                * (u + 0.28 * (std::f32::consts::TAU * v).sin()))
                            .sin()
                            * (std::f32::consts::PI / side as f32).sin()
                            / (std::f32::consts::PI / side as f32)
                    } else {
                        0.5
                    };
                    if colour {
                        let srgb = (255.0 * (1.055 * value.powf(1.0 / 2.4) - 0.055)).round() as u8;
                        bytes.extend_from_slice(&[srgb, srgb, srgb, 255]);
                    } else {
                        bytes.extend_from_slice(&[128, 128, 128, 255]);
                    }
                }
            }
        }
    }
    let extent = Extent3d {
        width,
        height: width,
        depth_or_array_layers: 8,
    };
    let format = if colour {
        TextureFormat::Rgba8UnormSrgb
    } else {
        TextureFormat::Rgba8Unorm
    };
    let mut image = Image::new_uninit(
        extent,
        TextureDimension::D2,
        format,
        RenderAssetUsages::default(),
    );
    image.texture_descriptor.mip_level_count = width.ilog2() + 1;
    image.data = Some(bytes);
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        ..ImageSamplerDescriptor::linear()
    });
    world.resource_mut::<Assets<Image>>().add(image)
}

pub fn setup(world: &mut World, state: &str) -> Result<u32> {
    let colour = swatch(world, true);
    let detail = swatch(world, false);
    let mut coverage = |rgba: &[u8; 4]| {
        world.resource_mut::<Assets<Image>>().add(Image::new_fill(
            Extent3d::default(),
            TextureDimension::D2,
            rgba,
            TextureFormat::Rgba8Unorm,
            RenderAssetUsages::default(),
        ))
    };
    let surface = SurfaceDetail {
        coordinates: DetailCoordinates::new(
            DVec3::ZERO,
            [if state == "fine" { 0.25 } else { 1.0 }; 8],
        )
        .unwrap(),
        meso_colour: colour.clone(),
        meso_detail: detail.clone(),
        colour,
        detail,
        coverage0: coverage(&[255, 0, 0, 0]),
        coverage1: coverage(&[0; 4]),
        gaussian_parameters: Vec4::ZERO,
        gaussian_mask: None,
        lommel: Vec4::ZERO,
    };
    let (patch, base) = put(
        world,
        Mesh::from(Cuboid::new(3.4, 1.9, 0.25)),
        StandardMaterial::from(Color::linear_rgb(0.35, 0.23, 0.12)),
        Transform::from_rotation(Quat::from_rotation_y(0.32) * Quat::from_rotation_x(-0.15)),
    )?;
    let registration =
        MaterialRegistration::new(world, base, MaterialModel::Detailed(Box::new(surface)))
            .map_err(|e| format!("detail registration: {e:?}"))?;
    if !registration.bind(world, patch) {
        return Err("failed to bind the detail swatch".into());
    }
    world.spawn((
        DirectionalLight {
            illuminance: 8.0,
            ..default()
        },
        SunDisk {
            angular_size: 0.08,
            ..default()
        },
        Transform::from_xyz(-0.7, 1.0, 2.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    Ok(48)
}
