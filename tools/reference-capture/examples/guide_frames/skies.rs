use super::Result;
use bevy::{
    asset::RenderAssetUsages,
    camera::Exposure,
    math::DVec3,
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};
use bevy_solarik::{
    atmosphere::{AtmosphereCamera, AtmosphereEnvironment, AtmosphereState},
    point_sky::{PhotometricPoint, PointSky},
    radiance_sky::RadianceSky,
    rings::{RingData, RingParameters, RingShadow, RingView},
    stellar_disks::StellarDisks,
    thin_volume::{GaussianKernel, ThinVolumes},
};

fn opaque(world: &mut World, mesh: Mesh, color: Color, transform: Transform) {
    let mesh = world.resource_mut::<Assets<Mesh>>().add(mesh);
    let material = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: color,
            unlit: true,
            ..default()
        });
    world.spawn((Mesh3d(mesh), MeshMaterial3d(material), transform));
}

/// A known input field lets a reader distinguish the background from catalogue points.
fn background(world: &mut World) -> Handle<Image> {
    let (width, height) = (192, 96);
    let mut bytes = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let u = x as f32 / width as f32;
            let v = y as f32 / height as f32;
            let band =
                (-((v - 0.5 - 0.1 * (std::f32::consts::TAU * u).cos()) / 0.036).powi(2)).exp();
            for value in [
                0.012 + 0.15 * band,
                0.025 + 0.12 * band,
                0.065 + 0.22 * band,
                1.0,
            ] {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
    }
    let image = Image::new(
        Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        bytes,
        TextureFormat::Rgba32Float,
        RenderAssetUsages::default(),
    );
    world.resource_mut::<Assets<Image>>().add(image)
}

pub fn setup(world: &mut World, camera: Entity, subject: &str, state: &str) -> Result<()> {
    match (subject, state) {
        ("atmosphere", "day" | "sunset") => {
            let elevation = if state == "day" { 32.0_f32 } else { 3.0_f32 }.to_radians();
            let azimuth = 16.0_f32.to_radians();
            let sky = AtmosphereEnvironment::new(&mut world.resource_mut::<Assets<Image>>());
            world.insert_resource(sky);
            world.insert_resource(AtmosphereState {
                sun_direction: Vec3::new(
                    azimuth.sin() * elevation.cos(),
                    elevation.sin(),
                    -azimuth.cos() * elevation.cos(),
                ),
                stars: 0.0,
                moon_illuminance: 0.0,
                ..default()
            });
            world.entity_mut(camera).insert((
                AtmosphereCamera,
                Exposure { ev100: 13.0 },
                Transform::from_rotation(Quat::from_rotation_x(10.0_f32.to_radians())),
            ));
        }
        ("star", "near" | "far") => {
            let field = background(world);
            world.entity_mut(camera).insert(RadianceSky(field));
            let radius: f32 = if state == "near" { 0.055 } else { 0.01375 };
            let illuminance = 15.0 * std::f32::consts::PI * radius.sin().powi(2);
            let direction = Vec3::new(0.07, 0.03, -1.0).normalize();
            world.entity_mut(camera).insert(StellarDisks {
                direction: [direction.extend(radius), Vec4::ZERO],
                irradiance: [
                    Vec3::new(1.0, 0.70, 0.38).extend(0.0) * illuminance,
                    Vec4::ZERO,
                ],
            });
        }
        ("photometry", "field" | "catalogue") => {
            let map = background(world);
            world.entity_mut(camera).insert(RadianceSky(map));
            if state == "catalogue" {
                let directions = [
                    (-0.26, 0.14),
                    (-0.20, 0.08),
                    (-0.14, 0.11),
                    (-0.12, 0.015),
                    (-0.03, 0.06),
                    (0.10, -0.06),
                    (0.15, -0.02),
                    (0.27, -0.11),
                    (0.30, 0.16),
                ];
                let points = directions
                    .into_iter()
                    .enumerate()
                    .map(|(i, (x, y))| PhotometricPoint {
                        position: Vec3::new(x, y, -1.0).normalize().extend(if i % 3 == 0 {
                            0.00032
                        } else {
                            0.00012
                        }),
                        colour: Vec4::ONE,
                    })
                    .collect::<Vec<_>>();
                world.entity_mut(camera).insert(PointSky {
                    points: points.into(),
                    observer: Vec3::ZERO,
                });
            }
        }
        ("volume", "open" | "occluded") => {
            let glow = GaussianKernel::axial(
                DVec3::new(0.0, 0.0, -30.0),
                DVec3::Y,
                2.0,
                8.0,
                DVec3::new(40.0, 20.0, 5.0),
            )
            .ok_or("invalid volume")?;
            world.entity_mut(camera).insert(ThinVolumes(vec![glow]));
            if state == "occluded" {
                opaque(
                    world,
                    Mesh::from(Cuboid::new(1.4, 8.0, 0.12)),
                    Color::srgb(0.12, 0.16, 0.20),
                    Transform::from_xyz(0.7, -1.5, -12.0),
                );
            }
        }
        ("ring", "open" | "grazing" | "lit" | "shadow") => {
            let tilt = if state == "grazing" {
                78.0_f32
            } else {
                50.0_f32
            }
            .to_radians();
            let normal = Vec3::new(0.0, tilt.sin(), tilt.cos());
            let centre = Vec3::new(0.0, 0.0, -1200.0);
            let samples = (0..96)
                .map(|i| {
                    let tau = match i {
                        0..=18 => 0.22,
                        19..=48 => 1.25,
                        49..=56 => 0.0,
                        _ => 0.48,
                    };
                    Vec4::new(tau, 0.75, 0.12, 0.0)
                })
                .collect();
            let shadow_control = matches!(state, "lit" | "shadow");
            let light = if shadow_control {
                Vec3::new(-0.62, -0.32, 0.72)
            } else {
                Vec3::new(-0.6, 0.5, 0.6)
            }
            .normalize();
            let ring = RingData {
                p: RingParameters {
                    centre: centre.extend(3.0),
                    normal: normal.extend(165.0),
                    axis: Vec3::X.extend(390.0),
                    sun: light.extend(0.005),
                    irradiance: Vec4::new(35.0, 24.0, 15.0, 1.0),
                    planet: Vec4::new(110.0, 110.0, 110.0, 165.0),
                    profile: Vec4::new((390.0 - 165.0) / 95.0, 0.0, 0.0, 0.0),
                },
                samples,
            };
            if shadow_control {
                // Isolate light reaching the sphere. The foreground ring is omitted from both close-ups.
                let mut shadow = ring;
                shadow.p.profile.z = f32::from(state == "shadow");
                world.insert_resource(RingShadow(shadow));
                super::studio::put(
                    world,
                    Sphere::new(110.0).mesh().uv(128, 80),
                    StandardMaterial::from(Color::linear_rgb(0.19, 0.28, 0.38)),
                    Transform::from_translation(centre),
                )?;
                world.spawn((
                    DirectionalLight {
                        illuminance: 22.0,
                        ..default()
                    },
                    bevy::light::SunDisk {
                        angular_size: 0.01,
                        ..default()
                    },
                    Transform::from_translation(light).looking_at(Vec3::ZERO, Vec3::Y),
                ));
                world
                    .entity_mut(camera)
                    .insert(Projection::Perspective(PerspectiveProjection {
                        fov: 15.0_f32.to_radians(),
                        ..default()
                    }));
            } else {
                world.entity_mut(camera).insert(RingView(ring));
                opaque(
                    world,
                    Mesh::from(Sphere::new(110.0)),
                    Color::srgb(0.30, 0.38, 0.46),
                    Transform::from_translation(centre),
                );
            }
        }
        _ => return Err(format!("unknown sky control {subject}-{state}").into()),
    }
    Ok(())
}
