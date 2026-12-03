//! Opposing backstage dressing mirrors expose paths that reflect several times before reaching a bulb.
use super::{SceneObject, emissive, material, place, ray_mesh};
use crate::Result;
use bevy::prelude::*;

pub(super) fn setup(world: &mut World) -> Result<()> {
    let cube = ray_mesh(world, Cuboid::new(1.0, 1.0, 1.0).into())?;
    let cylinder = ray_mesh(world, Cylinder::new(1.0, 1.0).mesh().resolution(32).build())?;
    let sphere = ray_mesh(world, Sphere::new(1.0).mesh().uv(32, 20))?;
    let mirror = material(world, [0.965, 0.975, 0.98], 0.0, 1.0);
    let brass = material(world, [0.74, 0.55, 0.30], 0.24, 0.85);
    let oak = material(world, [0.48, 0.31, 0.19], 0.42, 0.0);
    let enamel = material(world, [0.16, 0.32, 0.33], 0.42, 0.15);
    let ivory = material(world, [0.80, 0.77, 0.67], 0.46, 0.0);
    let glass_green = material(world, [0.12, 0.42, 0.32], 0.15, 0.25);
    let ochre = material(world, [0.80, 0.38, 0.12], 0.19, 0.35);
    let burgundy = material(world, [0.52, 0.075, 0.16], 0.26, 0.1);
    let dark = material(world, [0.08, 0.09, 0.095], 0.28, 0.36);
    let warm = emissive(world, [5.5, 3.4, 1.7]);
    let cool = emissive(world, [1.8, 4.0, 4.9]);

    let block = |world: &mut World, mat: &Handle<StandardMaterial>, position: Vec3, scale: Vec3| {
        place(
            world,
            &cube,
            mat,
            Transform::from_translation(position).with_scale(scale),
        );
    };
    let upright = |world: &mut World,
                   mat: &Handle<StandardMaterial>,
                   x: f32,
                   bottom: f32,
                   z: f32,
                   radius: f32,
                   height: f32| {
        place(
            world,
            &cylinder,
            mat,
            Transform::from_xyz(x, bottom + height * 0.5, z)
                .with_scale(Vec3::new(radius, height, radius)),
        );
    };

    // Each station has a mirror inset in brass and painted wood, with screw-in bulbs.
    // The rear station is outside the camera frustum and visible through reflection.
    for (z, face, half_width, lamp) in [(0.0, 1.0, 1.09, &warm), (3.18, -1.0, 1.55, &cool)] {
        let at = |x: f32, y: f32, depth: f32| Vec3::new(x, y, z + face * depth);
        block(
            world,
            &enamel,
            at(0.0, 1.25, -0.12),
            Vec3::new(9.0, 4.0, 0.10),
        );
        block(
            world,
            &oak,
            at(0.0, 1.16, -0.05),
            Vec3::new(2.0 * half_width + 0.28, 1.71, 0.13),
        );
        block(
            world,
            &brass,
            at(0.0, 1.16, 0.02),
            Vec3::new(2.0 * half_width + 0.042, 1.49, 0.035),
        );
        block(
            world,
            &mirror,
            at(0.0, 1.16, 0.047),
            Vec3::new(2.0 * half_width, 1.45, 0.025),
        );
        block(
            world,
            &oak,
            at(0.0, 0.32, 0.19),
            Vec3::new(2.0 * half_width + 0.76, 0.085, 0.76),
        );
        block(
            world,
            &enamel,
            at(0.0, 0.0, 0.11),
            Vec3::new(2.0 * half_width + 0.62, 0.56, 0.52),
        );
        for side in [-1.0, 1.0] {
            let x = side * (half_width + 0.081);
            for y in [0.55, 0.85, 1.15, 1.45, 1.75] {
                place(
                    world,
                    &cylinder,
                    &brass,
                    Transform::from_translation(at(x, y, 0.069))
                        .with_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2))
                        .with_scale(Vec3::new(0.041, 0.086, 0.041)),
                );
                place(
                    world,
                    &sphere,
                    lamp,
                    Transform::from_translation(at(x, y, 0.145)).with_scale(Vec3::splat(0.055)),
                );
            }
            block(
                world,
                &brass,
                at(side * half_width * 0.53, 0.22, 0.381),
                Vec3::new(0.19, 0.018, 0.024),
            );
        }
    }
    // Perfume atomizers, a powder compact, and a lipstick give the reflections distinct landmarks.
    let shelf = 0.363;
    for (x, z, radius, height, body) in [
        (-0.76, 0.38, 0.092, 0.21, &glass_green),
        (-0.55, 0.30, 0.065, 0.16, &ochre),
        (0.97, 3.00, 0.105, 0.27, &burgundy),
    ] {
        upright(world, body, x, shelf, z, radius, height);
        upright(world, &brass, x, shelf + height, z, radius * 0.52, 0.025);
        upright(
            world,
            &dark,
            x,
            shelf + height + 0.025,
            z,
            radius * 0.46,
            0.070,
        );
        block(
            world,
            &ivory,
            Vec3::new(x, shelf + 0.52 * height, z + radius * 0.96),
            Vec3::new(radius * 0.86, height * 0.32, 0.006),
        );
    }
    upright(world, &brass, 0.63, shelf, 0.39, 0.115, 0.024);
    upright(world, &ivory, 0.63, shelf + 0.024, 0.39, 0.109, 0.021);
    upright(world, &dark, 0.84, shelf, 0.33, 0.024, 0.097);
    upright(world, &brass, 0.84, shelf + 0.097, 0.33, 0.022, 0.044);
    upright(world, &burgundy, 0.84, shelf + 0.141, 0.33, 0.017, 0.036);
    block(
        world,
        &ivory,
        Vec3::new(0.0, -0.37, 1.6),
        Vec3::new(8.0, 0.10, 6.0),
    );
    world.spawn((
        SceneObject,
        DirectionalLight {
            color: Color::srgb(1.0, 0.94, 0.84),
            illuminance: 4.0,
            ..default()
        },
        Transform::from_xyz(-3.0, 5.0, 1.65).looking_at(Vec3::new(0.0, 0.4, 1.0), Vec3::Y),
    ));
    Ok(())
}
