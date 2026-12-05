//! A bust with ears, a lit candle and a marble block on a table: subsurface
//! scattering in three materials under a moving light, at the capture tool's
//! fixed exposure (EV100 0). Over 121 frames at 60 frames per second:
//!
//! - The key light is a directional light 25 degrees above the table. Its
//!   azimuth turns from 30 degrees beside the camera (frame 0) to 180 degrees
//!   (frame 80), directly behind the bust, where it shines through both ears.
//! - The jaw morph weight is 0.25 (1 − cos(2π · frame / 60)): closed at frames
//!   0, 60 and 120 and at its largest value, 0.5, at frames 30 and 90.
//! - From frame 80 to 120 the game edits two materials while the scene runs. The
//!   wax base colour changes from cream to crimson, and the marble's mean free
//!   path grows to 8 times its starting value.
//!
//! The skin uses the material of `validation/subsurface_cases.json`, which is
//! compared with Blender Cycles. Lengths are metres.
//!
//! [`Interior::Opaque`] builds the same scene with ordinary opaque materials of
//! the same colours, to measure what subsurface scattering adds to a frame.
use super::{SceneObject, actor, ray_mesh};
use crate::Result;
use bevy::{light::SunDisk, mesh::morph::MeshMorphWeights, prelude::*};
use bevy_solarik::{
    material::{MaterialModel, MaterialRegistration},
    scene::RaytracingMesh3d,
    subsurface::SubsurfaceScattering,
};

/// Frames of one replay, frame 0 included.
pub const FRAMES: u32 = 121;
/// Named frames for still images and the reference comparison.
pub const POSES: [(&str, u32); 4] = [("front", 0), ("side", 40), ("back", 80), ("edited", 120)];

const KEY_ELEVATION_DEGREES: f32 = 25.0;
const KEY_START_DEGREES: f32 = 30.0;
const KEY_END_DEGREES: f32 = 180.0;
const KEY_END_FRAME: u32 = 80;
const KEY_ILLUMINANCE_LUX: f32 = 4.0;
/// Angular diameter of the key light in radians: a 2.9 degree source.
const KEY_ANGULAR_SIZE: f32 = 0.05;
const JAW_PERIOD_FRAMES: f32 = 60.0;
const JAW_LARGEST: f32 = 0.5;
const EDIT_START_FRAME: u32 = 80;
const EDIT_END_FRAME: u32 = 120;

/// The actor's head scaled to 0.149 m wide, 0.188 m tall and 0.134 m deep.
const HEAD_SCALE: f32 = 0.34;
const HEAD_CENTRE: Vec3 = Vec3::new(-0.19, 0.205, -0.04);
/// Top of the plinth under the bust. The open jaw stays 1.6 mm above it.
const PLINTH_TOP: f32 = 0.09;
/// Ear half-extents: 7 mm thick, 54 mm tall, 32 mm wide.
const EAR_HALF_EXTENTS: Vec3 = Vec3::new(0.0035, 0.027, 0.016);
/// Ear centre relative to the head centre, for the ear at +x.
const EAR_OFFSET: Vec3 = Vec3::new(0.084, 0.004, -0.006);
/// The rear edge of each ear stands 20 degrees out from the head.
const EAR_YAW: f32 = 0.35;

const SKIN_IOR: f32 = 1.4;
const WAX_IOR: f32 = 1.45;
const MARBLE_IOR: f32 = 1.5;
const WAX_CREAM: Vec3 = Vec3::new(0.80, 0.70, 0.52);
const WAX_CRIMSON: Vec3 = Vec3::new(0.55, 0.05, 0.035);
const WAX_FREE_PATH: Vec3 = Vec3::new(0.005, 0.004, 0.003);
/// Jensen et al. 2001 marble: reduced mean free path 1 / σt′ per channel.
const MARBLE_FREE_PATH: Vec3 = Vec3::new(4.6e-4, 3.8e-4, 3.3e-4);
const MARBLE_GROWTH: f32 = 8.0;
/// Flame radiance in nits: 40 red, 18 green, 4 blue.
const FLAME_RADIANCE: [f32; 3] = [40.0, 18.0, 4.0];
const CANDLE_BASE: Vec3 = Vec3::new(0.04, 0.0, 0.03);
const CANDLE_RADIUS: f32 = 0.03;
const CANDLE_HEIGHT: f32 = 0.11;

/// Material values the game changes while the scene runs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Edits {
    /// Linear RGB base colour of the wax.
    pub wax_colour: Vec3,
    /// Mean free path of the marble per channel, in metres.
    pub marble_free_path: Vec3,
}

/// How light passes into the skin, wax and marble.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interior {
    /// Light scatters inside the closed meshes and leaves at other points.
    Subsurface,
    /// Ordinary opaque materials with the same base colours.
    Opaque,
}

#[derive(Resource)]
pub struct StudioRig {
    head: Entity,
    key: Entity,
    wax_base: Handle<StandardMaterial>,
    /// Absent for [`Interior::Opaque`]. Bound entities hold the other registrations.
    marble: Option<MaterialRegistration>,
    applied: Option<Edits>,
}

pub fn camera() -> (Vec3, Vec3, f32) {
    (
        Vec3::new(0.02, 0.30, 0.78),
        Vec3::new(0.02, 0.12, 0.0),
        28.0,
    )
}

/// Direction towards the key light at `frame`.
#[must_use]
pub fn key_direction(frame: u32) -> Vec3 {
    let progress = frame.min(KEY_END_FRAME) as f32 / KEY_END_FRAME as f32;
    let azimuth =
        (KEY_START_DEGREES + (KEY_END_DEGREES - KEY_START_DEGREES) * progress).to_radians();
    let (sin_e, cos_e) = KEY_ELEVATION_DEGREES.to_radians().sin_cos();
    // Azimuth 0 points at the camera (+z); positive azimuths turn towards -x.
    Vec3::new(-azimuth.sin() * cos_e, sin_e, azimuth.cos() * cos_e)
}

/// Jaw morph weight at `frame`.
#[must_use]
pub fn jaw(frame: u32) -> f32 {
    let phase = std::f32::consts::TAU * frame as f32 / JAW_PERIOD_FRAMES;
    0.5 * JAW_LARGEST * (1.0 - phase.cos())
}

/// Material values at `frame`. The marble's mean free path grows geometrically,
/// so each frame multiplies it by the same factor.
#[must_use]
pub fn edits(frame: u32) -> Edits {
    let t = (frame.clamp(EDIT_START_FRAME, EDIT_END_FRAME) - EDIT_START_FRAME) as f32
        / (EDIT_END_FRAME - EDIT_START_FRAME) as f32;
    Edits {
        wax_colour: WAX_CREAM.lerp(WAX_CRIMSON, t),
        marble_free_path: MARBLE_FREE_PATH * MARBLE_GROWTH.powf(t),
    }
}

/// Bevy reflectance whose F0 (0.16 reflectance²) equals the dielectric F0 of `ior`.
fn reflectance(ior: f32) -> f32 {
    ((ior - 1.0) / (ior + 1.0)) / 0.4
}

fn ear_transform(side: f32) -> Transform {
    Transform::from_translation(HEAD_CENTRE + EAR_OFFSET * Vec3::new(side, 1.0, 1.0))
        .with_rotation(Quat::from_rotation_y(-side * EAR_YAW))
        .with_scale(EAR_HALF_EXTENTS)
}

fn eye_transform(side: f32) -> Transform {
    Transform::from_translation(HEAD_CENTRE + Vec3::new(side * 0.0255, 0.015, 0.0695))
        .with_scale(Vec3::new(0.0095, 0.0068, 0.0045))
}

fn spawn(
    world: &mut World,
    name: &'static str,
    mesh: &Handle<Mesh>,
    material: &Handle<StandardMaterial>,
    transform: Transform,
) -> Entity {
    world
        .spawn((
            SceneObject,
            Name::new(name),
            Mesh3d(mesh.clone()),
            RaytracingMesh3d(mesh.clone()),
            MeshMaterial3d(material.clone()),
            transform,
        ))
        .id()
}

fn surface(world: &mut World, colour: Vec3, roughness: f32, ior: f32) -> Handle<StandardMaterial> {
    world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: Color::linear_rgb(colour.x, colour.y, colour.z),
            perceptual_roughness: roughness,
            reflectance: reflectance(ior),
            ior,
            ..default()
        })
}

/// The subsurface registration of `base`, or none for [`Interior::Opaque`].
fn subsurface(
    world: &mut World,
    interior: Interior,
    base: &Handle<StandardMaterial>,
    free_path: Vec3,
) -> Result<Option<MaterialRegistration>> {
    if interior == Interior::Opaque {
        return Ok(None);
    }
    let scattering = SubsurfaceScattering::new(free_path, 0.0)
        .map_err(|e| format!("studio subsurface parameters: {e}"))?;
    MaterialRegistration::new(world, base.clone(), MaterialModel::Subsurface(scattering))
        .map(Some)
        .map_err(|e| format!("studio subsurface registration: {e}").into())
}

fn bind(
    world: &mut World,
    registration: Option<&MaterialRegistration>,
    entity: Entity,
) -> Result<()> {
    match registration {
        Some(registration) if !registration.bind(world, entity) => {
            Err("failed to bind a studio subsurface material".into())
        }
        _ => Ok(()),
    }
}

pub(super) fn setup(world: &mut World, interior: Interior) -> Result<()> {
    let spec = &*super::subsurface::SPEC;
    let sphere = ray_mesh(world, Sphere::new(1.0).mesh().uv(48, 32))?;
    let cube = ray_mesh(world, Cuboid::new(1.0, 1.0, 1.0).into())?;
    let cylinder = ray_mesh(world, Cylinder::new(1.0, 1.0).mesh().resolution(64).build())?;
    let head_mesh = ray_mesh(world, actor::face(HEAD_SCALE))?;

    let skin_base = surface(world, spec.base_color(), 0.45, SKIN_IOR);
    let skin = subsurface(world, interior, &skin_base, spec.mean_free_path())?;
    let wax_base = surface(world, WAX_CREAM, 0.35, WAX_IOR);
    let wax = subsurface(world, interior, &wax_base, WAX_FREE_PATH)?;
    let marble_base = surface(world, Vec3::new(0.83, 0.81, 0.77), 0.25, MARBLE_IOR);
    let marble = subsurface(world, interior, &marble_base, MARBLE_FREE_PATH)?;
    let slate = surface(world, Vec3::new(0.09, 0.09, 0.10), 0.7, 1.5);
    let wood = surface(world, Vec3::new(0.25, 0.15, 0.08), 0.5, 1.5);
    let iris = surface(world, Vec3::splat(0.02), 0.15, 1.38);
    let flame = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: Color::BLACK,
            emissive: LinearRgba::rgb(FLAME_RADIANCE[0], FLAME_RADIANCE[1], FLAME_RADIANCE[2]),
            reflectance: 0.0,
            ..default()
        });

    spawn(
        world,
        "Table",
        &cube,
        &slate,
        Transform::from_xyz(0.0, -0.015, -0.1).with_scale(Vec3::new(1.4, 0.03, 0.8)),
    );
    spawn(
        world,
        "Plinth",
        &cylinder,
        &wood,
        Transform::from_xyz(HEAD_CENTRE.x, PLINTH_TOP / 2.0, HEAD_CENTRE.z)
            .with_scale(Vec3::new(0.024, PLINTH_TOP, 0.024)),
    );
    let head = spawn(
        world,
        "Face",
        &head_mesh,
        &skin_base,
        Transform::from_translation(HEAD_CENTRE),
    );
    world.entity_mut(head).insert(MeshMorphWeights::Value {
        weights: vec![jaw(0)],
    });
    bind(world, skin.as_ref(), head)?;
    for (name, side) in [("Left ear", -1.0), ("Right ear", 1.0)] {
        let ear = spawn(world, name, &sphere, &skin_base, ear_transform(side));
        bind(world, skin.as_ref(), ear)?;
    }
    for (name, side) in [("Left eye", -1.0), ("Right eye", 1.0)] {
        spawn(world, name, &sphere, &iris, eye_transform(side));
    }

    let candle = spawn(
        world,
        "Candle",
        &cylinder,
        &wax_base,
        Transform::from_translation(CANDLE_BASE + Vec3::Y * CANDLE_HEIGHT / 2.0)
            .with_scale(Vec3::new(CANDLE_RADIUS, CANDLE_HEIGHT, CANDLE_RADIUS)),
    );
    bind(world, wax.as_ref(), candle)?;
    let top = CANDLE_BASE + Vec3::Y * CANDLE_HEIGHT;
    spawn(
        world,
        "Wick",
        &cylinder,
        &slate,
        Transform::from_translation(top + Vec3::Y * 0.004)
            .with_scale(Vec3::new(0.0012, 0.012, 0.0012)),
    );
    spawn(
        world,
        "Flame",
        &sphere,
        &flame,
        Transform::from_translation(top + Vec3::Y * 0.021)
            .with_scale(Vec3::new(0.005, 0.012, 0.005)),
    );
    let block = spawn(
        world,
        "Marble block",
        &cube,
        &marble_base,
        Transform::from_xyz(0.21, 0.03, -0.03)
            .with_rotation(Quat::from_rotation_y(0.45))
            .with_scale(Vec3::new(0.09, 0.06, 0.07)),
    );
    bind(world, marble.as_ref(), block)?;

    let key = world
        .spawn((
            SceneObject,
            Name::new("Key light"),
            DirectionalLight {
                color: Color::WHITE,
                illuminance: KEY_ILLUMINANCE_LUX,
                ..default()
            },
            SunDisk {
                angular_size: KEY_ANGULAR_SIZE,
                ..default()
            },
            Transform::IDENTITY.looking_to(-key_direction(0), Vec3::Y),
        ))
        .id();
    world.insert_resource(StudioRig {
        head,
        key,
        wax_base,
        marble,
        applied: Some(edits(0)),
    });
    Ok(())
}

/// Set the light, expression and materials of `frame`. A material changes only
/// when its value differs from the value already applied.
pub fn animate(world: &mut World, frame: u32) -> Result<()> {
    let rig = world.resource::<StudioRig>();
    let (head, key, applied) = (rig.head, rig.key, rig.applied);
    world
        .entity_mut(key)
        .insert(Transform::IDENTITY.looking_to(-key_direction(frame), Vec3::Y));
    world.entity_mut(head).insert(MeshMorphWeights::Value {
        weights: vec![jaw(frame)],
    });
    let target = edits(frame);
    if applied.is_none_or(|a| a.wax_colour != target.wax_colour) {
        let base = world.resource::<StudioRig>().wax_base.clone();
        let mut materials = world.resource_mut::<Assets<StandardMaterial>>();
        let mut wax = materials.get_mut(&base).ok_or("missing wax material")?;
        let c = target.wax_colour;
        wax.base_color = Color::linear_rgb(c.x, c.y, c.z);
    }
    if applied.is_none_or(|a| a.marble_free_path != target.marble_free_path)
        && let Some(marble) = world.resource::<StudioRig>().marble.clone()
    {
        let scattering = SubsurfaceScattering::new(target.marble_free_path, 0.0)
            .map_err(|e| format!("marble mean free path: {e}"))?;
        if !marble.set_subsurface(world, scattering) {
            return Err("the marble is not a subsurface material".into());
        }
    }
    world.resource_mut::<StudioRig>().applied = Some(target);
    Ok(())
}

/// Release the marble registration held for live edits. Entities, which hold
/// the other registrations, leave with `SceneObject`.
pub fn release(world: &mut World) {
    world.remove_resource::<StudioRig>();
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::mesh::VertexAttributeValues;

    fn positions(mesh: &Mesh) -> &[[f32; 3]] {
        match mesh.attribute(Mesh::ATTRIBUTE_POSITION) {
            Some(VertexAttributeValues::Float32x3(p)) => p,
            _ => panic!("float3 positions"),
        }
    }

    /// Head vertices in world space at jaw weight `weight`.
    fn head_vertices(weight: f32) -> Vec<Vec3> {
        let mesh = actor::face(HEAD_SCALE);
        let deltas = mesh.get_morph_targets().unwrap();
        positions(&mesh)
            .iter()
            .zip(deltas)
            .map(|(&p, delta)| HEAD_CENTRE + Vec3::from(p) + weight * delta.position)
            .collect()
    }

    fn inside(transform: &Transform, point: Vec3) -> bool {
        transform
            .to_matrix()
            .inverse()
            .transform_point3(point)
            .length_squared()
            < 1.0
    }

    #[test]
    fn the_key_light_moves_from_in_front_of_the_bust_to_behind_it() {
        let front = key_direction(0);
        let back = key_direction(KEY_END_FRAME);
        assert!(front.z > 0.7, "{front}");
        assert!(back.z < -0.85, "{back}");
        assert_eq!(key_direction(FRAMES - 1), back);
        for frame in 0..FRAMES {
            let d = key_direction(frame);
            assert!((d.length() - 1.0).abs() < 1.0e-5);
            assert!((d.y - KEY_ELEVATION_DEGREES.to_radians().sin()).abs() < 1.0e-6);
        }
    }

    #[test]
    fn the_jaw_opens_twice_and_closes_on_the_last_frame() {
        for (frame, weight) in [(0, 0.0), (30, JAW_LARGEST), (60, 0.0), (90, JAW_LARGEST)] {
            assert!((jaw(frame) - weight).abs() < 1.0e-5, "frame {frame}");
        }
        assert!(jaw(FRAMES - 1).abs() < 1.0e-5);
        assert!((0..FRAMES).all(|f| (0.0..=JAW_LARGEST + 1.0e-6).contains(&jaw(f))));
    }

    #[test]
    fn edits_start_at_frame_80_and_reach_their_targets_at_frame_120() {
        assert_eq!(edits(0), edits(EDIT_START_FRAME));
        assert_eq!(edits(0).wax_colour, WAX_CREAM);
        assert_eq!(edits(0).marble_free_path, MARBLE_FREE_PATH);
        let last = edits(EDIT_END_FRAME);
        assert!(last.wax_colour.abs_diff_eq(WAX_CRIMSON, 1.0e-6));
        assert!(
            last.marble_free_path
                .abs_diff_eq(MARBLE_FREE_PATH * MARBLE_GROWTH, 1.0e-9)
        );
        let ratio = edits(101).marble_free_path / edits(100).marble_free_path;
        assert!((ratio.x - MARBLE_GROWTH.powf(1.0 / 40.0)).abs() < 1.0e-5);
    }

    #[test]
    fn ears_eyes_and_plinth_clear_the_moving_head() {
        let sphere = Sphere::new(1.0).mesh().uv(48, 32);
        let unit = positions(&sphere);
        let parts: Vec<_> = [-1.0, 1.0]
            .into_iter()
            .flat_map(|side| [ear_transform(side), eye_transform(side)])
            .collect();
        for weight in [0.0, JAW_LARGEST] {
            let head = head_vertices(weight);
            let lowest = head.iter().map(|p| p.y).fold(f32::INFINITY, f32::min);
            assert!(lowest > PLINTH_TOP + 1.0e-3, "jaw {weight}: {lowest}");
            for part in &parts {
                let hit = head.iter().find(|&&p| inside(part, p));
                assert!(hit.is_none(), "jaw {weight}: {hit:?} inside {part:?}");
            }
        }
        // Every ear and eye vertex lies outside the closed-jaw head ellipsoid.
        let half = Vec3::new(0.219, 0.276, 0.197) * HEAD_SCALE;
        for part in &parts {
            for &p in unit {
                let world = part.transform_point(Vec3::from(p));
                assert!(((world - HEAD_CENTRE) / half).length_squared() > 1.0);
            }
        }
    }

    #[test]
    fn reflectance_matches_the_dielectric_f0() {
        for ior in [SKIN_IOR, WAX_IOR, MARBLE_IOR] {
            let f0 = ((ior - 1.0) / (ior + 1.0)).powi(2);
            assert!((0.16 * reflectance(ior).powi(2) - f0).abs() < 1.0e-7);
        }
    }
}
