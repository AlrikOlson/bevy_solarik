//! A fitting-room mirror shows a clay actor changing expression and lifting a sleeve.
use super::{SceneObject, emissive, material, place, ray_mesh};
use crate::Result;
use bevy::{
    animation::{
        AnimatedBy, AnimationTargetId, animated_field, gltf_curves::WideLinearKeyframeCurve,
    },
    asset::RenderAssetUsages,
    curve::sample_curves::UnevenSampleAutoCurve,
    mesh::{
        Indices, PrimitiveTopology, VertexAttributeValues,
        morph::{MeshMorphWeights, MorphAttributes, MorphWeights},
        skinning::{SkinnedMesh, SkinnedMeshInverseBindposes},
    },
    prelude::*,
};
use std::f32::consts::TAU;

pub const TIMES: [f32; 5] = [0.0, 0.5, 1.0, 1.5, 2.0];
pub const JAW: [f32; 5] = [0.0, 1.0, 0.0, 0.7, 0.0];
pub const ELBOW: [f32; 5] = [-0.35, -0.35, 1.12, 0.64, -0.35];
pub const SHOULDER: Vec3 = Vec3::new(-0.29, 1.22, 0.04);
pub const HINGE: f32 = 0.34;

#[derive(Resource)]
pub struct ActorRig {
    pub player: Entity,
    pub clip: AnimationNodeIndex,
    pub head: Entity,
    pub sleeve: Entity,
    pub elbow: Entity,
    rest: [Handle<Mesh>; 2],
    baked: Vec<[Handle<Mesh>; 2]>,
}

/// Sample the ordinary AnimationPlayer at the exact game time used for this frame.
pub fn seek(world: &mut World, frame: u32) -> Result<()> {
    let rig = world.resource::<ActorRig>();
    if let Some(handles) = rig.baked.get(frame as usize) {
        let parts = [rig.head, rig.sleeve].into_iter().zip(handles.clone());
        for (entity, handle) in parts {
            if world
                .get::<Mesh3d>(entity)
                .is_none_or(|current| current.id() != handle.id())
            {
                world.entity_mut(entity).insert((
                    Mesh3d(handle.clone()),
                    bevy_solarik::scene::RaytracingMesh3d(handle),
                ));
            }
        }
        return Ok(());
    }
    let (entity, clip) = (rig.player, rig.clip);
    if let Some(mut player) = world.get_mut::<AnimationPlayer>(entity)
        && let Some(active) = player.animation_mut(clip)
    {
        active.set_seek_time(frame as f32 / 60.0);
    }
    Ok(())
}

pub fn camera() -> (Vec3, Vec3, f32) {
    (
        Vec3::new(0.21, 1.37, 3.40),
        Vec3::new(0.01, 1.00, -0.02),
        36.0,
    )
}

/// Ellipsoid head with one morph target that opens the jaw. `scale` multiplies
/// every length: 1.0 gives the actor's 0.438 m wide head.
pub(super) fn face(scale: f32) -> Mesh {
    let mut mesh = Sphere::new(1.0)
        .mesh()
        .uv(48, 32)
        .transformed_by(Transform::from_scale(
            Vec3::new(0.219, 0.276, 0.197) * scale,
        ));
    let Some(VertexAttributeValues::Float32x3(positions)) =
        mesh.attribute(Mesh::ATTRIBUTE_POSITION)
    else {
        unreachable!()
    };
    let Some(VertexAttributeValues::Float32x3(normals)) = mesh.attribute(Mesh::ATTRIBUTE_NORMAL)
    else {
        unreachable!()
    };
    let morph = positions
        .iter()
        .zip(normals)
        .map(|(&p, &n)| {
            let p = Vec3::from(p);
            let lower = ((0.025 * scale - p.y) / (0.30 * scale)).clamp(0.0, 1.0);
            let drop = Vec3::new(0.23 * p.x, -0.115 * scale, 0.062 * scale);
            let delta = drop * lower;
            // Differentiate the chin displacement to keep the surface normal aligned.
            let slope = if (0.0..1.0).contains(&lower) {
                -1.0 / (0.30 * scale)
            } else {
                0.0
            };
            let gradient = Mat3::from_cols(
                Vec3::X * (1.0 + 0.23 * lower),
                Vec3::Y + drop * slope,
                Vec3::Z,
            );
            let normal = Vec3::from(n);
            let dn = (gradient.inverse().transpose() * normal).normalize() - normal;
            MorphAttributes::from([delta, dn, Vec3::ZERO])
        })
        .collect();
    mesh.set_morph_targets(morph);
    mesh
}

fn sleeve() -> Mesh {
    const RINGS: u32 = 42;
    const SIDES: u32 = 32;
    let mut position = Vec::new();
    let mut normal = Vec::new();
    let mut uv = Vec::new();
    let mut color = Vec::new();
    let mut indices = Vec::new();
    let mut joints = Vec::new();
    let mut weights = Vec::new();
    for ring in 0..=RINGS {
        let u = ring as f32 / RINGS as f32;
        let x = 0.76 * u;
        let end = (u.min(1.0 - u) * 22.0).clamp(0.035, 1.0);
        let radius = (0.118 - 0.051 * u + 0.004 * (u * TAU * 6.0).cos()) * end;
        let w = ((x - HINGE + 0.085) / 0.17).clamp(0.0, 1.0);
        for side in 0..=SIDES {
            let v = side as f32 / SIDES as f32;
            let (sin, cos) = (TAU * v).sin_cos();
            position.push([x, radius * cos, radius * sin]);
            normal.push([0.0, cos, sin]);
            uv.push([u, v]);
            color.push(if u > 0.88 {
                [0.70, 0.32, 0.16, 1.0]
            } else if (0.80..0.86).contains(&u) {
                [0.69, 0.58, 0.36, 1.0]
            } else {
                [0.035, 0.26, 0.32, 1.0]
            });
            joints.push([0, 1, 0, 0]);
            weights.push([1.0 - w, w, 0.0, 0.0]);
            if ring < RINGS && side < SIDES {
                let a = ring * (SIDES + 1) + side;
                let b = a + SIDES + 1;
                indices.extend([a, a + 1, b, a + 1, b + 1, b]);
            }
        }
    }
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, position)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normal)
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uv)
    .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, color)
    .with_inserted_attribute(
        Mesh::ATTRIBUTE_JOINT_INDEX,
        VertexAttributeValues::Uint16x4(joints),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT, weights)
    .with_inserted_indices(Indices::U32(indices))
}

fn prop(
    world: &mut World,
    name: &'static str,
    geometry: &Handle<Mesh>,
    surface: &Handle<StandardMaterial>,
    pose: Transform,
) -> Entity {
    let entity = place(world, geometry, surface, pose);
    world.entity_mut(entity).insert(Name::new(name));
    entity
}

pub(super) fn setup(world: &mut World, bake_through: Option<u32>) -> Result<()> {
    let clay = material(world, [0.87, 0.52, 0.32], 0.48, 0.0);
    let wool = material(world, [0.12, 0.51, 0.57], 0.76, 0.0);
    let white = material(world, [1.0; 3], 0.72, 0.0);
    let black = material(world, [0.12, 0.073, 0.047], 0.53, 0.0);
    let plaster = material(world, [0.68, 0.62, 0.51], 0.77, 0.0);
    let frame = material(world, [0.43, 0.28, 0.16], 0.46, 0.12);
    let silver = material(world, [0.97, 0.97, 0.97], 0.0, 1.0);
    let key = emissive(world, [30.0, 26.5, 23.0]);
    let fill = emissive(world, [4.3, 5.4, 6.3]);
    let sphere = ray_mesh(world, Sphere::new(1.0).mesh().uv(32, 24))?;
    let cube = ray_mesh(world, Cuboid::default().into())?;
    let ellipsoid =
        |x, y, z, sx, sy, sz| Transform::from_xyz(x, y, z).with_scale(Vec3::new(sx, sy, sz));
    prop(
        world,
        "Jacket",
        &sphere,
        &wool,
        ellipsoid(-0.55, 1.03, 0.01, 0.29, 0.41, 0.17),
    );
    prop(
        world,
        "Collar",
        &sphere,
        &black,
        ellipsoid(-0.55, 1.32, 0.02, 0.15, 0.09, 0.13),
    );
    prop(
        world,
        "Left sleeve",
        &sphere,
        &wool,
        ellipsoid(-0.81, 1.03, 0.02, 0.10, 0.30, 0.11),
    );
    prop(
        world,
        "Stand",
        &cube,
        &frame,
        ellipsoid(-0.55, 0.36, 0.01, 0.16, 0.72, 0.15),
    );
    prop(
        world,
        "Studio floor",
        &cube,
        &plaster,
        ellipsoid(0.0, -0.06, 0.0, 6.0, 0.12, 6.0),
    );
    prop(
        world,
        "Studio wall",
        &cube,
        &plaster,
        ellipsoid(0.0, 1.55, -1.35, 6.0, 3.2, 0.1),
    );
    let tilt = Quat::from_rotation_y(-0.43);
    let mirror_pose = Transform::from_xyz(0.60, 1.08, -0.81).with_rotation(tilt);
    prop(
        world,
        "Mirror frame",
        &cube,
        &frame,
        mirror_pose.with_scale(Vec3::new(1.37, 2.09, 0.085)),
    );
    let mirror_center = mirror_pose.translation + tilt * Vec3::Z * 0.057;
    prop(
        world,
        "Mirror",
        &cube,
        &silver,
        Transform::from_translation(mirror_center)
            .with_rotation(tilt)
            .with_scale(Vec3::new(1.27, 1.99, 0.025)),
    );
    prop(
        world,
        "Key light",
        &cube,
        &key,
        ellipsoid(-1.66, 2.37, 1.45, 0.39, 0.34, 0.025),
    );
    prop(
        world,
        "Bounce light",
        &cube,
        &fill,
        ellipsoid(1.55, 2.12, 1.18, 0.72, 0.76, 0.025),
    );
    let head_source = ray_mesh(world, face(1.0))?;
    let head = prop(
        world,
        "Face",
        &head_source,
        &clay,
        Transform::from_xyz(-0.55, 1.59, 0.02),
    );
    for (name, x) in [("Left eye", -0.625), ("Right eye", -0.475)] {
        prop(
            world,
            name,
            &sphere,
            &black,
            ellipsoid(x, 1.634, 0.205, 0.028, 0.020, 0.015),
        );
    }
    prop(
        world,
        "Nose",
        &sphere,
        &clay,
        ellipsoid(-0.55, 1.591, 0.218, 0.044, 0.052, 0.04),
    );
    let sleeve_source = ray_mesh(world, sleeve())?;
    let sleeve = prop(
        world,
        "Right sleeve",
        &sleeve_source,
        &white,
        Transform::from_translation(SHOULDER),
    );
    let shoulder = world
        .spawn((SceneObject, Transform::from_translation(SHOULDER)))
        .id();
    let elbow_name = Name::new("Tailor elbow");
    let elbow = world
        .spawn((
            SceneObject,
            elbow_name.clone(),
            ChildOf(shoulder),
            Transform::from_xyz(HINGE, 0.0, 0.0),
        ))
        .id();
    let bind = world
        .resource_mut::<Assets<SkinnedMeshInverseBindposes>>()
        .add(SkinnedMeshInverseBindposes::from(vec![
            Mat4::IDENTITY,
            Mat4::from_translation(-Vec3::X * HINGE),
        ]));
    world.entity_mut(sleeve).insert(SkinnedMesh {
        joints: vec![shoulder, elbow],
        inverse_bindposes: bind,
    });
    let expression = Name::new("Tailor expression");
    let jaw_id = AnimationTargetId::from_name(&expression);
    let elbow_id = AnimationTargetId::from_name(&elbow_name);
    let mut clip = AnimationClip::default();
    clip.add_curve_to_target(
        jaw_id,
        WeightsCurve(WideLinearKeyframeCurve::new(TIMES, JAW)?),
    );
    clip.add_curve_to_target(
        elbow_id,
        AnimatableCurve::new(
            animated_field!(Transform::rotation),
            UnevenSampleAutoCurve::new(TIMES.into_iter().zip(ELBOW.map(Quat::from_rotation_z)))?,
        ),
    );
    let clip = world.resource_mut::<Assets<AnimationClip>>().add(clip);
    let (graph, index) = AnimationGraph::from_clip(clip);
    let graph = world.resource_mut::<Assets<AnimationGraph>>().add(graph);
    let mut player = AnimationPlayer::default();
    player.play(index).repeat().pause();
    let player = world
        .spawn((
            SceneObject,
            expression,
            player,
            AnimationGraphHandle(graph),
            MorphWeights::new(vec![0.0], Some(head_source.clone()))?,
        ))
        .id();
    world
        .entity_mut(player)
        .insert((jaw_id, AnimatedBy(player)));
    world
        .entity_mut(elbow)
        .insert((elbow_id, AnimatedBy(player)));
    world
        .entity_mut(head)
        .insert(MeshMorphWeights::Reference(player));
    world.insert_resource(ActorRig {
        player,
        clip: index,
        head,
        sleeve,
        elbow,
        rest: [head_source, sleeve_source],
        baked: Vec::new(),
    });
    if let Some(last) = bake_through {
        world.entity_mut(head).remove::<MeshMorphWeights>();
        world.entity_mut(sleeve).remove::<SkinnedMesh>();
        let mut poses = Vec::with_capacity(last as usize + 1);
        for frame in 0..=last {
            let pair =
                control(world, frame)?.map(|mesh| world.resource_mut::<Assets<Mesh>>().add(mesh));
            if let Some(ready) =
                world.get_resource::<bevy::render::scene_readiness::SceneGeometryReadiness>()
            {
                for mesh in &pair {
                    ready.request(mesh.id().untyped());
                }
            }
            poses.push(pair);
        }
        world.resource_mut::<ActorRig>().baked = poses;
        seek(world, 0)?;
    }
    Ok(())
}

/// Independent rigid control. The sleeve uses the closed-form two-link hinge
/// and the face uses its authored target. Neither path calls the renderer pose evaluator.
pub fn control(world: &World, frame: u32) -> Result<[Mesh; 2]> {
    let rig = world.resource::<ActorRig>();
    let meshes = world.resource::<Assets<Mesh>>();
    let sample = |keys: [f32; 5]| {
        let segment = (frame / 30).min(3) as usize;
        let interval = (frame as f32 - segment as f32 * 30.0) / 30.0;
        keys[segment] + (keys[segment + 1] - keys[segment]) * interval
    };
    let jaw = sample(JAW);
    let angle = sample(ELBOW);
    let (sin, cos) = angle.sin_cos();
    let bake = |part: usize| -> Result<Mesh> {
        let rest = meshes
            .get(&rig.rest[part])
            .ok_or("missing control source")?;
        let positions = rest
            .attribute(Mesh::ATTRIBUTE_POSITION)
            .and_then(VertexAttributeValues::as_float3)
            .ok_or("missing control positions")?;
        let normals = rest
            .attribute(Mesh::ATTRIBUTE_NORMAL)
            .and_then(VertexAttributeValues::as_float3)
            .ok_or("missing control normals")?;
        let Some(VertexAttributeValues::Float32x4(tangents)) =
            rest.attribute(Mesh::ATTRIBUTE_TANGENT)
        else {
            return Err("missing control tangents".into());
        };
        let mut p = Vec::new();
        let mut n = Vec::new();
        let mut t = Vec::new();
        for (i, &rest_p) in positions.iter().enumerate() {
            let pos = Vec3::from(rest_p);
            let normal = Vec3::from(normals[i]);
            let tangent = Vec4::from(tangents[i]);
            let (pos, normal, dir) = if part == 0 {
                let delta = &rest.get_morph_targets().ok_or("missing expression")?[i];
                (
                    pos + jaw * delta.position,
                    normal + jaw * delta.normal,
                    tangent.truncate() + jaw * delta.tangent,
                )
            } else {
                let w = ((pos.x - HINGE + 0.085) / 0.17).clamp(0.0, 1.0);
                let a = 1.0 + w * (cos - 1.0);
                let b = w * sin;
                let rotate = |v: Vec3| Vec3::new(a * v.x - b * v.y, b * v.x + a * v.y, v.z);
                let area = a * a + b * b;
                let rotated = rotate(normal);
                (
                    Vec3::X * HINGE + rotate(pos - Vec3::X * HINGE),
                    Vec3::new(rotated.x / area, rotated.y / area, rotated.z),
                    rotate(tangent.truncate()),
                )
            };
            p.push(pos.to_array());
            n.push(normal.normalize_or_zero().to_array());
            t.push(dir.normalize_or_zero().extend(tangent.w).to_array());
        }
        let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, Default::default())
            .with_inserted_indices(rest.indices().ok_or("missing control triangles")?.clone())
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, p)
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, n)
            .with_inserted_attribute(Mesh::ATTRIBUTE_TANGENT, t)
            .with_inserted_attribute(
                Mesh::ATTRIBUTE_UV_0,
                rest.attribute(Mesh::ATTRIBUTE_UV_0)
                    .ok_or("missing UVs")?
                    .clone(),
            );
        if let Some(colors) = rest.attribute(Mesh::ATTRIBUTE_COLOR) {
            mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors.clone());
        }
        mesh.enable_raytracing = true;
        Ok(mesh)
    };
    Ok([bake(0)?, bake(1)?])
}

/// Frame 52 repeats the preceding game update. At 72 the camera cuts to an oblique view.
pub fn pose_time(frame: u32) -> u32 {
    if frame == 52 { 51 } else { frame }
}
pub fn camera_pose(frame: u32) -> Transform {
    let (mut eye, look, _) = camera();
    if frame >= 72 {
        eye += Vec3::new(0.58, 0.18, -0.15);
    }
    Transform::from_translation(eye).looking_at(look, Vec3::Y)
}
pub fn baked_ready(world: &World) -> bool {
    let ready = world.resource::<bevy::render::scene_readiness::SceneGeometryReadiness>();
    world
        .resource::<ActorRig>()
        .baked
        .iter()
        .flatten()
        .all(|mesh| ready.ready(mesh.id().untyped()))
}
pub fn release(world: &mut World) {
    if let Some(rig) = world.remove_resource::<ActorRig>() {
        let ready = world.resource::<bevy::render::scene_readiness::SceneGeometryReadiness>();
        for mesh in rig.baked.iter().flatten() {
            ready.release(mesh.id().untyped());
        }
    }
}
