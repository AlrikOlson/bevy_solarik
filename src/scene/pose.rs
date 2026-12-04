//! Per-instance deformation. The source stays editable. A resident mesh owns the
//! stable topology and both raster and rays read its interleaved vertex range.
use super::RaytracingMesh3d;
use alloc::sync::Arc;
use bevy_asset::{AssetEvent, AssetId, Assets, Handle};
use bevy_camera::{primitives::Aabb, visibility::NoAutoAabb};
use bevy_ecs::{entity::EntityHashMap, prelude::*, system::SystemParam};
use bevy_math::{Mat4, Vec3};
use bevy_mesh::{
    Mesh, Mesh3d,
    morph::{MeshMorphWeights, MorphWeights},
    skinning::{SkinnedMesh, SkinnedMeshInverseBindposes},
};
use bevy_platform::collections::HashMap;
use bevy_render::{Extract, mesh::PosedMesh3d, scene_readiness::SceneGeometryReadiness};
use bevy_transform::components::GlobalTransform;

mod source;
use source::Source;
pub(super) use source::Vertex;

#[derive(PartialEq)]
struct Inputs {
    weights: Vec<f32>,
    joints: Vec<Mat4>,
}
#[derive(SystemParam)]
pub(super) struct PoseInputs<'w, 's> {
    weights: Query<'w, 's, &'static MorphWeights>,
    joints: Query<'w, 's, &'static GlobalTransform>,
    bindposes: Option<Res<'w, Assets<SkinnedMeshInverseBindposes>>>,
    materials: Res<'w, Assets<bevy_pbr::StandardMaterial>>,
    material_ids: Query<
        'w,
        's,
        (
            Option<&'static bevy_pbr::MeshMaterial3d<bevy_pbr::StandardMaterial>>,
            Option<&'static super::collimated::RaytracingMaterial3d>,
        ),
    >,
    alpha: Res<'w, super::SolarikAlphaTesting>,
}
impl PoseInputs<'_, '_> {
    fn needs_any_hit(&self, entity: Entity) -> bool {
        self.alpha.0
            && self
                .material_ids
                .get(entity)
                .ok()
                .and_then(|(material, custom)| {
                    custom
                        .map(|m| m.0.id())
                        .or_else(|| material.map(|m| m.id()))
                })
                .and_then(|id| self.materials.get(id))
                .is_some_and(super::binder::needs_any_hit)
    }
    fn sample(
        &self,
        root: &GlobalTransform,
        skin: Option<&SkinnedMesh>,
        morph: Option<&MeshMorphWeights>,
    ) -> Option<Inputs> {
        let weights = match morph {
            Some(MeshMorphWeights::Value { weights }) => weights.as_slice(),
            Some(MeshMorphWeights::Reference(entity)) => self.weights.get(*entity).ok()?.weights(),
            None => &[],
        };
        if !weights.iter().all(|w| w.is_finite()) {
            return None;
        }
        let mut joints = Vec::new();
        if let Some(skin) = skin {
            let inverse = self.bindposes.as_ref()?.get(&skin.inverse_bindposes)?;
            if inverse.len() != skin.joints.len() || inverse.is_empty() {
                return None;
            }
            let local = root.to_matrix().inverse();
            for (entity, bind) in skin.joints.iter().zip(inverse.iter()) {
                let joint = local * self.joints.get(*entity).ok()?.to_matrix() * *bind;
                if !joint.is_finite() {
                    return None;
                }
                joints.push(joint);
            }
        }
        Some(Inputs {
            weights: weights.to_vec(),
            joints,
        })
    }
}

/// Shape changes require a BLAS update. Clearing old motion only rewrites vertices.
#[derive(Component, Clone)]
pub(super) struct PoseFrame {
    pub mesh: AssetId<Mesh>,
    pub vertices: Arc<[Vertex]>,
    pub edges: Arc<[[Vec3; 2]]>,
    pub min: Vec3,
    pub max: Vec3,
    pub shape: u64,
    pub revision: u64,
}
impl PoseFrame {
    fn new(mesh: AssetId<Mesh>, vertices: Arc<[Vertex]>, source: &Source, revision: u64) -> Self {
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for v in vertices.iter() {
            let p = Vec3::from(v.position);
            min = min.min(p);
            max = max.max(p);
        }
        let edges = source
            .indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|tri| {
                let a = Vec3::from(vertices[tri[0] as usize].position);
                [
                    Vec3::from(vertices[tri[1] as usize].position) - a,
                    Vec3::from(vertices[tri[2] as usize].position) - a,
                ]
            })
            .collect();
        Self {
            mesh,
            vertices,
            edges,
            min,
            max,
            shape: revision,
            revision,
        }
    }
}
#[derive(Resource, Default)]
pub(super) struct PoseFrames(pub Vec<PoseFrame>);
pub(super) fn extract_frames(frames: Extract<Query<&PoseFrame>>, mut output: ResMut<PoseFrames>) {
    output.0.clear();
    output.0.extend(frames.iter().cloned());
}

struct Surface {
    source: Arc<Source>,
    mesh: Handle<Mesh>,
    inputs: Inputs,
    frame: PoseFrame,
    moving: bool,
}
impl Surface {
    fn advance(&mut self, inputs: Option<Inputs>, newly_visible: bool) -> bool {
        if let Some(input) = inputs
            && input != self.inputs
            && let Some(vertices) = self.source.evaluate(
                &input,
                (!newly_visible).then_some(self.frame.vertices.as_ref()),
            )
        {
            self.inputs = input;
            self.frame = PoseFrame::new(
                self.mesh.id(),
                vertices,
                &self.source,
                self.frame.revision + 1,
            );
            self.moving = !newly_visible;
            return true;
        }
        if self.moving {
            for v in Arc::make_mut(&mut self.frame.vertices).iter_mut() {
                v.previous = Vec3::from(v.position).extend(1.0).to_array();
            }
            self.frame.revision += 1;
            self.moving = false;
            return true;
        }
        false
    }
}
struct Upload {
    surface: Surface,
    _request: ReadinessRequest,
    any_hit: bool,
}
struct ReadinessRequest(AssetId<Mesh>, SceneGeometryReadiness);
impl Drop for ReadinessRequest {
    fn drop(&mut self) {
        self.1.release(self.0.untyped());
    }
}
#[derive(Default)]
struct Instance {
    current: Option<Surface>,
    pending: Option<Upload>,
}
#[derive(Default)]
pub(super) struct PoseCache {
    sources: HashMap<AssetId<Mesh>, Arc<Source>>,
    instances: EntityHashMap<Instance>,
}

pub(super) fn update(
    mut commands: Commands,
    mut cache: Local<PoseCache>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut events: MessageReader<AssetEvent<Mesh>>,
    readiness: Res<SceneGeometryReadiness>,
    input: PoseInputs,
    actors: Query<
        (
            Entity,
            &RaytracingMesh3d,
            Option<&Mesh3d>,
            &GlobalTransform,
            Option<&SkinnedMesh>,
            Option<&MeshMorphWeights>,
            Option<&Aabb>,
            Has<NoAutoAabb>,
        ),
        Or<(With<SkinnedMesh>, With<MeshMorphWeights>, With<PoseFrame>)>,
    >,
    detached: Query<(Entity, Has<NoAutoAabb>), (With<PoseFrame>, Without<RaytracingMesh3d>)>,
) {
    let _timing = bevy_render::diagnostic::profile_scope("scene.pose");
    let cache = &mut *cache;
    for ev in events.read() {
        if let AssetEvent::Modified { id } | AssetEvent::Removed { id } = ev {
            cache.sources.remove(id);
        }
    }
    for (entity, manual_bounds) in &detached {
        let mut drawable = commands.entity(entity);
        drawable.remove::<(PosedMesh3d, PoseFrame)>();
        if !manual_bounds {
            drawable.remove::<Aabb>();
        }
    }
    cache.instances.retain(|entity, _| actors.contains(*entity));
    for (entity, ray, raster, root, skin, morph, bound, manual_bounds) in &actors {
        if raster.is_some_and(|m| m.id() != ray.id()) {
            if cache.instances.remove(&entity).is_some() {
                let mut drawable = commands.entity(entity);
                drawable.remove::<(PosedMesh3d, PoseFrame)>();
                if !manual_bounds {
                    drawable.remove::<Aabb>();
                }
            }
            continue;
        }
        let source = meshes.get(ray.id()).and_then(|mesh| {
            use bevy_platform::collections::hash_map::Entry;
            Some(match cache.sources.entry(ray.id()) {
                Entry::Occupied(entry) => entry.get().clone(),
                Entry::Vacant(entry) => entry.insert(Arc::new(Source::from_mesh(mesh)?)).clone(),
            })
        });
        let state = cache.instances.entry(entity).or_default();
        let mut sampled = input.sample(root, skin, morph);
        let same = |surface: &Surface| {
            source
                .as_ref()
                .is_some_and(|s| Arc::ptr_eq(s, &surface.source))
        };
        if state.pending.as_ref().is_some_and(|p| !same(&p.surface)) {
            state.pending = None;
        }
        if let Some(source) = source.as_ref()
            && !state.current.as_ref().is_some_and(same)
            && state.pending.is_none()
            && let Some(inputs) = sampled.take()
            && let Some(vertices) = source.evaluate(&inputs, None)
        {
            let mesh = meshes.add(source.output_mesh(&vertices));
            let any_hit = input.needs_any_hit(entity);
            if any_hit {
                readiness.request_alpha(mesh.id().untyped());
            } else {
                readiness.request(mesh.id().untyped());
            }
            let frame = PoseFrame::new(mesh.id(), vertices, source, 1);
            let request = ReadinessRequest(mesh.id(), readiness.clone());
            state.pending = Some(Upload {
                surface: Surface {
                    source: source.clone(),
                    mesh,
                    inputs,
                    frame,
                    moving: false,
                },
                _request: request,
                any_hit,
            });
        }
        let mut activated = false;
        if let Some(pending) = &mut state.pending {
            let any_hit = input.needs_any_hit(entity);
            let id = pending.surface.mesh.id().untyped();
            if any_hit != pending.any_hit {
                readiness.release(id);
                if any_hit {
                    readiness.request_alpha(id);
                } else {
                    readiness.request(id);
                }
                pending.any_hit = any_hit;
            } else if readiness.ready(id)
                && let Some(now) = sampled.take()
            {
                let surface = &mut pending.surface;
                activated = surface.inputs == now || surface.advance(Some(now), true);
            }
        }
        if activated {
            state.current = state.pending.take().map(|p| p.surface);
        }
        if let Some(current) = &mut state.current {
            let changed = current.advance(if same(current) { sampled } else { None }, activated);
            if activated {
                commands
                    .entity(entity)
                    .insert(PosedMesh3d(Mesh3d(current.mesh.clone())));
            }
            if changed || activated {
                commands.entity(entity).insert(current.frame.clone());
            }
            let actual = Aabb::from_min_max(current.frame.min, current.frame.max);
            if !manual_bounds
                && bound.is_none_or(|b| {
                    b.center != actual.center || b.half_extents != actual.half_extents
                })
            {
                commands.entity(entity).insert(actual);
            }
        }
    }
    cache
        .sources
        .retain(|_, source| Arc::strong_count(source) > 1);
}
