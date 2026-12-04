use super::{GeometryPage, GeometryPageBudget, GeometryPageUsage, PagedMesh3d};
use crate::scene::{RaytracingMesh3d, collimated::RaytracingMaterial3d};
use alloc::sync::Arc;
use bevy_asset::{AssetId, Assets, Handle};
use bevy_camera::{
    Camera, Camera3d,
    primitives::Frustum,
    visibility::{InheritedVisibility, RenderLayers},
};
use bevy_ecs::{
    change_detection::{DetectChanges, Ref},
    component::Component,
    entity::Entity,
    query::{With, Without},
    resource::Resource,
    system::{Commands, Local, Query, Res, ResMut, SystemParam},
};
use bevy_material::AlphaMode;
use bevy_mesh::{Mesh, Mesh3d};
#[cfg(feature = "meshlet")]
use bevy_pbr::experimental::meshlet::{MeshletMesh, MeshletMesh3d};
use bevy_pbr::{MeshMaterial3d, StandardMaterial};
use bevy_platform::collections::{HashMap, HashSet};
use bevy_render::{
    extract_resource::ExtractResource, mesh::RenderMesh, render_asset::RenderAssets,
    renderer::RenderQueue, scene_readiness::SceneGeometryReadiness,
};
use bevy_transform::components::GlobalTransform;
use core::sync::atomic::{AtomicU64, Ordering};

#[derive(Resource, Default, Clone, ExtractResource)]
#[extract_app(bevy_render::RenderApp)]
pub(super) struct Fence {
    requested: u64,
    completed: Arc<AtomicU64>,
}

// Extraction carries the retirement epoch of this exact game frame. A pipelined
// game thread cannot signal reuse while an older frame still has unsubmitted draws.
pub(super) fn complete_after_submission(
    fence: Res<Fence>,
    queue: Res<RenderQueue>,
    mut sent: Local<u64>,
) {
    if *sent < fence.requested {
        let epoch = fence.requested;
        let completed = Arc::clone(&fence.completed);
        queue.on_submitted_work_done(move || {
            completed.fetch_max(epoch, Ordering::Release);
        });
        *sent = epoch;
    }
}

pub(super) fn publish_raster_readiness(
    meshes: Res<RenderAssets<RenderMesh>>,
    ready: Res<SceneGeometryReadiness>,
) {
    for id in ready.requested::<Mesh>() {
        ready.publish(id.untyped(), meshes.get(id).is_some());
    }
}

struct Resident {
    source: GeometryPage,
    mesh: Handle<Mesh>,
    #[cfg(feature = "meshlet")]
    packed: Option<Handle<MeshletMesh>>,
    bytes: usize,
}

impl Resident {
    fn ready(&self, ready: &SceneGeometryReadiness) -> bool {
        #[cfg(feature = "meshlet")]
        if let Some(packed) = &self.packed
            && !ready.ready(packed.id().untyped())
        {
            return false;
        }
        ready.ready(self.mesh.id().untyped())
    }
    fn release(&self, ready: &SceneGeometryReadiness) {
        ready.release(self.mesh.id().untyped());
        #[cfg(feature = "meshlet")]
        if let Some(packed) = &self.packed {
            ready.release(packed.id().untyped());
        }
    }
    fn draw(&self, entity: Entity, bounds: bevy_camera::primitives::Aabb, commands: &mut Commands) {
        let mut entity = commands.entity(entity);
        entity.insert((
            Drawn {
                page: self.source.key(),
                mesh: self.mesh.id(),
                bounds,
                #[cfg(feature = "meshlet")]
                packed: self.packed.as_ref().map(Handle::id),
            },
            bounds,
            RaytracingMesh3d(self.mesh.clone()),
        ));
        #[cfg(feature = "meshlet")]
        if let Some(mesh) = &self.packed {
            entity
                .remove::<Mesh3d>()
                .insert(MeshletMesh3d(mesh.clone()));
            return;
        }
        #[cfg(feature = "meshlet")]
        entity.remove::<MeshletMesh3d>();
        entity.insert(Mesh3d(self.mesh.clone()));
    }
}

#[derive(Component)]
pub(super) struct Drawn {
    page: usize,
    mesh: AssetId<Mesh>,
    bounds: bevy_camera::primitives::Aabb,
    #[cfg(feature = "meshlet")]
    packed: Option<AssetId<MeshletMesh>>,
}

fn remove_draw(entity: Entity, commands: &mut Commands) {
    commands.queue(move |world: &mut bevy_ecs::world::World| {
        let Ok(mut entity) = world.get_entity_mut(entity) else {
            return;
        };
        if entity.contains::<PagedMesh3d>() {
            return;
        }
        let Some(old) = entity.take::<Drawn>() else {
            return;
        };
        if entity.get::<Mesh3d>().is_some_and(|m| m.0.id() == old.mesh) {
            entity.remove::<Mesh3d>();
        }
        if entity
            .get::<RaytracingMesh3d>()
            .is_some_and(|m| m.0.id() == old.mesh)
        {
            entity.remove::<RaytracingMesh3d>();
        }
        #[cfg(feature = "meshlet")]
        if entity
            .get::<MeshletMesh3d>()
            .is_some_and(|m| Some(m.0.id()) == old.packed)
        {
            entity.remove::<MeshletMesh3d>();
        }
        if entity
            .get::<bevy_camera::primitives::Aabb>()
            .is_some_and(|b| {
                b.center == old.bounds.center && b.half_extents == old.bounds.half_extents
            })
        {
            entity.remove::<bevy_camera::primitives::Aabb>();
        }
    });
}

#[derive(Default)]
pub(super) struct Pool {
    active: HashMap<usize, Resident>,
    retiring: Vec<(u64, Resident)>,
}

#[derive(SystemParam)]
pub(super) struct Uploads<'w> {
    meshes: ResMut<'w, Assets<Mesh>>,
    #[cfg(feature = "meshlet")]
    meshlets: Option<ResMut<'w, Assets<MeshletMesh>>>,
    readiness: Res<'w, SceneGeometryReadiness>,
}

impl Uploads<'_> {
    fn uses_meshlets(&self) -> bool {
        #[cfg(feature = "meshlet")]
        {
            self.meshlets.is_some()
        }
        #[cfg(not(feature = "meshlet"))]
        {
            false
        }
    }
    fn stage(&mut self, page: &Demand) -> Resident {
        let mesh = self.meshes.add(page.source.0.mesh.clone());
        if page.alpha {
            self.readiness.request_alpha(mesh.id().untyped());
        } else {
            self.readiness.request(mesh.id().untyped());
        }
        #[cfg(feature = "meshlet")]
        let packed = self
            .meshlets
            .as_mut()
            .zip(page.source.0.packed.as_ref())
            .map(|(assets, data)| {
                let handle = assets.add(data.clone());
                self.readiness.request(handle.id().untyped());
                handle
            });
        Resident {
            source: page.source.clone(),
            mesh,
            bytes: page.source.bytes(self.uses_meshlets()),
            #[cfg(feature = "meshlet")]
            packed,
        }
    }
}

struct Demand {
    source: GeometryPage,
    score: f32,
    order: Entity,
    root: bool,
    alpha: bool,
}

fn demand(
    pages: &mut HashMap<usize, Demand>,
    source: &GeometryPage,
    score: f32,
    entity: Entity,
    root: bool,
    alpha: bool,
) {
    let item = pages.entry(source.key()).or_insert_with(|| Demand {
        source: source.clone(),
        score,
        order: entity,
        root,
        alpha,
    });
    item.score = item.score.max(score);
    item.order = item.order.min(entity);
    item.root |= root;
    item.alpha |= alpha;
}

type Views<'w, 's> = Query<
    'w,
    's,
    (
        &'static Camera,
        &'static GlobalTransform,
        &'static Frustum,
        Option<&'static RenderLayers>,
    ),
    With<Camera3d>,
>;

fn projected_error(
    page: &PagedMesh3d,
    transform: &GlobalTransform,
    layers: Option<&RenderLayers>,
    views: &Views,
) -> f32 {
    let affine = transform.affine();
    let linear = affine.matrix3;
    let axes = [
        linear.x_axis.abs(),
        linear.y_axis.abs(),
        linear.z_axis.abs(),
    ];
    let max_column_sum = axes
        .iter()
        .map(|axis| axis.element_sum())
        .fold(0.0, f32::max);
    let max_row_sum = (axes[0] + axes[1] + axes[2]).max_element();
    let error = page.deviation * (max_column_sum * max_row_sum).sqrt();
    let center = affine.transform_point3a(page.bounds.center);
    let extent = page.bounds.half_extents;
    let mut maximum = 0.0_f32;
    for (camera, pose, frustum, view_layers) in views {
        if !camera.is_active
            || !layers
                .unwrap_or_default()
                .intersects(view_layers.unwrap_or_default())
        {
            continue;
        }
        let Some(size) = camera.physical_viewport_size() else {
            continue;
        };
        let clip = camera.clip_from_view();
        let focal =
            (clip.x_axis.x.abs() * size.x as f32).max(clip.y_axis.y.abs() * size.y as f32) * 0.5;
        let direct = frustum.intersects_obb(&page.bounds, &affine, true, true);
        let depth = if clip.w_axis.w == 1.0 {
            if !direct {
                continue;
            }
            1.0
        } else if !direct {
            // A reflected ray can see a nearby surface outside the primary frustum.
            // Its broken path is at least the straight distance from the eye.
            let half = axes[0] * extent.x + axes[1] * extent.y + axes[2] * extent.z;
            let offset = (center - bevy_math::Vec3A::from(pose.translation())).abs();
            (offset - half)
                .max(bevy_math::Vec3A::ZERO)
                .length()
                .max(0.001)
        } else {
            let forward = bevy_math::Vec3A::from(*pose.forward());
            let depth = (center - bevy_math::Vec3A::from(pose.translation())).dot(forward);
            let radius = linear.x_axis.dot(forward).abs() * extent.x
                + linear.y_axis.dot(forward).abs() * extent.y
                + linear.z_axis.dot(forward).abs() * extent.z;
            (depth - radius).max(0.001)
        };
        maximum = maximum.max(error * focal / depth);
    }
    maximum
}

type Pages<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        Ref<'static, PagedMesh3d>,
        &'static GlobalTransform,
        &'static InheritedVisibility,
        Option<&'static RenderLayers>,
        Option<&'static MeshMaterial3d<StandardMaterial>>,
        Option<&'static RaytracingMaterial3d>,
        Option<&'static Drawn>,
    ),
>;

fn prioritize(
    pages: &Pages,
    views: &Views,
    materials: &Assets<StandardMaterial>,
    budget: &GeometryPageBudget,
    meshlets: bool,
) -> (Vec<Demand>, bevy_ecs::entity::EntityHashMap<f32>, usize) {
    let mut demand_by_page = HashMap::default();
    let mut errors = bevy_ecs::entity::EntityHashMap::default();
    for (entity, page, transform, visible, layers, base, proxy, _) in pages {
        let alpha = proxy
            .map(|m| &m.0)
            .or_else(|| base.map(|m| &m.0))
            .and_then(|id| materials.get(id))
            .is_some_and(|m| m.alpha_mode != AlphaMode::Opaque);
        demand(
            &mut demand_by_page,
            &page.root,
            f32::INFINITY,
            entity,
            true,
            alpha,
        );
        let error = if visible.get() {
            projected_error(&page, transform, layers, views)
        } else {
            0.0
        };
        errors.insert(entity, error);
        if error > budget.pixel_error {
            demand(
                &mut demand_by_page,
                &page.detail,
                error,
                entity,
                false,
                alpha,
            );
        }
    }
    let mut order: Vec<_> = demand_by_page.into_values().collect();
    order.sort_unstable_by(|a, b| {
        b.root
            .cmp(&a.root)
            .then_with(|| b.score.total_cmp(&a.score))
            .then_with(|| a.order.cmp(&b.order))
    });
    let root_bytes = order
        .iter()
        .filter(|entry| entry.root)
        .map(|p| p.source.bytes(meshlets))
        .sum();
    let mut reserved = root_bytes;
    order.retain(|p| {
        if p.root {
            return true;
        }
        let bytes = p.source.bytes(meshlets);
        if bytes > budget.upload_bytes_per_frame
            || bytes > budget.resident_bytes.saturating_sub(reserved)
        {
            return false;
        }
        reserved += bytes;
        true
    });
    (order, errors, root_bytes)
}

pub(super) fn update(
    pages: Pages,
    views: Views,
    materials: Res<Assets<StandardMaterial>>,
    orphans: Query<Entity, (With<Drawn>, Without<PagedMesh3d>)>,
    budget: Res<GeometryPageBudget>,
    mut usage: ResMut<GeometryPageUsage>,
    mut uploads: Uploads,
    mut pool: Local<Pool>,
    mut fence: ResMut<Fence>,
    mut commands: Commands,
) {
    for entity in &orphans {
        remove_draw(entity, &mut commands);
    }
    if pages.is_empty() && pool.active.is_empty() && pool.retiring.is_empty() {
        return;
    }
    let mut stats = GeometryPageUsage::default();
    let complete = fence.completed.load(Ordering::Acquire);
    pool.retiring.retain(|(epoch, gpu)| {
        if *epoch > complete {
            true
        } else {
            gpu.release(&uploads.readiness);
            false
        }
    });
    let (order, errors, root_bytes) =
        prioritize(&pages, &views, &materials, &budget, uploads.uses_meshlets());
    stats.root_bytes = root_bytes;
    let mut keep: HashSet<_> = order.iter().map(|p| p.source.key()).collect();
    let charged = pool.admit(&order, &budget, &mut uploads, &mut stats);
    let ready: HashSet<_> = pool
        .active
        .iter()
        .filter(|(_, p)| p.ready(&uploads.readiness))
        .map(|(key, _)| *key)
        .collect();
    let mut predecessors = Vec::new();
    for (entity, page, _, _, _, _, _, drawn) in &pages {
        let fine = page.detail.key();
        let root = page.root.key();
        let selected = ready.contains(&root).then(|| {
            if keep.contains(&fine) && ready.contains(&fine) {
                fine
            } else {
                root
            }
        });
        if let Some(key) = selected {
            if drawn.is_none_or(|old| old.page != key) || page.is_changed() {
                pool.active[&key].draw(entity, page.bounds, &mut commands);
            }
            if key == fine {
                stats.detailed_instances += 1;
            } else {
                stats.coarse_instances += 1;
                stats.max_coarse_error_pixels = stats.max_coarse_error_pixels.max(errors[&entity]);
            }
        } else if let Some(old) = drawn {
            // The replacement root itself may still be uploading.
            predecessors.push(old.page);
            stats.coarse_instances += 1;
        } else {
            stats.waiting_instances += 1;
        }
    }
    keep.extend(predecessors);
    let Pool { active, retiring } = &mut *pool;
    let old_count = retiring.len();
    let epoch = fence.requested + 1;
    retiring.extend(
        active
            .extract_if(|id, _| !keep.contains(id))
            .map(|(_, gpu)| (epoch, gpu)),
    );
    if retiring.len() != old_count {
        fence.requested = epoch;
    }
    stats.retiring_bytes = retiring.iter().map(|(_, gpu)| gpu.bytes).sum();
    stats.resident_bytes = charged;
    *usage = stats;
}
impl Pool {
    fn admit(
        &mut self,
        order: &[Demand],
        budget: &GeometryPageBudget,
        uploads: &mut Uploads,
        stats: &mut GeometryPageUsage,
    ) -> usize {
        let mut charged: usize = self.active.values().map(|p| p.bytes).sum::<usize>()
            + self.retiring.iter().map(|(_, p)| p.bytes).sum::<usize>();
        // A second upload batch cannot catch a still-pending first batch if Bevy's
        // global render-asset limiter suspends and later resumes ordinary meshes.
        let in_flight = self
            .active
            .values()
            .any(|gpu| !gpu.ready(&uploads.readiness))
            || self
                .retiring
                .iter()
                .any(|(_, gpu)| !gpu.ready(&uploads.readiness));
        for request in order {
            let key = request.source.key();
            if !self.active.contains_key(&key)
                && let Some(index) = self
                    .retiring
                    .iter()
                    .position(|(_, p)| p.source.key() == key)
            {
                let (_, gpu) = self.retiring.swap_remove(index);
                self.active.insert(key, gpu);
            }
            if let Some(gpu) = self.active.get(&key) {
                if request.alpha {
                    uploads.readiness.request_alpha(gpu.mesh.id().untyped());
                }
                continue;
            }
            let bytes = request.source.bytes(uploads.uses_meshlets());
            if in_flight
                || bytes > budget.resident_bytes.saturating_sub(charged)
                || bytes
                    > budget
                        .upload_bytes_per_frame
                        .saturating_sub(stats.admitted_bytes)
            {
                continue;
            }
            self.active.insert(key, uploads.stage(request));
            stats.admitted_bytes += bytes;
            charged += bytes;
        }
        charged
    }
}
