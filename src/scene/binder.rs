#[cfg(test)]
#[path = "input_tests.rs"]
mod input_tests;
#[path = "instance_publication.rs"]
mod instance_publication;
#[path = "material_table.rs"]
mod material_table;
#[path = "publication_rows.rs"]
mod publication_rows;
#[path = "scene_binding.rs"]
mod scene_binding;

use super::collimated::CollimatedMaterials;
use super::instance_rows::SceneRows;
use super::{
    SolarikRaySettings,
    blas::BlasManager,
    extract::StandardMaterialAssets,
    light_sampling::{build_alias_table, local_flux, luminance},
};
use crate::gaussian::GaussianRayMaterials;
use crate::surface_detail::{DetailedRayMaterials, GpuSurfaceDetail};
use bevy_asset::{AssetId, Handle};
use bevy_color::{ColorToComponents, LinearRgba};
use bevy_ecs::{
    change_detection::DetectChanges,
    entity::Entity,
    resource::Resource,
    system::{Local, Query, Res, ResMut},
};
use bevy_image::Image;
use bevy_material::AlphaMode;
use bevy_math::{Affine3A, Mat4, UVec4, Vec3, Vec4, ops::cos};
use bevy_mesh::Mesh;
use bevy_pbr::{ExtractedDirectionalLight, ExtractedPointLight, StandardMaterial};
use bevy_platform::{
    collections::{HashMap, HashSet},
    hash::FixedHasher,
    time::Instant,
};
use bevy_render::scene_slots::SceneInstance;
use bevy_render::{
    extract_resource::ExtractResource,
    mesh::allocator::MeshAllocator,
    render_asset::RenderAssets,
    render_resource::{binding_types::*, *},
    renderer::{RenderDevice, RenderQueue},
    texture::{FallbackImage, GpuImage},
};
use core::{
    cell::Cell,
    f32::consts::{PI, TAU},
    hash::Hash,
    num::NonZeroU32,
};

const MAX_MESH_SLAB_COUNT: NonZeroU32 = NonZeroU32::new(500).unwrap();
const MAX_TEXTURE_COUNT: NonZeroU32 = NonZeroU32::new(5_000).unwrap();
// Shared scan atlases, not one texture per mesh. Keep sampler descriptors
// bounded independently of the much larger per-material 2D texture table.
const MAX_SCAN_ATLASES: NonZeroU32 = NonZeroU32::new(64).unwrap();

// wgpu counts every array element, including the samplers, toward the first
// limit. The sampler entries also have their own limit.
pub(crate) const SCENE_SAMPLER_ELEMENTS: u32 =
    MAX_TEXTURE_COUNT.get() + MAX_SCAN_ATLASES.get() + super::fog::TEXTURE_SLOTS.get();
pub(crate) const SCENE_ARRAY_ELEMENTS: u32 =
    2 * (MAX_MESH_SLAB_COUNT.get() + SCENE_SAMPLER_ELEMENTS);

const TEXTURE_MAP_NONE: u32 = u32::MAX;
const LIGHT_NOT_PRESENT_THIS_FRAME: u32 = u32::MAX;

/// The sky: a cubemap image (the one a `Skybox` or an `EnvironmentMapLight`
/// would show, in the scene's radiance units) scaled by `intensity`. Rays
/// that leave the scene see it: the `ReSTIR` GI first bounce, the world
/// cache's GI rays, the specular GI paths and the pathtracer. No image, or an
/// intensity of zero, means no sky (upstream behaviour: escaped rays are
/// black).
#[derive(Resource, ExtractResource, Clone)]
#[extract_app(bevy_render::RenderApp)]
pub struct SolarikSkyLight {
    /// A cubemap (`TextureViewDimension::Cube`) in the scene's radiance units.
    pub image: Option<Handle<Image>>,
    /// Multiplier on the cubemap's radiance.
    pub intensity: f32,
}

impl Default for SolarikSkyLight {
    fn default() -> Self {
        Self {
            image: None,
            intensity: 1.0,
        }
    }
}

/// Whether alpha-masked and blended materials get alpha-tested acceleration
/// structures (default) or are treated as opaque quads the way upstream
/// does. Off is the escape hatch for a scene where the any-hit cost is too
/// high.
#[derive(Resource, ExtractResource, Clone, Copy, Debug)]
#[extract_app(bevy_render::RenderApp)]
pub struct SolarikAlphaTesting(pub bool);

impl Default for SolarikAlphaTesting {
    fn default() -> Self {
        Self(true)
    }
}

/// The intensity the shaders see: the sky's own when its image is bound,
/// zero when the fallback cubemap stands in for a missing or unloaded image
/// (the fallback is white, and a white sky is not what "no sky" means).
fn sky_shader_intensity(intensity: f32, image_bound: bool) -> f32 {
    if image_bound { intensity.max(0.0) } else { 0.0 }
}

#[derive(Resource)]
pub struct RaytracingSceneBindings {
    pub bind_group: Option<BindGroup>,
    /// Resident environment bound by this scene, with its effective shader intensity.
    pub(crate) environment: Option<(GpuImage, f32)>,
    /// Requested instances and the device limit when this scene outgrows its TLAS.
    pub(crate) instance_capacity_exceeded: Option<(usize, u32)>,
    pub(crate) material_residency: super::SceneMaterialResidency,
    pub bind_group_layout: BindGroupLayoutDescriptor,
    /// Render entities whose camera transparency the ray scene can composite.
    pub(crate) glass_entities: HashSet<Entity>,
    /// The published triangles all have full coverage; no any-hit material tests.
    full_coverage_triangles: bool,
    opaque_transport: bool,
    untextured_materials: bool,
    /// Whether this frame's TLAS contains explicitly transmissive foliage.
    pub(crate) has_foliage: bool,
    pub(crate) has_mirror_material: bool,
    pub(crate) has_sun_caustics: bool,
    /// Whether this frame's TLAS contains a subsurface material
    /// (`MATERIAL_FLAG_SUBSURFACE`). Selects the realtime subsurface pass.
    pub(crate) has_subsurface: bool,
    pub(crate) has_canopy: bool,
    /// Region about the render origin untouched by this event's geometry.
    /// Infinity means unchanged; zero means unknown or a global change other
    /// than a light edit.
    pub(crate) history_stable_radius: f32,
    /// Directional or local lights were added, removed, moved or changed
    /// colour or intensity in this event.
    pub(crate) history_lights_changed: bool,
    pub(crate) history_generation: u64,
    /// A new density field invalidates a progressive camera's accumulated light.
    pub(crate) fog_revision: u64,
    has_fog: bool,
    pub(crate) history_regional: bool,
    pub(crate) history_motion_only: bool,
    pub(crate) history_only_color_images: bool,
    pub(crate) history_gained_emissive_detail: bool,
    history_regions: StorageBuffer<Vec<Vec4>>,
    previous_frame_light_entities: Vec<SceneInstance>,
    settle_light_history: bool,
    #[cfg(feature = "graphics_debug")]
    /// Capture-only prepared scene generations and readback handles.
    pub debug: super::graphics_debug::SceneSnapshot,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RaySceneVariant {
    General,
    MaskedTriangles,
    FullCoverage,
    UntexturedTriangles,
    OpaqueMasked,
    OpaqueFullCoverage,
    OpaqueUntextured,
}

#[derive(Clone, Copy)]
pub(crate) struct RayScenePipelineKey {
    pub geometry: RaySceneVariant,
    pub has_fog: bool,
}

impl RaySceneVariant {
    pub(crate) fn full_coverage(self) -> bool {
        matches!(
            self,
            Self::FullCoverage
                | Self::UntexturedTriangles
                | Self::OpaqueFullCoverage
                | Self::OpaqueUntextured
        )
    }
}

impl RaytracingSceneBindings {
    pub(crate) fn shader_variant(&self) -> RayScenePipelineKey {
        let geometry = if self.has_canopy {
            RaySceneVariant::General
        } else {
            match (
                self.full_coverage_triangles,
                self.untextured_materials,
                self.opaque_transport,
            ) {
                (false, _, true) => RaySceneVariant::OpaqueMasked,
                (false, _, false) => RaySceneVariant::MaskedTriangles,
                (true, true, true) => RaySceneVariant::OpaqueUntextured,
                (true, true, false) => RaySceneVariant::UntexturedTriangles,
                (true, false, true) => RaySceneVariant::OpaqueFullCoverage,
                (true, false, false) => RaySceneVariant::FullCoverage,
            }
        };
        RayScenePipelineKey {
            geometry,
            has_fog: self.has_fog,
        }
    }
}

#[derive(Default)]
pub(crate) struct SceneCache {
    inputs: Option<SceneInputs>,
    storage: SceneStorage,
    tlas: super::tlas::SceneTlas,
    slots: bevy_render::scene_slots::SceneSlots,
    instance_inputs: Vec<Option<RayInstanceInput>>,
    input_roots: super::input_roots::InputRoots,
    /// Radius untouched by this frame's geometry and global changes. Light-only
    /// changes leave it infinite and set `lights_changed`.
    history_stable_radius: f32,
    lights_changed: bool,
    motion_only: bool,
    regions: super::history::Regions,
    dependencies: super::dependencies::Dependencies,
    users: super::scene_users::SceneUsers,
    publication: instance_publication::Publication,
    /// The texture and sampler arrays of the material table.
    materials: Option<material_table::MaterialBindings>,
    /// The buffers that the publication's binding lists name.
    slab_buffers: HashMap<BufferId, Buffer>,
    /// What the bind group binds; it is created again when this changes.
    binding_key: Option<scene_binding::BindingKey>,
    /// Material table builds and TLAS allocations.
    revisions: [u64; 2],
    /// Meshes alpha-tested because scene readiness asked for them.
    alpha_requested: HashSet<AssetId<Mesh>>,
    /// The publication holds every change up to the previous frame. False
    /// before the first publication and after a frame that skipped it.
    current: bool,
    dirty_causes: [usize; DIRTY_CAUSE_NAMES.len()],
    #[cfg(feature = "graphics_debug")]
    memory_profile: super::memory_profile::MemoryProfile,
}

impl SceneCache {
    /// This frame's changes go unread: read every input and publish every
    /// slot on the next frame.
    fn skip_frame(&mut self) {
        self.inputs = None;
        self.input_roots.initialized = false;
        self.current = false;
        self.binding_key = None;
    }
}

#[derive(Default)]
struct SceneStorage {
    materials: StorageBufferList<GpuMaterial>,
    detail_parameters: StorageBufferList<GpuSurfaceDetail>,
    transforms: StorageBufferList<Mat4>,
    previous_frame_transforms: StorageBufferList<Mat4>,
    geometry_ids: StorageBufferList<GpuInstanceGeometryIds>,
    material_ids: StorageBufferList<u32>,
    active_indices: StorageBufferList<u32>,
    light_sources: StorageBufferList<GpuLightSource>,
    directional_lights: StorageBufferList<GpuDirectionalLight>,
    local_lights: StorageBufferList<GpuLocalLight>,
    previous_frame_light_id_translations: StorageBufferList<u32>,
    sky: StorageBuffer<GpuSkyLight>,
    rings: StorageBuffer<crate::rings::RingData>,
}
#[derive(Clone)]
pub(super) struct RayInstanceInput {
    pub(super) entity: SceneInstance,
    pub(super) shadow_only: bool,
    pub(super) mesh: AssetId<Mesh>,
    pub(super) material: AssetId<StandardMaterial>,
    pub(super) transform: Affine3A,
    pub(super) previous: Affine3A,
}
impl PartialEq for RayInstanceInput {
    fn eq(&self, other: &Self) -> bool {
        self.entity == other.entity
            && self.shadow_only == other.shadow_only
            && self.mesh == other.mesh
            && self.material == other.material
            && self.transform.to_cols_array().map(f32::to_bits)
                == other.transform.to_cols_array().map(f32::to_bits)
            && self.previous.to_cols_array().map(f32::to_bits)
                == other.previous.to_cols_array().map(f32::to_bits)
    }
}
#[derive(PartialEq)]
struct SceneInputs {
    directional: Vec<(Entity, GpuDirectionalLight)>,
    local: Vec<(Entity, GpuLocalLight)>,
    sky: Option<AssetId<Image>>,
    sky_intensity: f32,
    ray_max: f32,
    ray_min: f32,
    alpha_testing: bool,
    medium: GpuLightMedium,
    weather: Option<AssetId<Image>>,
    rings: crate::rings::RingData,
}

/// How a frame's scene inputs differ from the previous frame's, for lighting history.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InputChange {
    None,
    /// Only directional or local lights were added, removed, moved or changed
    /// colour or intensity.
    Lights,
    /// The environment, ray distance limits, alpha testing, medium, weather or
    /// rings changed, or there is no previous frame.
    Global,
}

impl SceneInputs {
    fn change_from(&self, previous: Option<&Self>) -> InputChange {
        let Some(previous) = previous else {
            return InputChange::Global;
        };
        let Self {
            directional,
            local,
            sky,
            sky_intensity,
            ray_max,
            ray_min,
            alpha_testing,
            medium,
            weather,
            rings,
        } = self;
        let others_equal = *sky == previous.sky
            && *sky_intensity == previous.sky_intensity
            && *ray_max == previous.ray_max
            && *ray_min == previous.ray_min
            && *alpha_testing == previous.alpha_testing
            && *medium == previous.medium
            && *weather == previous.weather
            && *rings == previous.rings;
        if !others_equal {
            InputChange::Global
        } else if *directional != previous.directional || *local != previous.local {
            InputChange::Lights
        } else {
            InputChange::None
        }
    }
}

/// Slots whose input changed this frame and slots that left the scene.
#[derive(Default)]
struct InputPass {
    /// Each changed slot with its input before this frame, `None` when new.
    changed: Vec<(u32, Option<RayInstanceInput>)>,
    removed: Vec<(u32, RayInstanceInput)>,
}

/// Read the inputs under the changed roots, or every input when `roots` is
/// `None`, keeping each slot's input and the user index.
fn read_inputs(
    cache: &mut SceneCache,
    rows: &SceneRows<'_, '_>,
    queue: &RenderQueue,
    roots: Option<&HashSet<Entity>>,
    any_hit: &impl Fn(AssetId<StandardMaterial>) -> bool,
) -> InputPass {
    let _profile = bevy_render::diagnostic::profile_scope("scene.prepare_inputs");
    cache.slots.begin();
    cache.dirty_causes = [0; DIRTY_CAUSE_NAMES.len()];
    let mut pass = InputPass::default();
    let mut visited = 0usize;
    let (removed, roots_visited) = if let Some(roots) = roots {
        let mut retiring = Vec::new();
        for &root in roots {
            let inputs = rows.for_root(root);
            for part in cache.input_roots.replace(root, &inputs) {
                if let Some(slot) = cache.slots.get_part(part) {
                    retiring.push((part, slot));
                }
            }
            visited += inputs.len();
            for input in inputs {
                observe_instance(cache, input, any_hit, &mut pass);
            }
        }
        (cache.slots.remove_parts(queue, retiring), roots.len())
    } else {
        cache.input_roots.clear();
        for input in rows.iter() {
            cache.input_roots.observe(&input);
            observe_instance(cache, input, any_hit, &mut pass);
            visited += 1;
        }
        (cache.slots.finish(queue), cache.input_roots.len())
    };
    profile_inputs(roots.is_some(), roots_visited, visited);
    for slot in removed {
        cache.users.set(slot.index, None, any_hit);
        if let Some(old) = cache.instance_inputs[slot.index as usize].take() {
            pass.removed.push((slot.index, old));
        }
    }
    pass
}
fn profile_reasons(values: &[(&'static str, usize)]) {
    for &(name, value) in values {
        bevy_render::diagnostic::profile_value(name, value as f64, "count");
    }
}
fn input_change_of(inputs: &SceneInputs, cache: &SceneCache) -> InputChange {
    inputs.change_from(cache.inputs.as_ref())
}
fn profile_inputs(partial: bool, roots: usize, parts: usize) {
    bevy_render::diagnostic::profile_value(
        "scene.partial_input_update",
        f64::from(partial),
        "count",
    );
    bevy_render::diagnostic::profile_value("scene.input_roots_visited", roots as f64, "count");
    bevy_render::diagnostic::profile_value("scene.input_parts_visited", parts as f64, "count");
}
/// Record what this frame's changed, removed and resource-affected slots
/// mean for lighting history.
fn record_history(
    cache: &mut SceneCache,
    pass: &InputPass,
    changes: &super::dependencies::Changes,
    blas: &BlasManager,
    materials: &StandardMaterialAssets,
) {
    let _profile = bevy_render::diagnostic::profile_scope("scene.prepare_history");
    for (slot, old) in &pass.changed {
        let Some(input) = cache.instance_inputs[*slot as usize].clone() else {
            continue;
        };
        update_input_history(cache, old.as_ref(), &input, blas, materials, changes);
    }
    cache.motion_only &= pass.removed.is_empty();
    for (_, old) in &pass.removed {
        let bounds = cache
            .dependencies
            .old_bounds(changes, old, || history_bounds(old, blas, materials));
        cache.regions.record(bounds, old.transform);
        cache.history_stable_radius = cache
            .history_stable_radius
            .min(bounds.map_or(0.0, |bounds| bounds.stable_radius(old.transform)));
    }
    if changes.meshes.is_empty() && changes.materials.is_empty() {
        return;
    }
    // Unchanged inputs whose mesh or material changed.
    let changed: HashSet<u32> = pass.changed.iter().map(|(slot, _)| *slot).collect();
    let mut affected: Vec<u32> = changes
        .meshes
        .iter()
        .flat_map(|mesh| cache.users.mesh_users(mesh))
        .chain(
            changes
                .materials
                .iter()
                .flat_map(|material| cache.users.material_users(material)),
        )
        .filter(|slot| !changed.contains(slot))
        .collect();
    affected.sort_unstable();
    affected.dedup();
    for slot in affected {
        let Some(input) = cache.instance_inputs[slot as usize].clone() else {
            continue;
        };
        update_input_history(cache, Some(&input), &input, blas, materials, changes);
    }
}
fn update_input_history(
    cache: &mut SceneCache,
    previous: Option<&RayInstanceInput>,
    input: &RayInstanceInput,
    blas: &BlasManager,
    materials: &StandardMaterialAssets,
    changes: &super::dependencies::Changes,
) {
    cache.motion_only &= !changes.affects(input)
        && previous.is_some_and(|old| {
            old.entity == input.entity
                && old.mesh == input.mesh
                && old.material == input.material
                && old.shadow_only == input.shadow_only
        });
    // Previous-transform settling does not change an occluder.
    if !changes.affects(input) && previous.is_some_and(|old| same_occluder(old, input)) {
        return;
    }
    let old_bounds = previous.map(|old| {
        let bounds = cache
            .dependencies
            .old_bounds(changes, old, || history_bounds(old, blas, materials));
        (bounds, old.transform)
    });
    if let Some((bounds, transform)) = old_bounds {
        cache.regions.record(bounds, transform);
    }
    cache
        .regions
        .record(history_bounds(input, blas, materials), input.transform);
    let previous_radius = old_bounds.map_or(f32::INFINITY, |(bounds, transform)| {
        bounds.map_or(0.0, |bounds| bounds.stable_radius(transform))
    });
    cache.history_stable_radius = cache
        .history_stable_radius
        .min(previous_radius)
        .min(history_distance(input, blas, materials));
}
fn same_occluder(old: &RayInstanceInput, new: &RayInstanceInput) -> bool {
    old.entity == new.entity
        && old.shadow_only == new.shadow_only
        && old.mesh == new.mesh
        && old.material == new.material
        && old.transform.to_cols_array().map(f32::to_bits)
            == new.transform.to_cols_array().map(f32::to_bits)
}

fn history_bounds(
    input: &RayInstanceInput,
    blas: &BlasManager,
    materials: &StandardMaterialAssets,
) -> Option<super::history::Bounds> {
    let material = materials.get(&input.material)?;
    if material.emissive.red != 0.0
        || material.emissive.green != 0.0
        || material.emissive.blue != 0.0
    {
        return None;
    }
    blas.bounds.get(&input.mesh).copied()
}

fn history_distance(
    input: &RayInstanceInput,
    blas: &BlasManager,
    materials: &StandardMaterialAssets,
) -> f32 {
    let Some(material) = materials.get(&input.material) else {
        return 0.0;
    };
    // Moving an emitter can change selection probabilities and lighting anywhere.
    if material.emissive.red != 0.0
        || material.emissive.green != 0.0
        || material.emissive.blue != 0.0
    {
        return 0.0;
    }
    blas.bounds
        .get(&input.mesh)
        .map_or(0.0, |bounds| bounds.stable_radius(input.transform))
}

fn observe_instance(
    cache: &mut SceneCache,
    input: RayInstanceInput,
    any_hit: &impl Fn(AssetId<StandardMaterial>) -> bool,
    pass: &mut InputPass,
) {
    let slot = cache.slots.touch_part(input.entity);
    let index = slot.index as usize;
    if cache.instance_inputs.len() <= index {
        cache.instance_inputs.resize_with(index + 1, || None);
    }
    let Some(cause) = DirtyCause::of(cache.instance_inputs[index].as_ref(), &input) else {
        return;
    };
    cache.dirty_causes[cause as usize] += 1;
    let used = super::scene_users::Use {
        mesh: input.mesh,
        material: input.material,
    };
    cache.users.set(slot.index, Some(used), any_hit);
    let old = cache.instance_inputs[index].replace(input);
    pass.changed.push((slot.index, old));
}

/// Why a slot was published, counted per frame (`scene.dirty_*`).
#[derive(Clone, Copy)]
enum DirtyCause {
    /// The slot had no input: a new instance or part.
    Added,
    /// Mesh, material, shadow-only state or owner changed.
    Assigned,
    /// The transform changed.
    Moved,
    /// Only the previous-frame transform changed.
    Settled,
    /// The input is unchanged: its mesh's BLAS was built, rebuilt, compacted
    /// or dropped, or its buffers moved, or the whole scene was published.
    Forced,
}
const DIRTY_CAUSE_NAMES: [&str; 5] = [
    "scene.dirty_added",
    "scene.dirty_assigned",
    "scene.dirty_moved",
    "scene.dirty_settled",
    "scene.dirty_forced",
];
impl DirtyCause {
    fn of(old: Option<&RayInstanceInput>, new: &RayInstanceInput) -> Option<Self> {
        let Some(old) = old else {
            return Some(Self::Added);
        };
        let bits = |a: &Affine3A| a.to_cols_array().map(f32::to_bits);
        if old.entity != new.entity
            || old.mesh != new.mesh
            || old.material != new.material
            || old.shadow_only != new.shadow_only
        {
            Some(Self::Assigned)
        } else if bits(&old.transform) != bits(&new.transform) {
            Some(Self::Moved)
        } else if bits(&old.previous) != bits(&new.previous) {
            Some(Self::Settled)
        } else {
            None
        }
    }
}
fn profile_slots(cache: &SceneCache, added: usize, removed: usize, dirty: usize) {
    let (live, free, retired) = cache.slots.counts();
    for (name, count) in [
        ("scene.slots_live", live),
        ("scene.slots_free", free),
        ("scene.slots_retired", retired),
    ] {
        bevy_render::diagnostic::profile_value(name, count as f64, "count");
    }
    bevy_render::diagnostic::profile_value("scene.slots_added", added as f64, "count");
    bevy_render::diagnostic::profile_value("scene.slots_removed", removed as f64, "count");
    bevy_render::diagnostic::profile_value("scene.slots_changed", dirty as f64, "count");
    bevy_render::diagnostic::profile_value("scene.dirty_slots", dirty as f64, "count");
    for (name, count) in DIRTY_CAUSE_NAMES.iter().zip(cache.dirty_causes) {
        bevy_render::diagnostic::profile_value(name, count as f64, "count");
    }
    bevy_render::diagnostic::profile_value(
        "scene.slot_capacity",
        cache.slots.capacity() as f64,
        "count",
    );
}

/// One line per prepared frame while CPU profiling is enabled: the time
/// `scene.prepare` took, how many slots it published, why it published every
/// slot if it did, and the time of its TLAS encode, which `scene.prepare`
/// includes. Material counts say what changed the material table.
struct FrameLog {
    start: Instant,
    frame: Option<u32>,
    published: usize,
    full_cause: Option<&'static str>,
    tlas_encode_ms: f64,
    instances: usize,
    /// Materials that started and stopped being used, and used materials
    /// whose state changed.
    materials: [usize; 3],
    rebound_images: usize,
}
impl Drop for FrameLog {
    fn drop(&mut self) {
        let ms = self.start.elapsed().as_secs_f64() * 1000.0;
        let [started, stopped, changed] = self.materials;
        tracing::info!(
            "scene.prepare frame={} ms={ms:.4} dirty={} full={} cause={} tlas_encode_ms={:.4} instances={} materials_started={started} materials_stopped={stopped} materials_changed={changed} rebound_images={}",
            self.frame.map_or(-1, i64::from),
            self.published,
            u8::from(self.full_cause.is_some()),
            self.full_cause.unwrap_or("none"),
            self.tlas_encode_ms,
            self.instances,
            self.rebound_images,
        );
    }
}

/// Mesh facts from the BLAS manager and the mesh allocator. It keeps the
/// buffers that sources name, for the bind group, and times the emitters'
/// area sums while profiling.
struct SceneFacts<'a> {
    blas: &'a BlasManager,
    allocator: &'a MeshAllocator,
    buffers: &'a mut HashMap<BufferId, Buffer>,
    area_seconds: Option<Cell<f64>>,
}
impl instance_publication::MeshFacts for SceneFacts<'_> {
    fn source(&mut self, mesh: AssetId<Mesh>) -> Option<instance_publication::MeshSource> {
        self.blas.get(&mesh)?;
        let vertex = self.allocator.mesh_vertex_slice(&mesh)?;
        let index = self.allocator.mesh_index_slice(&mesh)?;
        let vertex_words = self.blas.vertex_words(&mesh)?;
        for buffer in [vertex.buffer, index.buffer] {
            self.buffers
                .entry(buffer.id())
                .or_insert_with(|| buffer.clone());
        }
        Some(instance_publication::MeshSource {
            vertex_buffer: vertex.buffer.id(),
            vertex_offset: vertex.range.start,
            vertex_words,
            index_buffer: index.buffer.id(),
            index_offset: index.range.start,
            triangle_count: (index.range.len() / 3) as u32,
        })
    }
    fn partial_vertex_alpha(&self, mesh: AssetId<Mesh>) -> bool {
        self.blas.partial_vertex_alpha.contains(&mesh)
    }
    fn extents(&self, mesh: AssetId<Mesh>, transform: Affine3A) -> Option<(Vec3, Vec3)> {
        self.blas
            .bounds
            .get(&mesh)
            .and_then(|bounds| bounds.transformed_extents(transform))
    }
    fn world_areas(&self, mesh: AssetId<Mesh>, transform: Mat4) -> (f64, f32) {
        let Some(seconds) = &self.area_seconds else {
            return self.blas.mesh_world_areas(&mesh, transform);
        };
        let start = Instant::now();
        let areas = self.blas.mesh_world_areas(&mesh, transform);
        seconds.set(seconds.get() + start.elapsed().as_secs_f64());
        areas
    }
}

/// The directional and local lights of this frame with their power estimates.
fn frame_lights(
    directional: &Query<(Entity, &ExtractedDirectionalLight)>,
    local: &Query<(Entity, &ExtractedPointLight)>,
) -> instance_publication::Lights {
    instance_publication::Lights {
        // A nominal 1 m² collection area puts lux in the same power scale
        // as local lumens. This changes variance, never emitted radiance.
        directional: directional
            .iter()
            .map(|(entity, light)| {
                let flux = luminance(light.color.to_vec3()) * f64::from(light.illuminance.max(0.0));
                (entity, GpuDirectionalLight::new(light), flux)
            })
            .collect(),
        // Point and spot lights are sphere lights of the light's radius, in the
        // raster path's candela; a light that cannot light anything (no power)
        // is left out so it costs no candidates.
        local: local
            .iter()
            .filter(|(_, light)| light.intensity > 0.0 && light.color != LinearRgba::BLACK)
            .map(|(entity, light)| {
                let flux = local_flux(
                    light.color.to_vec3(),
                    light.intensity,
                    light.spot_light_angles,
                );
                let spot = light.spot_light_angles.is_some();
                (entity, GpuLocalLight::new(light), flux, spot)
            })
            .collect(),
    }
}

/// Keep the meshes that need alpha-tested acceleration structures: those
/// with a user whose material needs any-hit tests and those scene readiness
/// asks for. `resync` replaces the whole set; otherwise only this frame's
/// changes are applied.
fn update_opacity(
    cache: &mut SceneCache,
    blas: &mut BlasManager,
    readiness: &bevy_render::scene_readiness::SceneGeometryReadiness,
    transitions: &super::scene_users::Transitions,
    resync: bool,
) {
    let _profile = bevy_render::diagnostic::profile_scope("scene.prepare_opacity");
    let requested: HashSet<AssetId<Mesh>> =
        readiness.alpha_requested::<Mesh>().into_iter().collect();
    if resync {
        let mut required: HashSet<_> = cache.users.non_opaque_meshes().collect();
        required.extend(requested.iter().copied());
        blas.set_non_opaque_meshes(required);
    } else {
        let required: Vec<_> = transitions
            .non_opaque_started
            .iter()
            .chain(requested.difference(&cache.alpha_requested))
            .copied()
            .collect();
        let released: Vec<_> = transitions
            .non_opaque_stopped
            .iter()
            .filter(|mesh| !requested.contains(*mesh))
            .chain(
                cache
                    .alpha_requested
                    .difference(&requested)
                    .filter(|mesh| !cache.users.is_non_opaque(mesh)),
            )
            .copied()
            .collect();
        if !required.is_empty() || !released.is_empty() {
            blas.update_non_opaque_meshes(&required, &released);
        }
    }
    cache.alpha_requested = requested;
}

/// Build the material table again and start publishing every slot from it,
/// on a TLAS with room for `count` instances.
fn publish_in_full(
    cache: &mut SceneCache,
    sources: &material_table::MaterialSources<'_>,
    bindings: &mut RaytracingSceneBindings,
    device: &RenderDevice,
    count: usize,
) {
    let reset_profile = bevy_render::diagnostic::profile_scope("scene.prepare_reset");
    let (admitted, residency) = cache.dependencies.admit_materials(
        &cache.publication.table.ids,
        [
            MAX_TEXTURE_COUNT.get() as usize,
            MAX_SCAN_ATLASES.get() as usize,
        ],
    );
    bindings.material_residency = residency;
    let reallocate = cache.tlas.retained(count).is_none();
    if reallocate {
        cache.tlas.prepare(device, count);
        cache.revisions[1] += 1;
    }
    bevy_render::diagnostic::profile_value(
        "scene.tlas_allocation_reused",
        f64::from(!reallocate),
        "count",
    );
    drop(reset_profile);
    let materials_profile = bevy_render::diagnostic::profile_scope("scene.prepare_materials");
    let (table, materials) = material_table::build(&admitted, sources, &mut cache.storage);
    cache.materials = Some(materials);
    cache.revisions[0] += 1;
    cache.publication.reset(table, &mut bindings.glass_entities);
    drop(materials_profile);
}

/// Publish the slots that changed, or every slot when the material table,
/// the TLAS allocation or a scene-wide input changed, and keep everything
/// else from the previous frame.
///
/// Timers: `scene.prepare` holds the whole system after the fog update. Its
/// stages are `scene.prepare_inputs` (reading changed roots), `_opacity`,
/// `_dependencies`, `_history`, `_reset` and `_materials` (full publication
/// only), `_instances` (publishing slots, with `_tlas_entries`), `_lights`,
/// `scene.upload`, `scene.tlas_encode` (encoding and submitting the TLAS
/// build) and `_bind_group` (the sky row, and the bind group when it changed).
pub(crate) fn prepare_raytracing_scene_bindings(
    (instances_query, mut input_changes): (
        SceneRows<'_, '_>,
        super::instance_changes::RayInstanceChanges,
    ),
    directional_lights_query: Query<(Entity, &ExtractedDirectionalLight)>,
    // Point and spot lights: bevy_pbr extracts both into ExtractedPointLight
    // (spot_light_angles tells them apart).
    local_lights_query: Query<(Entity, &ExtractedPointLight)>,
    mesh_allocator: Res<MeshAllocator>,
    mut blas_manager: ResMut<BlasManager>,
    material_assets: Res<StandardMaterialAssets>,
    (collimated, detailed, gaussian, lommel, subsurface): (
        Res<CollimatedMaterials>,
        Res<DetailedRayMaterials>,
        Res<GaussianRayMaterials>,
        Res<crate::lommel::LommelRayMaterials>,
        Res<crate::subsurface::SubsurfaceRayMaterials>,
    ),
    (texture_assets, fog_volumes, mut fog): (
        Res<RenderAssets<GpuImage>>,
        Query<(
            Entity,
            &bevy_light::FogVolume,
            &bevy_transform::components::GlobalTransform,
        )>,
        Local<super::fog::FogScene>,
    ),
    fallback_texture: Res<FallbackImage>,
    coating: Res<super::coating::CoatingTable>,
    sky_light: Res<SolarikSkyLight>,
    (alpha_testing, ray_settings, planet, atmosphere, rings, readiness, canopy): (
        Res<SolarikAlphaTesting>,
        Res<SolarikRaySettings>,
        Option<Res<crate::atmosphere::PlanetaryAtmosphere>>,
        Option<Res<crate::atmosphere::AtmosphereState>>,
        Res<crate::rings::RingShadow>,
        Res<bevy_render::scene_readiness::SceneGeometryReadiness>,
        Res<crate::filtered_canopy::CanopyGpu>,
    ),
    (render_device, diagnostics, mut scene_cache, frame, _capture_indices): (
        Res<RenderDevice>,
        Option<Res<bevy_render::diagnostic::DiagnosticsRecorder>>,
        Local<SceneCache>,
        Option<Res<bevy_diagnostic::FrameCount>>,
        Option<Res<super::CaptureSceneIndices>>,
    ),
    pipeline_cache: Res<PipelineCache>,
    render_queue: Res<RenderQueue>,
    mut raytracing_scene_bindings: ResMut<RaytracingSceneBindings>,
) {
    let frame_id = frame.as_deref().map(|f| f.0);
    raytracing_scene_bindings.has_fog = !fog_volumes.is_empty();
    fog.update(&fog_volumes, &texture_assets);
    let fog_changed = raytracing_scene_bindings.fog_revision != fog.revision;
    raytracing_scene_bindings.fog_revision = fog.revision;
    if fog.over_capacity {
        raytracing_scene_bindings.bind_group = None;
        scene_cache.skip_frame();
        return;
    }
    raytracing_scene_bindings.has_canopy = canopy.active;
    let _source = frame_id.and_then(bevy_render::diagnostic::profile_source_frame);
    #[cfg(feature = "graphics_debug")]
    let dense_reference = {
        let slots = scene_cache.slots.capacity();
        let tlas = scene_cache.tlas.get().map_or(0, |t| t.get().len());
        scene_cache
            .memory_profile
            .sample(&render_device, frame_id, slots, tlas);
        super::memory_profile::dense_reference()
    };
    #[cfg(not(feature = "graphics_debug"))]
    let dense_reference = false;
    let count = instances_query.len();
    let mut log = bevy_render::diagnostic::profile_enabled().then(|| FrameLog {
        start: Instant::now(),
        frame: frame_id,
        published: 0,
        full_cause: None,
        tlas_encode_ms: 0.0,
        instances: count,
        materials: [0; 3],
        rebound_images: 0,
    });
    let _cpu_profile = bevy_render::diagnostic::profile_scope("scene.prepare");
    bevy_render::diagnostic::profile_value("scene.ray_instances", count as f64, "count");

    let limit = render_device.limits().max_tlas_instance_count;
    if count > limit as usize {
        if raytracing_scene_bindings.instance_capacity_exceeded != Some((count, limit)) {
            tracing::warn!(
                "The scene has {count} ray instances. This device supports {limit}. Reduce ray instances or raise max_tlas_instance_count on a capable adapter."
            );
        }
        raytracing_scene_bindings.instance_capacity_exceeded = Some((count, limit));
        raytracing_scene_bindings.bind_group = None;
        raytracing_scene_bindings.environment = None;
        raytracing_scene_bindings.glass_entities.clear();
        raytracing_scene_bindings.has_foliage = false;
        raytracing_scene_bindings.has_mirror_material = false;
        #[cfg(feature = "graphics_debug")]
        {
            raytracing_scene_bindings.debug = Default::default();
        }
        scene_cache.skip_frame();
        return;
    }
    raytracing_scene_bindings.instance_capacity_exceeded = None;

    let changed_roots = input_changes.collect();
    let instance_inputs_unchanged = changed_roots.is_empty();
    let weather = planet
        .as_deref()
        .filter(|p| p.cloud_coverage > 0.0)
        .and_then(|p| p.weather.as_ref());
    let inputs = SceneInputs {
        directional: directional_lights_query
            .iter()
            .map(|(entity, light)| (entity, GpuDirectionalLight::new(light)))
            .collect(),
        local: local_lights_query
            .iter()
            .map(|(entity, light)| (entity, GpuLocalLight::new(light)))
            .collect(),
        sky: sky_light.image.as_ref().map(Handle::id),
        sky_intensity: sky_light.intensity,
        ray_max: ray_settings.max_distance(),
        ray_min: ray_settings.relative_min_distance(),
        alpha_testing: alpha_testing.0,
        medium: GpuLightMedium::new(
            planet.as_deref(),
            atmosphere.as_deref(),
            weather
                .and_then(|image| texture_assets.get(image.id()))
                .is_some(),
        )
        .history_key(),
        weather: weather.map(Handle::id),
        rings: rings.0.clone(),
    };
    let full_inputs = !scene_cache.input_roots.initialized;
    let any_hit = |material: AssetId<StandardMaterial>| {
        alpha_testing.0 && material_assets.get(&material).is_some_and(needs_any_hit)
    };
    let pass = read_inputs(
        &mut scene_cache,
        &instances_query,
        &render_queue,
        (!full_inputs).then_some(&changed_roots),
        &any_hit,
    );
    if material_assets.is_changed() || alpha_testing.is_changed() {
        scene_cache.users.refresh_any_hit(&any_hit);
    }
    let transitions = scene_cache.users.take_transitions();
    // Meshes with an alpha-masked or blended material on any instance need a
    // BLAS the shader can alpha-test; the manager rebuilds the ones built the
    // other way (they are missing from the TLAS for the frame it takes).
    update_opacity(
        &mut scene_cache,
        &mut blas_manager,
        &readiness,
        &transitions,
        full_inputs || alpha_testing.is_changed(),
    );
    let changed_meshes = blas_manager.take_changed();
    let extensions_changed = detailed.is_changed()
        || gaussian.is_changed()
        || lommel.is_changed()
        || subsurface.is_changed();
    let dependency_profile = bevy_render::diagnostic::profile_scope("scene.prepare_dependencies");
    let changes = scene_cache.dependencies.observe(
        &super::dependencies::Usage {
            transitions: &transitions,
            changed_meshes: &changed_meshes,
            assets_changed: material_assets.is_changed(),
            images_changed: texture_assets.is_changed(),
            extensions_changed,
        },
        &blas_manager,
        &material_assets,
        &*texture_assets,
        (&detailed, &gaussian, &lommel, &subsurface),
        [inputs.sky, inputs.weather],
    );
    drop(dependency_profile);
    // A mesh whose slab grew keeps its BLAS; its users read the new buffer.
    let displaced: Vec<AssetId<Mesh>> = mesh_allocator
        .meshes_displaced_by_slab_growth()
        .filter(|mesh| !changed_meshes.contains(mesh))
        .collect();
    let input_change = input_change_of(&inputs, &scene_cache);
    profile_reasons(&[
        (
            "scene.changed_blas",
            usize::from(!changed_meshes.is_empty()),
        ),
        (
            "scene.changed_allocator",
            usize::from(mesh_allocator.is_changed()),
        ),
        (
            "scene.changed_material_assets",
            usize::from(material_assets.is_changed()),
        ),
        (
            "scene.changed_textures",
            usize::from(texture_assets.is_changed()),
        ),
        ("scene.changed_registries", usize::from(extensions_changed)),
        (
            "scene.changed_material_table",
            usize::from(changes.material_table_changed),
        ),
        ("scene.changed_global", usize::from(changes.global)),
        ("scene.changed_meshes", changes.meshes.len()),
        ("scene.changed_materials", changes.materials.len()),
        (
            "scene.resource_meshes",
            changed_meshes.len() + displaced.len(),
        ),
        ("scene.full_inputs", usize::from(full_inputs)),
        (
            "scene.inputs_global",
            usize::from(input_change == InputChange::Global),
        ),
    ]);
    // Asset arrivals and BLAS compaction are publication events, not global
    // lighting changes. Used geometry/material dependencies invalidate their
    // old/new support; emitter, environment and unknown extensions remain global.
    // Known material registries are diffed by used material in Dependencies.
    // Preparing or evicting an unused terrain tile must not erase canopy GI.
    // A light-only change keeps the geometry radius and is published as its
    // own flag, so passes that test each pixel's lighting keep their history.
    let other_global_change = fog_changed
        || changes.global
        || canopy.history_global_changed
        || input_change == InputChange::Global
        || collimated.is_changed()
        || fallback_texture.is_changed();
    let lights_changed = input_change == InputChange::Lights;
    let global_history_change = other_global_change || lights_changed;
    bevy_render::diagnostic::profile_value(
        "scene.history_registry_changed",
        f64::from(detailed.is_changed() || gaussian.is_changed() || lommel.is_changed()),
        "count",
    );
    bevy_render::diagnostic::profile_value(
        "scene.history_global_sources_changed",
        f64::from(global_history_change),
        "count",
    );
    scene_cache.history_stable_radius = if other_global_change {
        0.0
    } else {
        f32::INFINITY
    };
    scene_cache.lights_changed = lights_changed;
    scene_cache.motion_only = !global_history_change && canopy.changed_bounds.is_empty();
    scene_cache.regions.clear(global_history_change);
    for &[min, max] in &canopy.changed_bounds {
        let bounds = super::history::Bounds::from_extents(min, max);
        scene_cache.regions.record(bounds, Affine3A::IDENTITY);
        scene_cache.history_stable_radius = 0.0;
    }
    record_history(
        &mut scene_cache,
        &pass,
        &changes,
        &blas_manager,
        &material_assets,
    );
    let geometry_radius = scene_cache.history_stable_radius;
    let history_event = scene_cache.lights_changed || geometry_radius.is_finite();
    if history_event {
        raytracing_scene_bindings.history_stable_radius = geometry_radius;
        raytracing_scene_bindings.history_lights_changed = scene_cache.lights_changed;
        raytracing_scene_bindings.history_only_color_images = changes.only_color_images
            && instance_inputs_unchanged
            && !full_inputs
            && changed_meshes.is_empty()
            && scene_cache.inputs.as_ref() == Some(&inputs)
            && !fog_changed
            && !collimated.is_changed()
            && !fallback_texture.is_changed()
            && !canopy.active
            && !canopy.history_global_changed
            && canopy.changed_bounds.is_empty()
            && raytracing_scene_bindings
                .material_residency
                .capacity
                .is_none();
        raytracing_scene_bindings.history_gained_emissive_detail = changes.gained_emissive_detail;
        raytracing_scene_bindings.history_regional = !scene_cache.regions.global;
        raytracing_scene_bindings.history_motion_only =
            scene_cache.motion_only && !scene_cache.regions.global;
        let packed = scene_cache.regions.packed();
        raytracing_scene_bindings.history_regions.set(packed);
        raytracing_scene_bindings
            .history_regions
            .write_buffer_changed(&render_device, &render_queue);
        raytracing_scene_bindings.history_generation = raytracing_scene_bindings
            .history_generation
            .wrapping_add(1)
            .max(1);
    }
    bevy_render::diagnostic::profile_value(
        "scene.history_changed",
        f64::from(history_event),
        "count",
    );
    bevy_render::diagnostic::profile_value(
        "scene.history_full_reset",
        f64::from(geometry_radius == 0.0),
        "count",
    );
    bevy_render::diagnostic::profile_value(
        "scene.history_lights_changed",
        f64::from(history_event && scene_cache.lights_changed),
        "count",
    );
    let tlas_fits = scene_cache
        .tlas
        .get()
        .is_some_and(|tlas| tlas.get().len() >= count);
    let alpha_testing_changed = scene_cache
        .inputs
        .as_ref()
        .is_some_and(|old| old.alpha_testing != inputs.alpha_testing);
    let full_cause = [
        (!scene_cache.current, "unpublished"),
        (dense_reference, "dense_reference"),
        (changes.material_table_changed, "material_table"),
        (collimated.is_changed(), "collimated"),
        (fallback_texture.is_changed(), "fallback_image"),
        (alpha_testing_changed, "alpha_testing"),
        (!tlas_fits, "tlas_capacity"),
    ]
    .into_iter()
    .find_map(|(cause, name)| cause.then_some(name));
    let full = full_cause.is_some();
    if let Some(log) = &mut log {
        log.full_cause = full_cause;
        log.materials = [
            transitions.started_materials.len(),
            transitions.stopped_materials.len(),
            changes.materials.len(),
        ];
        log.rebound_images = changes.rebound_images.len();
    }
    let light_inputs_changed = scene_cache
        .inputs
        .as_ref()
        .is_none_or(|old| old.directional != inputs.directional || old.local != inputs.local);
    scene_cache.inputs = Some(inputs);
    scene_cache.current = true;
    bevy_render::diagnostic::profile_value("scene.full_publication", f64::from(full), "count");

    let instances_profile = bevy_render::diagnostic::profile_scope("scene.prepare_instances");
    for (slot, _) in &pass.removed {
        scene_cache
            .publication
            .remove(*slot, &mut raytracing_scene_bindings.glass_entities);
    }
    if full {
        let sources = material_table::MaterialSources {
            assets: &material_assets,
            images: &texture_assets,
            detailed: &detailed,
            gaussian: &gaussian,
            lommel: &lommel,
            subsurface: &subsurface,
            collimated: &collimated,
            alpha_testing: alpha_testing.0,
            fallback: &fallback_texture,
        };
        publish_in_full(
            &mut scene_cache,
            &sources,
            &mut raytracing_scene_bindings,
            &render_device,
            count,
        );
    } else if !changes.rebound_images.is_empty()
        && scene_cache
            .materials
            .as_mut()
            .is_some_and(|materials| materials.rebind(&texture_assets, &changes.rebound_images))
    {
        // Streamed images replaced under kept rows: new views, same indices.
        scene_cache.revisions[0] += 1;
    }
    bevy_render::diagnostic::profile_value(
        "scene.rebound_images",
        changes.rebound_images.len() as f64,
        "count",
    );
    let SceneCache {
        storage,
        tlas,
        slots,
        instance_inputs,
        users,
        publication,
        slab_buffers,
        current,
        dirty_causes,
        ..
    } = &mut *scene_cache;
    let slot_capacity = slots.capacity();
    storage
        .transforms
        .get_mut()
        .resize(slot_capacity, Mat4::IDENTITY);
    storage
        .previous_frame_transforms
        .get_mut()
        .resize(slot_capacity, Mat4::IDENTITY);
    storage
        .geometry_ids
        .get_mut()
        .resize(slot_capacity, GpuInstanceGeometryIds::default());
    storage.material_ids.get_mut().resize(slot_capacity, 0);
    let changed_inputs: Vec<u32> = pass.changed.iter().map(|(slot, _)| *slot).collect();
    let changed_set = super::tlas::DirtySlots::new(slot_capacity, &changed_inputs);
    let publish: Vec<u32> = if full {
        (0..instance_inputs.len() as u32)
            .filter(|&slot| instance_inputs[slot as usize].is_some())
            .collect()
    } else {
        publication.dirty_slots(
            changed_inputs.iter().copied(),
            changed_meshes.iter().chain(&displaced),
            users,
        )
    };
    let materials_before = storage.materials.get().len();
    let mut facts = SceneFacts {
        blas: &blas_manager,
        allocator: &mesh_allocator,
        buffers: slab_buffers,
        area_seconds: bevy_render::diagnostic::profile_enabled().then(|| Cell::new(0.0)),
    };
    let mut frame = instance_publication::Frame {
        facts: &mut facts,
        storage,
        glass_entities: &mut raytracing_scene_bindings.glass_entities,
        alpha_testing: alpha_testing.0,
        transform_rows: Vec::new(),
        geometry_rows: Vec::new(),
        material_rows: Vec::new(),
    };
    let mut published = 0usize;
    for &slot in &publish {
        let Some(input) = instance_inputs[slot as usize].as_ref() else {
            continue;
        };
        let input_changed = dense_reference || changed_set.contains(slot);
        publication.publish(slot, input, &mut frame, input_changed);
        published += 1;
    }
    let instance_publication::Frame {
        transform_rows,
        mut geometry_rows,
        material_rows,
        ..
    } = frame;
    let materials_changed = full || storage.materials.get().len() != materials_before;
    if let Some(seconds) = &facts.area_seconds {
        bevy_render::diagnostic::profile_value(
            "scene.mesh_world_areas",
            seconds.get() * 1000.0,
            "ms",
        );
    }
    dirty_causes[DirtyCause::Forced as usize] = published.saturating_sub(changed_inputs.len());
    if let Some(log) = &mut log {
        log.published = published;
    }

    // Readiness failures can swap active positions during the loop above.
    // Publish TLAS entries only after that final compact order is known.
    let entries_profile = bevy_render::diagnostic::profile_scope("scene.prepare_tlas_entries");
    let tlas_changes = publication.take_tlas_changes(storage.transforms.get());
    let tlas = tlas
        .retained(count)
        .expect("TLAS capacity checked before publication");
    for (address, descriptor) in &tlas_changes {
        let instance = descriptor.and_then(|d| {
            let blas = blas_manager.get(&d.mesh);
            if blas.is_none() {
                // Every BLAS change reaches the change list before this
                // system; republish every slot next frame if one did not.
                *current = false;
            }
            Some(TlasInstance::new(blas?, d.transform, d.slot, d.mask))
        });
        super::tlas::publish_slot(tlas, *address, instance);
    }
    let active = publication.active();
    let mut active_rows = Vec::new();
    for &(address, _) in &tlas_changes {
        let position = address as usize;
        if position < active.len() && storage.active_indices.set_index(position, active[position]) {
            active_rows.push(address);
        }
    }
    storage.active_indices.get_mut().truncate(active.len());
    let active_count = active.len();
    drop(entries_profile);
    drop(instances_profile);

    let lights_profile = bevy_render::diagnostic::profile_scope("scene.prepare_lights");
    let publish_lights = full
        || light_inputs_changed
        || raytracing_scene_bindings.settle_light_history
        || publication.emitters_changed();
    if publish_lights {
        let lights = frame_lights(&directional_lights_query, &local_lights_query);
        let bindings = &mut *raytracing_scene_bindings;
        bindings.settle_light_history = publication.publish_lights(
            &lights,
            storage,
            &mut bindings.previous_frame_light_entities,
            &mut geometry_rows,
        );
    }
    drop(lights_profile);

    let upload_profile = bevy_render::diagnostic::profile_scope("scene.upload");
    #[cfg(feature = "graphics_debug")]
    {
        if storage.active_indices.buffer().is_none() {
            storage.active_indices.set_label(Some("ray_active_indices"));
            storage.active_indices.add_usages(BufferUsages::COPY_SRC);
        }
        if storage.materials.buffer().is_none() {
            storage.materials.set_label(Some("scene_materials"));
            storage.materials.add_usages(BufferUsages::COPY_SRC);
        }
        if storage.transforms.buffer().is_none() {
            storage.transforms.set_label(Some("scene_transforms"));
            storage.transforms.add_usages(BufferUsages::COPY_SRC);
        }
        if storage.previous_frame_transforms.buffer().is_none() {
            storage
                .previous_frame_transforms
                .set_label(Some("scene_previous_transforms"));
            storage
                .previous_frame_transforms
                .add_usages(BufferUsages::COPY_SRC);
        }
        if storage.geometry_ids.buffer().is_none() {
            storage.geometry_ids.set_label(Some("scene_geometry_ids"));
            storage.geometry_ids.add_usages(BufferUsages::COPY_SRC);
        }
        if storage.material_ids.buffer().is_none() {
            storage.material_ids.set_label(Some("scene_material_ids"));
            storage.material_ids.add_usages(BufferUsages::COPY_SRC);
        }
    }
    let mut batch = StorageBufferUploadBatch::default();
    let mut uploads = vec![
        storage.active_indices.stage_buffer_indices(
            &render_device,
            &render_queue,
            &active_rows,
            &mut batch,
        ),
        storage.transforms.stage_buffer_indices(
            &render_device,
            &render_queue,
            &transform_rows,
            &mut batch,
        ),
        storage.previous_frame_transforms.stage_buffer_indices(
            &render_device,
            &render_queue,
            &transform_rows,
            &mut batch,
        ),
        storage.geometry_ids.stage_buffer_indices(
            &render_device,
            &render_queue,
            &geometry_rows,
            &mut batch,
        ),
        storage.material_ids.stage_buffer_indices(
            &render_device,
            &render_queue,
            &material_rows,
            &mut batch,
        ),
    ];
    if materials_changed {
        uploads.push(
            storage
                .materials
                .write_buffer_changed(&render_device, &render_queue),
        );
        uploads.push(
            storage
                .detail_parameters
                .write_buffer_changed(&render_device, &render_queue),
        );
    }
    if publish_lights {
        uploads.extend([
            storage
                .light_sources
                .write_buffer_changed(&render_device, &render_queue),
            storage
                .directional_lights
                .write_buffer_changed(&render_device, &render_queue),
            storage
                .local_lights
                .write_buffer_changed(&render_device, &render_queue),
            storage
                .previous_frame_light_id_translations
                .write_buffer_changed(&render_device, &render_queue),
        ]);
    }
    let (staging_bytes, staging_buffers) = batch.finish(&render_device, &render_queue);
    for (name, count) in [
        ("scene.transform_dirty_rows", transform_rows.len()),
        ("scene.geometry_dirty_rows", geometry_rows.len()),
        ("scene.material_dirty_rows", material_rows.len()),
    ] {
        bevy_render::diagnostic::profile_value(name, count as f64, "count");
    }
    bevy_render::diagnostic::profile_value("scene.staging_bytes", staging_bytes as f64, "bytes");
    bevy_render::diagnostic::profile_value(
        "scene.staging_buffers",
        staging_buffers as f64,
        "count",
    );
    bevy_render::diagnostic::profile_value(
        "scene.upload_bytes",
        uploads.iter().map(|u| u.bytes as f64).sum(),
        "bytes",
    );
    bevy_render::diagnostic::profile_value(
        "scene.upload_ranges",
        uploads.iter().map(|u| f64::from(u.ranges)).sum(),
        "count",
    );
    bevy_render::diagnostic::profile_value(
        "scene.buffer_allocations",
        uploads.iter().filter(|u| u.allocated).count() as f64,
        "count",
    );
    drop(upload_profile);
    let tlas_built = !tlas_changes.is_empty() && active_count != 0;
    #[cfg(feature = "graphics_debug")]
    if published != 0 || tlas_built || publish_lights {
        raytracing_scene_bindings.debug = super::graphics_debug::SceneSnapshot {
            buffers: [
                ("ray_transforms", storage.transforms.buffer()),
                (
                    "ray_previous_transforms",
                    storage.previous_frame_transforms.buffer(),
                ),
                ("ray_geometry_ids", storage.geometry_ids.buffer()),
                ("ray_material_ids", storage.material_ids.buffer()),
                ("ray_active_indices", storage.active_indices.buffer()),
                ("ray_materials", storage.materials.buffer()),
            ]
            .into_iter()
            .filter_map(|(role, buffer)| buffer.map(|b| (role, b.clone())))
            .collect(),
            instances: count,
            blas_generation: blas_manager.generation,
            material_change_tick: material_assets.last_changed().get(),
            tlas_capacity: tlas.get().len(),
            tlas_active: tlas.get().iter().filter(|i| i.is_some()).count(),
            active_indices: _capture_indices
                .as_ref()
                .map_or_else(Vec::new, |_| storage.active_indices.get().clone()),
        };
    }

    if tlas_built {
        let encode = Instant::now();
        let encode_profile = bevy_render::diagnostic::profile_scope("scene.tlas_encode");
        let mut command_encoder = render_device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("build_tlas_command_encoder"),
        });
        use bevy_render::diagnostic::RecordDiagnostics;
        let diagnostics = diagnostics.as_deref();
        let span = diagnostics.time_span(&mut command_encoder, "scene/tlas_build");
        command_encoder.build_acceleration_structures(&[], [&*tlas]);
        span.end(&mut command_encoder);
        render_queue.submit([command_encoder.finish()]);
        drop(encode_profile);
        if let Some(log) = &mut log {
            log.tlas_encode_ms = encode.elapsed().as_secs_f64() * 1000.0;
        }
    }
    let pending = slots.counts().0.saturating_sub(active_count);
    let transport = publication.transport_flags();
    raytracing_scene_bindings.has_foliage = publication.has_foliage();
    raytracing_scene_bindings.has_mirror_material = publication.has_mirror();
    let (medium_index, medium_min, medium_max) = publication.medium();
    let solid_bodies = medium_index.bodies;
    let indexed_bodies = medium_index.indexed_count();
    let added = dirty_causes[DirtyCause::Added as usize];
    bevy_render::diagnostic::profile_value("scene.pending_slots", pending as f64, "count");
    profile_slots(&scene_cache, added, pass.removed.len(), published);

    let _bind_group_profile = bevy_render::diagnostic::profile_scope("scene.prepare_bind_group");
    if active_count == 0 {
        raytracing_scene_bindings.bind_group = None;
        raytracing_scene_bindings.environment = None;
        scene_cache.binding_key = None;
        bevy_render::diagnostic::profile_value("scene.reused", 0.0, "count");
        return;
    }
    let sky_image = sky_light
        .image
        .as_ref()
        .and_then(|image| texture_assets.get(image.id()));
    let sky_intensity = sky_shader_intensity(sky_light.intensity, sky_image.is_some());
    raytracing_scene_bindings.environment = sky_image
        .filter(|_| sky_intensity > 0.0)
        .map(|image| (image.clone(), sky_intensity));
    let (sky_view, sky_sampler) = sky_image
        .map(|image| (&image.texture_view, &image.sampler))
        .unwrap_or((
            &fallback_texture.cube.texture_view,
            &fallback_texture.cube.sampler,
        ));
    // The weather of the planet's cloud layer, for cloud shadows.
    let weather_image = weather.and_then(|image| texture_assets.get(image.id()));
    let (weather_view, weather_sampler) = weather_image
        .map(|image| (&image.texture_view, &image.sampler))
        .unwrap_or((
            &fallback_texture.cube.texture_view,
            &fallback_texture.cube.sampler,
        ));
    let Some(materials) = scene_cache.materials.as_ref() else {
        raytracing_scene_bindings.bind_group = None;
        return;
    };
    let untextured = materials.untextured;
    let sampler_count = materials.samplers.len() as u32;
    let scan_sampler_count = materials.scan_samplers.len() as u32;
    let storage = &mut scene_cache.storage;
    let directional_count = storage.directional_lights.get().len() as u32;
    raytracing_scene_bindings.has_sun_caustics =
        transport & MATERIAL_FLAG_SOLID_DIELECTRIC != 0 && directional_count != 0;
    raytracing_scene_bindings.has_subsurface = transport & MATERIAL_FLAG_SUBSURFACE != 0;
    raytracing_scene_bindings.untextured_materials = untextured;
    raytracing_scene_bindings.opaque_transport = transport & COMPOSITED_MATERIALS == 0;
    raytracing_scene_bindings.full_coverage_triangles = transport
        & (MATERIAL_FLAG_ALPHA_MASK | MATERIAL_FLAG_ALPHA_BLEND | MATERIAL_FLAG_DIFFUSE_BLEND)
        == 0;
    // CPU and GPU matrix products can round to opposite sides of a boundary.
    let pad = (medium_min.abs().max(medium_max.abs()).max(Vec3::ONE)) * (4.0 * f32::EPSILON);
    // A storage buffer: wgpu refuses a uniform buffer in a bind group that
    // also holds binding arrays (the textures and mesh slabs above).
    storage.sky.set(GpuSkyLight {
        intensity: sky_intensity,
        ray_max_distance: ray_settings.max_distance(),
        relative_ray_min: ray_settings.relative_min_distance(),
        material_transport_flags: transport,
        solid_min: (medium_min - pad).extend(indexed_bodies as f32),
        solid_bodies,
        local_light_count: storage.local_lights.get().len() as u32,
        directional_light_count: directional_count,
        solid_max: (medium_max + pad).extend(0.0),
        scan_sampler_base: sampler_count,
        fog_sampler_base: sampler_count + scan_sampler_count,
        fog_count: fog.rows.len() as u32,
        listed_light_count: storage
            .light_sources
            .get()
            .iter()
            .filter(|source| source.selection_probability > 0.0)
            .count() as u32,
        fog: fog.rows.clone(),
        medium: GpuLightMedium::new(
            planet.as_deref(),
            atmosphere.as_deref(),
            weather_image.is_some(),
        ),
    });
    storage
        .sky
        .write_buffer_changed(&render_device, &render_queue);
    if *storage.rings.get() != rings.0 {
        storage.rings.set(rings.0.clone());
    }
    storage
        .rings
        .write_buffer_changed(&render_device, &render_queue);
    let environment = scene_binding::Environment {
        coating: &coating,
        sky: (sky_view, sky_sampler),
        weather: (weather_view, weather_sampler),
        fog: fog
            .textures(&texture_assets, &fallback_texture.d3)
            .collect(),
        canopy: &canopy,
        history_regions: &raytracing_scene_bindings.history_regions,
    };
    let key = scene_binding::key(&scene_cache, &environment);
    let rebind = raytracing_scene_bindings.bind_group.is_none()
        || scene_cache.binding_key.as_ref() != Some(&key);
    if rebind {
        scene_binding::release_unbound(&mut scene_cache);
        let layout =
            pipeline_cache.get_bind_group_layout(&raytracing_scene_bindings.bind_group_layout);
        let bind_group =
            scene_binding::bind_group(&scene_cache, &environment, &render_device, &layout);
        scene_cache.binding_key = bind_group.is_some().then_some(key);
        raytracing_scene_bindings.bind_group = bind_group;
    }
    let reused = !full
        && published == 0
        && !tlas_built
        && !publish_lights
        && !rebind
        && pass.removed.is_empty();
    bevy_render::diagnostic::profile_value("scene.reused", f64::from(reused), "count");
}

impl RaytracingSceneBindings {
    pub fn new() -> Self {
        Self {
            bind_group: None,
            instance_capacity_exceeded: None,
            material_residency: Default::default(),
            bind_group_layout: BindGroupLayoutDescriptor::new(
                "raytracing_scene_bind_group_layout",
                &BindGroupLayoutEntries::sequential(
                    ShaderStages::COMPUTE,
                    (
                        storage_buffer_read_only_sized(false, None).count(MAX_MESH_SLAB_COUNT),
                        storage_buffer_read_only_sized(false, None).count(MAX_MESH_SLAB_COUNT),
                        texture_2d(TextureSampleType::Float { filterable: true })
                            .count(MAX_TEXTURE_COUNT),
                        sampler(SamplerBindingType::Filtering)
                            .count(NonZeroU32::new(SCENE_SAMPLER_ELEMENTS).unwrap()),
                        storage_buffer_read_only_sized(false, None),
                        acceleration_structure(),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        texture_3d(TextureSampleType::Float { filterable: true }),
                        sampler(SamplerBindingType::Filtering),
                        texture_cube(TextureSampleType::Float { filterable: true }),
                        sampler(SamplerBindingType::Filtering),
                        storage_buffer_read_only::<GpuSkyLight>(false),
                        texture_cube(TextureSampleType::Float { filterable: true }),
                        sampler(SamplerBindingType::Filtering),
                        texture_2d_array(TextureSampleType::Float { filterable: true })
                            .count(MAX_SCAN_ATLASES),
                        texture_3d(TextureSampleType::Float { filterable: true })
                            .count(super::fog::TEXTURE_SLOTS),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only::<crate::rings::RingData>(false),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                    ),
                ),
            ),
            previous_frame_light_entities: Vec::new(),
            settle_light_history: false,
            environment: None,
            #[cfg(feature = "graphics_debug")]
            debug: super::graphics_debug::SceneSnapshot::default(),
            glass_entities: HashSet::default(),
            full_coverage_triangles: false,
            untextured_materials: false,
            opaque_transport: false,
            has_foliage: false,
            has_mirror_material: false,
            has_sun_caustics: false,
            has_subsurface: false,
            has_canopy: false,
            history_stable_radius: 0.0,
            history_lights_changed: false,
            history_generation: 0,
            fog_revision: 0,
            has_fog: false,
            history_regional: false,
            history_motion_only: false,
            history_only_color_images: false,
            history_gained_emissive_detail: false,
            history_regions: StorageBuffer::default(),
        }
    }
}

impl Default for RaytracingSceneBindings {
    fn default() -> Self {
        Self::new()
    }
}

struct CachedBindingArray<T, I: Eq + Hash> {
    map: HashMap<I, u32>,
    vec: Vec<T>,
}

impl<T, I: Eq + Hash> Default for CachedBindingArray<T, I> {
    fn default() -> Self {
        Self {
            map: HashMap::default(),
            vec: Vec::default(),
        }
    }
}

impl<T, I: Eq + Hash> CachedBindingArray<T, I> {
    fn push_if_absent(&mut self, item: T, item_id: I) -> (u32, bool) {
        let mut is_new = false;
        let i = *self.map.entry(item_id).or_insert_with(|| {
            is_new = true;
            let i = self.vec.len() as u32;
            self.vec.push(item);
            i
        });
        (i, is_new)
    }

    fn is_empty(&self) -> bool {
        self.vec.is_empty()
    }
}

type StorageBufferList<T> = StorageBuffer<Vec<T>>;

#[derive(ShaderType, Clone, Default, PartialEq)]
struct GpuInstanceGeometryIds {
    vertex_buffer_id: u32,
    vertex_buffer_offset: u32,
    vertex_stride_words: u32,
    index_buffer_id: u32,
    index_buffer_offset: u32,
    triangle_count: u32,
    light_probability: f32,
    emitter_area: f32,
    max_triangle_area: f32,
}

#[derive(ShaderType, Clone, Copy, Debug, PartialEq)]
struct GpuMaterial {
    normal_map_texture_id: u32,
    base_color_texture_id: u32,
    emissive_texture_id: u32,
    metallic_roughness_texture_id: u32,

    base_color: Vec3,
    perceptual_roughness: f32,
    emissive: Vec3,
    metallic: f32,
    // Upstream's vec3 padding, spent on the alpha handling the rays need.
    alpha_cutoff: f32,
    flags: u32,
    base_color_alpha: f32,
    reflectance: f32,
    emission_cone: Vec4,
    gaussian: Vec4,
    medium: Vec4,
    // Henyey–Greenstein g of a subsurface medium.
    anisotropy: f32,
}

/// `Material.flags` bits, mirrored in `raytracing_scene_bindings.wesl`.
const MATERIAL_FLAG_OPAQUE: u32 = 1;
const MATERIAL_FLAG_ALPHA_MASK: u32 = 2;
const MATERIAL_FLAG_ALPHA_BLEND: u32 = 4;
const MATERIAL_FLAG_DIFFUSE_BLEND: u32 = 16;
const MATERIAL_FLAG_DOUBLE_SIDED: u32 = 8;
const MATERIAL_FLAG_SOLID_DIELECTRIC: u32 = 64;
/// Diffuse light enters this opaque closed mesh and scatters inside it.
const MATERIAL_FLAG_SUBSURFACE: u32 = 256;
impl GpuMaterial {
    fn mirror_candidate(&self, shadow_only: bool) -> bool {
        !shadow_only && self.metallic >= 254.5 / 255.0
    }
}

const COMPOSITED_MATERIALS: u32 =
    MATERIAL_FLAG_ALPHA_BLEND | MATERIAL_FLAG_DIFFUSE_BLEND | MATERIAL_FLAG_SOLID_DIELECTRIC;

// Scene-wide shadow visibility is independent of each material's alpha behavior.
const SCENE_HAS_SHADOW_ONLY: u32 = 128;

/// The TLAS mask of an instance before its body index or shadow-only state
/// replaces it (`medium_index::mask`).
///
/// A pane or a surface with diffuse coverage carries the shadow-only bit
/// beside the bit of ordinary geometry. Every ray that reached it still does,
/// since none asks for the shadow-only bit alone, and a ray that asks for that
/// bit alone visits these instances and skips the rest of the scene. The
/// camera's glass pass uses such a ray to tell whether a pixel has anything
/// to composite (`may_hit_primary_glass` in `solid_boundary.wesl`).
fn instance_mask(flags: u32) -> u8 {
    if flags & MATERIAL_FLAG_SOLID_DIELECTRIC != 0 {
        2
    } else if flags & (MATERIAL_FLAG_ALPHA_BLEND | MATERIAL_FLAG_DIFFUSE_BLEND) != 0 {
        0x81
    } else {
        1
    }
}

/// What fills a closed mesh: a clear absorbing medium for glass and water, or
/// a scattering medium for an opaque subsurface material.
#[derive(Debug, Clone, Copy, PartialEq)]
struct InteriorMedium {
    flags: u32,
    medium: Vec4,
    anisotropy: f32,
}
impl InteriorMedium {
    fn new(
        material: &StandardMaterial,
        alpha_flags: u32,
        scattering: Option<&crate::subsurface::SubsurfaceScattering>,
    ) -> Self {
        match scattering.filter(|_| alpha_flags & MATERIAL_FLAG_OPAQUE != 0) {
            Some(scattering) => Self {
                flags: MATERIAL_FLAG_SUBSURFACE,
                medium: scattering.medium(material.ior),
                anisotropy: scattering.anisotropy(),
            },
            None => Self {
                flags: 0,
                medium: optical_medium(material),
                anisotropy: 0.0,
            },
        }
    }
}

// RGB extinction in inverse world metres and absolute IOR. Geometry supplies the distance.
fn optical_medium(material: &StandardMaterial) -> Vec4 {
    let distance = material.attenuation_distance;
    let extinction = if distance.is_finite() && distance > 0.0 {
        LinearRgba::from(material.attenuation_color)
            .to_vec3()
            .clamp(Vec3::splat(f32::MIN_POSITIVE), Vec3::ONE)
            .map(|channel| -channel.ln() / distance)
    } else {
        Vec3::ZERO
    };
    extinction.extend(material.ior)
}

/// How the rays treat a material's alpha: exactly one of `OPAQUE`,
/// `ALPHA_MASK` (test the base colour alpha against `cutoff`) or
/// `ALPHA_BLEND` (thin glass) or a closed dielectric, plus `DOUBLE_SIDED`.
/// `DIFFUSE_BLEND` shades an ordinary surface with fractional coverage.
/// No mode bit means raster fallback: never bind it in the TLAS.
#[derive(Clone, Copy, Debug, PartialEq)]
struct MaterialAlpha {
    flags: u32,
    cutoff: f32,
}

pub(super) fn needs_any_hit(material: &StandardMaterial) -> bool {
    material_alpha(material).flags & MATERIAL_FLAG_OPAQUE == 0
}

fn material_alpha(material: &StandardMaterial) -> MaterialAlpha {
    let solid = material.specular_transmission == 1.0
        && material.thickness.is_finite()
        && material.thickness > 0.0
        && material.ior.is_finite()
        && material.ior > 0.0;
    let (mode, cutoff) = match material.alpha_mode {
        AlphaMode::Opaque if solid => (MATERIAL_FLAG_SOLID_DIELECTRIC, 0.0),
        // Partial coverage punches holes in a boundary. Preserve the existing
        // coverage/tint pane when Blend can vary across this material.
        AlphaMode::Blend
            if solid
                && LinearRgba::from(material.base_color).alpha == 1.0
                && material.base_color_texture.is_none() =>
        {
            (MATERIAL_FLAG_SOLID_DIELECTRIC, 0.0)
        }
        AlphaMode::Opaque => (MATERIAL_FLAG_OPAQUE, 0.0),
        AlphaMode::Mask(cutoff) => (MATERIAL_FLAG_ALPHA_MASK, cutoff),
        AlphaMode::AlphaToCoverage => (MATERIAL_FLAG_ALPHA_MASK, 0.5),
        AlphaMode::Blend if material.specular_transmission == 1.0 => {
            (MATERIAL_FLAG_ALPHA_BLEND, 0.0)
        }
        AlphaMode::Blend if material.specular_transmission == 0.0 => {
            (MATERIAL_FLAG_DIFFUSE_BLEND, 0.0)
        }
        // Unsupported blend semantics stay in Bevy's raster pass, outside TLAS.
        AlphaMode::Blend | AlphaMode::Premultiplied | AlphaMode::Add | AlphaMode::Multiply => {
            (0, 0.0)
        }
    };
    let double_sided = if material.double_sided {
        MATERIAL_FLAG_DOUBLE_SIDED
    } else {
        0
    };
    // The high 16 flag bits hold unorm16
    // diffuse transmission. Only explicitly authored two-sided masks opt in.
    let transmission = if material.double_sided
        && matches!(material.alpha_mode, AlphaMode::Mask(_))
        && material.diffuse_transmission.is_finite()
    {
        (material.diffuse_transmission.clamp(0.0, 1.0) * 65535.0).round() as u32
    } else {
        0
    };
    MaterialAlpha {
        flags: mode | double_sided | (transmission << 16),
        cutoff,
    }
}

#[derive(ShaderType, Default, Debug, PartialEq)]
struct GpuLightSource {
    kind: u32,
    id: u32,
    selection_probability: f32,
    alias_threshold: f32,
    alias_index: u32,
}

impl GpuLightSource {
    fn new_emissive_mesh_light(instance_id: u32, triangle_count: u32) -> GpuLightSource {
        if triangle_count > u16::MAX as u32 {
            panic!("Too many triangles ({triangle_count}) in an emissive mesh, maximum is 65535.");
        }

        Self {
            kind: triangle_count << 1,
            id: instance_id,
            ..Default::default()
        }
    }

    fn new_directional_light(directional_light_id: u32) -> GpuLightSource {
        Self {
            kind: LIGHT_SOURCE_KIND_DIRECTIONAL,
            id: directional_light_id,
            ..Default::default()
        }
    }

    fn new_point_light(local_light_id: u32) -> GpuLightSource {
        Self {
            kind: LIGHT_SOURCE_KIND_POINT,
            id: local_light_id,
            ..Default::default()
        }
    }

    fn new_spot_light(local_light_id: u32) -> GpuLightSource {
        Self {
            kind: LIGHT_SOURCE_KIND_SPOT,
            id: local_light_id,
            ..Default::default()
        }
    }
}

/// `LightSource.kind` values, mirrored in `raytracing_scene_bindings.wesl`.
/// The low bit clear is an emissive mesh (upstream: the triangle count sits
/// above it); the low bit set is any other light, with the kind above it.
const LIGHT_SOURCE_KIND_DIRECTIONAL: u32 = 1;
const LIGHT_SOURCE_KIND_POINT: u32 = 3;
const LIGHT_SOURCE_KIND_SPOT: u32 = 5;

/// The smallest sphere a point or spot light is sampled as (metres). glTF
/// and Bevy's defaults give lights a radius of 0, and the sampler needs an
/// area; at a centimetre the light is a point to anything it can light.
const LOCAL_LIGHT_MIN_RADIUS: f32 = 0.01;

/// A point or spot light as a sphere light. Mirrors `LocalLight` in
/// `raytracing_scene_bindings.wesl`.
#[derive(ShaderType, Default, Debug, Clone, Copy, PartialEq)]
struct GpuLocalLight {
    position: Vec3,
    radius: f32,
    /// Radiance of the sphere's surface: the light's intensity (candela, as
    /// `bevy_pbr` extracts it) over π r², so the sphere's intensity in every
    /// direction is the light's.
    radiance: Vec3,
    /// The sphere's area, 4π r²: the inverse pdf of a uniform area sample.
    inverse_pdf: f32,
    /// Spot cone axis (the transform's forward), unused for point lights.
    direction: Vec3,
    /// The raster path's cut-off; its smooth window is applied so the two
    /// paths agree by construction.
    range: f32,
    /// Filament's cone: cos of the outer and inner angles. -1 for both means
    /// no cone (a point light).
    cos_outer: f32,
    cos_inner: f32,
    _padding: bevy_math::Vec2,
}

impl GpuLocalLight {
    fn new(light: &ExtractedPointLight) -> Self {
        let radius = light.radius.max(LOCAL_LIGHT_MIN_RADIUS);
        let area = 4.0 * PI * radius * radius;
        let radiance = light.color.to_vec3() * (light.intensity / (PI * radius * radius));
        let (cos_inner, cos_outer) = match light.spot_light_angles {
            Some((inner, outer)) => (cos(inner), cos(outer)),
            None => (-1.0, -1.0),
        };
        Self {
            position: light.transform.translation(),
            radius,
            radiance,
            inverse_pdf: area,
            direction: light.transform.forward().into(),
            range: light.range,
            cos_outer,
            cos_inner,
            _padding: bevy_math::Vec2::ZERO,
        }
    }
}

#[derive(ShaderType, Default, Clone, Debug, PartialEq)]
struct GpuDirectionalLight {
    direction_to_light: Vec3,
    cos_theta_max: f32,
    luminance: Vec3,
    inverse_pdf: f32,
}

impl GpuDirectionalLight {
    fn new(directional_light: &ExtractedDirectionalLight) -> Self {
        let cos_theta_max = cos(directional_light.sun_disk_angular_size / 2.0);
        let solid_angle = TAU * (1.0 - cos_theta_max);
        // Once the disk collapses to a direction, sample its full intensity
        // with unit probability. Its cosine still excludes finite-disk hits.
        let inverse_pdf = if solid_angle > 0.0 { solid_angle } else { 1.0 };
        let luminance =
            (directional_light.color.to_vec3() * directional_light.illuminance) / inverse_pdf;

        Self {
            direction_to_light: directional_light.transform.back().into(),
            cos_theta_max,
            luminance,
            inverse_pdf,
        }
    }
}

/// Mirrors `SkyLight` in `raytracing_scene_bindings.wesl`.
#[derive(ShaderType, Default)]
struct GpuSkyLight {
    intensity: f32,
    ray_max_distance: f32,
    relative_ray_min: f32,
    material_transport_flags: u32,
    medium: GpuLightMedium,
    solid_min: Vec4,
    solid_max: Vec4,
    solid_bodies: [super::medium_index::MediumBounds; super::medium_index::CAPACITY],
    local_light_count: u32,
    directional_light_count: u32,
    scan_sampler_base: u32,
    fog_sampler_base: u32,
    fog_count: u32,
    listed_light_count: u32,
    #[shader(size(runtime))]
    fog: Vec<super::fog::GpuFogVolume>,
}

/// Mirrors `LightMedium` in `light_medium.wesl`. Metres.
#[derive(ShaderType, Clone, Copy, Debug, PartialEq, Default)]
struct GpuLightMedium {
    centre: Vec3,
    radius: f32,
    rayleigh: Vec3,
    top: f32,
    ozone: Vec3,
    mie: f32,
    cloud: Vec4,
    physical: [Vec4; 5],
    weather_motion: [Vec4; 2],
}

/// Extinction of Earth's air at the ground, per metre: the atmosphere pass's
/// Rayleigh and ozone coefficients, and its Mie scattering over a
/// single-scattering albedo of 0.9.
const RAYLEIGH_EXTINCTION: Vec3 = Vec3::new(5.802e-6, 13.558e-6, 33.1e-6);
const OZONE_ABSORPTION: Vec3 = Vec3::new(0.65e-6, 1.881e-6, 0.085e-6);
const MIE_EXTINCTION: f32 = 3.996e-6 / 0.9;
/// Share of cloud extinction left after the droplets' forward peak is
/// counted as unscattered: the atmosphere pass's `CLOUD_DRAINE_WEIGHT`.
const CLOUD_SCALED_SHARE: f32 = 0.498_159;

impl GpuLightMedium {
    /// Motion phases evolve under the existing temporal lighting machinery;
    /// changing the flow model or actual optical medium still invalidates it.
    fn history_key(mut self) -> Self {
        self.weather_motion[0] = Vec4::ZERO;
        self
    }
    /// The air directional light crosses: that of the planetary atmosphere,
    /// when the scene has a valid one.
    fn new(
        planet: Option<&crate::atmosphere::PlanetaryAtmosphere>,
        atmosphere: Option<&crate::atmosphere::AtmosphereState>,
        weather_bound: bool,
    ) -> Self {
        let none = Self {
            centre: Vec3::ZERO,
            radius: 0.0,
            rayleigh: Vec3::ZERO,
            top: 0.0,
            ozone: Vec3::ZERO,
            mie: 0.0,
            cloud: Vec4::ZERO,
            physical: [Vec4::ZERO; 5],
            weather_motion: [Vec4::ZERO; 2],
        };
        let (Some(planet), Some(atmosphere)) = (planet, atmosphere) else {
            return none;
        };
        if planet.validate().is_err() || atmosphere.validate().is_err() {
            return none;
        }
        Self {
            physical: atmosphere.physical.map_or(
                [Vec4::ZERO; 5],
                crate::atmosphere::PhysicalAtmosphere::gpu_fields,
            ),
            weather_motion: planet.weather_motion,
            centre: planet.world_centre,
            radius: planet.radius,
            rayleigh: RAYLEIGH_EXTINCTION * atmosphere.medium.rayleigh,
            top: planet.radius + planet.height,
            ozone: OZONE_ABSORPTION * atmosphere.medium.ozone,
            mie: MIE_EXTINCTION * atmosphere.medium.mie,
            // Clouds cast shadows when a weather map gives them shape; the
            // built-in noise cover has no map to look up.
            cloud: Vec4::new(
                planet.radius + planet.cloud_base,
                planet.radius + planet.cloud_top,
                planet.cloud_extinction * CLOUD_SCALED_SHARE,
                f32::from(weather_bound),
            ),
        }
    }
}

fn tlas_transform(transform: &Mat4) -> [f32; 12] {
    transform.transpose().to_cols_array()[..12]
        .try_into()
        .unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weather_phases_preserve_scene_history_but_medium_and_belts_do_not() {
        let base = GpuLightMedium::default();
        let mut moving = base;
        moving.weather_motion[0] = Vec4::new(0.4, 0.7, 0.9, 0.0);
        assert_eq!(base.history_key(), moving.history_key());
        moving.weather_motion[1].x = 0.5;
        assert_ne!(base.history_key(), moving.history_key());
        moving = base;
        moving.cloud.z = 0.01;
        assert_ne!(base.history_key(), moving.history_key());
        moving = base;
        moving.centre.x = 1.0;
        assert_ne!(base.history_key(), moving.history_key());
    }
    use bevy_transform::components::GlobalTransform;
    use bevy_transform::components::Transform;

    #[test]
    fn history_scope_uses_authored_bounds_and_rejects_unknown_or_emitting_sources() {
        use bevy_asset::{Assets, RenderAssetUsages};
        let mut meshes = Assets::<Mesh>::default();
        let mesh = meshes.add(
            Mesh::new(
                PrimitiveTopology::TriangleList,
                RenderAssetUsages::MAIN_WORLD,
            )
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, vec![[-1.0f32; 3], [1.0; 3]]),
        );
        let mut source = Assets::<StandardMaterial>::default();
        let material = source.add(StandardMaterial::default());
        let entity = bevy_ecs::world::World::new().spawn_empty().id();
        let input = RayInstanceInput {
            entity: entity.into(),
            shadow_only: false,
            mesh: mesh.id(),
            material: material.id(),
            transform: Affine3A::from_translation(Vec3::X * 1000.0),
            previous: Affine3A::IDENTITY,
        };
        let mut blas = BlasManager::default();
        let materials = StandardMaterialAssets::extract_resource(&source);
        assert_eq!(
            history_distance(&input, &blas, &materials),
            0.0,
            "unknown geometry"
        );
        blas.bounds.insert(
            mesh.id(),
            super::super::history::Bounds::from_mesh(meshes.get(&mesh).unwrap()).unwrap(),
        );
        let radius = history_distance(&input, &blas, &materials);
        assert!(
            radius > 998.0 && radius < 999.0,
            "full authored bounds, not root distance"
        );
        let mut settled = input.clone();
        settled.previous = settled.transform;
        assert!(
            same_occluder(&input, &settled),
            "previous-transform settling preserves history"
        );
        settled.transform.translation.x = 2.0;
        assert!(!same_occluder(&input, &settled));
        assert!(
            history_distance(&settled, &blas, &materials) < 1.0,
            "old and new positions both constrain validity"
        );
        settled.entity = bevy_ecs::world::World::new().spawn_empty().id().into();
        settled.mesh = AssetId::from(bevy_asset::uuid::Uuid::from_u128(7));
        assert!(!same_occluder(&input, &settled), "source replacement");
        source.get_mut(&material).unwrap().emissive = LinearRgba::rgb(1.0, 0.0, 0.0);
        assert_eq!(
            history_distance(
                &input,
                &blas,
                &StandardMaterialAssets::extract_resource(&source)
            ),
            0.0,
            "emitter changes are global"
        );
        source.remove(material.id());
        assert_eq!(
            history_distance(
                &input,
                &blas,
                &StandardMaterialAssets::extract_resource(&source)
            ),
            0.0,
            "missing material fails closed"
        );
    }

    fn inputs() -> SceneInputs {
        SceneInputs {
            directional: vec![(Entity::PLACEHOLDER, GpuDirectionalLight::default())],
            local: vec![(Entity::PLACEHOLDER, GpuLocalLight::default())],
            sky: None,
            sky_intensity: 1.0,
            ray_max: 1000.0,
            ray_min: 1e-4,
            alpha_testing: true,
            medium: GpuLightMedium::default(),
            weather: None,
            rings: crate::rings::RingData::default(),
        }
    }

    #[test]
    fn light_edits_alone_are_told_apart_from_other_input_changes() {
        let previous = inputs();
        assert_eq!(inputs().change_from(None), InputChange::Global);
        assert_eq!(inputs().change_from(Some(&previous)), InputChange::None);
        let mut sun = inputs();
        sun.directional[0].1.direction_to_light = Vec3::Y;
        assert_eq!(sun.change_from(Some(&previous)), InputChange::Lights);
        let mut lamp = inputs();
        lamp.local[0].1.radiance = Vec3::ONE;
        assert_eq!(lamp.change_from(Some(&previous)), InputChange::Lights);
        let mut removed = inputs();
        removed.local.clear();
        assert_eq!(removed.change_from(Some(&previous)), InputChange::Lights);
        let mut sky = inputs();
        sky.sky_intensity = 2.0;
        assert_eq!(sky.change_from(Some(&previous)), InputChange::Global);
        // A light edit in the same frame as an environment edit is a global change.
        sky.directional[0].1.direction_to_light = Vec3::Y;
        assert_eq!(sky.change_from(Some(&previous)), InputChange::Global);
        let mut rays = inputs();
        rays.ray_max = 10.0;
        assert_eq!(rays.change_from(Some(&previous)), InputChange::Global);
    }

    #[test]
    fn foliage_flags_restrict_and_quantize_authored_transmission() {
        let mut material = StandardMaterial {
            diffuse_transmission: 0.5,
            double_sided: true,
            alpha_mode: AlphaMode::Mask(0.5),
            ..Default::default()
        };
        assert_eq!(material_alpha(&material).flags >> 16, 32768);
        assert_eq!(material_alpha(&material).flags & 0xffff, 10);
        for (value, expected) in [
            (0.0, 0),
            (1.0, 65535),
            (2.0, 65535),
            (-1.0, 0),
            (f32::NAN, 0),
            (f32::INFINITY, 0),
        ] {
            material.diffuse_transmission = value;
            assert_eq!(material_alpha(&material).flags >> 16, expected);
        }
        material.diffuse_transmission = 1.0;
        material.double_sided = false;
        assert_eq!(material_alpha(&material).flags >> 16, 0);
        material.double_sided = true;
        for mode in [
            AlphaMode::Opaque,
            AlphaMode::Blend,
            AlphaMode::AlphaToCoverage,
        ] {
            material.alpha_mode = mode;
            assert_eq!(material_alpha(&material).flags >> 16, 0);
        }
        // 116 bytes of fields, padded to the 16-byte stride of the material array.
        assert_eq!(GpuMaterial::min_size().get(), 128);
    }

    #[test]
    fn sky_intensity_is_zero_without_a_bound_image() {
        assert_eq!(sky_shader_intensity(1.5, true), 1.5);
        assert_eq!(sky_shader_intensity(1.5, false), 0.0);
        assert_eq!(sky_shader_intensity(-2.0, true), 0.0, "no negative sky");
        assert_eq!(sky_shader_intensity(0.0, true), 0.0);
    }

    #[test]
    fn a_closed_transmissive_material_publishes_its_medium() {
        let mut material = StandardMaterial {
            alpha_mode: AlphaMode::Blend,
            specular_transmission: 1.0,
            thickness: 0.004,
            ior: 1.333,
            attenuation_color: bevy_color::Color::linear_rgb(0.25, 0.5, 1.0),
            attenuation_distance: 2.0,
            ..Default::default()
        };
        assert_ne!(
            material_alpha(&material).flags & MATERIAL_FLAG_SOLID_DIELECTRIC,
            0
        );
        let medium = optical_medium(&material);
        assert_eq!(medium.w, material.ior);
        for (sigma, expected) in medium
            .truncate()
            .to_array()
            .into_iter()
            .zip([0.25, 0.5, 1.0])
        {
            assert!(((-2.0 * sigma).exp() - expected).abs() < 1e-6);
        }
        material.alpha_mode = AlphaMode::Opaque;
        assert_eq!(
            material_alpha(&material).flags,
            MATERIAL_FLAG_SOLID_DIELECTRIC
        );
        material.alpha_mode = AlphaMode::Blend;
        material.base_color = bevy_color::Color::linear_rgba(1.0, 1.0, 1.0, 0.4);
        assert_eq!(material_alpha(&material).flags, MATERIAL_FLAG_ALPHA_BLEND);
        material.base_color = bevy_color::Color::WHITE;
        material.thickness = 0.0;
        assert_eq!(material_alpha(&material).flags, MATERIAL_FLAG_ALPHA_BLEND);
    }

    #[test]
    fn an_opaque_subsurface_material_publishes_its_scattering_medium() {
        let skin =
            crate::subsurface::SubsurfaceScattering::new(Vec3::new(0.0013, 0.00095, 0.00067), 0.25)
                .unwrap();
        let material = StandardMaterial {
            ior: 1.4,
            ..Default::default()
        };
        let opaque = material_alpha(&material).flags;
        let interior = InteriorMedium::new(&material, opaque, Some(&skin));
        assert_eq!(interior.flags, MATERIAL_FLAG_SUBSURFACE);
        assert_eq!(interior.medium, skin.medium(1.4));
        assert_eq!(interior.anisotropy, 0.25);
        let plain = InteriorMedium::new(&material, opaque, None);
        assert_eq!(plain.flags, 0);
        assert_eq!(plain.medium, optical_medium(&material));
        // Masked and blended coverage cannot bound a scattering volume.
        for flags in [MATERIAL_FLAG_ALPHA_MASK, MATERIAL_FLAG_ALPHA_BLEND] {
            assert_eq!(InteriorMedium::new(&material, flags, Some(&skin)), plain);
        }
    }

    #[test]
    fn only_explicit_blend_transmission_is_thin_glass() {
        let mut material = StandardMaterial::default();
        for mode in [
            AlphaMode::Blend,
            AlphaMode::Premultiplied,
            AlphaMode::Add,
            AlphaMode::Multiply,
        ] {
            material.alpha_mode = mode;
            for transmission in [0.5, f32::NAN, f32::INFINITY] {
                material.specular_transmission = transmission;
                assert_eq!(material_alpha(&material).flags & 7, 0);
            }
            material.specular_transmission = 0.0;
            assert_eq!(
                material_alpha(&material).flags & 23,
                if mode == AlphaMode::Blend {
                    MATERIAL_FLAG_DIFFUSE_BLEND
                } else {
                    0
                }
            );
            material.specular_transmission = 1.0;
            assert_eq!(
                material_alpha(&material).flags & 7,
                if mode == AlphaMode::Blend {
                    MATERIAL_FLAG_ALPHA_BLEND
                } else {
                    0
                }
            );
        }
    }
    #[test]
    fn material_alpha_picks_one_mode_and_keeps_double_sidedness() {
        let mut material = StandardMaterial::default();
        assert_eq!(
            material_alpha(&material),
            MaterialAlpha {
                flags: MATERIAL_FLAG_OPAQUE,
                cutoff: 0.0
            }
        );

        material.alpha_mode = AlphaMode::Mask(0.35);
        material.double_sided = true;
        assert_eq!(
            material_alpha(&material),
            MaterialAlpha {
                flags: MATERIAL_FLAG_ALPHA_MASK | MATERIAL_FLAG_DOUBLE_SIDED,
                cutoff: 0.35
            }
        );

        material.alpha_mode = AlphaMode::AlphaToCoverage;
        assert_eq!(material_alpha(&material).cutoff, 0.5);

        for blended in [
            AlphaMode::Blend,
            AlphaMode::Premultiplied,
            AlphaMode::Add,
            AlphaMode::Multiply,
        ] {
            material.alpha_mode = blended;
            let alpha = material_alpha(&material);
            assert_eq!(alpha.flags & MATERIAL_FLAG_ALPHA_BLEND, 0);
            assert_eq!(
                alpha.flags & MATERIAL_FLAG_OPAQUE,
                0,
                "{blended:?} blocks no ray"
            );
        }
    }

    #[test]
    fn light_source_kinds_keep_the_low_bit_convention() {
        // Emissive meshes: triangle count in the upper bits, low bit clear;
        // the fork relies on this staying as upstream left it. Every other
        // light sets the low bit and picks its kind above it.
        assert_eq!(GpuLightSource::new_emissive_mesh_light(7, 12).kind, 24);
        assert_eq!(GpuLightSource::new_directional_light(0).kind, 1);
        assert_eq!(GpuLightSource::new_point_light(3).kind, 3);
        assert_eq!(GpuLightSource::new_point_light(3).id, 3);
        assert_eq!(GpuLightSource::new_spot_light(4).kind, 5);
    }

    fn extracted_light(lumens: f32, radius: f32, spot: Option<(f32, f32)>) -> ExtractedPointLight {
        ExtractedPointLight {
            color: LinearRgba::WHITE,
            // What bevy_pbr's extract_lights stores: candela.
            intensity: lumens / (4.0 * PI),
            range: 20.0,
            radius,
            transform: GlobalTransform::from(
                Transform::from_xyz(1.0, 2.0, 3.0).looking_to(Vec3::NEG_Y, Vec3::X),
            ),
            shadow_maps_enabled: false,
            contact_shadows_enabled: false,
            shadow_depth_bias: 0.0,
            shadow_normal_bias: 0.0,
            shadow_map_near_z: 0.1,
            spot_light_angles: spot,
            volumetric: false,
            soft_shadows_enabled: false,
            affects_lightmapped_mesh_diffuse: true,
        }
    }

    #[test]
    fn point_light_photometry_matches_the_raster_path() {
        // An 800 lm bulb: I = 800 / 4π cd. A sphere of uniform radiance L and
        // radius r has intensity L π r², so a receiver facing it at distance d
        // sees I / d², the raster path's value. The sampler's estimator is
        // L × area × cos / d² over the whole sphere, whose expectation on the
        // facing side is L × π r² / d² (a quarter of the area sees the
        // receiver on average), so L × area / 4 must equal I.
        let light = GpuLocalLight::new(&extracted_light(800.0, 0.05, None));
        let intensity = 800.0 / (4.0 * PI);
        assert_eq!(light.radius, 0.05);
        assert!((light.radiance.x * light.inverse_pdf / 4.0 - intensity).abs() < 1e-3);
        assert_eq!(light.radiance.x, light.radiance.z, "white light");
        assert_eq!(light.position, Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(light.range, 20.0);
        assert_eq!(light.cos_outer, -1.0, "a point light has no cone");
        assert_eq!(light.cos_inner, -1.0);
    }

    #[test]
    fn zero_radius_lights_get_the_floor_radius() {
        // glTF lights arrive with radius 0; the sphere must stay finite and
        // its photometry unchanged.
        let light = GpuLocalLight::new(&extracted_light(800.0, 0.0, None));
        assert_eq!(light.radius, LOCAL_LIGHT_MIN_RADIUS);
        let intensity = 800.0 / (4.0 * PI);
        assert!((light.radiance.x * light.inverse_pdf / 4.0 - intensity).abs() < 1e-3);
        assert!(light.radiance.x.is_finite());
    }

    #[test]
    fn spot_light_carries_its_cone_and_direction() {
        let inner = 0.3f32;
        let outer = 0.5f32;
        let light = GpuLocalLight::new(&extracted_light(1000.0, 0.0, Some((inner, outer))));
        assert!((light.cos_outer - outer.cos()).abs() < 1e-6);
        assert!((light.cos_inner - inner.cos()).abs() < 1e-6);
        // The cone points along the transform's forward axis, as bevy_pbr.
        assert!((light.direction - Vec3::NEG_Y).length() < 1e-5);
        // Same candela conversion as a point light (Bevy divides spot lumens
        // by 4π too, so a lit patch keeps its brightness when a point light
        // becomes a spot).
        let intensity = 1000.0 / (4.0 * PI);
        assert!((light.radiance.x * light.inverse_pdf / 4.0 - intensity).abs() < 1e-3);
    }
}
