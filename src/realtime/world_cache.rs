//! Stable world-space hash addresses share a per-camera pool of lighting records.
//! Queries claim records and decay recycles them in a separate dispatch. Completed
//! GPU counters drive growth without a CPU wait on the frame that reveals geometry.
use super::{SolarikLighting, prepare::SolarikLightingResources, sky::SkyDistribution};
use alloc::sync::Arc;
use bevy_ecs::{entity::Entity, system::Query};
use bevy_render::view::ExtractedView;
use bevy_render::{
    render_resource::{Buffer, BufferDescriptor, BufferUsages},
    renderer::RenderDevice,
};
use bevy_transform::components::GlobalTransform;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

pub const WORLD_CACHE_SIZE: u64 = 1 << 20;
const INITIAL_RECORDS: u32 = 16_384;
pub(super) const RECORD_BYTES: u64 = 96;
const CACHE_UPDATES: u64 = 40_000;
const WORK_WORDS: u64 = WORLD_CACHE_SIZE / 8;
const _: () = assert!(WORK_WORDS >= CACHE_UPDATES);

// Keep the uniform slice for the sky revisions aligned when the pool grows.
pub(super) const SKY_REVISIONS_OFFSET: u64 =
    WORLD_CACHE_SIZE * 8 + CACHE_UPDATES * 16 + WORK_WORDS * 4;
pub(super) const PRESSURE_OFFSET: u64 = SKY_REVISIONS_OFFSET + 8;
pub(super) const RECORDS_OFFSET: u64 = SKY_REVISIONS_OFFSET + 32;
pub(super) const fn cache_bytes(records: u32) -> u64 {
    RECORDS_OFFSET + records as u64 * RECORD_BYTES
}
pub(crate) const WORLD_CACHE_BYTES: u64 = cache_bytes(INITIAL_RECORDS);

fn cache_buffer(device: &RenderDevice, size: u64) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some("solarik_world_cache"),
        size,
        usage: BufferUsages::STORAGE
            | BufferUsages::UNIFORM
            | BufferUsages::COPY_DST
            | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

pub(super) fn initialization_encoder<'a>(
    device: &RenderDevice,
    initialization: &'a mut Option<wgpu::CommandEncoder>,
) -> &'a mut wgpu::CommandEncoder {
    initialization.get_or_insert_with(|| {
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("solarik_camera_history_initialization"),
        })
    })
}

pub(super) type SourceViews<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static ExtractedView,
        &'static SolarikLightingResources,
        &'static SolarikLighting,
    ),
>;

// A short baseline and overlapping directions make useful diffuse hits likely.
// Exact scene, sky, world-cell size and hemisphere checks govern reuse itself.
fn overlap_distance(a: &GlobalTransform, b: &GlobalTransform) -> Option<f32> {
    let distance = a.translation().distance_squared(b.translation());
    (distance <= 1.0 && a.forward().dot(*b.forward()) >= core::f32::consts::FRAC_1_SQRT_2)
        .then_some(distance)
}

pub(super) fn source_for_view<'a>(
    cameras: &'a SourceViews,
    entity: Entity,
    view: &ExtractedView,
    generation: u64,
    sky: &SkyDistribution,
) -> Option<&'a SolarikLightingResources> {
    cameras
        .iter()
        .filter_map(|(id, other, resources, light)| {
            if id == entity
                || light.reset
                || resources.history.completed_generation() != Some(generation)
                || !resources.sky_history.matches_source_presence(sky)
            {
                return None;
            }
            let distance = overlap_distance(&view.world_from_view, &other.world_from_view)?;
            Some((distance, id, resources))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
        .map(|(_, _, view)| view)
}

#[derive(Default)]
struct Feedback {
    mapping: AtomicBool,
    requested: AtomicU32,
    demand: AtomicU32,
}

pub(super) struct ViewWorldCache {
    pub buffer: Buffer,
    capacity: u32,
    limit: u32,
    staging: Buffer,
    feedback: Arc<Feedback>,
}

impl ViewWorldCache {
    pub fn new(device: &RenderDevice) -> Self {
        let limits = device.limits();
        let bytes = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        let limit = ((bytes - RECORDS_OFFSET) / RECORD_BYTES).min(WORLD_CACHE_SIZE) as u32;
        Self {
            buffer: cache_buffer(device, WORLD_CACHE_BYTES),
            capacity: INITIAL_RECORDS,
            limit,
            staging: device.create_buffer(&BufferDescriptor {
                label: Some("solarik_world_cache_pressure"),
                size: 8,
                usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            feedback: Default::default(),
        }
    }

    #[cfg(feature = "graphics_debug")]
    pub(super) fn capacity(&self) -> u32 {
        self.capacity
    }

    // Only the completed, actually drawn view can request more space.
    pub fn sample(&self, encoder: &mut wgpu::CommandEncoder, frame: u32) {
        if (frame > 2 && !frame.is_multiple_of(4))
            || self.feedback.mapping.swap(true, Ordering::AcqRel)
        {
            return;
        }
        encoder.copy_buffer_to_buffer(&self.buffer, PRESSURE_OFFSET, &self.staging, 0, 8);
        let staging = self.staging.clone();
        let feedback = Arc::clone(&self.feedback);
        let capacity = self.capacity;
        let limit = self.limit;
        encoder.map_buffer_on_submit(&self.staging, wgpu::MapMode::Read, .., move |result| {
            if result.is_ok() {
                if let Ok(words) = staging.slice(..).get_mapped_range() {
                    let [occupied, pending] = bytemuck::pod_read_unaligned::<[u32; 2]>(&words);
                    let demand = occupied.saturating_add(pending);
                    feedback.demand.store(demand, Ordering::Release);
                    if capacity < limit && demand >= capacity - capacity / 4 {
                        let target = (demand + demand / 4).next_power_of_two().max(capacity * 2);
                        feedback
                            .requested
                            .fetch_max(target.min(limit), Ordering::Release);
                    }
                }
                staging.unmap();
            }
            feedback.mapping.store(false, Ordering::Release);
        });
    }

    pub fn resize(
        &mut self,
        device: &RenderDevice,
        initialization: &mut Option<wgpu::CommandEncoder>,
        reset: bool,
    ) {
        // A full camera cut discards all irradiance. Release an old dense pool
        // once completed frames have shown that its remaining working set fits.
        let demand = self.feedback.demand.load(Ordering::Acquire);
        if reset && self.capacity > INITIAL_RECORDS && demand <= INITIAL_RECORDS / 2 {
            *self = Self::new(device);
            initialization_encoder(device, initialization).clear_buffer(&self.buffer, 0, None);
            return;
        }
        let requested = self.feedback.requested.load(Ordering::Acquire);
        if requested <= self.capacity {
            return;
        }
        let grown = cache_buffer(device, cache_bytes(requested));
        let encoder = initialization_encoder(device, initialization);
        encoder.copy_buffer_to_buffer(&self.buffer, 0, &grown, 0, self.buffer.size());
        encoder.clear_buffer(&grown, self.buffer.size(), None);
        self.buffer = grown;
        self.capacity = requested;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_nearby_cameras_with_overlapping_directions_offer_light() {
        use bevy_math::{Quat, Vec3};
        use bevy_transform::components::Transform;
        let eye = GlobalTransform::IDENTITY;
        let neighbor = GlobalTransform::from_translation(Vec3::X * 0.25);
        let other_room = GlobalTransform::from_translation(Vec3::X * 16.0);
        let facing_away = GlobalTransform::from(Transform::from_rotation(Quat::from_rotation_y(
            core::f32::consts::PI,
        )));
        assert_eq!(overlap_distance(&eye, &neighbor), Some(0.0625));
        assert_eq!(overlap_distance(&eye, &other_room), None);
        assert_eq!(overlap_distance(&eye, &facing_away), None);
    }

    #[test]
    fn sparse_camera_keeps_full_hash_coverage_within_twelve_mib() {
        assert_eq!(WORLD_CACHE_SIZE, 1 << 20);
        // The paired 1080p fitting-room replay reached 7,272 compacted cells.
        let cold_allocation = core::hint::black_box(WORLD_CACHE_BYTES);
        assert!(
            cold_allocation <= 12 << 20,
            "cold cache reserved {cold_allocation} bytes"
        );
    }
}
