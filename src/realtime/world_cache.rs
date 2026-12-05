//! Stable world-space hash addresses share a per-camera pool of lighting records.
//! Queries claim records and decay recycles them in a separate dispatch. Completed
//! GPU counters drive growth without a CPU wait on the frame that reveals geometry.
use alloc::sync::Arc;
use bevy_render::{
    render_resource::{Buffer, BufferDescriptor, BufferUsages},
    renderer::RenderDevice,
};
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

pub const WORLD_CACHE_SIZE: u64 = 1 << 20;
const INITIAL_RECORDS: u32 = 16_384;
const RECORD_BYTES: u64 = 64;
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
