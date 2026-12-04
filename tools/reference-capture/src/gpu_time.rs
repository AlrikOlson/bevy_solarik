//! Measure the actual Solarik compute pass through portable pass-boundary timestamps.
use crate::Result;
use bevy::render::renderer::{RenderDevice, RenderQueue};
use std::sync::mpsc;

pub struct LightingGpuTimer {
    pub queries: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    period_ns: f64,
}

impl LightingGpuTimer {
    pub fn new(device: &RenderDevice, queue: &RenderQueue) -> Option<Self> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let device = device.wgpu_device();
        let queries = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("Solarik pass timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: 4,
        });
        let buffer = |label, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: 32,
                usage,
                mapped_at_creation: false,
            })
        };
        Some(Self {
            queries,
            resolve: buffer(
                "pass timestamps",
                wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            ),
            readback: buffer(
                "timestamp readback",
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            ),
            period_ns: f64::from(queue.get_timestamp_period()),
        })
    }

    pub fn milliseconds(&self, device: &RenderDevice, queue: &RenderQueue) -> Result<Option<f64>> {
        Ok(self.pass_milliseconds(device, queue, false)?[0])
    }

    pub fn pass_milliseconds(
        &self,
        device: &RenderDevice,
        queue: &RenderQueue,
        primary: bool,
    ) -> Result<[Option<f64>; 2]> {
        let count = if primary { 4 } else { 2 };
        let size = u64::from(count) * 8;
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.resolve_query_set(&self.queries, 0..count, &self.resolve, 0);
        encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.readback, 0, size);
        queue.submit([encoder.finish()]);
        let (send, receive) = mpsc::channel();
        let slice = self.readback.slice(..size);
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = send.send(result);
        });
        device.poll(wgpu::PollType::wait_indefinitely())?;
        receive.recv()??;
        let bytes = slice.get_mapped_range()?;
        let mut times = [None; 2];
        for (slot, pair) in times.iter_mut().zip(bytes.as_chunks::<16>().0) {
            let first = u64::from_le_bytes(pair[..8].try_into()?);
            let last = u64::from_le_bytes(pair[8..].try_into()?);
            if first != u64::MAX && last != u64::MAX && last > first {
                *slot = Some((last - first) as f64 * self.period_ns / 1e6);
            }
        }
        drop(bytes);
        self.readback.unmap();
        Ok(times)
    }
}
