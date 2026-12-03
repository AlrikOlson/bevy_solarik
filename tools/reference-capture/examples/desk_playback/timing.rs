use crate::{
    replay::FRAMES,
    report::{Recorder, Result, Row, elapsed},
};
use bevy::{
    diagnostic::FrameCount,
    prelude::*,
    render::{
        camera::ExtractedCamera,
        renderer::{RenderAdapterInfo, RenderDevice, RenderQueue},
        view::ViewTarget,
    },
};
use bevy_solarik::{realtime::graphics_debug::completed_frames, scene::RaytracingSceneBindings};
use serde_json::json;
use std::sync::mpsc;

#[derive(Resource)]
pub struct GpuClock {
    queries: wgpu::QuerySet,
    marker: wgpu::ComputePipeline,
    data: wgpu::BindGroup,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    tick_ns: f64,
}

impl GpuClock {
    fn record(&self, device: &RenderDevice, queue: &RenderQueue, index: u32, opening: bool) {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("whole game frame marker"),
        });
        {
            let base = 4 * index + if opening { 0 } else { 2 };
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("whole game frame timestamp"),
                timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                    query_set: &self.queries,
                    beginning_of_pass_write_index: Some(base),
                    end_of_pass_write_index: Some(base + 1),
                }),
            });
            pass.set_pipeline(&self.marker);
            pass.set_bind_group(0, &self.data, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        queue.submit([encoder.finish()]);
    }

    fn read(&self, device: &RenderDevice, queue: &RenderQueue) -> Result<Vec<f64>> {
        // Metal publishes the final counter samples when the closing command buffer completes.
        device.poll(wgpu::PollType::wait_indefinitely())?;
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.resolve_query_set(&self.queries, 0..4 * FRAMES, &self.resolve, 0);
        encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.readback, 0, self.readback.size());
        queue.submit([encoder.finish()]);
        let slice = self.readback.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        device.poll(wgpu::PollType::wait_indefinitely())?;
        rx.recv()??;
        let data = slice.get_mapped_range()?;
        let mut frames = Vec::with_capacity(FRAMES as usize);
        for (i, pair) in data.as_chunks::<32>().0.iter().enumerate() {
            let start = u64::from_le_bytes(pair[8..16].try_into()?);
            let end = u64::from_le_bytes(pair[16..24].try_into()?);
            if start == 0 || end <= start || end == u64::MAX {
                return Err(
                    format!("invalid whole-frame timestamp on frame {i}: {start}..{end}").into(),
                );
            }
            frames.push((end - start) as f64 * self.tick_ns / 1_000_000.0);
        }
        drop(data);
        self.readback.unmap();
        Ok(frames)
    }
}

pub fn initialize(
    mut commands: Commands,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    info: Res<RenderAdapterInfo>,
    recorder: Res<Recorder>,
) {
    let mut run = recorder.lock();
    run.adapter = json!({"name":info.name,"backend":format!("{:?}",info.backend),
        "driver":info.driver, "driver_info":info.driver_info, "device_type":format!("{:?}",info.device_type)});
    let required =
        bevy_solarik::SolarikPlugins::required_wgpu_features() | wgpu::Features::TIMESTAMP_QUERY;
    if !device.features().contains(required) {
        run.error = Some(format!(
            "{} lacks required features {:?}",
            info.name,
            required - device.features()
        ));
        return;
    }
    let gpu = device.wgpu_device();
    let queries = gpu.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("whole game frame timestamps"),
        ty: wgpu::QueryType::Timestamp,
        count: FRAMES * 4,
    });
    let buffer = |label, usage| {
        gpu.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: u64::from(FRAMES) * 32,
            usage,
            mapped_at_creation: false,
        })
    };
    // Metal can omit an empty encoder. Each boundary writes one word. The measured interval excludes these two dispatches.
    let shader = gpu.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("frame clock marker"),
        source: wgpu::ShaderSource::Wgsl("@group(0) @binding(0) var<storage, read_write> tick: u32; @compute @workgroup_size(1) fn mark() { tick += 1u; }".into()),
    });
    let marker = gpu.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("whole frame clock marker"),
        layout: None,
        module: &shader,
        entry_point: Some("mark"),
        compilation_options: Default::default(),
        cache: None,
    });
    let word = gpu.create_buffer(&wgpu::BufferDescriptor {
        label: Some("frame clock word"),
        size: 4,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let data = gpu.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("frame clock word"),
        layout: &marker.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: word.as_entire_binding(),
        }],
    });
    commands.insert_resource(GpuClock {
        marker,
        data,
        queries,
        resolve: buffer(
            "whole game query resolve",
            wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        ),
        readback: buffer(
            "whole game query readback",
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        ),
        tick_ns: f64::from(queue.get_timestamp_period()),
    });
}

pub fn open(
    clock: Option<Res<GpuClock>>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    recorder: Res<Recorder>,
) {
    if let (Some(clock), Some(index)) = (clock, recorder.lock().current) {
        clock.record(&device, &queue, index, true);
    }
}

fn allocated(device: &RenderDevice) -> Option<(u64, &'static str)> {
    let gpu = device.wgpu_device();
    #[cfg(target_vendor = "apple")]
    {
        use objc2_metal::MTLDevice;
        // The HAL guard keeps Bevy's actual Metal device alive throughout this read-only query.
        if let Some(metal) = unsafe { gpu.as_hal::<wgpu::hal::api::Metal>() } {
            return Some((
                metal.raw_device().currentAllocatedSize() as u64,
                "MTLDevice.currentAllocatedSize sampled after every render, including startup",
            ));
        }
    }
    gpu.generate_allocator_report().map(|r| {
        (
            r.total_allocated_bytes,
            "wgpu allocator live bytes sampled after every render, including startup",
        )
    })
}

pub fn close(world: &mut World) {
    let device = world.resource::<RenderDevice>().clone();
    let queue = world.resource::<RenderQueue>().clone();
    let recorder = world.resource::<Recorder>().clone();
    let rendered = world.resource::<FrameCount>().0;
    let camera = world
        .query_filtered::<(Entity, &ExtractedCamera, &ViewTarget), With<bevy_solarik::prelude::SolarikLighting>>()
        .single(world)
        .ok()
        .and_then(|(e, c, target)| {
            let window = c.physical_target_size?;
            let tex = target.main_texture();
            Some((e, (window.to_array(), [tex.width(), tex.height()])))
        });
    let dispatches = camera
        .and_then(|(e, _)| completed_frames(world, e))
        .unwrap_or_default();
    let bindings = world.get_resource::<RaytracingSceneBindings>();
    let instances = bindings.map_or(0, |b| b.debug.tlas_active);
    let bound = bindings.is_some_and(|b| b.bind_group.is_some());
    let mut run = recorder.lock();
    let allocation = allocated(&device);
    if let Some((bytes, method)) = allocation {
        run.peak_bytes = Some(run.peak_bytes.unwrap_or_default().max(bytes));
        run.memory_method = method;
    }
    if let Some((_, sizes)) = camera {
        run.sizes = Some(sizes);
    }
    let all_published = instances > 0 && instances == run.expected_instances && bound;
    if all_published && dispatches > 0 && !run.first_submitted {
        run.first_submitted = true;
        let entered = run.entered;
        let first_lit = run.first_lit_ms.clone();
        queue.on_submitted_work_done(move || {
            let _ = first_lit.set(elapsed(entered));
        });
    }
    if all_published {
        run.last_dispatch = dispatches;
    }
    let Some(frame) = run.current else { return };
    if camera.is_none() || !all_published {
        run.error = Some(format!(
            "game frame {frame} lost its window target or scene. Keep the game visible. Published {instances}/{} ray instances",
            run.expected_instances
        ));
        return;
    }
    let Some(clock) = world.get_resource::<GpuClock>() else {
        return;
    };
    // Take the CPU reading immediately after present submission. Resolving the GPU queries happens after the final frame.
    let present_submit_ms = elapsed(run.entered);
    let cpu_ms = elapsed(run.frame_started);
    clock.record(&device, &queue, frame, false);
    let allocated_bytes = allocation.map(|(bytes, _)| bytes);
    run.rows.push(Row {
        frame,
        render_frame: rendered,
        cpu_ms,
        present_submit_ms,
        completed_lighting: dispatches,
        ray_instances: instances,
        allocated_bytes,
    });
    if frame + 1 == FRAMES {
        drop(run);
        let read = clock.read(&device, &queue);
        let mut run = recorder.lock();
        match read {
            Ok(times) => run.gpu_ms = times,
            Err(error) => run.error = Some(error.to_string()),
        }
    }
}
