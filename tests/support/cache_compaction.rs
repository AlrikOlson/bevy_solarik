//! Read back the actual compacted list, including the final cell of a block.
use super::{function, preprocess};

#[test]
#[ignore = "requires a headless compute adapter supporting 1024-lane workgroups"]
fn block_boundaries_survive_priority_compaction() {
    futures_lite::future::block_on(async {
        const CELLS: u32 = 1 << 20;
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = instance.request_adapter(&Default::default()).await.unwrap();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_limits: wgpu::Limits {
                    max_compute_invocations_per_workgroup: 1024,
                    max_compute_workgroup_size_x: 1024,
                    ..Default::default()
                },
                ..Default::default()
            })
            .await
            .unwrap();
        let entries = [
            "compact_world_cache_single_block",
            "compact_world_cache_blocks",
            "compact_world_cache_write_active_cells",
        ];
        let mut code = String::from(
            r#"
struct Cache {
    life: array<u32, 1048576>, work_indices: array<u32, 1048576>, active_cell_indices: array<u32, 1048576>,
    block_offsets: array<u32, 1024>, count: u32, dispatch: vec3u,
}
@group(0) @binding(0) var<storage, read_write> world_cache: Cache;
var<workgroup> w1: array<u32, 1024>;
var<workgroup> w2: array<u32, 1024>;
"#,
        );
        let production = include_str!("../../src/realtime/world_cache_compact.wesl");
        for entry in entries {
            code.push_str("\n@compute @workgroup_size(1024)\n");
            code.push_str(
                &function(production, entry)
                    .replace("world_cache_b[", "world_cache.block_offsets[")
                    .replace("world_cache_active_cells_count", "world_cache.count")
                    .replace("world_cache_active_cells_dispatch", "world_cache.dispatch"),
            );
        }
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cache compaction at block boundaries"),
            source: preprocess::wgsl(code.into()),
        });
        let totals_offset = u64::from(3 * CELLS + 1024) * 4;
        let cache = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: totals_offset + 32,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let mut live: Vec<u32> = (0..251).collect();
        live.extend([1023, 1024, 2047, 2048, CELLS - 2, CELLS - 1]);
        for &cell in &live {
            queue.write_buffer(&cache, u64::from(cell) * 4, bytemuck::bytes_of(&1u32));
        }
        let result = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 32 + 4 * live.len() as u64,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        for (entry, groups) in entries.into_iter().zip([1024, 1, 1024]) {
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            });
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: cache.as_entire_binding(),
                }],
            });
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&cache, totals_offset, &result, 0, 32);
        encoder.copy_buffer_to_buffer(
            &cache,
            u64::from(2 * CELLS) * 4,
            &result,
            32,
            live.len() as u64 * 4,
        );
        queue.submit([encoder.finish()]);
        result.map_async(wgpu::MapMode::Read, .., |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let mapped = result.get_mapped_range(..).unwrap();
        let words: &[u32] = bytemuck::cast_slice(&mapped);
        assert_eq!(words[0], 257);
        assert_eq!(&words[4..7], &[2, 1, 1], "priority groups have 256 lanes");
        assert_eq!(&words[8..], live);
    });
}
