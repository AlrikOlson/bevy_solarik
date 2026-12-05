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
struct Record { active_record: u32 }
struct Cache {
    life: array<u32, 1048576>, work_indices: array<u32, 1048576>, records: array<Record, 1048576>,
    block_offsets: array<u32, 1024>, count: u32, dispatch: vec3u,
}
@group(0) @binding(0) var<storage, read_write> world_cache: Cache;
var<workgroup> w1: array<u32, 1024>;
var<workgroup> w2: array<u32, 1024>;
"#,
        );
        let production = include_str!("../../src/realtime/world_cache_compact.wesl");
        for (entry, lanes) in entries.into_iter().zip([128, 1024, 128]) {
            code.push_str(&format!("\n@compute @workgroup_size({lanes})\n"));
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
        // Dense and empty blocks, every bit position, and both ends of the table.
        let live: Vec<u32> = (0..CELLS)
            .filter(|&i| {
                i < 1025
                    || i == 2047
                    || i == 2048
                    || i >= CELLS - 2
                    || (i >= 4096 && i.is_multiple_of(89))
            })
            .collect();
        let mut life = vec![0_u32; CELLS as usize];
        // Physical IDs deliberately run opposite to the stable hash compaction order.
        let records: Vec<u32> = (0..live.len() as u32).rev().collect();
        for (&cell, &record) in live.iter().zip(&records) {
            life[cell as usize] = (record << 8) | 10;
        }
        queue.write_buffer(&cache, 0, bytemuck::cast_slice(&life));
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
        assert_eq!(words[0], live.len() as u32);
        assert_eq!(
            &words[4..7],
            &[(live.len() as u32).div_ceil(256), 1, 1],
            "priority groups have 256 lanes"
        );
        assert_eq!(&words[8..], records);
    });
}
