//! Production GI history expires old radiance even after repeated spatial reuse.
#[path = "support/preprocess.rs"]
mod preprocess;
use wgpu::util::DeviceExt;

fn declaration(source: &str, marker: &str) -> String {
    let start = source.find(marker).expect("production declaration");
    let body = start + source[start..].find('{').expect("body");
    let mut depth = 0;
    for (offset, ch) in source[body..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return source[start..=body + offset].to_owned();
                }
            }
            _ => {}
        }
    }
    panic!("unterminated function");
}

#[test]
#[ignore = "requires Vulkan; run separately from builds and captures"]
fn gi_history_gpu() {
    for regional in [false, true] {
        run(regional);
    }
}

fn preprocess(source: &str, regional: bool) -> String {
    preprocess::select(source, if regional { &["REGIONAL_HISTORY"] } else { &[] })
}

fn run(regional: bool) {
    futures_lite::future::block_on(async {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = instance
            .request_adapter(&Default::default())
            .await
            .expect("adapter");
        let (device, queue) = adapter
            .request_device(&Default::default())
            .await
            .expect("device");
        let gi = include_str!("../src/realtime/restir_gi.wesl");
        let sampling = include_str!("../src/scene/sampling.wesl");
        let mut source = include_str!("gi_history_fixture.wesl").to_owned();
        let bindings = include_str!("../src/realtime/realtime_bindings.wesl");
        let normals = include_str!("../vendor/bevy_pbr/src/deferred/types.wesl");
        let utils = include_str!("../vendor/bevy_render/src/utils.wesl");
        for name in ["Reservoir", "PackedReservoir"] {
            source.push_str(&declaration(bindings, &format!("struct {name} {{")));
        }
        source.push_str(
            normals
                .lines()
                .find(|s| s.starts_with("const U12MAXF "))
                .unwrap(),
        );
        for (module, name) in [
            (normals, "pack_24bit_normal_and_flags"),
            (normals, "unpack_24bit_normal"),
            (utils, "octahedral_encode"),
            (utils, "octahedral_decode"),
            (utils, "octahedral_decode_signed"),
        ] {
            source.push_str(&declaration(module, &format!("fn {name}(")));
        }
        for name in [
            "pack_reservoir",
            "unpack_reservoir",
            "empty_reservoir",
            "merge_reservoirs",
            "jacobian",
            "isinf",
            "age_temporal_reservoir",
        ] {
            source.push_str(&declaration(gi, &format!("fn {name}(")));
        }
        for name in ["balance_heuristic", "isnan", "shade_gi_connection"] {
            source.push_str(&declaration(sampling, &format!("fn {name}(")));
        }
        for line in gi.lines().filter(|line| {
            line.starts_with("const MAX_GI_SAMPLE_AGE")
                || line.starts_with("const CONFIDENCE_WEIGHT_CAP")
        }) {
            source.push_str(line);
            source.push('\n');
        }
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("production GI connection reuse"),
            source: preprocess::wgsl(preprocess(&source, regional).into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &shader,
            entry_point: Some("probe"),
            compilation_options: Default::default(),
            cache: None,
        });
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 6 * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let packed = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("two production GI history slots"),
            size: 2 * if regional { 48 } else { 32 },
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: output.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // Tint includes black and single-channel energy; repeat temporal/spatial reuse.
        for tint in [
            [1.0f32, 1.0, 1.0, 0.0],
            [0.2, 0.5, 0.8, 1.0],
            [0.0, 0.0, 0.0, 8.0],
            [1.0, 0.0, 0.0, 64.0],
            [0.25, 0.5, 0.75, 256.0],
        ] {
            let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&[tint]),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: input.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: output.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: packed.as_entire_binding(),
                    },
                ],
            });
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, output.size());
            queue.submit([encoder.finish()]);
            let (sender, receiver) = std::sync::mpsc::channel();
            readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                sender.send(r).expect("callback");
            });
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("GPU");
            receiver.recv().expect("callback").expect("map");
            let data = readback
                .slice(..)
                .get_mapped_range()
                .expect("completed GPU readback range");
            let samples: &[[f32; 4]] = bytemuck::cast_slice(&data);
            for (channel, expected) in tint[..3].iter().enumerate() {
                for sample in &samples[..1] {
                    assert!(
                        (sample[channel] - expected * 2.0).abs() < 2e-4,
                        "tint {tint:?}: {samples:?}"
                    );
                }
            }
            assert!(
                (samples[2][0] - 2.0).abs() < 2e-4,
                "UCW changed: {samples:?}"
            );
            if tint[3] > 0.0 {
                assert_eq!(samples[2][1], 7.0, "spatial reuse rejuvenated old radiance");
            }
            assert_eq!(samples[2][2], 0.0, "expired history still has confidence");
            assert_eq!(samples[2][3], 0.0, "expired history still emits light");
            for value in &samples[1][..3] {
                assert!((*value - 1.0).abs() < 2e-4, "endpoint changed: {samples:?}");
            }
            assert_eq!(
                samples[4],
                [2.0, 1.0, 15.0, 15.0],
                "GI storage layout or payload changed"
            );
            assert_eq!(samples[5][0], 0.0, "empty normal acquired a direction");
            assert!(
                samples[5][1] <= 0.0011,
                "octahedral direction error: {samples:?}"
            );
            assert_eq!(samples[5][2], 1.0, "south pole collided with empty history");
            assert_eq!(samples[5][3], if regional { 123456.125 } else { 0.0 });
            if regional {
                assert!(
                    samples[3][0] >= samples[3][1] - 1e-5,
                    "lost canonical support: {samples:?}"
                );
                assert!(
                    samples[3][0] >= samples[3][2] - 1e-5,
                    "lost reused support: {samples:?}"
                );
                assert_eq!(samples[3][3], 0.0, "empty support not initialized");
            }
            drop(data);
            readback.unmap();
        }
    });
}
