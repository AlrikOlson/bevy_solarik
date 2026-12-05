//! Production analytic light ray intersections against independent geometric controls.
#[path = "support/preprocess.rs"]
mod preprocess;
use wgpu::util::DeviceExt;

fn shader_item<'a>(source: &'a str, declaration: &str) -> &'a str {
    let start = source.find(declaration).expect("production shader item");
    let body = start + source[start..].find('{').expect("body");
    let mut depth = 0;
    for (offset, ch) in source[body..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return &source[start..=body + offset];
                }
            }
            _ => {}
        }
    }
    panic!("unterminated shader item");
}

#[test]
#[ignore = "requires a compute adapter; run separately from builds and captures"]
fn analytic_lights_gpu() {
    futures_lite::future::block_on(async {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = instance
            .request_adapter(&Default::default())
            .await
            .expect("adapter");
        let (device, queue) = adapter
            .request_device(&Default::default())
            .await
            .expect("device");
        let sampling = include_str!("../src/scene/sampling.wesl");
        let types_start = sampling
            .find("struct ResolvedLightSample {")
            .expect("types");
        let types_end = sampling
            .find("struct LightContributionNoPdf {")
            .expect("types end");
        let mut source = sampling[types_start..types_end].to_owned();
        for name in ["analytic_light_radiance", "local_light_attenuation"] {
            source.push_str(shader_item(sampling, &format!("fn {name}(")));
        }
        let direct = include_str!("../src/realtime/analytic_direct.wesl");
        source.push_str(shader_item(direct, "struct DirectSample {"));
        source.push_str(shader_item(direct, "fn sample_sphere("));
        let maths = include_str!("../vendor/bevy_render/src/maths.wesl");
        source.push_str(shader_item(maths, "fn copysign("));
        source.push_str(shader_item(maths, "fn orthonormalize("));
        let vacuum = preprocess::select(include_str!("../src/scene/fog.wesl"), &["NO_FOG_VOLUMES"]);
        source.push_str(shader_item(&vacuum, "fn fog_transmission("));
        source.push_str(include_str!("analytic_lights_fixture.wgsl"));
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("production analytic lights"),
            source: preprocess::wgsl(source.into()),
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
            size: 32 * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: output.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        for scale in [0.1f32, 1.0, 10.0] {
            let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&[[scale, 0.0, 0.0, 0.0]]),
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
            // Center hit, miss, blocker, behind, inside/backface, spot on/off,
            // range cutoff, sun on/off/blocked, disabled ownership, additivity.
            let window = (1.0f32 - (4.5f32 / 100.0).powi(4)).powi(2);
            let expected = [
                2.0 * window,
                0.0,
                0.0,
                0.0,
                0.0,
                2.0 * window,
                0.0,
                0.0,
                3.0,
                0.0,
                0.0,
                0.0,
                2.0 * window + 3.0,
                0.0,
                2.0 * (1.0f32 - 0.9f32.powi(4)).powi(2),
                0.0,
            ];
            for (i, (sample, expected)) in samples.iter().zip(expected).enumerate() {
                for channel in &sample[..3] {
                    assert!(
                        (channel - expected).abs() < 2e-5,
                        "case {i} scale {scale}: {sample:?}, expected {expected}"
                    );
                }
            }
            // Integrating a uniform sphere against a facing receiver gives
            // π L (r / d)². A central blocker with half its angular sine removes
            // one quarter of that projected area. Exercise 256 stratified rays.
            for (i, value) in samples[16..].iter().enumerate() {
                let ratio = [0.6f32, 0.9995, 0.0001, 0.3][i % 4];
                if i >= 12 {
                    assert_eq!(*value, [0.0; 4], "inside sphere, spot or range exclusion");
                } else {
                    let irradiance = core::f32::consts::PI * 2.0 * ratio * ratio;
                    assert!(
                        (value[0] / irradiance - 1.0).abs() < 0.0001,
                        "{i} {value:?}"
                    );
                    assert!(
                        (value[1] / irradiance - 0.75).abs() < 0.005,
                        "{i} {value:?}"
                    );
                    assert!(value[2] < 0.004, "off-sphere shadow endpoint {i} {value:?}");
                    assert!(
                        value[3] <= 0.0001,
                        "backfacing emitter sample {i} {value:?}"
                    );
                }
            }
            if scale == 1.0
                && let Some(path) = std::env::var_os("SOLARIK_ANALYTIC_DISK_CAPTURE")
            {
                let rows = [(0.6, 16), (0.3, 19)].map(|(radius, i)| {
                    serde_json::json!({
                        "radius": radius, "distance": 1.0, "radiance": 2.0,
                        "open_irradiance": samples[i][0], "blocked_irradiance": samples[i][1],
                    })
                });
                std::fs::write(path, serde_json::to_vec_pretty(&rows).unwrap()).unwrap();
            }
            drop(data);
            readback.unmap();
        }
    });
}
