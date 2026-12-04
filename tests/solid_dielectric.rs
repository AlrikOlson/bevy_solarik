//! Numerical checks on the smooth dielectric used by both production kernels.
#[path = "support/medium_containment.rs"]
mod medium_containment;
#[path = "support/preprocess.rs"]
mod preprocess;
#[test]
#[ignore = "requires a compute adapter"]
fn snell_fresnel_absorption_and_nested_interfaces() {
    futures_lite::future::block_on(async {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = instance
            .request_adapter(&Default::default())
            .await
            .expect("compute adapter");
        let (device, queue) = adapter
            .request_device(&Default::default())
            .await
            .expect("device");
        let program = concat!(
            include_str!("../src/scene/dielectric.wesl"),
            r"
@group(0) @binding(0) var<storage, read_write> result: array<vec4f>;
@compute @workgroup_size(1)
fn probe() {
    let n = vec3f(0, 0, 1);
    let wi = vec3f(0.5, 0, -sqrt(0.75));
    let glass = dielectric_interface(wi, n, 1.0, 1.5);
    let water = dielectric_interface(glass.transmitted, n, 1.5, 1.333);
    let back = dielectric_interface(-water.transmitted, -n, 1.333, 1.5);
    let air = dielectric_interface(back.transmitted, -n, 1.5, 1.0);
    result[0] = vec4f(glass.transmitted.x, water.transmitted.x, back.transmitted.x, air.transmitted.x);
    result[1] = vec4f(glass.fresnel, dielectric_interface(-n, n, 1.0, 1.5).fresnel,
        dielectric_interface(vec3f(0.8, 0, -0.6), n, 1.5, 1.0).fresnel,
        glass.radiance_scale * water.radiance_scale * back.radiance_scale * air.radiance_scale);
    result[2] = vec4f(medium_transmission(vec4f(0.69314718, 0.34657359, 0, 1.5), 2.0), 1);
}
"
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("solid dielectric controls"),
            source: wgpu::ShaderSource::Wgsl(program.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("probe"),
            compilation_options: Default::default(),
            cache: None,
        });
        let buffer = |usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 48,
                usage,
                mapped_at_creation: false,
            })
        };
        let output = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let readback = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: output.as_entire_binding(),
            }],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, 48);
        queue.submit([encoder.finish()]);
        readback.map_async(wgpu::MapMode::Read, .., |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let bytes = readback.get_mapped_range(..).unwrap();
        let measured: &[f32] = bytemuck::cast_slice(&bytes);
        let expected = [
            0.5 / 1.5,
            0.5 / 1.333,
            -0.5 / 1.5,
            -0.5,
            0.041522626,
            0.04,
            1.0,
            1.0,
            0.25,
            0.5,
            1.0,
            1.0,
        ];
        for (&actual, target) in measured.iter().zip(expected) {
            assert!(
                (actual - target).abs() < 2e-6,
                "measured {actual}, expected {target}"
            );
        }
    });
}
