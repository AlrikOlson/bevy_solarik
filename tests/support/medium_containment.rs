use super::preprocess;
use bevy_math::{Mat4, Quat, Vec3};
use bevy_mesh::{Mesh, VertexAttributeValues};
use bevy_render::{renderer::initialize_headless_renderer, settings::WgpuSettings};
use bevy_shape::Cuboid;
use wgpu::util::DeviceExt;

#[test]
#[ignore = "requires a headless ray-query adapter"]
fn nested_sparse_and_touching_instances_use_the_medium_on_each_side() {
    futures_lite::future::block_on(async {
        let resources = initialize_headless_renderer(&WgpuSettings {
            features: wgpu::Features::EXPERIMENTAL_RAY_QUERY,
            disabled_features: Some(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX),
            ..Default::default()
        })
        .await;
        let (gpu, queue) = (resources.0.wgpu_device(), resources.1);
        let mesh = Mesh::from(Cuboid::new(2.0, 2.0, 2.0));
        let Some(VertexAttributeValues::Float32x3(corners)) =
            mesh.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            panic!("cuboid vertex positions");
        };
        let vertices: Vec<[f32; 4]> = mesh
            .indices()
            .unwrap()
            .iter()
            .map(|i| Vec3::from_array(corners[i]).extend(1.0).to_array())
            .collect();
        let positions = gpu.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("outward-wound cuboid for optical boundaries"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::STORAGE,
        });
        let geometry = wgpu::BlasTriangleGeometrySizeDescriptor {
            vertex_format: wgpu::VertexFormat::Float32x3,
            vertex_count: vertices.len() as u32,
            index_format: None,
            index_count: None,
            flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
        };
        let blas = gpu.create_blas(
            &wgpu::CreateBlasDescriptor {
                label: None,
                flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                update_mode: wgpu::AccelerationStructureUpdateMode::Build,
            },
            wgpu::BlasGeometrySizeDescriptors::Triangles {
                descriptors: vec![geometry.clone()],
            },
        );
        let mut scene = gpu.create_tlas(&wgpu::CreateTlasDescriptor {
            label: None,
            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
            max_instances: 4,
        });
        let mut material_ids = [0u32; 42];
        let mut matrices = [Mat4::IDENTITY.to_cols_array(); 42];
        // The first two are nested. The third touches the outer body's +X
        // wall at x=2. The last has a mirrored, nonuniform transform.
        for (i, (slot, x, scale)) in [
            (2, 0.0, Vec3::splat(2.0)),
            (17, 0.0, Vec3::splat(0.7)),
            (25, 2.5, Vec3::splat(0.5)),
            (41, 5.0, Vec3::new(-0.75, 0.5, 1.25)),
        ]
        .into_iter()
        .enumerate()
        {
            let transform =
                Mat4::from_scale_rotation_translation(scale, Quat::IDENTITY, Vec3::X * x);
            matrices[slot] = transform.to_cols_array();
            material_ids[slot] = i as u32 + 1;
            let rows = transform.transpose().to_cols_array();
            scene[i] = Some(wgpu::TlasInstance::new(
                &blas,
                rows[..12].try_into().unwrap(),
                slot as u32,
                2 | (4 << i),
            ));
        }
        let ids = gpu.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sparse instance material IDs"),
            contents: bytemuck::cast_slice(&material_ids),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let transforms = gpu.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&matrices),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let mut encoder = gpu.create_command_encoder(&Default::default());
        encoder.build_acceleration_structures(
            &[wgpu::BlasBuildEntry {
                blas: &blas,
                geometry: wgpu::BlasGeometries::TriangleGeometries(vec![
                    wgpu::BlasTriangleGeometry {
                        size: &geometry,
                        vertex_buffer: &positions,
                        first_vertex: 0,
                        vertex_stride: 16,
                        index_buffer: None,
                        first_index: None,
                        transform_buffer: None,
                        transform_buffer_offset: None,
                    },
                ]),
            }],
            [&scene],
        );
        queue.submit([encoder.finish()]);

        let boundary =
            preprocess::selected_module(include_str!("../../src/scene/solid_boundary.wesl"), &[]);
        let mut scene_source = preprocess::selected_module(
            include_str!("../../src/scene/raytracing_scene_bindings.wesl"),
            &[],
        );
        scene_source.global_directives.clear();
        scene_source.global_declarations.retain(|decl| matches!(decl.node(),
            wesl::syntax::GlobalDeclaration::Function(f) if f.ident.name().as_str() == "ray_normal_matrix"));
        let source = format!(
            "{boundary}\n{scene_source}\n{}\n{}",
            include_str!("../../src/scene/dielectric.wesl"),
            include_str!("medium_containment.wgsl")
        );
        let shader = gpu.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("actual solid boundary and containment queries"),
            source: preprocess::wgsl(source.into()),
        });
        let pipeline = gpu.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &shader,
            entry_point: Some("probe"),
            compilation_options: Default::default(),
            cache: None,
        });
        let expected = [
            1.0, 1.52, 1.333, 1.52, 1.2, 1.7, 1.0, 1.52, 1.333, 1.2, 1.52, 1.0,
        ];
        let bytes = (2 * expected.len() * size_of::<f32>()) as u64;
        let buffer = |usage| {
            gpu.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: bytes,
                usage,
                mapped_at_creation: false,
            })
        };
        let output = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let readback = buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
        let bind = gpu.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::AccelerationStructure(&scene),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: positions.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: transforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: output.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: ids.as_entire_binding(),
                },
            ],
        });
        let mut encoder = gpu.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, bytes);
        queue.submit([encoder.finish()]);
        readback.map_async(wgpu::MapMode::Read, .., |r| r.unwrap());
        gpu.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let mapped = readback.get_mapped_range(..).unwrap();
        let measured: &[f32] = bytemuck::cast_slice(&mapped);
        for (i, (observed, target)) in measured
            .iter()
            .zip(expected.into_iter().cycle())
            .enumerate()
        {
            assert!(
                (observed - target).abs() < 1e-5,
                "probe {i}: {observed} versus {target}; all {measured:?}"
            );
        }
    });
}
