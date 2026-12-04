//! Compare native refit with full rebuild on the same actor vertices and rays.
//! Runs on an image-free device queue. Supply metal or vulkan and a new JSON output.
use bevy::{
    mesh::skinning::SkinnedMeshInverseBindposes,
    prelude::*,
    render::{renderer::try_initialize_headless_renderer, settings::WgpuSettings},
};
use serde_json::{Value, json};
use solarik_reference::scene::{self, Subject, actor};
use std::{error::Error, fs, path::Path, time::Instant};
use wgpu::{
    hal::{self, CommandEncoder as _, Device as _},
    util::DeviceExt,
};
type Result<T> = std::result::Result<T, Box<dyn Error>>;
const WIDTH: u32 = 320;
const HEIGHT: u32 = 180;
struct Workload {
    poses: Vec<Vec<u8>>,
    indices: Vec<u8>,
    count: u32,
}

fn workloads() -> Result<[Workload; 2]> {
    let mut world = World::new();
    world.init_resource::<Assets<Mesh>>();
    world.init_resource::<Assets<StandardMaterial>>();
    world.init_resource::<Assets<AnimationClip>>();
    world.init_resource::<Assets<AnimationGraph>>();
    world.init_resource::<Assets<SkinnedMeshInverseBindposes>>();
    scene::setup(&mut world, Subject::Actor)?;
    let mut work = [
        Workload {
            poses: vec![],
            indices: vec![],
            count: 0,
        },
        Workload {
            poses: vec![],
            indices: vec![],
            count: 0,
        },
    ];
    for frame in 0..121 {
        for (part, mesh) in actor::control(&world, actor::pose_time(frame))?
            .into_iter()
            .enumerate()
        {
            let w = &mut work[part];
            if frame == 0 {
                w.indices = mesh
                    .indices()
                    .ok_or("missing indices")?
                    .iter()
                    .flat_map(|n| (n as u32).to_le_bytes())
                    .collect();
                w.count = mesh.count_vertices() as u32;
            }
            let points = mesh
                .attribute(Mesh::ATTRIBUTE_POSITION)
                .and_then(|v| v.as_float3())
                .ok_or("missing positions")?;
            let mut vertices = Vec::with_capacity(points.len() * 80);
            for &p in points {
                for c in p {
                    vertices.extend(c.to_le_bytes());
                }
                vertices.extend_from_slice(&[0; 68]);
            }
            w.poses.push(vertices);
        }
    }
    Ok(work)
}

const TRACE: &str = r"
enable wgpu_ray_query;
@group(0) @binding(0) var scene: acceleration_structure;
@group(0) @binding(1) var<storage,read_write> depth:array<f32>;
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3u) {
    if id.x>=320u || id.y>=180u {return;}
    let xy=(vec2f(id.xy)+vec2f(0.5))/vec2f(320.,180.)*vec2f(1.20,1.12)-vec2f(.33,.43);
    var q:ray_query; rayQueryInitialize(&q,scene,RayDesc(0u,255u,0.001,5.,vec3f(xy,2.),vec3f(0.,0.,-1.)));
    while rayQueryProceed(&q) {}
    let hit=rayQueryGetCommittedIntersection(&q);
    depth[id.y*320u+id.x]=select(0.,hit.t,hit.kind!=RAY_QUERY_INTERSECTION_NONE);
}";

struct Geometry {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    blas: wgpu::Blas,
    flags: wgpu::AccelerationStructureFlags,
    vertex_count: u32,
    index_count: u32,
}
impl Geometry {
    fn entries<'a, B: hal::DynBuffer>(
        &self,
        vertices: Option<&'a B>,
        indices: Option<&'a B>,
    ) -> hal::AccelerationStructureEntries<'a, B> {
        hal::AccelerationStructureEntries::Triangles(vec![hal::AccelerationStructureTriangles {
            vertex_buffer: vertices,
            vertex_format: wgpu::VertexFormat::Float32x3,
            first_vertex: 0,
            vertex_count: self.vertex_count,
            vertex_stride: 80,
            indices: Some(hal::AccelerationStructureTriangleIndices {
                format: wgpu::IndexFormat::Uint32,
                buffer: indices,
                offset: 0,
                count: self.index_count,
            }),
            transform: None,
            flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
        }])
    }
    fn build<A: hal::Api>(
        &self,
        device: &wgpu::Device,
        scratch: &A::Buffer,
        refit: bool,
    ) -> Result<wgpu::CommandBuffer> {
        let mut encoder = device.create_command_encoder(&Default::default());
        // SAFETY: The isolated queue completed the preceding sample. The fixed index buffer,
        // geometry descriptor, counts, flags and allocation never change during this series.
        // Input buffers have been transitioned to BLAS input. All resources outlive submission.
        unsafe {
            let vertices = self
                .vertices
                .as_hal::<A>()
                .ok_or("vertex backend mismatch")?;
            let indices = self.indices.as_hal::<A>().ok_or("index backend mismatch")?;
            let mut owned = self.blas.clone();
            let blas = owned.as_hal::<A>().ok_or("BLAS backend mismatch")?;
            let entries = self.entries(Some(&*vertices), Some(&*indices));
            encoder.as_hal_mut::<A, _, _>(|raw| -> Result<()> {
                let raw = raw.ok_or("encoder backend mismatch")?;
                raw.place_acceleration_structure_barrier(hal::AccelerationStructureBarrier {
                    usage: hal::StateTransition {
                        from: hal::AccelerationStructureUses::BUILD_INPUT,
                        to: hal::AccelerationStructureUses::BUILD_OUTPUT,
                    },
                });
                raw.build_acceleration_structures(
                    1,
                    [hal::BuildAccelerationStructureDescriptor {
                        entries: &entries,
                        mode: if refit {
                            hal::AccelerationStructureBuildMode::Update
                        } else {
                            hal::AccelerationStructureBuildMode::Build
                        },
                        flags: self.flags,
                        source_acceleration_structure: refit.then_some(&*blas),
                        destination_acceleration_structure: &*blas,
                        scratch_buffer: scratch,
                        scratch_buffer_offset: 0,
                    }],
                );
                raw.place_acceleration_structure_barrier(hal::AccelerationStructureBarrier {
                    usage: hal::StateTransition {
                        from: hal::AccelerationStructureUses::BUILD_OUTPUT,
                        to: hal::AccelerationStructureUses::BUILD_INPUT,
                    },
                });
                Ok(())
            })?;
            encoder.mark_acceleration_structures_built([&self.blas], []);
        }
        Ok(encoder.finish())
    }
}
fn run<A: hal::Api>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    work: &Workload,
    refit: bool,
    baseline: &mut Vec<Vec<f32>>,
) -> Result<Value> {
    let start = Instant::now();
    let mut flags = wgpu::AccelerationStructureFlags::PREFER_FAST_BUILD;
    if refit {
        flags |= wgpu::AccelerationStructureFlags::ALLOW_UPDATE;
    }
    let index_count = (work.indices.len() / 4) as u32;
    let size = wgpu::BlasTriangleGeometrySizeDescriptor {
        vertex_format: wgpu::VertexFormat::Float32x3,
        vertex_count: work.count,
        index_format: Some(wgpu::IndexFormat::Uint32),
        index_count: Some(index_count),
        flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
    };
    let geometry = Geometry {
        vertices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mutable pose"),
            contents: &work.poses[0],
            usage: wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::COPY_DST,
        }),
        indices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("immutable topology"),
            contents: &work.indices,
            usage: wgpu::BufferUsages::BLAS_INPUT,
        }),
        blas: device.create_blas(
            &wgpu::CreateBlasDescriptor {
                label: Some("actor benchmark"),
                flags,
                update_mode: wgpu::AccelerationStructureUpdateMode::Build,
            },
            wgpu::BlasGeometrySizeDescriptors::Triangles {
                descriptors: vec![size],
            },
        ),
        flags,
        vertex_count: work.count,
        index_count,
    };
    let mut tlas = device.create_tlas(&wgpu::CreateTlasDescriptor {
        label: None,
        max_instances: 1,
        flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
        update_mode: wgpu::AccelerationStructureUpdateMode::Build,
    });
    tlas[0] = Some(wgpu::TlasInstance::new(
        &geometry.blas,
        [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.],
        0,
        255,
    ));
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(TRACE.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let byte_count = u64::from(WIDTH * HEIGHT) * 4;
    let allocate = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: byte_count,
            usage,
            mapped_at_creation: false,
        })
    };
    let depth = allocate(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let staging = allocate(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
    let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: tlas.as_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: depth.as_entire_binding(),
            },
        ],
    });
    // SAFETY: Only the scratch allocation is owned by the probe. Size and usages come
    // from this device for the exact descriptor. Release follows the final device fence.
    let (scratch, bytes) = unsafe {
        let raw = device.as_hal::<A>().ok_or("wrong device backend")?;
        let v = geometry
            .vertices
            .as_hal::<A>()
            .ok_or("missing vertex buffer")?;
        let i = geometry
            .indices
            .as_hal::<A>()
            .ok_or("missing index buffer")?;
        let sizes = raw.get_acceleration_structure_build_sizes(
            &hal::GetAccelerationStructureBuildSizesDescriptor {
                entries: &geometry.entries::<A::Buffer>(Some(&*v), Some(&*i)),
                flags,
            },
        );
        let bytes = sizes
            .update_scratch_size
            .max(sizes.build_scratch_size)
            .max(256);
        (
            raw.create_buffer(&hal::BufferDescriptor {
                label: Some("actor BLAS scratch"),
                size: bytes,
                usage: wgpu::BufferUses::ACCELERATION_STRUCTURE_SCRATCH,
                memory_flags: hal::MemoryFlags::empty(),
            })?,
            bytes,
        )
    };
    let mut samples = Vec::new();
    let mut max_depth_error = 0.0_f32;
    let mut hits = 0usize;
    let mut cold_ms = 0.;
    for (frame, vertices) in work.poses.iter().enumerate() {
        queue.write_buffer(&geometry.vertices, 0, vertices);
        let mut upload = device.create_command_encoder(&Default::default());
        upload.transition_resources(
            [&geometry.vertices, &geometry.indices]
                .into_iter()
                .map(|b| wgpu::BufferTransition {
                    buffer: b,
                    state: wgpu::BufferUses::BOTTOM_LEVEL_ACCELERATION_STRUCTURE_INPUT,
                }),
            core::iter::empty(),
        );
        queue.submit([upload.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely())?;
        let clock = Instant::now();
        queue.submit([geometry.build::<A>(device, &scratch, refit && frame != 0)?]);
        device.poll(wgpu::PollType::wait_indefinitely())?;
        let build_ms = clock.elapsed().as_secs_f64() * 1000.;
        let mut top = device.create_command_encoder(&Default::default());
        top.build_acceleration_structures(&[], [&tlas]);
        queue.submit([top.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely())?;
        let clock = Instant::now();
        let mut cast = device.create_command_encoder(&Default::default());
        {
            let mut pass = cast.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bindings, &[]);
            pass.dispatch_workgroups(WIDTH.div_ceil(8), HEIGHT.div_ceil(8), 1);
        }
        queue.submit([cast.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely())?;
        let trace_ms = clock.elapsed().as_secs_f64() * 1000.;
        let mut copy = device.create_command_encoder(&Default::default());
        copy.copy_buffer_to_buffer(&depth, 0, &staging, 0, byte_count);
        queue.submit([copy.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device.poll(wgpu::PollType::wait_indefinitely())?;
        rx.recv()??;
        let values: Vec<f32> = staging
            .slice(..)
            .get_mapped_range()?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&v| f32::from_le_bytes(v))
            .collect();
        staging.unmap();
        hits += values.iter().filter(|&&x| x > 0.).count();
        if refit {
            for (&x, &y) in values.iter().zip(&baseline[frame]) {
                if (x == 0.) != (y == 0.) || !x.is_finite() || !y.is_finite() {
                    return Err(format!("ray hit mismatch at frame {frame}").into());
                }
                max_depth_error = max_depth_error.max((x - y).abs());
            }
        } else {
            baseline.push(values);
        }
        if frame == 0 {
            cold_ms = start.elapsed().as_secs_f64() * 1000.;
        }
        samples.push(json!({"frame":frame,"build_ms":build_ms,"trace_ms":trace_ms}));
    }
    // SAFETY: No submission remains in flight and no command buffer retains scratch.
    unsafe {
        device
            .as_hal::<A>()
            .ok_or("backend")?
            .destroy_buffer(scratch);
    }
    if hits == 0 || max_depth_error > 1e-4 {
        return Err("ray distances diverged".into());
    }
    Ok(
        json!({"native_operation":if refit{"refit"}else{"rebuild"},"vertices":work.count,"triangles":index_count/3,
        "rays_per_pose":WIDTH*HEIGHT,"intersections":hits,"max_depth_error_m":max_depth_error,"first_frame_including_setup_ms":cold_ms,"scratch_bytes":bytes,"samples":samples}),
    )
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 3 || Path::new(&args[2]).exists() {
        return Err("actor_blas metal|vulkan NEW_OUTPUT.json".into());
    }
    let backends = match args[1].as_str() {
        "metal" => wgpu::Backends::METAL,
        "vulkan" => wgpu::Backends::VULKAN,
        _ => return Err("unknown backend".into()),
    };
    let resources =
        futures_lite::future::block_on(try_initialize_headless_renderer(&WgpuSettings {
            backends: Some(backends),
            features: wgpu::Features::EXPERIMENTAL_RAY_QUERY,
            disabled_features: Some(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX),
            ..Default::default()
        }))?;
    let mut report = Vec::new();
    for (name, work) in ["face", "sleeve"].into_iter().zip(workloads()?) {
        let mut baseline = Vec::new();
        for refit in [false, true] {
            let mut r = match resources.2.backend {
                #[cfg(target_vendor = "apple")]
                wgpu::Backend::Metal => run::<hal::api::Metal>(
                    resources.0.wgpu_device(),
                    &resources.1,
                    &work,
                    refit,
                    &mut baseline,
                )?,
                #[cfg(any(not(target_vendor = "apple"), feature = "vulkan-portability"))]
                wgpu::Backend::Vulkan => run::<hal::api::Vulkan>(
                    resources.0.wgpu_device(),
                    &resources.1,
                    &work,
                    refit,
                    &mut baseline,
                )?,
                _ => return Err("requested backend unavailable in this build".into()),
            };
            r["part"] = json!(name);
            report.push(r);
        }
    }
    fs::write(
        &args[2],
        serde_json::to_vec_pretty(&json!({"adapter":resources.2.name,"backend":args[1],
       "timing":"Native BLAS encode, queue submission and completion. Trace covers 57,600 closest rays after separately rebuilding the TLAS. Readback is outside both intervals.","trials":report}))?,
    )?;
    Ok(())
}
