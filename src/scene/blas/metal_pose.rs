//! Native refit for one fixed-topology pose allocation. wgpu's public build
//! command currently performs a full rebuild even with `PreferUpdate`.
use bevy_render::{
    mesh::allocator::MeshBufferSlice,
    render_resource::{Buffer, BufferId},
    renderer::{RenderDevice, RenderQueue},
};
use wgpu::{
    hal::{self, CommandEncoder as _, Device as _, api::Metal},
    util::DeviceExt,
};

pub(super) struct MetalPose {
    // Private and immutable. No queue write or storage binding can modify topology.
    indices: wgpu::Buffer,
    scratch: Option<wgpu::Buffer>,
    previous: Option<(BufferId, u32)>,
}
/// One ordered submission for all fixed-topology updates in this game frame.
#[derive(Default)]
pub(super) struct MetalPoseBatch {
    commands: Option<wgpu::CommandEncoder>,
    inputs: Vec<BuildResources>,
}

struct BuildResources {
    vertices: Buffer,
    indices: wgpu::Buffer,
    _scratch: wgpu::Buffer,
    _blas: wgpu::Blas,
}

impl MetalPoseBatch {
    pub fn submit(self, device: &RenderDevice, queue: &RenderQueue) -> bool {
        if self.inputs.is_empty() {
            return false;
        }
        let mut transitions = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("posed BLAS input transitions"),
        });
        transitions.transition_resources(
            self.inputs
                .iter()
                .flat_map(|entry| [&*entry.vertices, &entry.indices])
                .map(|buffer| wgpu::BufferTransition {
                    buffer,
                    state: wgpu::BufferUses::BOTTOM_LEVEL_ACCELERATION_STRUCTURE_INPUT,
                }),
            core::iter::empty(),
        );
        let commands = self.commands.expect("a retained build has an encoder");
        queue.submit([transitions.finish(), commands.finish()]);
        // The raw commands use these buffers and structures through GPU completion.
        queue.on_submitted_work_done(move || drop(self.inputs));
        true
    }
}

pub(super) const FLAGS: wgpu::AccelerationStructureFlags =
    wgpu::AccelerationStructureFlags::PREFER_FAST_BUILD
        .union(wgpu::AccelerationStructureFlags::ALLOW_UPDATE);
impl MetalPose {
    #[expect(
        unsafe_code,
        reason = "Inspect the backend without taking ownership of its handle."
    )]
    pub fn new(device: &RenderDevice, indices: &[u32]) -> Option<Self> {
        let raw = device.wgpu_device();
        // SAFETY: The temporary read-only HAL guard is dropped before allocating.
        if !unsafe { raw.as_hal::<Metal>().is_some() } {
            return None;
        }
        Some(Self {
            indices: raw.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("immutable posed triangle indices"),
                contents: bytemuck::cast_slice(indices),
                usage: wgpu::BufferUsages::BLAS_INPUT,
            }),
            scratch: None,
            previous: None,
        })
    }
    pub fn invalidate(&mut self) {
        self.previous = None;
        self.scratch = None;
    }
    #[expect(
        unsafe_code,
        reason = "Metal exposes refit through wgpu HAL. This owner fixes indices, descriptor and submission order."
    )]
    pub fn encode(
        &mut self,
        device: &RenderDevice,
        batch: &mut MetalPoseBatch,
        blas: &mut wgpu::Blas,
        vertices: &MeshBufferSlice,
        size: &wgpu::BlasTriangleGeometrySizeDescriptor,
    ) -> Option<hal::AccelerationStructureBuildMode> {
        let raw = device.wgpu_device();
        let slot = (vertices.buffer.id(), vertices.range.start);
        let refit = self.previous == Some(slot);
        let mode = if refit {
            hal::AccelerationStructureBuildMode::Update
        } else {
            hal::AccelerationStructureBuildMode::Build
        };
        // Any unsuccessful encoding forces a complete build before a later refit.
        self.previous = None;
        // SAFETY: The three guards refer to this device. Each command uses one live allocation,
        // a fixed index buffer, equal triangle counts, flags and stride, and finite vertices.
        // A first build, opacity change or slab move always uses Build. Only the vertex values
        // can change between updates. The queue retains all inputs through completion below.
        unsafe {
            let v = vertices.buffer.as_hal::<Metal>()?;
            let i = self.indices.as_hal::<Metal>()?;
            let acceleration = blas.as_hal::<Metal>()?;
            let entries = hal::AccelerationStructureEntries::Triangles(vec![
                hal::AccelerationStructureTriangles {
                    vertex_buffer: Some(&*v),
                    vertex_format: size.vertex_format,
                    first_vertex: vertices.range.start,
                    vertex_count: size.vertex_count,
                    vertex_stride: super::super::pose::Vertex::STRIDE,
                    indices: Some(hal::AccelerationStructureTriangleIndices {
                        format: wgpu::IndexFormat::Uint32,
                        buffer: Some(&*i),
                        offset: 0,
                        count: size.index_count.unwrap_or(0),
                    }),
                    transform: None,
                    flags: size.flags,
                },
            ]);
            if self.scratch.is_none() {
                let device = raw.as_hal::<Metal>()?;
                let sizes = device.get_acceleration_structure_build_sizes(
                    &hal::GetAccelerationStructureBuildSizesDescriptor {
                        entries: &entries,
                        flags: FLAGS,
                    },
                );
                drop(device);
                self.scratch = Some(
                    raw.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("Metal pose build and refit scratch"),
                        size: sizes
                            .build_scratch_size
                            .max(sizes.update_scratch_size)
                            .max(256),
                        usage: wgpu::BufferUsages::STORAGE,
                        mapped_at_creation: false,
                    }),
                );
            }
            let scratch_buffer = self.scratch.as_ref()?;
            let scratch = scratch_buffer.as_hal::<Metal>()?;
            let commands = batch.commands.get_or_insert_with(|| {
                raw.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("native posed BLAS builds and refits"),
                })
            });
            let encoded = commands.as_hal_mut::<Metal, _, _>(|encoder| {
                let Some(encoder) = encoder else { return false };
                encoder.build_acceleration_structures(
                    1,
                    [hal::BuildAccelerationStructureDescriptor {
                        entries: &entries,
                        mode,
                        flags: FLAGS,
                        source_acceleration_structure: refit.then_some(&*acceleration),
                        destination_acceleration_structure: &*acceleration,
                        scratch_buffer: &*scratch,
                        scratch_buffer_offset: 0,
                    }],
                );
                true
            });
            if !encoded {
                return None;
            }
            drop(acceleration);
            commands.mark_acceleration_structures_built([&*blas], []);
            batch.inputs.push(BuildResources {
                vertices: vertices.buffer.clone(),
                indices: self.indices.clone(),
                _scratch: scratch_buffer.clone(),
                _blas: blas.clone(),
            });
        }
        self.previous = Some(slot);
        Some(mode)
    }
}
