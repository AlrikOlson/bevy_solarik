//! Read the buffers actually consumed by the draws and the BLAS, after GPU completion.
use super::{CameraRun, Renderer};
use crate::Result;
use bevy::{
    core_pipeline::prepass::ViewPrepassTextures,
    mesh::VertexAttributeValues,
    prelude::*,
    render::{
        RenderApp,
        mesh::{PosedMesh3d, allocator::MeshAllocator},
    },
};
use serde_json::{Value, json};
use solarik_reference::scene::actor;
use std::{fs, path::Path, sync::mpsc};

impl Renderer {
    fn buffer_bytes(&self, buffer: &wgpu::Buffer, offset: u64, size: u64) -> Result<Vec<u8>> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("actor readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, offset, &staging, 0, size);
        self.queue.submit([encoder.finish()]);
        let (tx, rx) = mpsc::channel();
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
        self.device.poll(wgpu::PollType::wait_indefinitely())?;
        rx.recv()??;
        Ok(staging.slice(..).get_mapped_range()?.to_vec())
    }
    pub(super) fn check_actor_vertices(&self, frame: u32) -> Result<Value> {
        let world = self.app.world();
        let rig = world.resource::<actor::ActorRig>();
        let current = actor::control(world, actor::pose_time(frame))?;
        let prior = actor::control(world, actor::pose_time(frame.saturating_sub(1)))?;
        let render = self.app.sub_app(RenderApp).world();
        let allocator = render.resource::<MeshAllocator>();
        let mut checks = Vec::new();
        for (part, entity) in [rig.head, rig.sleeve].into_iter().enumerate() {
            let id = world
                .get::<PosedMesh3d>(entity)
                .ok_or("actor missing its resident mesh")?
                .0
                .id();
            let vertices = allocator
                .mesh_vertex_slice(&id)
                .ok_or("no resident actor vertices")?;
            let indices = allocator
                .mesh_index_slice(&id)
                .ok_or("no resident actor indices")?;
            let topology = self.buffer_bytes(
                indices.buffer,
                u64::from(indices.range.start) * 4,
                (indices.range.len() * 4) as u64,
            )?;
            let indices: Vec<_> = topology
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b) as usize)
                .collect();
            if !current[part]
                .indices()
                .ok_or("missing CPU triangles")?
                .iter()
                .eq(indices.iter().copied())
            {
                return Err("GPU actor triangle indices changed".into());
            }
            let packed = self.buffer_bytes(
                vertices.buffer,
                u64::from(vertices.range.start) * 80,
                (vertices.range.len() * 80) as u64,
            )?;
            let positions = |mesh: &Mesh| -> Result<Vec<Vec3>> {
                Ok(mesh
                    .attribute(Mesh::ATTRIBUTE_POSITION)
                    .and_then(VertexAttributeValues::as_float3)
                    .ok_or("no control positions")?
                    .iter()
                    .map(|p| Vec3::from_array(*p))
                    .collect())
            };
            let expected = positions(&current[part])?;
            let previous = positions(&prior[part])?;
            if expected.len() != vertices.range.len() {
                return Err("actor vertex count changed".into());
            }
            let mut errors = [0.0_f32; 2];
            for (i, v) in packed.as_chunks::<80>().0.iter().enumerate() {
                let read = |word: usize| f32::from_le_bytes(v.as_chunks::<4>().0[word]);
                for (sample, word, reference) in [(0, 0, expected[i]), (1, 16, previous[i])] {
                    let p = Vec3::new(read(word), read(word + 1), read(word + 2));
                    if !p.is_finite() {
                        return Err("nonfinite actor vertex".into());
                    }
                    errors[sample] = errors[sample].max(p.distance(reference));
                }
            }
            checks.push(json!({"part":(["face","sleeve"][part]),"vertices":expected.len(),"triangles":indices.len()/3,"max_position_error_m":errors[0],"max_previous_error_m":errors[1]}));
            if errors.iter().any(|&e| e > 0.0001) {
                return Err(format!("actor frame {frame} geometry disagrees: {checks:?}").into());
            }
        }
        Ok(json!(checks))
    }

    /// Copy sampled depth and velocity to a diagnostic buffer without changing
    /// the production prepass texture usages or the measured frame.
    pub(super) fn save_actor_motion(&self, run: &CameraRun, path: &Path) -> Result<()> {
        let render = self.app.sub_app(RenderApp).world();
        let views = render
            .get::<ViewPrepassTextures>(self.render_entity(run.camera).ok_or("missing actor view")?)
            .ok_or("missing prepass")?;
        let raw = self.device.wgpu_device();
        let shader = raw.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("actor depth and motion readback"),
            source: wgpu::ShaderSource::Wgsl(
                r"
@group(0) @binding(0) var depth: texture_depth_2d;
@group(0) @binding(1) var motion: texture_2d<f32>;
@group(0) @binding(2) var<storage,read_write> result: array<vec4f>;
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3u) {
    let size=textureDimensions(depth);
    if any(id.xy>=size) { return; }
    result[id.y*size.x+id.x]=vec4f(textureLoad(motion,id.xy,0).xy,textureLoad(depth,id.xy,0),1.);
}"
                .into(),
            ),
        });
        let pipeline = raw.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("actor motion check"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let size = u64::from(views.size.width) * u64::from(views.size.height) * 16;
        let result = raw.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let group = raw.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(
                        views.depth_only_view().ok_or("actor depth unavailable")?,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(
                        views
                            .motion_vectors_view()
                            .ok_or("actor motion unavailable")?,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: result.as_entire_binding(),
                },
            ],
        });
        let mut encoder = raw.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(
                views.size.width.div_ceil(8),
                views.size.height.div_ceil(8),
                1,
            );
        }
        self.queue.submit([encoder.finish()]);
        fs::write(path, self.buffer_bytes(&result, 0, size)?)?;
        Ok(())
    }
}
impl Renderer {
    pub(super) fn save_actor_visibility(&self, run: &CameraRun, path: &Path) -> Result<()> {
        use bevy::render::render_resource::PipelineCache;
        use bevy_solarik::scene::RaytracingSceneBindings;
        use wgpu::util::DeviceExt;
        let raw = self.device.wgpu_device();
        let world = self.app.sub_app(RenderApp).world();
        let scene = world.resource::<RaytracingSceneBindings>();
        let scene_layout = world
            .resource::<PipelineCache>()
            .get_bind_group_layout(&scene.bind_group_layout);
        let buffer_entry = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = raw.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[buffer_entry(0, true), buffer_entry(1, false)],
        });
        let pipeline_layout = raw.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&scene_layout), Some(&layout)],
            immediate_size: 0,
        });
        let shader = raw.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("actor silhouettes"),
            source: wgpu::ShaderSource::Wgsl(include_str!("actor_visibility.wgsl").into()),
        });
        let pipeline = raw.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let camera = self
            .app
            .world()
            .get::<GlobalTransform>(run.camera)
            .ok_or("missing camera")?;
        let bytes: Vec<u8> = camera
            .to_matrix()
            .to_cols_array()
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let parameters = raw.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: &bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let size = 320 * 180 * 4;
        let masks = raw.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let bindings = raw.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: parameters.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: masks.as_entire_binding(),
                },
            ],
        });
        let mut encoder = raw.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            let group = scene
                .bind_group
                .as_ref()
                .ok_or("missing published ray scene")?;
            pass.set_bind_group(0, &**group, &[]);
            pass.set_bind_group(1, &bindings, &[]);
            pass.dispatch_workgroups(40, 23, 1);
        }
        self.queue.submit([encoder.finish()]);
        fs::write(path, self.buffer_bytes(&masks, 0, size)?)?;
        Ok(())
    }
}
impl Renderer {
    fn sleeve_positions(&self, entity: Entity) -> Result<(bevy::asset::AssetId<Mesh>, Vec<Vec3>)> {
        let id = self
            .app
            .world()
            .get::<PosedMesh3d>(entity)
            .ok_or("missing drawn sleeve")?
            .0
            .id();
        let world = self.app.sub_app(RenderApp).world();
        let v = world
            .resource::<MeshAllocator>()
            .mesh_vertex_slice(&id)
            .ok_or("missing sleeve allocation")?;
        let bytes = self.buffer_bytes(
            v.buffer,
            u64::from(v.range.start) * 80,
            (v.range.len() * 80) as u64,
        )?;
        let positions = bytes
            .as_chunks::<80>()
            .0
            .iter()
            .map(|vertex| {
                let words = vertex.as_chunks::<4>().0;
                Vec3::new(
                    f32::from_le_bytes(words[0]),
                    f32::from_le_bytes(words[1]),
                    f32::from_le_bytes(words[2]),
                )
            })
            .collect();
        Ok((id, positions))
    }
    pub(super) fn actor_lifetimes(&mut self, run: &CameraRun) -> Result<Value> {
        use bevy::mesh::skinning::SkinnedMesh;
        use bevy_solarik::scene::{RaytracingMesh3d, RaytracingSceneBindings};
        let count = |r: &Self| {
            r.app
                .sub_app(RenderApp)
                .world()
                .resource::<RaytracingSceneBindings>()
                .debug
                .tlas_active
        };
        let sleeve = self.app.world().resource::<actor::ActorRig>().sleeve;
        let source = self
            .app
            .world()
            .get::<Mesh3d>(sleeve)
            .ok_or("missing authored sleeve")?
            .0
            .clone();
        actor::seek(self.app.world_mut(), 60)?;
        self.frame()?;
        self.frame()?;
        let initial = self.sleeve_positions(sleeve)?;
        let skin = self
            .app
            .world()
            .get::<SkinnedMesh>(sleeve)
            .ok_or("missing authored skin")?
            .clone();
        let mut incomplete = skin.clone();
        incomplete.joints[1] = Entity::PLACEHOLDER;
        self.app.world_mut().entity_mut(sleeve).insert(incomplete);
        actor::seek(self.app.world_mut(), 90)?;
        self.frame()?;
        if self.sleeve_positions(sleeve)? != initial || count(self) != run.mesh_count {
            return Err("missing joint retired the drawable pose".into());
        }
        self.app.world_mut().entity_mut(sleeve).insert(skin);
        self.frame()?;
        let resumed = self.sleeve_positions(sleeve)?;
        if resumed.0 != initial.0 || resumed.1 == initial.1 {
            return Err("reinserted joint failed to update the existing sleeve".into());
        }
        let mesh = self
            .app
            .world_mut()
            .resource_mut::<Assets<Mesh>>()
            .remove(source.id())
            .ok_or("missing replacement source")?;
        actor::seek(self.app.world_mut(), 30)?;
        for _ in 0..3 {
            self.frame()?;
            if self.sleeve_positions(sleeve)? != resumed || count(self) != run.mesh_count {
                return Err("missing replacement lost its predecessor".into());
            }
        }
        self.app
            .world_mut()
            .resource_mut::<Assets<Mesh>>()
            .insert(source.id(), mesh)?;
        let mut waited = 0;
        for _ in 0..8 {
            self.frame()?;
            if count(self) != run.mesh_count {
                return Err("replacement left a missing ray instance".into());
            }
            let value = self.sleeve_positions(sleeve)?;
            if value.0 != resumed.0 {
                break;
            }
            if value.1 != resumed.1 {
                return Err("predecessor changed before replacement was ready".into());
            }
            waited += 1;
        }
        let replacement = self.sleeve_positions(sleeve)?;
        if replacement.0 == resumed.0 || replacement.1 == resumed.1 {
            return Err("replacement failed to activate".into());
        }
        self.app
            .world_mut()
            .entity_mut(sleeve)
            .remove::<RaytracingMesh3d>();
        self.frame()?;
        if count(self) + 1 != run.mesh_count {
            return Err("removed ray component stayed in TLAS".into());
        }
        self.app
            .world_mut()
            .entity_mut(sleeve)
            .insert(RaytracingMesh3d(source));
        for _ in 0..8 {
            self.frame()?;
            if count(self) == run.mesh_count {
                break;
            }
        }
        let reinserted = self.sleeve_positions(sleeve)?;
        if count(self) != run.mesh_count || reinserted.1 != replacement.1 {
            return Err("reinserted actor lost its pose".into());
        }
        Ok(
            json!({"missing_joint_held":true,"joint_restored_in_same_allocation":true,"missing_source_held_frames":3,
            "prior_frames_during_upload":waited,"reinserted_vertices":reinserted.1.len(),"restored_instances":count(self)}),
        )
    }
}
