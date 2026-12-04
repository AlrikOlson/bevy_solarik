//! Run the reference kernel with a calibrated sky and inspect both its film and its HDR output.
use super::{glossy_transport, preprocess};
use crate::pathtracer::prepare::PathtracerHistory;
use bevy_render::render_resource::BindGroupEntries;
use wgpu::util::DeviceExt;

pub const KERNEL: &str = include_str!("../../src/pathtracer/pathtracer.wesl");
pub type Pixel = [f32; 4];
pub type Capture = Vec<[Pixel; 2]>;

pub struct Scene {
    pub device: wgpu::Device,
    pub size: [u32; 2],
    queue: wgpu::Queue,
    has_sampling_uniform: bool,
    trace: wgpu::ComputePipeline,
    read: wgpu::ComputePipeline,
    target: wgpu::TextureView,
}

impl Scene {
    pub async fn new(
        size: [u32; 2],
        kernel: &str,
        defines: &[&str],
        panorama: Option<[u32; 2]>,
    ) -> Self {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = instance.request_adapter(&Default::default()).await.unwrap();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features: wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES,
                ..Default::default()
            })
            .await
            .unwrap();
        let mut reference = preprocess::selected_module(kernel, defines);
        reference.global_directives.clear();
        let mut fixture =
            preprocess::selected_module(include_str!("../path_roulette_fixture.wgsl"), &[]);
        let mut sky_function = String::new();
        if let Some([width, height]) = panorama {
            fixture.global_declarations.retain(|decl| !matches!(decl.node(),
                wesl::syntax::GlobalDeclaration::Function(f) if f.ident.name().as_str() == "sample_sky"));
            sky_function = format!(
                "const panorama_size = vec2u({width}u, {height}u);\n{}",
                include_str!("reference_panorama.wgsl")
            );
        }
        let absorption = glossy_transport::functions(
            include_str!("../../src/scene/brdf.wesl"),
            &[],
            &["has_zero_scattering"],
        );
        let shader = format!(
            "{reference}\n{}\n{absorption}\n{fixture}\n{sky_function}",
            glossy_transport::source(false)
        );
        let compute = |source, entry| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(entry),
                source,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let trace = compute(preprocess::wgsl(shader.into()), "pathtrace");
        let read = compute(
            wgpu::ShaderSource::Wgsl(
                r"
            @group(0) @binding(0) var film: texture_storage_2d<rgba32float, read>;
            @group(0) @binding(1) var hdr: texture_2d<f32>;
            @group(0) @binding(2) var<storage, read_write> pixels: array<vec4f>;
            @compute @workgroup_size(8, 8) fn inspect(@builtin(global_invocation_id) id: vec3u) {
                if any(id.xy >= textureDimensions(hdr)) { return; }
                let i = 2u * (id.x + id.y * textureDimensions(hdr).x);
                if all(id.xy < textureDimensions(film)) { pixels[i] = textureLoad(film, id.xy); }
                pixels[i+1u] = textureLoad(hdr, id.xy, 0);
            }"
                .into(),
            ),
            "inspect",
        );
        let target = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("two viewports"),
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        Self {
            device,
            size,
            has_sampling_uniform: kernel.contains("@group(1) @binding(3)"),
            queue,
            trace,
            read,
            target,
        }
    }

    pub fn sky_buffer(&self, radiance: &[[f32; 4]]) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("sky radiance"),
                contents: bytemuck::cast_slice(radiance),
                usage: wgpu::BufferUsages::STORAGE,
            })
    }

    pub fn sample(
        &self,
        history: &mut PathtracerHistory,
        viewport: [u32; 4],
        world_from_clip: bevy_math::Mat4,
        eye: bevy_math::Vec3,
        sky: &wgpu::Buffer,
        exposure: f32,
    ) {
        let buffer = |data: &[u8], usage| {
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: data,
                    usage,
                })
        };
        let mut camera = [0.0f32; 24];
        camera[..4].copy_from_slice(&viewport.map(|v| v as f32));
        camera[4..20].copy_from_slice(&world_from_clip.to_cols_array());
        camera[20..23].copy_from_slice(&eye.to_array());
        camera[23] = exposure;
        let uniform = buffer(bytemuck::cast_slice(&camera), wgpu::BufferUsages::UNIFORM);
        let visits = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ray counts"),
            size: u64::from(viewport[2] * viewport[3]) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let scene = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.trace.get_bind_group_layout(0),
            entries: &BindGroupEntries::sequential((
                sky.as_entire_binding(),
                visits.as_entire_binding(),
            )),
        });
        let mut entries = BindGroupEntries::sequential((
            &history.view,
            &self.target,
            uniform.as_entire_binding(),
        ))
        .to_vec();
        // Archived reference shaders predate the explicit first-sample uniform.
        if self.has_sampling_uniform {
            entries.push(wgpu::BindGroupEntry {
                binding: 3,
                resource: history.sampling_uniform().as_entire_binding(),
            });
        }
        let view = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.trace.get_bind_group_layout(1),
            entries: &entries,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.trace);
            pass.set_bind_group(0, &scene, &[]);
            pass.set_bind_group(1, &view, &[]);
            history.dispatch(&mut pass);
        }
        self.queue.submit([encoder.finish()]);
    }

    pub fn pixels(&self, film: &wgpu::TextureView) -> Capture {
        let storage = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("linear film and displayed HDR"),
            size: u64::from(self.size[0] * self.size[1] * 32),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.read.get_bind_group_layout(0),
            entries: &BindGroupEntries::sequential((
                film,
                &self.target,
                storage.as_entire_binding(),
            )),
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.read);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(self.size[0].div_ceil(8), self.size[1].div_ceil(8), 1);
        }
        self.queue.submit([encoder.finish()]);
        let (send, receive) = std::sync::mpsc::channel();
        wgpu::util::DownloadBuffer::read_buffer(
            &self.device,
            &self.queue,
            &storage.slice(..),
            move |result| {
                send.send(result).unwrap();
            },
        );
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let mapped = receive.recv().unwrap().unwrap();
        bytemuck::cast_slice(&mapped).to_vec()
    }
}
