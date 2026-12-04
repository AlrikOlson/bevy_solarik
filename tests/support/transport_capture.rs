//! Dispatch production transport kernels with controlled scene inputs and read linear RGBA32F.
use super::preprocess;
use bevy_math::{Mat4, Vec3};
use bevy_render::render_resource::BindGroupEntries;
use std::io::Write;
use wgpu::util::DeviceExt;

pub struct Frame {
    pub entry: &'static str,
    pub colors: Vec<[f32; 4]>,
    pub visits: Vec<u32>,
}

pub async fn render(
    shader: String,
    entries: &[&'static str],
    width: u32,
    patches: &[[u32; 4]],
    world_from_clip: Mat4,
    eye: Vec3,
    capture_variable: &str,
) -> (String, Vec<Frame>) {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = instance
        .request_adapter(&Default::default())
        .await
        .expect("compute adapter");
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES,
            ..Default::default()
        })
        .await
        .expect("compute device");
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("controlled transport scene"),
        source: preprocess::wgsl(shader.into()),
    });

    let height = patches.len() as u32;
    let pixels = u64::from(width * height);
    let image_bytes = pixels * 16;
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let patch_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("scene controls"),
        contents: bytemuck::cast_slice(patches),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let mut camera = [0.0f32; 24];
    camera[2] = width as f32;
    camera[3] = height as f32;
    camera[4..20].copy_from_slice(&world_from_clip.to_cols_array());
    camera[20..23].copy_from_slice(&eye.to_array());
    camera[23] = 1.0; // fixed exposure
    let view = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("control camera"),
        contents: bytemuck::cast_slice(&camera),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let texture = |format| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    };
    let mut frames = Vec::new();
    for &entry in entries {
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        let accumulation = texture(wgpu::TextureFormat::Rgba32Float);
        let hdr = texture(wgpu::TextureFormat::Rgba16Float);
        let visits = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("intersection counts"),
            size: pixels * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let scene = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &BindGroupEntries::sequential((
                patch_buffer.as_entire_binding(),
                visits.as_entire_binding(),
            )),
        });
        let film_view = accumulation.create_view(&Default::default());
        let hdr_view = hdr.create_view(&Default::default());
        let mut entries =
            BindGroupEntries::sequential((&film_view, &hdr_view, view.as_entire_binding()))
                .to_vec();
        let restart = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("first reference sample"),
            contents: bytemuck::cast_slice(&[1u32, 0, 1, 0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        if entry == "pathtrace" {
            entries.push(wgpu::BindGroupEntry {
                binding: 3,
                resource: restart.as_entire_binding(),
            });
        }
        let view_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(1),
            entries: &entries,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("linear radiance and ray counts"),
            size: image_bytes + visits.size(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &scene, &[]);
            pass.set_bind_group(1, &view_group, &[]);
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        }
        encoder.copy_texture_to_buffer(
            accumulation.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width * 16),
                    rows_per_image: None,
                },
            },
            size,
        );
        encoder.copy_buffer_to_buffer(&visits, 0, &readback, image_bytes, visits.size());
        queue.submit([encoder.finish()]);
        let (send, receive) = std::sync::mpsc::channel();
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                send.send(result).expect("readback receiver");
            });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("GPU finished");
        receive.recv().unwrap().expect("readback mapped");
        let data = readback.slice(..).get_mapped_range().expect("mapped bytes");
        let (colors, counts) = data.split_at(image_bytes as usize);
        let colors: &[[f32; 4]] = bytemuck::cast_slice(colors);
        let counts: &[u32] = bytemuck::cast_slice(counts);
        capture(capture_variable, entry, width, height, colors);
        frames.push(Frame {
            entry,
            colors: colors.to_vec(),
            visits: counts.to_vec(),
        });
    }
    (adapter.get_info().name, frames)
}

// Optional Portable Float Maps preserve the HDR controls before display conversion.
fn capture(variable: &str, entry: &str, width: u32, height: u32, colors: &[[f32; 4]]) {
    let Some(directory) = std::env::var_os(variable) else {
        return;
    };
    std::fs::create_dir_all(&directory).unwrap();
    let path = std::path::PathBuf::from(directory).join(format!("{entry}.pfm"));
    let mut file = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    write!(file, "PF\n{width} {height}\n-1.0\n").unwrap();
    for row in colors.chunks_exact(width as usize).rev() {
        for color in row {
            for channel in &color[..3] {
                file.write_all(&channel.to_le_bytes()).unwrap();
            }
        }
    }
    file.flush().unwrap();
}
