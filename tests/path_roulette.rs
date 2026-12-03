//! Render calibrated scattering weights to a floating-point image through the
//! production reference kernel and glossy path loop, with a unit-radiance sky.
#[path = "support/glossy_transport.rs"]
mod glossy_transport;
#[path = "support/preprocess.rs"]
mod preprocess;

use bevy_render::render_resource::BindGroupEntries;
use std::io::Write;
use wgpu::util::DeviceExt;

const WIDTH: u32 = 4096;
const PATCHES: [([f32; 3], u32); 6] = [
    ([4.0; 3], 1),
    ([8.0, 0.25, 0.0625], 1),
    ([0.125, 0.25, 0.5], 1),
    ([0.0, 0.0, 1.0], 1),
    ([0.0; 3], 1),
    ([1.0; 3], 3),
];

fn shader() -> String {
    let mut reference =
        preprocess::selected_module(include_str!("../src/pathtracer/pathtracer.wesl"), &[]);
    reference.global_directives.clear();
    let glossy = glossy_transport::source(false);
    let fixture = include_str!("path_roulette_fixture.wgsl");
    format!("{reference}\n{glossy}\n{fixture}")
}

#[test]
#[ignore = "requires a compute adapter with read-write RGBA32Float storage"]
fn path_roulette_gpu() {
    futures_lite::future::block_on(async {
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
            label: Some("path roulette radiant patches"),
            source: preprocess::wgsl(shader().into()),
        });

        let height = PATCHES.len() as u32;
        let pixels = u64::from(WIDTH * height);
        let image_bytes = pixels * 16;
        let size = wgpu::Extent3d {
            width: WIDTH,
            height,
            depth_or_array_layers: 1,
        };
        let patches =
            PATCHES.map(|([r, g, b], bounces)| [r.to_bits(), g.to_bits(), b.to_bits(), bounces]);
        let patch_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("known path weights"),
            contents: bytemuck::cast_slice(&patches),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let mut camera = [0.0f32; 24];
        camera[2] = WIDTH as f32;
        camera[3] = height as f32;
        camera[4..20].copy_from_slice(&bevy_math::Mat4::IDENTITY.to_cols_array());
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
        let mut failures = Vec::new();
        for entry in ["pathtrace", "glossy_control"] {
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
            let view_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(1),
                entries: &BindGroupEntries::sequential((
                    &accumulation.create_view(&Default::default()),
                    &hdr.create_view(&Default::default()),
                    view.as_entire_binding(),
                )),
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
                pass.dispatch_workgroups(WIDTH.div_ceil(8), height.div_ceil(8), 1);
            }
            encoder.copy_texture_to_buffer(
                accumulation.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(WIDTH * 16),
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
            capture(entry, colors);
            check_patches(entry, colors, counts, &mut failures);
        }
        assert!(
            failures.is_empty(),
            "{}\n{}",
            adapter.get_info().name,
            failures.join("\n")
        );
    });
}

fn check_patches(entry: &str, colors: &[[f32; 4]], counts: &[u32], failures: &mut Vec<String>) {
    for (row, &(weight, bounces)) in PATCHES.iter().enumerate() {
        let start = row * WIDTH as usize;
        let range = start..start + WIDTH as usize;
        let patch_counts = &counts[range.clone()];
        let mut mean = [0.0; 3];
        for color in &colors[range] {
            for (sum, value) in mean.iter_mut().zip(color) {
                *sum += f64::from(*value) / f64::from(WIDTH);
            }
        }
        // The glossy path terminates in a black cache at vertex three.
        let bounded = entry == "glossy_control" && bounces == 3;
        let expected = if bounded { [0.0; 3] } else { weight };
        let correct_mean = mean
            .iter()
            .zip(expected)
            .all(|(actual, expected)| (actual - f64::from(expected)).abs() < 0.001);
        let escaped = patch_counts
            .iter()
            .filter(|count| **count == bounces + 1)
            .count();
        let correct_visits = if bounded {
            patch_counts.iter().all(|count| *count == 3)
        } else if bounces == 3 {
            // Bright paths eventually face roulette in the unbounded integrator.
            (1..WIDTH as usize).contains(&escaped)
        } else {
            let peak = weight.into_iter().fold(0.0, f32::max);
            escaped == (peak.min(1.0) * WIDTH as f32) as usize
        };
        if !correct_mean || !correct_visits {
            failures.push(format!("{entry} weight {weight:?}, bounces {bounces}: mean {mean:?}, expected {expected:?}, escaped {escaped}/{WIDTH}"));
        }
    }
}

// Optional Portable Float Maps preserve the HDR controls before display conversion.
fn capture(entry: &str, colors: &[[f32; 4]]) {
    let Some(directory) = std::env::var_os("SOLARIK_ROULETTE_CAPTURE") else {
        return;
    };
    std::fs::create_dir_all(&directory).unwrap();
    let path = std::path::PathBuf::from(directory).join(format!("{entry}.pfm"));
    let mut file = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    write!(file, "PF\n{WIDTH} {}\n-1.0\n", PATCHES.len()).unwrap();
    for row in colors.as_chunks::<{ WIDTH as usize }>().0.iter().rev() {
        for color in row {
            for channel in &color[..3] {
                file.write_all(&channel.to_le_bytes()).unwrap();
            }
        }
    }
    file.flush().unwrap();
}
