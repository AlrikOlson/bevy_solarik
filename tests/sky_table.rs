//! Runs the sky table's shaders (`src/scene/sky_table.wesl` and
//! `sky_table_build.wesl`) and the realtime renderer's direction mixture
//! (`src/realtime/sky_sampling.wesl`) on a local GPU with skies whose
//! irradiance is known in closed form.
#[path = "support/preprocess.rs"]
mod preprocess;
use wgpu::util::DeviceExt;

/// Cells per edge of a cube face in this test.
const SIDE: u32 = 64;
/// Directions drawn per sky.
const SAMPLES: usize = 65_536;
/// Half-angle of the disc in radians: 1.5 degrees.
const DISC_HALF_ANGLE: f64 = 1.5 * core::f64::consts::PI / 180.0;
const DISC_RADIANCE: f64 = 4000.0;
const DISC_BACKGROUND: f64 = 0.05;

/// The disc's centre: on the edge between two cube faces, 44.8 degrees above
/// the horizon.
fn disc_direction() -> [f64; 3] {
    let length = (1.0f64 + 1.0 + 0.12 * 0.12).sqrt();
    [1.0 / length, 1.0 / length, 0.12 / length]
}

/// The world direction of the point (u, v) of a cube face, as
/// `cube_direction` of the shader computes it.
fn cube_direction(face: u32, u: f64, v: f64) -> [f64; 3] {
    let d = match face {
        0 => [1.0, -v, -u],
        1 => [-1.0, -v, u],
        2 => [u, 1.0, v],
        3 => [u, -1.0, -v],
        4 => [u, -v, 1.0],
        _ => [-u, -v, -1.0],
    };
    let length = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    [d[0] / length, d[1] / length, -d[2] / length]
}

/// For the disc sky of this test, whose radiance is constant inside each
/// cell of the table: the irradiance on a surface that faces +y, the share of
/// the sky's power that the cells inside the disc hold, and the variance of
/// the radiance over all directions divided by the square of its mean. Each
/// cell is summed over 8 x 8 points.
fn disc_sky() -> (f64, f64, f64) {
    let disc = disc_direction();
    let side = f64::from(SIDE);
    let (mut irradiance, mut bright, mut power, mut squares) = (0.0, 0.0, 0.0, 0.0);
    for face in 0..6 {
        for y in 0..SIDE {
            for x in 0..SIDE {
                let centre = cube_direction(
                    face,
                    (2.0 * f64::from(x) + 1.0) / side - 1.0,
                    (2.0 * f64::from(y) + 1.0) / side - 1.0,
                );
                let cosine = centre[0] * disc[0] + centre[1] * disc[1] + centre[2] * disc[2];
                let inside = cosine >= DISC_HALF_ANGLE.cos();
                let radiance = if inside {
                    DISC_RADIANCE
                } else {
                    DISC_BACKGROUND
                };
                for j in 0..8 {
                    for i in 0..8 {
                        let u = (f64::from(8 * x + i) + 0.5) / (4.0 * side) - 1.0;
                        let v = (f64::from(8 * y + j) + 0.5) / (4.0 * side) - 1.0;
                        let r2 = 1.0 + u * u + v * v;
                        let solid_angle = (0.25 / side) * (0.25 / side) / (r2 * r2.sqrt());
                        let direction = cube_direction(face, u, v);
                        irradiance += radiance * direction[1].max(0.0) * solid_angle;
                        power += radiance * solid_angle;
                        squares += radiance * radiance * solid_angle;
                        if inside {
                            bright += radiance * solid_angle;
                        }
                    }
                }
            }
        }
    }
    (
        irradiance,
        bright / power,
        4.0 * core::f64::consts::PI * squares / (power * power) - 1.0,
    )
}

#[test]
#[ignore = "runs the sky table shader on a local GPU"]
#[expect(
    clippy::print_stdout,
    reason = "the test prints the measured values next to the expected ones"
)]
fn sky_table_gpu() {
    futures_lite::future::block_on(async {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle().with_env());
        let adapter = instance
            .request_adapter(&Default::default())
            .await
            .expect("GPU adapter for the sky table");
        let info = adapter.get_info();
        println!("Sky table on {} ({:?})", info.name, info.backend);
        let (device, queue) = adapter
            .request_device(&Default::default())
            .await
            .expect("device");
        let disc = disc_direction();
        // The fixture supplies the sky, the luminance and the random numbers
        // that the production module imports.
        let fixture = format!(
            r#"
const PI: f32 = 3.141592653589793;
const DISC: vec3<f32> = vec3({:?}, {:?}, {:?});
const DISC_COSINE: f32 = {:?};
@group(0) @binding(0) var<storage> sky_case: u32;
@group(0) @binding(1) var<storage, read_write> output: array<vec4<f32>>;
fn sample_sky(d: vec3<f32>) -> vec3<f32> {{
    if sky_case == 0u {{ return vec3(0.0); }}
    if sky_case == 1u {{ return vec3(1.0); }}
    // Constant inside each cell of the table, as a cube image with one
    // texel per cell and no interpolation is.
    return vec3(select({:?}, {:?}, in_disc(d)));
}}
fn in_disc(d: vec3<f32>) -> bool {{
    let point = cube_point(d);
    let cell = min(vec2<u32>(max((point.uv + 1.0) * {:?}, vec2(0.0))), vec2({}u));
    let centre = cube_direction(point.face, (vec2<f32>(cell) + 0.5) * {:?} - 1.0);
    return dot(centre, DISC) >= DISC_COSINE;
}}
fn luminance(c: vec3<f32>) -> f32 {{ return dot(c, vec3(0.2126, 0.7152, 0.0722)); }}
// One texel of the sky image per cell of the table.
fn sky_texels() -> u32 {{ return {}u; }}
// The mixture asks whether the sky is sampled as a light; here it is not.
fn sky_light_share() -> f32 {{ return 0.0; }}
fn rand_f(rng: ptr<function, u32>) -> f32 {{
    *rng = *rng * 1664525u + 1013904223u;
    return f32(*rng >> 8u) / 16777216.0;
}}
// Cosine-distributed around +y, the only normal that the probe passes.
fn sample_cosine_hemisphere(n: vec3<f32>, rng: ptr<function, u32>) -> vec3<f32> {{
    let r = sqrt(rand_f(rng));
    let phi = 2.0 * PI * rand_f(rng);
    return vec3(r * cos(phi), sqrt(1.0 - r * r), r * sin(phi));
}}
"#,
            disc[0] as f32,
            disc[1] as f32,
            disc[2] as f32,
            DISC_HALF_ANGLE.cos() as f32,
            DISC_BACKGROUND as f32,
            DISC_RADIANCE as f32,
            0.5 * SIDE as f32,
            SIDE - 1,
            2.0 / SIDE as f32,
            SIDE,
        );
        // Two values per invocation. The first holds a direction drawn from
        // the table: the irradiance estimate for a surface that faces +y,
        // the cosine between the direction and the direction rebuilt from
        // its cube point, the density, and whether it lies in the disc. The
        // second holds the density of a direction that is uniform on the
        // sphere, the table's variance of the sky's luminance, the
        // irradiance estimate of a direction drawn from the mixture of the
        // table and the cosine lobe, and the irradiance estimate of a
        // direction that was drawn as a stored word and read back from it.
        let probe = r#"
@compute @workgroup_size(64)
fn probe(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= 65536u { return; }
    var rng = id.x * 747796405u + 2891336453u;
    var estimate = 0.0;
    var roundtrip = 1.0;
    var density = 0.0;
    var inside = 0.0;
    if sky_table_total() > 0.0 {
        let direction = sample_sky_table(&rng);
        density = sky_table_pdf(direction);
        estimate = sample_sky(direction).x * max(direction.y, 0.0) / density;
        let point = cube_point(direction);
        roundtrip = dot(cube_direction(point.face, point.uv), direction);
        inside = f32(in_disc(direction));
    }
    output[2u * id.x] = vec4(estimate, roundtrip, density, inside);
    let z = 1.0 - 2.0 * rand_f(&rng);
    let phi = 2.0 * PI * rand_f(&rng);
    let r = sqrt(max(1.0 - z * z, 0.0));
    let mixed = sample_sky_mixture(vec3(0.0, 1.0, 0.0), &rng);
    let mixture = sample_sky(mixed.direction).x * max(mixed.direction.y, 0.0) * mixed.inverse_pdf;
    var stored = 0.0;
    if sky_table_total() > 0.0 {
        let direction = sky_table_stored_direction(sample_sky_table_stored(&rng));
        stored = sample_sky(direction).x * max(direction.y, 0.0) / sky_table_pdf(direction);
    }
    output[2u * id.x + 1u] = vec4(sky_table_pdf(vec3(r * cos(phi), z, r * sin(phi))), sky_luminance_variance(), mixture, stored);
}
"#;
        // Imports belong before every declaration, and the fixture supplies
        // what the later modules import, so their import lines are left out.
        let without_imports = |text: &str| {
            text.lines()
                .filter(|line| !line.starts_with("import "))
                .collect::<Vec<_>>()
                .join("\n")
        };
        let source = format!(
            "{}\n{}\n{}\n{fixture}\n{probe}",
            include_str!("../src/scene/sky_table.wesl"),
            without_imports(include_str!("../src/scene/sky_table_build.wesl")),
            without_imports(include_str!("../src/realtime/sky_sampling.wesl")),
        );
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("the sky table's WGSL with analytic skies"),
            source: preprocess::wgsl(source.into()),
        });
        let rows = 6 * SIDE;
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (SAMPLES * 2 * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: output.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let storage_entry = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let input_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[storage_entry(0, true), storage_entry(1, false)],
        });
        // The build passes write the table as a storage texture. The probe
        // reads it as the production readers do.
        let build_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::ReadWrite,
                    format: wgpu::TextureFormat::R32Float,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            }],
        });
        let table_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 24,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let pipeline = |entry, second: &wgpu::BindGroupLayout| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&input_layout), Some(second)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let build_rows = pipeline("build_sky_table_rows", &build_layout);
        let build_marginal = pipeline("build_sky_table_marginal", &build_layout);
        let probe = pipeline("probe", &table_layout);

        let pi = core::f64::consts::PI;
        let (disc_irradiance, disc_share, disc_variance) = disc_sky();
        // End with the dark sky again: a table that keeps the sums of the
        // bright sky would still report light.
        for (case, sky, irradiance) in [
            (0u32, "dark sky", 0.0),
            (1, "uniform sky of radiance 1", pi),
            (2, "disc of 1.5 degrees and radiance 4,000", disc_irradiance),
            (0, "dark sky after the disc", 0.0),
        ] {
            // A new texture holds zeros: one row per row of cells, 6 rows of
            // sums over rows, 6 rows of squared sums and 1 row for the variance.
            let table = device
                .create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d {
                        width: SIDE,
                        height: rows + 13,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::R32Float,
                    usage: wgpu::TextureUsages::STORAGE_BINDING
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default());
            let build_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &build_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&table),
                }],
            });
            let table_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &table_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 24,
                    resource: wgpu::BindingResource::TextureView(&table),
                }],
            });
            let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::bytes_of(&case),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &input_layout,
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
                pass.set_bind_group(0, &group, &[]);
                pass.set_bind_group(1, &build_group, &[]);
                pass.set_pipeline(&build_rows);
                pass.dispatch_workgroups(rows.div_ceil(64), 1, 1);
                pass.set_pipeline(&build_marginal);
                pass.dispatch_workgroups(1, 1, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_bind_group(0, &group, &[]);
                pass.set_bind_group(1, &table_group, &[]);
                pass.set_pipeline(&probe);
                pass.dispatch_workgroups((SAMPLES as u32).div_ceil(64), 1, 1);
            }
            encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, output.size());
            queue.submit([encoder.finish()]);
            let (sender, receiver) = std::sync::mpsc::channel();
            readback
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| {
                    sender.send(result).expect("send map result");
                });
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("GPU finished");
            receiver.recv().expect("map callback").expect("map");
            let (mean, largest, inside, sphere, variance, mixture, stored) = {
                let data = readback
                    .slice(..)
                    .get_mapped_range()
                    .expect("completed GPU readback range");
                let values: &[[f32; 4]] = bytemuck::cast_slice(&data);
                let mut sum = 0.0;
                let mut largest = 0.0f64;
                let mut inside = 0.0;
                let mut sphere = 0.0;
                let mut mixture = 0.0;
                let mut stored = 0.0;
                let variance = f64::from(values[1][1]);
                for [drawn, uniform] in values.as_chunks::<2>().0 {
                    let (drawn, uniform) = (*drawn, *uniform);
                    assert!(
                        drawn.iter().chain(&uniform).all(|x| x.is_finite()),
                        "{sky}: {drawn:?} {uniform:?}"
                    );
                    assert!(
                        drawn[1] > 0.99999,
                        "{sky}: a direction and the direction of its cube point differ: {drawn:?}"
                    );
                    sum += f64::from(drawn[0]);
                    largest = largest.max(f64::from(drawn[0]));
                    inside += f64::from(drawn[3]);
                    sphere += f64::from(uniform[0]);
                    mixture += f64::from(uniform[2]);
                    stored += f64::from(uniform[3]);
                }
                let count = SAMPLES as f64;
                (
                    sum / count,
                    largest,
                    inside / count,
                    4.0 * pi * sphere / count,
                    variance,
                    mixture / count,
                    stored / count,
                )
            };
            readback.unmap();
            println!(
                "{sky}: irradiance {mean:.5} (expected {irradiance:.5}), largest sample {largest:.3}, share of directions in the disc {inside:.4}, density summed over the sphere {sphere:.4}, variance of the luminance {variance:.3}, irradiance from the mixture with the cosine lobe {mixture:.5}, irradiance from stored directions {stored:.5}"
            );
            if irradiance == 0.0 {
                assert_eq!(mean, 0.0, "{sky}: a table without light gave a sample");
                assert_eq!(mixture, 0.0, "{sky}: the mixture found light in a dark sky");
                assert_eq!(
                    stored, 0.0,
                    "{sky}: a stored direction found light in a dark sky"
                );
                assert_eq!(sphere, 0.0, "{sky}: a table without light has a density");
                assert_eq!(variance, 0.0, "{sky}: a table without light has a variance");
                continue;
            }
            assert!(
                (mean / irradiance - 1.0).abs() < 0.01,
                "{sky}: {SAMPLES} directions give {mean}; the irradiance is {irradiance}"
            );
            assert!(
                (mixture / irradiance - 1.0).abs() < 0.02,
                "{sky}: {SAMPLES} directions of the mixture give {mixture}; the irradiance is {irradiance}"
            );
            assert!(
                (stored / irradiance - 1.0).abs() < 0.01,
                "{sky}: {SAMPLES} stored directions give {stored}; the irradiance is {irradiance}"
            );
            // No single direction carries much more than the mean: the
            // density follows the brightness.
            assert!(
                largest < 8.0 * irradiance,
                "{sky}: the largest sample is {largest}; the irradiance is {irradiance}"
            );
            if case == 1 {
                // The density of a uniform sky is 1 / 4 pi in every
                // direction, so it sums to 1 over the sphere.
                assert!(
                    (sphere - 1.0).abs() < 0.01,
                    "{sky}: the density sums to {sphere} over the sphere"
                );
                assert!(
                    variance < 0.001,
                    "{sky}: a sky of one luminance has the variance {variance}"
                );
            } else {
                assert!(
                    (variance / disc_variance - 1.0).abs() < 0.01,
                    "{sky}: the table holds the variance {variance}; the sky's is {disc_variance}"
                );
                assert!(
                    (inside - disc_share).abs() < 0.01,
                    "{sky}: {inside} of the directions lie in the disc; its share of the sky's power is {disc_share}"
                );
            }
        }
    });
}
