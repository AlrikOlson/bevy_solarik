//! The production subsurface walk in an analytic slab, against an independent
//! analog random walk on the CPU: reflected and transmitted energy and the
//! RMS radius of the reflected profile, per colour channel.
//!
//! The reference samples free flights with the channel's own extinction,
//! survives each scattering event with probability equal to the albedo, and
//! samples Henyey–Greenstein directions. It uses no guiding, no channel
//! mixing and no weights. Like the production model, it changes to the
//! isotropic similar medium after the tenth segment.
//!
//! A second test counts the rays one production walk traces in the studio
//! scene's three materials.
#![expect(
    clippy::print_stderr,
    reason = "The slab tests print each channel's energy and radius and each material's ray counts."
)]
#[path = "support/preprocess.rs"]
mod preprocess;
use bevy_solarik::subsurface::single_scattering_albedo;
use wgpu::util::DeviceExt;

const WALKS: u32 = 1 << 18;
const REFERENCE_WALKS: usize = 200_000;
const SIMILARITY_SEGMENTS: usize = 10;

struct Case {
    name: &'static str,
    colour: [f32; 3],
    radius: [f32; 3],
    anisotropy: f32,
    thickness: f32,
    incidence_degrees: f32,
    ior: f32,
}

const CASES: [Case; 3] = [
    Case {
        name: "thick, isotropic, normal incidence",
        colour: [0.80, 0.55, 0.30],
        radius: [1.0e-3, 0.6e-3, 0.35e-3],
        anisotropy: 0.0,
        thickness: 20.0e-3,
        incidence_degrees: 0.0,
        ior: 1.4,
    },
    Case {
        name: "thin, forward scattering, normal incidence",
        colour: [0.90, 0.70, 0.50],
        radius: [2.0e-3, 1.5e-3, 1.0e-3],
        anisotropy: 0.6,
        thickness: 1.5e-3,
        incidence_degrees: 0.0,
        ior: 1.4,
    },
    Case {
        name: "backward scattering, 60 degree incidence",
        colour: [0.60, 0.45, 0.30],
        radius: [0.8e-3, 0.5e-3, 0.3e-3],
        anisotropy: -0.3,
        thickness: 2.5e-3,
        incidence_degrees: 60.0,
        ior: 1.4,
    },
];

/// Reflected and transmitted fractions, the RMS exit radius of the reflected
/// light, and the standard errors of the two fractions.
#[derive(Debug, Clone, Copy, Default)]
struct Channel {
    reflected: f64,
    transmitted: f64,
    radius: f64,
    reflected_error: f64,
    transmitted_error: f64,
}

struct SplitMix(u64);
impl SplitMix {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn entry_direction(case: &Case) -> [f64; 3] {
    let theta = f64::from(case.incidence_degrees).to_radians();
    let eta = 1.0 / f64::from(case.ior);
    let sin_t = eta * theta.sin();
    [-sin_t, 0.0, -(1.0 - sin_t * sin_t).sqrt()]
}

fn scatter(d: [f64; 3], g: f64, rng: &mut SplitMix) -> [f64; 3] {
    let u = rng.next();
    let cosine = if g.abs() < 1e-3 {
        1.0 - 2.0 * u
    } else {
        let k = (1.0 - g * g) / (1.0 - g + 2.0 * g * u);
        (1.0 + g * g - k * k) / (2.0 * g)
    }
    .clamp(-1.0, 1.0);
    let sine = (1.0 - cosine * cosine).sqrt();
    let phi = core::f64::consts::TAU * rng.next();
    let helper = if d[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let t = cross(helper, d);
    let length = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
    let t = t.map(|c| c / length);
    let b = cross(d, t);
    core::array::from_fn(|i| sine * phi.cos() * t[i] + sine * phi.sin() * b[i] + cosine * d[i])
}

fn reference(case: &Case, channel: usize, seed: u64) -> Channel {
    let g = f64::from(case.anisotropy);
    let albedo = f64::from(single_scattering_albedo(
        case.colour[channel],
        case.anisotropy,
    ));
    let extinction = 1.0 / f64::from(case.radius[channel]);
    let scattering = extinction * albedo;
    let similar_scattering = scattering * (1.0 - g);
    let similar_extinction = extinction - scattering + similar_scattering;
    let thickness = f64::from(case.thickness);
    let mut rng = SplitMix(seed);
    let (mut reflected, mut transmitted, mut squared) = (0usize, 0usize, 0.0f64);
    for _ in 0..REFERENCE_WALKS {
        let mut p = [0.0f64; 3];
        let mut d = entry_direction(case);
        let mut segment = 0usize;
        loop {
            let similar = segment >= SIMILARITY_SEGMENTS;
            let (sigma_t, sigma_s) = if similar {
                (similar_extinction, similar_scattering)
            } else {
                (extinction, scattering)
            };
            let t = -(1.0 - rng.next()).ln() / sigma_t;
            let boundary = if d[2] > 0.0 {
                -p[2] / d[2]
            } else if d[2] < 0.0 {
                (-thickness - p[2]) / d[2]
            } else {
                f64::INFINITY
            };
            if t >= boundary {
                if d[2] > 0.0 {
                    reflected += 1;
                    let x = p[0] + boundary * d[0];
                    let y = p[1] + boundary * d[1];
                    squared += x * x + y * y;
                } else {
                    transmitted += 1;
                }
                break;
            }
            p = core::array::from_fn(|i| p[i] + t * d[i]);
            if rng.next() >= sigma_s / sigma_t {
                break;
            }
            segment += 1;
            let g_next = if segment >= SIMILARITY_SEGMENTS {
                0.0
            } else {
                g
            };
            d = scatter(d, g_next, &mut rng);
        }
    }
    let n = REFERENCE_WALKS as f64;
    let r = reflected as f64 / n;
    let t = transmitted as f64 / n;
    Channel {
        reflected: r,
        transmitted: t,
        radius: (squared / reflected.max(1) as f64).sqrt(),
        reflected_error: (r * (1.0 - r) / n).sqrt(),
        transmitted_error: (t * (1.0 - t) / n).sqrt(),
    }
}

fn shader() -> String {
    use wesl::syntax::GlobalDeclaration;
    let mut module = preprocess::selected_module(include_str!("../src/scene/subsurface.wesl"), &[]);
    module.global_directives.clear();
    // The fixture replaces the scene query; the exit resolution needs the scene.
    module.global_declarations.retain(|decl| match decl.node() {
        GlobalDeclaration::Function(f) => {
            !["walk_intersection", "subsurface_walk"].contains(&f.ident.name().as_str())
        }
        GlobalDeclaration::Struct(s) => s.ident.name().as_str() != "SubsurfaceExit",
        _ => true,
    });
    format!("{module}\n{}", include_str!("subsurface_walk_fixture.wgsl"))
}

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
}

impl Gpu {
    async fn new() -> Self {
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
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("production subsurface walk in a slab"),
            source: preprocess::wgsl(shader().into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("walk_slab"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self {
            device,
            queue,
            pipeline,
        }
    }

    fn walk(&self, case: &Case) -> Vec<[f32; 4]> {
        let theta = case.incidence_degrees.to_radians();
        let slab: [f32; 12] = [
            case.colour[0],
            case.colour[1],
            case.colour[2],
            case.anisotropy,
            1.0 / case.radius[0],
            1.0 / case.radius[1],
            1.0 / case.radius[2],
            case.thickness,
            theta.sin(),
            0.0,
            theta.cos(),
            case.ior,
        ];
        let uniform = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("slab"),
                contents: bytemuck::cast_slice(&slab),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let size = u64::from(WALKS) * 32;
        let exits = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("exits"),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: exits.as_entire_binding(),
                },
            ],
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(WALKS / 64, 1, 1);
        }
        self.queue.submit([encoder.finish()]);
        let (send, receive) = std::sync::mpsc::channel();
        wgpu::util::DownloadBuffer::read_buffer(
            &self.device,
            &self.queue,
            &exits.slice(..),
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

fn production(exits: &[[f32; 4]], channel: usize) -> Channel {
    let n = f64::from(WALKS);
    let (mut sums, mut squares) = ([0.0f64; 2], [0.0f64; 2]);
    let mut moment = 0.0f64;
    for pair in exits.as_chunks::<2>().0 {
        let [weight, position] = [pair[0], pair[1]];
        let side = match weight[3] {
            0.0 => 0,
            1.0 => 1,
            _ => continue,
        };
        let w = f64::from(weight[channel]);
        sums[side] += w;
        squares[side] += w * w;
        if side == 0 {
            moment += w * f64::from(position[0] * position[0] + position[1] * position[1]);
        }
    }
    let error = |side: usize| {
        let mean = sums[side] / n;
        ((squares[side] / n - mean * mean).max(0.0) / n).sqrt()
    };
    Channel {
        reflected: sums[0] / n,
        transmitted: sums[1] / n,
        radius: (moment / sums[0]).sqrt(),
        reflected_error: error(0),
        transmitted_error: error(1),
    }
}

#[test]
#[ignore = "requires a compute adapter; run separately from builds and captures"]
fn guided_walk_matches_an_analog_walk_in_slabs() {
    let gpu = futures_lite::future::block_on(Gpu::new());
    let mut failures = Vec::new();
    for (index, case) in CASES.iter().enumerate() {
        let exits = gpu.walk(case);
        for channel in 0..3 {
            let walk = production(&exits, channel);
            let truth = reference(case, channel, 17 + 3 * index as u64 + channel as u64);
            eprintln!(
                "{:<44} ch{channel}  R {:.4} / {:.4}  T {:.4} / {:.4}  rms radius {:.3} / {:.3} mm",
                case.name,
                walk.reflected,
                truth.reflected,
                walk.transmitted,
                truth.transmitted,
                walk.radius * 1e3,
                truth.radius * 1e3
            );
            let reflected_limit = 4.0 * walk.reflected_error.hypot(truth.reflected_error) + 1.0e-3;
            let transmitted_limit =
                4.0 * walk.transmitted_error.hypot(truth.transmitted_error) + 1.0e-3;
            if (walk.reflected - truth.reflected).abs() > reflected_limit {
                failures.push(format!("{} ch{channel} reflected", case.name));
            }
            if (walk.transmitted - truth.transmitted).abs() > transmitted_limit {
                failures.push(format!("{} ch{channel} transmitted", case.name));
            }
            if (walk.radius / truth.radius - 1.0).abs() > 0.03 {
                failures.push(format!("{} ch{channel} profile radius", case.name));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The studio scene's skin (from `subsurface_cases.json`), wax and marble, at
/// normal incidence. 40 mm stands for a half-space; the 7 mm skin slab is the ear.
const STUDIO: [Case; 5] = [
    Case {
        name: "skin, 40 mm",
        colour: [0.75, 0.48, 0.36],
        radius: [3.6e-3, 1.4e-3, 0.7e-3],
        anisotropy: 0.0,
        thickness: 40.0e-3,
        incidence_degrees: 0.0,
        ior: 1.4,
    },
    Case {
        name: "skin, 7 mm ear",
        colour: [0.75, 0.48, 0.36],
        radius: [3.6e-3, 1.4e-3, 0.7e-3],
        anisotropy: 0.0,
        thickness: 7.0e-3,
        incidence_degrees: 0.0,
        ior: 1.4,
    },
    Case {
        name: "wax, 40 mm",
        colour: [0.80, 0.70, 0.52],
        radius: [5.0e-3, 4.0e-3, 3.0e-3],
        anisotropy: 0.0,
        thickness: 40.0e-3,
        incidence_degrees: 0.0,
        ior: 1.45,
    },
    Case {
        name: "marble, 40 mm",
        colour: [0.83, 0.81, 0.77],
        radius: [0.46e-3, 0.38e-3, 0.33e-3],
        anisotropy: 0.0,
        thickness: 40.0e-3,
        incidence_degrees: 0.0,
        ior: 1.5,
    },
    Case {
        name: "marble x8, 40 mm",
        colour: [0.83, 0.81, 0.77],
        radius: [3.68e-3, 3.04e-3, 2.64e-3],
        anisotropy: 0.0,
        thickness: 40.0e-3,
        incidence_degrees: 0.0,
        ior: 1.5,
    },
];

#[test]
#[ignore = "requires a compute adapter; run separately from builds and captures"]
fn rays_per_walk_of_the_studio_materials() {
    const MAX_RAYS: f32 = 256.0;
    let gpu = futures_lite::future::block_on(Gpu::new());
    for case in &STUDIO {
        let exits = gpu.walk(case);
        let mut rays: Vec<f32> = exits.as_chunks::<2>().0.iter().map(|p| p[1][3]).collect();
        rays.sort_by(f32::total_cmp);
        let mean = rays.iter().map(|&r| f64::from(r)).sum::<f64>() / rays.len() as f64;
        let quantile = |q: f64| rays[((rays.len() - 1) as f64 * q) as usize];
        let capped = rays.iter().filter(|&&r| r >= MAX_RAYS).count() as f64 / rays.len() as f64;
        eprintln!(
            "{:<18} walk rays: mean {mean:.1}, median {}, p99 {}, at the {MAX_RAYS} cap {:.2}%",
            case.name,
            quantile(0.5),
            quantile(0.99),
            100.0 * capped
        );
        assert!(
            rays[0] >= 1.0 && *rays.last().unwrap() <= MAX_RAYS,
            "{}",
            case.name
        );
    }
}
