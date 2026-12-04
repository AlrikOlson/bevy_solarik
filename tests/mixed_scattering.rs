//! Analytic controls for a smooth coating and diffuse base under finite and infinite lights.
#[path = "support/glossy_transport.rs"]
mod glossy_transport;
#[path = "support/preprocess.rs"]
mod preprocess;
#[path = "support/transport_capture.rs"]
mod transport_capture;

use bevy_math::{Mat4, Vec3, Vec4};
use glossy_transport::functions;

const WIDTH: u32 = 4096;
const REPLICAS: usize = 8;
const METALS: [f32; 3] = [0.0, 0.5, 1.0];
const ROUGH_SKY: usize = 6;
const LIGHTS: [&str; 7] = [
    "unit sky",
    "mesh disk",
    "analytic disk",
    "analytic disk through a pane",
    "mesh annulus",
    "mesh disk through a pane",
    "rough unit sky",
];
const BASE: [f64; 3] = [0.8, 0.35, 0.12];

fn shader() -> String {
    let mut reference =
        preprocess::selected_module(include_str!("../src/pathtracer/pathtracer.wesl"), &[]);
    reference.global_directives.clear();
    let surface = include_str!("../src/realtime/surface_path.wesl")
        .replace("arrayLength(&light_sources)", "arrayLength(&patches)");
    let mut surface = preprocess::selected_module(&surface, &[]);
    surface.global_directives.clear();
    let mut brdf = preprocess::selected_module(include_str!("../src/scene/brdf.wesl"), &[]);
    brdf.global_directives.clear();
    [
        reference.to_string(),
        surface.to_string(),
        brdf.to_string(),
        include_str!("support/coating_fixture.wgsl").to_owned(),
        glossy_transport::source(false),
        functions(
            include_str!("../src/realtime/specular_gi.wesl"),
            &[],
            &["trace_primary_specular"],
        ),
        functions(
            include_str!("../src/scene/sampling.wesl"),
            &[],
            &[
                "ggx_vndf_pdf",
                "sample_ggx_vndf",
                "ggx_vndf_sample_invalid",
                "isnan",
                "power_heuristic",
                "balance_heuristic",
            ],
        ),
        functions(
            include_str!("../vendor/bevy_pbr/src/render/pbr_functions.wesl"),
            &[],
            &[
                "calculate_F0",
                "calculate_F0_dielectric",
                "calculate_diffuse_color",
            ],
        ),
        functions(
            include_str!("../vendor/bevy_pbr/src/render/pbr_lighting.wesl"),
            &[],
            &["D_GGX", "V_SmithGGXCorrelated", "specular_multiscatter"],
        ),
        functions(
            include_str!("../vendor/bevy_pbr/src/render/utils.wesl"),
            &[],
            &["rand_u", "rand_f", "rand_vec2f", "sample_cosine_hemisphere"],
        ),
        functions(
            include_str!("../vendor/bevy_render/src/maths.wesl"),
            &[],
            &["copysign", "orthonormalize"],
        ),
        include_str!("../src/gaussian_math.wesl").to_owned(),
        include_str!("../src/lommel_math.wesl").to_owned(),
        include_str!("mixed_scattering_fixture.wgsl").to_owned(),
    ]
    .join("\n")
}

fn dielectric(cosine: f64) -> f64 {
    let transmitted = (1.0 - (1.0 - cosine * cosine) / 2.25).sqrt();
    let rs = (cosine - 1.5 * transmitted) / (cosine + 1.5 * transmitted);
    let rp = (1.5 * cosine - transmitted) / (1.5 * cosine + transmitted);
    (rs * rs + rp * rp) / 2.0
}

fn mixed_fresnel(base: f64, metal: f64, cosine: f64) -> f64 {
    let conductor = base + (1.0 - base) * (1.0 - cosine).powi(5);
    (1.0 - metal) * dielectric(cosine) + metal * conductor
}

fn diffuse_cap(lower: f64, upper: f64) -> f64 {
    let step = (upper - lower) / 1024.0;
    (0..1024)
        .map(|i| {
            let mu = lower + (f64::from(i) + 0.5) * step;
            2.0 * mu * (1.0 - dielectric(mu)) * step
        })
        .sum()
}

// Hemispherical integral of isotropic GGX with correlated Smith visibility at normal view.
fn rough_specular_albedo(base: f64, metal: f64, lower_cosine: f64, upper_cosine: f64) -> f64 {
    const BINS: usize = 8192;
    let a2 = 0.25_f64.powi(2);
    (0..BINS)
        .map(|i| {
            let mu = lower_cosine + (upper_cosine - lower_cosine) * (i as f64 + 0.5) / BINS as f64;
            let h2 = (1.0 + mu) / 2.0;
            let d_times_pi = a2 / (1.0 + (a2 - 1.0) * h2).powi(2);
            let visibility = 0.5 / (mu + ((1.0 - a2) * mu * mu + a2).sqrt());
            let fresnel = mixed_fresnel(base, metal, h2.sqrt());
            2.0 * d_times_pi * visibility * fresnel * mu * (upper_cosine - lower_cosine)
                / BINS as f64
        })
        .sum()
}

fn oracle(metal: f64, lighting: usize, specular_only: bool) -> [f64; 3] {
    let (lower, upper) = match lighting {
        0 | ROUGH_SKY => (0.0, 1.0),
        4 => (0.4, 0.8),
        _ => (0.8, 1.0),
    };
    let diffuse = diffuse_cap(lower, upper) / diffuse_cap(0.0, 1.0);
    BASE.map(|color| {
        let f0 = (1.0 - metal) * 0.04 + metal * color;
        let specular = if lighting == ROUGH_SKY {
            rough_specular_albedo(color, metal, 0.0, 1.0)
        } else if upper == 1.0 {
            f0
        } else {
            0.0
        };
        if specular_only {
            return specular;
        }
        specular + color * (1.0 - metal) * 0.96 * diffuse
    })
}

fn density_oracle(metal: f64, rough: bool) -> [f64; 3] {
    let f0 = BASE.map(|color| (1.0 - metal) * 0.04 + metal * color);
    let base_luminance = BASE[0] * 0.2126 + BASE[1] * 0.7152 + BASE[2] * 0.0722;
    let diffuse = (1.0 - metal) * 0.96 * base_luminance;
    let reflected = (1.0 - metal) * 0.04 + metal * base_luminance;
    let diffuse_probability = diffuse / (diffuse + reflected);
    let pi = core::f64::consts::PI;
    let a2 = 0.25_f64.powi(2);
    let ggx_pdf = if rough {
        (1.0 + a2) / (4.0 * pi * a2)
    } else {
        0.0
    };
    let specular = if rough { f0[0] / (4.0 * pi * a2) } else { 0.0 };
    [
        ggx_pdf,
        diffuse_probability / pi + (1.0 - diffuse_probability) * ggx_pdf,
        BASE[0] * (1.0 - metal) * 0.96_f64.powi(2) / (diffuse_cap(0.0, 1.0) * pi) + specular,
    ]
}

#[test]
#[ignore = "requires a compute adapter with read-write RGBA32Float storage"]
fn mixed_scattering_gpu() {
    let mut patches = Vec::new();
    for metal in METALS {
        for light in 0..LIGHTS.len() {
            patches.extend([[metal.to_bits(), light as u32, 0, 0]; REPLICAS]);
        }
    }
    // Project each camera ray straight down onto the same point.
    let world_from_clip = Mat4::from_cols(
        Vec4::ZERO,
        Vec4::ZERO,
        Vec4::ZERO,
        Vec4::new(0.0, 0.0, -1.0, 1.0),
    );
    let (adapter, frames) = futures_lite::future::block_on(transport_capture::render(
        shader(),
        &[
            "pathtrace",
            "surface_control",
            "glossy_control",
            "primary_control",
            "density_control",
        ],
        WIDTH,
        &patches,
        world_from_clip,
        Vec3::new(0.0, 0.0, 0.5),
        "SOLARIK_MIXED_CAPTURE",
    ));
    let mut failures = Vec::new();
    let count = WIDTH as usize * REPLICAS;
    for frame in frames {
        assert!(
            frame.visits.iter().any(|hits| *hits > 0),
            "{} executed",
            frame.entry
        );
        for (case, samples) in frame.colors.chunks_exact(count).enumerate() {
            let metal = f64::from(METALS[case / LIGHTS.len()]);
            let light = case % LIGHTS.len();
            let density = frame.entry == "density_control";
            let expected = if density {
                density_oracle(metal, light == ROUGH_SKY)
            } else {
                oracle(metal, light, frame.entry == "primary_control")
            };
            let mut mean = [0.0; 3];
            for pixel in samples {
                for (sum, value) in mean.iter_mut().zip(pixel) {
                    *sum += f64::from(*value) / count as f64;
                }
            }
            let tolerance = if density { 0.00001 } else { 0.012 };
            if !mean
                .iter()
                .zip(expected)
                .all(|(a, b)| (a - b).abs() < tolerance)
            {
                failures.push(format!(
                    "{} metal {metal} {}: {mean:.5?}, expected {expected:.5?}",
                    frame.entry, LIGHTS[light]
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{adapter}\n{}", failures.join("\n"));
    if std::env::var_os("SOLARIK_MIXED_PREVIEW").is_some() {
        render_material_preview();
    }
}

// Rotating the environment around the surface normal preserves the diffuse integral.
// At this viewing angle the mirror ray sees either twice unit radiance or zero.
#[test]
#[ignore = "requires a compute adapter with read-write RGBA32Float storage"]
fn glossy_cache_preserves_direction_and_material() {
    let mut patches = Vec::new();
    for (relays, mode) in [(0, 0), (2, 0), (128, 0), (128, 1), (128, 3)] {
        for metallic in METALS {
            for sky in [0, 1] {
                patches.extend([[metallic.to_bits(), sky, relays, mode]; REPLICAS]);
            }
        }
    }
    // A real cosine-sampled first diffuse hit must trigger early termination at hit two.
    patches.extend([[0, 0, 0, 4]; REPLICAS]);
    let (adapter, frames) = futures_lite::future::block_on(transport_capture::render(
        shader(),
        &["cache_directional_control"],
        WIDTH,
        &patches,
        Mat4::IDENTITY,
        Vec3::new(0.0, 0.0, 0.5),
        "SOLARIK_CACHE_CAPTURE",
    ));
    let frame = &frames[0];
    let samples = WIDTH as usize * REPLICAS;
    let mut failures = Vec::new();
    for (case, pixels) in frame.colors.chunks_exact(samples).enumerate() {
        let [metal_bits, sky, relays, mode] = patches[case * REPLICAS];
        if mode == 4 {
            let reached = pixels.iter().filter(|p| p[0] == 2.0).count();
            assert!(reached > samples * 9 / 10);
            assert!(pixels.iter().all(|p| p[0] == 0.0 || p[0] == 2.0));
            continue;
        }
        let metallic = f64::from(f32::from_bits(metal_bits));
        let max_queries = frame.visits[case * samples..(case + 1) * samples]
            .iter()
            .max()
            .copied()
            .unwrap();
        let limit = match mode {
            1 => 8,  // Broad primary reflection.
            3 => 99, // A row of clear panes between mirrors.
            _ => 24,
        };
        let expected_queries = (relays + 2).min(limit);
        let rgb: [f64; 3] = core::array::from_fn(|c| {
            pixels.iter().map(|p| f64::from(p[c])).sum::<f64>() / samples as f64
        });
        let expected = BASE.map(|base| {
            if relays >= limit {
                return 0.0;
            }
            let fresnel = mixed_fresnel(base, metallic, 0.75_f64.sqrt());
            let diffuse = base * (1.0 - metallic) * (1.0 - dielectric(0.75_f64.sqrt()));
            diffuse + if sky == 0 { 2.0 * fresnel } else { 0.0 }
        });
        if max_queries != expected_queries
            || rgb.iter().zip(expected).any(|(x, y)| (x - y).abs() > 0.012)
        {
            failures.push(format!("relays {relays}, metallic {metallic}, sky {sky}: {rgb:.5?} vs {expected:.5?}; longest path {max_queries} vs {expected_queries}"));
        }
    }
    assert!(failures.is_empty(), "{adapter}\n{}", failures.join("\n"));
}

// Only the diffuse part uses the isotropic cell. The rough specular part still sees
// the finite light through its own NEE and continuation densities, including panes.
#[test]
#[ignore = "requires a compute adapter with read-write RGBA32Float storage"]
fn rough_cache_endpoint_owns_each_finite_light_once() {
    let mut patches = Vec::new();
    for metal in METALS {
        for light in 1..=5 {
            patches.extend([[metal.to_bits(), light, 0, 2]; REPLICAS]);
        }
    }
    let (adapter, frames) = futures_lite::future::block_on(transport_capture::render(
        shader(),
        &["cache_directional_control"],
        WIDTH,
        &patches,
        Mat4::IDENTITY,
        Vec3::new(0.0, 0.0, 0.5),
        "SOLARIK_CACHE_FINITE_CAPTURE",
    ));
    let count = WIDTH as usize * REPLICAS;
    for (case, pixels) in frames[0].colors.chunks_exact(count).enumerate() {
        let [metal_bits, source, _, _] = patches[case * REPLICAS];
        let metal = f64::from(f32::from_bits(metal_bits));
        let (lo, hi) = if source == 4 { (0.4, 0.8) } else { (0.8, 1.0) };
        for (channel, base) in BASE.into_iter().enumerate() {
            let diffuse = base * (1.0 - metal) * 0.96;
            let expected =
                diffuse * (hi * hi - lo * lo) + rough_specular_albedo(base, metal, lo, hi);
            let actual = pixels.iter().map(|p| f64::from(p[channel])).sum::<f64>() / count as f64;
            assert!(
                (expected - actual).abs() < 0.012,
                "{adapter} light {source} metallic {metal} channel {channel}: {actual} vs {expected}"
            );
        }
    }
}

fn render_material_preview() {
    let source = format!(
        "{}\n{}",
        shader(),
        include_str!("mixed_scattering_preview.wgsl")
    );
    let rows = [[0; 4]; 256];
    let (_, frames) = futures_lite::future::block_on(transport_capture::render(
        source,
        &["material_spheres"],
        768,
        &rows,
        Mat4::IDENTITY,
        Vec3::Z,
        "SOLARIK_MIXED_PREVIEW",
    ));
    assert!(
        frames[0]
            .colors
            .iter()
            .flatten()
            .all(|value| value.is_finite())
    );
}
