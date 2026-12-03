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
    // At zero roughness the split-sum table represents the Schlick interface exactly.
    let brdf = include_str!("../src/scene/brdf.wesl").replace(
        "return textureSampleLevel(brdf_dfg_lut, brdf_dfg_lut_sampler, vec2<f32>(NdotV, perceptual_roughness), 0.0).rg;",
        "let f = pow(1.0-NdotV,5.0); return vec2f(1.0-f,f);"
    );
    let mut brdf = preprocess::selected_module(&brdf, &[]);
    brdf.global_directives.clear();
    [
        reference.to_string(),
        surface.to_string(),
        brdf.to_string(),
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

// Integral of 2 μ (1 − (1 − μ)^5) from μ to 1 for the diffuse exit interface.
fn diffuse_cap(mu: f64) -> f64 {
    let t = 1.0 - mu;
    1.0 - mu * mu - t.powi(6) / 3.0 + 2.0 * t.powi(7) / 7.0
}

// Hemispherical integral of isotropic GGX with correlated Smith visibility at normal view.
fn rough_specular_albedo(f0: f64) -> f64 {
    const BINS: usize = 8192;
    let a2 = 0.25_f64.powi(2);
    (0..BINS)
        .map(|i| {
            let mu = (i as f64 + 0.5) / BINS as f64;
            let h2 = (1.0 + mu) / 2.0;
            let d_times_pi = a2 / (1.0 + (a2 - 1.0) * h2).powi(2);
            let visibility = 0.5 / (mu + ((1.0 - a2) * mu * mu + a2).sqrt());
            let fresnel = f0 + (1.0 - f0) * (1.0 - h2.sqrt()).powi(5);
            2.0 * d_times_pi * visibility * fresnel * mu / BINS as f64
        })
        .sum()
}

fn oracle(metal: f64, lighting: usize, specular_only: bool) -> [f64; 3] {
    let (lower, upper) = match lighting {
        0 | ROUGH_SKY => (0.0, 1.0),
        4 => (0.4, 0.8),
        _ => (0.8, 1.0),
    };
    let diffuse = diffuse_cap(lower) - diffuse_cap(upper);
    BASE.map(|color| {
        let f0 = (1.0 - metal) * 0.04 + metal * color;
        let specular = if lighting == ROUGH_SKY {
            rough_specular_albedo(f0)
        } else if upper == 1.0 {
            f0
        } else {
            0.0
        };
        if specular_only {
            return specular;
        }
        specular + color * (1.0 - metal) * (1.0 - f0).powi(2) * diffuse
    })
}

fn density_oracle(metal: f64, rough: bool) -> [f64; 3] {
    let f0 = BASE.map(|color| (1.0 - metal) * 0.04 + metal * color);
    let reflected = f0[0] * 0.2126 + f0[1] * 0.7152 + f0[2] * 0.0722;
    let diffuse_probability = (1.0 - metal) * (1.0 - reflected);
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
        BASE[0] * (1.0 - metal) * (1.0 - f0[0]).powi(2) / pi + specular,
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
