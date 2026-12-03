//! Render calibrated scattering weights to a floating-point image through the
//! production reference kernel and glossy path loop, with a unit-radiance sky.
#[path = "support/glossy_transport.rs"]
mod glossy_transport;
#[path = "support/preprocess.rs"]
mod preprocess;

#[path = "support/transport_capture.rs"]
mod transport_capture;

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
    let patches =
        PATCHES.map(|([r, g, b], bounces)| [r.to_bits(), g.to_bits(), b.to_bits(), bounces]);
    let (adapter, frames) = futures_lite::future::block_on(transport_capture::render(
        shader(),
        &["pathtrace", "glossy_control"],
        WIDTH,
        &patches,
        bevy_math::Mat4::IDENTITY,
        bevy_math::Vec3::ZERO,
        "SOLARIK_ROULETTE_CAPTURE",
    ));
    let mut failures = Vec::new();
    for frame in frames {
        check_patches(frame.entry, &frame.colors, &frame.visits, &mut failures);
    }
    assert!(failures.is_empty(), "{adapter}\n{}", failures.join("\n"));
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
