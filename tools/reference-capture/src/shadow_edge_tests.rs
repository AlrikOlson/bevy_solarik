//! Measures how wide the denoised realtime renderer draws a sun shadow edge on
//! a rough diffuse floor, against the exact width. Run with
//! `cargo test --release -p solarik-reference --bins shadow_edge -- --ignored --nocapture`.
//!
//! The exact edge profile is the visible fraction of the sun disk past the
//! plate edge, averaged over each pixel's width. The 10-90% width is the
//! distance across the edge between 10% and 90% of the lit level. The test
//! also limits the largest difference between the rendered and the exact
//! profile, as a fraction of the lit level, which catches a penumbra whose
//! width is right but whose ends are pulled towards full light or shadow.
use super::*;
use crate::output::write_linear;
use bevy::math::DVec3;
use scene::shadow_edge::{CAMERA_HEIGHT_M, CASES, PLATE_HEIGHT_M};
use std::path::PathBuf;

const LUMA: DVec3 = DVec3::new(0.2126, 0.7152, 0.0722);
/// Allowed excess over the exact 10-90% width, in pixels.
const ALLOWED_EXCESS_PX: f64 = 2.0;
/// Largest allowed difference between the rendered and the exact profile,
/// as a fraction of the lit level.
const MAX_PROFILE_DIFFERENCE: f64 = 0.04;

/// Fraction of a uniform sun disk of full angle `disk` that a receiver sees
/// at `x` metres from the point under the plate edge, on the lit side for x > 0.
fn visible_fraction(x: f64, disk: f64) -> f64 {
    if disk <= 0.0 {
        return if x > 0.0 { 1.0 } else { 0.0 };
    }
    let s = ((x / f64::from(PLATE_HEIGHT_M)).atan() / (0.5 * disk)).clamp(-1.0, 1.0);
    1.0 - (s.acos() - s * (1.0 - s * s).sqrt()) / std::f64::consts::PI
}

/// Distance between the 10% and 90% crossings of a profile that rises from
/// 0 at the first entry to 1 at the last, in units of the sample spacing.
fn rise_width(profile: &[f64]) -> Option<f64> {
    let crossing = |level: f64| {
        let first = profile.iter().position(|v| *v >= level)?;
        if first == 0 {
            return Some(0.0);
        }
        let (a, b) = (profile[first - 1], profile[first]);
        Some(first as f64 - 1.0 + (level - a) / (b - a))
    };
    Some(crossing(0.9)? - crossing(0.1)?)
}

/// Exact profile at the pixel centres of `columns` pixels, each averaged
/// over its width, from the shadowed side to the lit side.
fn exact_profile(columns: usize, metres_per_pixel: f64, disk: f64) -> Vec<f64> {
    const SUBSAMPLES: usize = 64;
    (0..columns)
        .map(|i| {
            (0..SUBSAMPLES)
                .map(|k| {
                    let x = (i as f64 + (k as f64 + 0.5) / SUBSAMPLES as f64
                        - columns as f64 / 2.0)
                        * metres_per_pixel;
                    visible_fraction(x, disk)
                })
                .sum::<f64>()
                / SUBSAMPLES as f64
        })
        .collect()
}

struct Edge {
    width_px: f64,
    /// Normalized column profile from the shadowed side to the lit side.
    profile: Vec<f64>,
    /// Relative standard deviation of single frames on the lit floor.
    lit_noise: f64,
}

/// Normalized column profile of the middle half of the rows, ordered from
/// the shadowed side to the lit side, and the 10-90% width in pixels.
fn measure(mean: &[DVec3], frames: &[Vec<DVec3>], size: UVec2) -> Option<Edge> {
    let (w, h) = (size.x as usize, size.y as usize);
    let rows = h / 4..3 * h / 4;
    let mut profile: Vec<f64> = (0..w)
        .map(|i| rows.clone().map(|j| mean[j * w + i].dot(LUMA)).sum::<f64>() / rows.len() as f64)
        .collect();
    let band = (w / 10).max(4);
    let left = profile[..band].iter().sum::<f64>() / band as f64;
    let right = profile[w - band..].iter().sum::<f64>() / band as f64;
    if left > right {
        profile.reverse();
    }
    let (dark, lit) = (left.min(right), left.max(right));
    let normalized: Vec<f64> = profile.iter().map(|v| (v - dark) / (lit - dark)).collect();
    // Single-frame noise on the lit side, beyond the outermost tenth of the view.
    let lit_columns: Vec<usize> = if left > right {
        (0..band).collect()
    } else {
        (w - band..w).collect()
    };
    let mut relative = 0.0;
    let mut count = 0.0;
    for i in &lit_columns {
        for j in rows.clone() {
            let values: Vec<f64> = frames.iter().map(|f| f[j * w + i].dot(LUMA)).collect();
            let m = values.iter().sum::<f64>() / values.len() as f64;
            let var = values.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / values.len() as f64;
            if m > 0.0 {
                relative += var.sqrt() / m;
                count += 1.0;
            }
        }
    }
    Some(Edge {
        width_px: rise_width(&normalized)?,
        profile: normalized,
        lit_noise: relative / count,
    })
}

fn capture_directory() -> Option<PathBuf> {
    std::env::var_os("SOLARIK_SHADOW_CAPTURE").map(PathBuf::from)
}

#[test]
#[ignore = "renders a sun shadow edge on an offscreen GPU"]
fn denoised_sun_shadow_edges_stay_as_sharp_as_the_exact_edge() -> Result<()> {
    let directory = capture_directory();
    if let Some(path) = &directory {
        std::fs::create_dir_all(path)?;
    }
    let only = std::env::var("SOLARIK_SHADOW_CASE").ok();
    let mut failures = Vec::new();
    for (index, case) in CASES.iter().enumerate() {
        if only.as_deref().is_some_and(|name| name != case.name) {
            continue;
        }
        let size = UVec2::from_array(case.dimensions);
        let mut game = Renderer::new(&[Mode::Realtime])?;
        let run = game.start(
            Subject::ShadowEdge(index),
            Mode::Realtime,
            size,
            17,
            Coverage::Fixed,
        )?;
        for _ in 0..32 {
            game.frame()?;
        }
        let mut frames = Vec::new();
        for _ in 0..16 {
            game.frame()?;
            let count = game.sample_count(&run).ok_or("camera not ready")?;
            let image = game.linear_frame(&run, count)?;
            frames.push(
                image
                    .iter()
                    .map(|p| DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2])))
                    .collect::<Vec<_>>(),
            );
        }
        let mut mean = vec![DVec3::ZERO; frames[0].len()];
        for frame in &frames {
            for (m, p) in mean.iter_mut().zip(frame) {
                *m += *p / frames.len() as f64;
            }
        }
        if let Some(path) = &directory {
            let pixels: Vec<[f32; 4]> = mean
                .iter()
                .map(|p| [p.x as f32, p.y as f32, p.z as f32, 1.0])
                .collect();
            write_linear(&path.join(format!("{}.exr", case.name)), size, &pixels)?;
        }
        let mpp = f64::from(case.metres_per_pixel());
        let exact_columns = exact_profile(size.x as usize, mpp, f64::from(case.sun_disk_rad));
        let exact = rise_width(&exact_columns).ok_or("exact profile has no edge")?;
        let edge = measure(&mean, &frames, size).ok_or("rendered profile has no edge")?;
        let difference = edge
            .profile
            .iter()
            .zip(&exact_columns)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        println!(
            "{}: 10-90% width {:.2} px ({:.2} mm), exact {:.2} px ({:.2} mm), largest profile difference {:.3}, lit-floor noise {:.2}% per frame, camera {} m",
            case.name,
            edge.width_px,
            edge.width_px * mpp * 1000.0,
            exact,
            exact * mpp * 1000.0,
            difference,
            100.0 * edge.lit_noise,
            CAMERA_HEIGHT_M,
        );
        if edge.width_px > exact + ALLOWED_EXCESS_PX {
            failures.push(format!(
                "{}: edge {:.2} px wide, exact {:.2} px",
                case.name, edge.width_px, exact
            ));
        }
        if difference > MAX_PROFILE_DIFFERENCE {
            failures.push(format!(
                "{}: profile differs from the exact edge by {difference:.3} of the lit level",
                case.name
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

#[test]
fn the_exact_edge_widths_follow_the_sun_disk() {
    // A step averaged over one pixel rises from 10% to 90% within 0.8 pixel.
    let hard = rise_width(&exact_profile(64, 0.001, 0.0)).expect("edge");
    assert!((hard - 0.8).abs() < 0.02, "{hard}");
    // A uniform disk rises from 10% to 90% over 0.687 of the penumbra width
    // h * angle, which is 5.58 mm for the real sun 0.6 m below the plate.
    let sun = rise_width(&exact_profile(4096, 0.00001, 0.0093)).expect("edge") * 0.00001;
    assert!((sun - 0.687 * 0.6 * 0.0093).abs() < 0.00005, "{sun}");
}
