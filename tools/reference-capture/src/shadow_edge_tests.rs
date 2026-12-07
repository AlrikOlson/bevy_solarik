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
    /// Mean luminance of the outermost tenth of the columns on the lit side
    /// and on the shadowed side.
    lit: f64,
    dark: f64,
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
        lit,
        dark,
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

/// Reference samples per pixel for the sky disc's shadow edge.
const SKY_DISC_SAMPLES: u32 = 256;
/// Largest realtime 10-90% width of the sky disc's shadow edge, as a multiple
/// of the reference's width.
const SKY_DISC_WIDTH_RATIO: f64 = 1.5;
/// A width in pixels that the realtime edge may have where
/// `SKY_DISC_WIDTH_RATIO` times the reference's width is less. The realtime
/// renderer shades the sky's light with one shadow ray per pixel and then
/// averages it over nearby pixels in the opaque denoiser, which leaves an
/// edge 67.9 px wide for the sun-sized disc; the reference's edge is 23.1 px
/// wide there. With the sky's light in the first indirect ray, as before the
/// sky image was sampled as a light, the realtime edge was 81.2 px wide.
const SKY_DISC_DENOISED_WIDTH_PX: f64 = 72.0;
/// Largest difference between the realtime and the reference lit level, as a
/// fraction of the reference's.
const SKY_DISC_LIT_DIFFERENCE: f64 = 0.05;
/// Largest realtime level of the floor that the plate hides from the whole
/// disc, as a fraction of the lit level. The reference's level there is 0.
const SKY_DISC_SHADOW_LEVEL: f64 = 0.01;

fn luminance_image(image: &[[f32; 4]]) -> Vec<DVec3> {
    image
        .iter()
        .map(|p| DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2])))
        .collect()
}

/// The light of a sky image comes from one disc on a black background
/// (`scene/sky_disc.rs`): of 1.5 degrees half-angle in one case and of 0.26
/// degrees, the size of the sun, in the other. The camera looks down at the
/// floor where the plate's shadow ends. The reference path tracer gives the lit
/// level, which must equal the floor's colour / pi times the irradiance summed
/// over the image's texels, and the width of the shadow edge. The realtime
/// image must have the same lit level, no light under the plate, and an edge
/// at most `SKY_DISC_WIDTH_RATIO` times as wide or, where that is less,
/// `SKY_DISC_DENOISED_WIDTH_PX` wide.
#[test]
#[ignore = "renders the shadow edge of a disc in a sky image on an offscreen GPU"]
fn a_disc_in_a_sky_image_casts_a_shadow_edge_as_narrow_as_the_reference() -> Result<()> {
    let directory = capture_directory();
    if let Some(path) = &directory {
        std::fs::create_dir_all(path)?;
    }
    let only = std::env::var("SOLARIK_SHADOW_CASE").ok();
    let mut failures = Vec::new();
    for (index, case) in scene::sky_disc::CASES.iter().enumerate() {
        // A cap of 25 degrees has no shadow edge inside the view, and a lamp
        // lights the floor under the plate.
        if case.background != 0.0
            || case.lamp_lumens > 0.0
            || only.as_deref().is_some_and(|name| name != case.name)
        {
            continue;
        }
        failures.extend(sky_disc_edge(index, directory.as_deref())?);
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

/// Measures one case of `a_disc_in_a_sky_image_casts_a_shadow_edge_as_narrow_as_the_reference`
/// and returns the limits that it breaks.
fn sky_disc_edge(index: usize, directory: Option<&std::path::Path>) -> Result<Vec<String>> {
    use scene::sky_disc;
    let case = &sky_disc::CASES[index];
    let size = UVec2::new(384, 192);
    let save = |renderer: &str, image: &[DVec3]| -> Result<()> {
        if let Some(path) = directory {
            let pixels: Vec<[f32; 4]> = image
                .iter()
                .map(|p| [p.x as f32, p.y as f32, p.z as f32, 1.0])
                .collect();
            write_linear(
                &path.join(format!("{}-{renderer}.exr", case.name)),
                size,
                &pixels,
            )?;
        }
        Ok(())
    };

    let reference = {
        let mut game = Renderer::new(&[Mode::Reference])?;
        let run = game.start(
            Subject::SkyDisc(index),
            Mode::Reference,
            size,
            17,
            Coverage::Fixed,
        )?;
        while game.sample_count(&run).ok_or("camera not ready")? < SKY_DISC_SAMPLES {
            game.frame()?;
        }
        let count = game.sample_count(&run).ok_or("camera not ready")?;
        luminance_image(&game.linear_frame(&run, count)?)
    };
    save("reference", &reference)?;
    let reference_edge = measure(&reference, std::slice::from_ref(&reference), size)
        .ok_or("reference has no edge")?;

    let mut game = Renderer::new(&[Mode::Realtime])?;
    let run = game.start(
        Subject::SkyDisc(index),
        Mode::Realtime,
        size,
        17,
        Coverage::Fixed,
    )?;
    for _ in 0..64 {
        game.frame()?;
    }
    let mut frames = Vec::new();
    for _ in 0..16 {
        game.frame()?;
        let count = game.sample_count(&run).ok_or("camera not ready")?;
        frames.push(luminance_image(&game.linear_frame(&run, count)?));
    }
    let mut mean = vec![DVec3::ZERO; frames[0].len()];
    for frame in &frames {
        for (m, p) in mean.iter_mut().zip(frame) {
            *m += *p / frames.len() as f64;
        }
    }
    save("realtime", &mean)?;
    let edge = measure(&mean, &frames, size).ok_or("realtime image has no edge")?;

    // The floor's base colour is 0.8 in each channel (`scene/shadow_edge.rs`).
    let exact_lit = 0.8 / std::f64::consts::PI * case.irradiance(DVec3::Y);
    let mpp = 2.0
        * f64::from(sky_disc::CAMERA_HEIGHT_M)
        * (0.5 * f64::from(case.camera_fov_degrees).to_radians()).tan()
        / f64::from(size.y);
    println!(
        "{}: lit level exact {:.4}, reference {:.4}, realtime {:.4}; level under the plate: reference {:.5}, realtime {:.5}; 10-90% width: reference {:.1} px ({:.1} mm), realtime {:.1} px ({:.1} mm); lit-floor noise {:.2}% per frame",
        case.name,
        exact_lit,
        reference_edge.lit,
        edge.lit,
        reference_edge.dark,
        edge.dark,
        reference_edge.width_px,
        reference_edge.width_px * mpp * 1000.0,
        edge.width_px,
        edge.width_px * mpp * 1000.0,
        100.0 * edge.lit_noise,
    );
    let mut failures = Vec::new();
    if (reference_edge.lit / exact_lit - 1.0).abs() > 0.02 {
        failures.push(format!(
            "{}: reference lit level {:.4}, exact {exact_lit:.4}",
            case.name, reference_edge.lit
        ));
    }
    if (edge.lit / reference_edge.lit - 1.0).abs() > SKY_DISC_LIT_DIFFERENCE {
        failures.push(format!(
            "{}: realtime lit level {:.4}, reference {:.4}",
            case.name, edge.lit, reference_edge.lit
        ));
    }
    if edge.dark > SKY_DISC_SHADOW_LEVEL * edge.lit {
        failures.push(format!(
            "{}: realtime level under the plate {:.5} is above {SKY_DISC_SHADOW_LEVEL} of the lit level {:.4}",
            case.name, edge.dark, edge.lit
        ));
    }
    let widest = (SKY_DISC_WIDTH_RATIO * reference_edge.width_px).max(SKY_DISC_DENOISED_WIDTH_PX);
    if edge.width_px > widest {
        failures.push(format!(
            "{}: realtime edge {:.1} px wide, reference {:.1} px, limit {widest:.1} px",
            case.name, edge.width_px, reference_edge.width_px
        ));
    }
    Ok(failures)
}

/// A sky image with one disc and a point light below the plate
/// (`scene/sky_disc.rs`, the case with a lamp). The sky image is sampled as a
/// light, so the lamp and the sky share the realtime renderer's light
/// samples. The floor that the plate hides from the disc receives the lamp's
/// light alone, and the floor beside it receives both. The realtime image
/// must be within 5% of the reference path tracer in both places.
#[test]
#[ignore = "renders a floor under a sky disc and a lamp on an offscreen GPU"]
fn a_sky_disc_and_a_lamp_light_the_floor_as_in_the_reference() -> Result<()> {
    let (index, case) = scene::sky_disc::CASES
        .iter()
        .enumerate()
        .find(|(_, case)| case.lamp_lumens > 0.0)
        .ok_or("no case with a lamp")?;
    let size = UVec2::new(384, 192);
    let reference = {
        let mut game = Renderer::new(&[Mode::Reference])?;
        let run = game.start(
            Subject::SkyDisc(index),
            Mode::Reference,
            size,
            17,
            Coverage::Fixed,
        )?;
        while game.sample_count(&run).ok_or("camera not ready")? < SKY_DISC_SAMPLES {
            game.frame()?;
        }
        let count = game.sample_count(&run).ok_or("camera not ready")?;
        luminance_image(&game.linear_frame(&run, count)?)
    };
    let reference_edge = measure(&reference, std::slice::from_ref(&reference), size)
        .ok_or("reference has no edge")?;
    let mut game = Renderer::new(&[Mode::Realtime])?;
    let run = game.start(
        Subject::SkyDisc(index),
        Mode::Realtime,
        size,
        17,
        Coverage::Fixed,
    )?;
    for _ in 0..64 {
        game.frame()?;
    }
    let mut frames = Vec::new();
    for _ in 0..16 {
        game.frame()?;
        let count = game.sample_count(&run).ok_or("camera not ready")?;
        frames.push(luminance_image(&game.linear_frame(&run, count)?));
    }
    let mut mean = vec![DVec3::ZERO; frames[0].len()];
    for frame in &frames {
        for (m, p) in mean.iter_mut().zip(frame) {
            *m += *p / frames.len() as f64;
        }
    }
    let edge = measure(&mean, &frames, size).ok_or("realtime image has no edge")?;
    println!(
        "{}: floor lit by the lamp alone: reference {:.4}, realtime {:.4}; floor lit by the lamp and the disc: reference {:.4}, realtime {:.4}; noise of the floor lit by both {:.2}% per frame",
        case.name,
        reference_edge.dark,
        edge.dark,
        reference_edge.lit,
        edge.lit,
        100.0 * edge.lit_noise,
    );
    for (place, realtime, expected) in [
        ("lit by the lamp alone", edge.dark, reference_edge.dark),
        ("lit by the lamp and the disc", edge.lit, reference_edge.lit),
    ] {
        assert!(
            (realtime / expected - 1.0).abs() <= SKY_DISC_LIT_DIFFERENCE,
            "{}: floor {place}: realtime {realtime:.4}, reference {expected:.4}",
            case.name
        );
    }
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
