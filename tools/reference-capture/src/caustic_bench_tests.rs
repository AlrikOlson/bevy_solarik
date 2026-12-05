//! Compares sunlight focused by a glass lens and a glass ball with the light
//! tracer in `validation/caustic_lens.py`. Run with
//! `cargo test --release -p solarik-reference --bins caustic_bench -- --ignored --nocapture`.
//!
//! Each case renders three images of the same view: the full scene, the
//! scene with an empty focused-light field, and the table with the body
//! removed. (full - empty) / open is the light that reached the table through
//! the glass, in units of the open table's irradiance, the quantity that
//! `caustic_reference.json` holds.
use super::*;
use crate::output::write_linear;
use bevy::math::{DVec2, DVec3};
use bevy_solarik::realtime::graphics_debug::EmptyCausticField;
use scene::caustic_bench::{CausticBody, SPEC};
use serde::Deserialize;
use std::{collections::HashMap, fs, path::PathBuf};

#[derive(Deserialize)]
struct ReferenceFile {
    cases: HashMap<String, Measurement>,
}

#[derive(Deserialize, Debug, Clone)]
struct Measurement {
    power_m2: f64,
    centroid_m: [f64; 2],
    r50_m: f64,
    chromaticity_uv: [f64; 2],
    #[serde(skip)]
    power_rgb: [f64; 3],
    profile: Vec<f64>,
    /// Ring index around the centroid and luminance of each pixel in the window.
    #[serde(skip)]
    pixel_rings: Vec<Option<(usize, f64)>>,
}

const RING_M: f64 = 0.001;
const LUMA: [f64; 3] = [0.2126, 0.7152, 0.0722];

fn reference() -> ReferenceFile {
    serde_json::from_str(include_str!("../validation/caustic_reference.json"))
        .expect("validation/caustic_reference.json matches its schema")
}

/// The table point each pixel sees and the table area it covers, or `None`
/// for a pixel outside the measured window or one whose view passes the body.
fn table_pixels(case: usize, size: UVec2) -> Vec<Option<(DVec2, f64)>> {
    let (eye, target, fov) = SPEC.camera();
    let pose = Transform::from_translation(eye).looking_at(target, Vec3::Y);
    let (body, radius) = SPEC.body_bound(case);
    let half = f64::from(SPEC.measure.half_window_m);
    let tan = f64::from((0.5 * fov.to_radians()).tan());
    let aspect = f64::from(size.x) / f64::from(size.y);
    let eye = eye.as_dvec3();
    let rotation = pose.rotation.as_dquat();
    let hit = |i: f64, j: f64| {
        let x = (2.0 * i / f64::from(size.x) - 1.0) * tan * aspect;
        let y = (1.0 - 2.0 * j / f64::from(size.y)) * tan;
        let ray = rotation * DVec3::new(x, y, -1.0);
        let t = -eye.y / ray.y;
        (eye + ray * t, ray.normalize())
    };
    (0..size.y)
        .flat_map(|j| (0..size.x).map(move |i| (f64::from(i), f64::from(j))))
        .map(|(i, j)| {
            let (p, ray) = hit(i + 0.5, j + 0.5);
            if p.x.abs() > half || p.z.abs() > half {
                return None;
            }
            let to_body = body.as_dvec3() - eye;
            if (to_body - ray * to_body.dot(ray)).length() <= f64::from(radius) {
                return None;
            }
            let a = hit(i, j).0;
            let b = hit(i + 1.0, j).0;
            let c = hit(i, j + 1.0).0;
            let d = hit(i + 1.0, j + 1.0).0;
            let area = 0.5 * (d - a).cross(c - b).length();
            Some((DVec2::new(p.x, p.z), area))
        })
        .collect()
}

fn chromaticity(rgb: DVec3) -> [f64; 2] {
    let x = 0.4124 * rgb.x + 0.3576 * rgb.y + 0.1805 * rgb.z;
    let y = 0.2126 * rgb.x + 0.7152 * rgb.y + 0.0722 * rgb.z;
    let z = 0.0193 * rgb.x + 0.1192 * rgb.y + 0.9505 * rgb.z;
    let den = x + 15.0 * y + 3.0 * z;
    [4.0 * x / den, 9.0 * y / den]
}

fn measure(irradiance: &[DVec3], pixels: &[Option<(DVec2, f64)>], rings: usize) -> Measurement {
    let luma = DVec3::from_array(LUMA);
    let mut power = 0.0;
    let mut moment = DVec2::ZERO;
    let mut rgb = DVec3::ZERO;
    for (e, px) in irradiance.iter().zip(pixels) {
        if let Some((p, area)) = px {
            power += e.dot(luma) * area;
            moment += *p * e.dot(luma) * area;
            rgb += *e * *area;
        }
    }
    let centroid = moment / power;
    let mut by_radius: Vec<(f64, f64)> = irradiance
        .iter()
        .zip(pixels)
        .filter_map(|(e, px)| px.map(|(p, area)| (p.distance(centroid), e.dot(luma) * area)))
        .collect();
    by_radius.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut cumulative = 0.0;
    let r50 = by_radius
        .iter()
        .find(|(_, w)| {
            cumulative += w;
            cumulative >= 0.5 * power
        })
        .map_or(0.0, |(r, _)| *r);
    let mut sums = vec![0.0; rings];
    let mut areas = vec![0.0; rings];
    for (e, px) in irradiance.iter().zip(pixels) {
        if let Some((p, area)) = px {
            let ring = (p.distance(centroid) / RING_M) as usize;
            if ring < rings {
                sums[ring] += e.dot(luma) * area;
                areas[ring] += area;
            }
        }
    }
    Measurement {
        power_m2: power,
        centroid_m: centroid.to_array(),
        r50_m: r50,
        chromaticity_uv: chromaticity(rgb),
        power_rgb: rgb.to_array(),
        profile: sums
            .iter()
            .zip(&areas)
            .map(|(s, a)| if *a > 0.0 { s / a } else { 0.0 })
            .collect(),
        pixel_rings: irradiance
            .iter()
            .zip(pixels)
            .map(|(e, px)| px.map(|(p, _)| ((p.distance(centroid) / RING_M) as usize, e.dot(luma))))
            .collect(),
    }
}

/// Mean linear radiance over `frames` frames after `settle` frames.
fn settled(game: &mut Renderer, run: &CameraRun, settle: u32, frames: u32) -> Result<Vec<DVec3>> {
    for _ in 0..settle {
        game.frame()?;
    }
    let mut sum: Vec<DVec3> = Vec::new();
    for _ in 0..frames {
        game.frame()?;
        let count = game.sample_count(run).ok_or("camera not ready")?;
        let image = game.linear_frame(run, count)?;
        if sum.is_empty() {
            sum = vec![DVec3::ZERO; image.len()];
        }
        for (s, p) in sum.iter_mut().zip(&image) {
            *s += DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2]));
        }
    }
    Ok(sum.into_iter().map(|s| s / f64::from(frames)).collect())
}

fn save(directory: &Option<PathBuf>, name: &str, size: UVec2, image: &[DVec3]) -> Result<()> {
    if let Some(path) = directory {
        let pixels: Vec<[f32; 4]> = image
            .iter()
            .map(|p| [p.x as f32, p.y as f32, p.z as f32, 1.0])
            .collect();
        write_linear(&path.join(format!("{name}.exr")), size, &pixels)?;
    }
    Ok(())
}

/// The focused light of one case after `frames` frames, normalized by the open table.
fn focused_light(case: usize, frames: u32, directory: &Option<PathBuf>) -> Result<Measurement> {
    let [width, height] = SPEC.dimensions;
    let size = UVec2::new(width, height);
    let name = SPEC.cases[case].name.clone();
    let mut game = Renderer::new(&[Mode::Realtime])?;
    // Temporal denoising carries history from one render into the next; the
    // subtraction needs three independent images.
    game.denoising = bevy_solarik::realtime::SolarikDenoising::Raw;
    let run = game.start(
        Subject::CausticBench(case),
        Mode::Realtime,
        size,
        17,
        Coverage::Fixed,
    )?;
    let full = settled(&mut game, &run, 20, frames)?;
    game.app
        .sub_app_mut(RenderApp)
        .insert_resource(EmptyCausticField);
    let direct = settled(&mut game, &run, 30, frames)?;
    game.app
        .sub_app_mut(RenderApp)
        .world_mut()
        .remove_resource::<EmptyCausticField>();
    let world = game.app.world_mut();
    let body = world
        .query_filtered::<Entity, With<CausticBody>>()
        .single(world)?;
    world.despawn(body);
    let open = settled(&mut game, &run, 30, frames)?;
    let pixels = table_pixels(case, size);
    let window = (2.0 * f64::from(SPEC.measure.half_window_m)).powi(2);
    let covered: f64 = pixels.iter().flatten().map(|(_, area)| area).sum();
    assert!(
        (covered / window - 1.0).abs() < 0.01,
        "{name}: the view covers {covered} of the {window} m^2 window"
    );
    let open_mean = {
        let (sum, n) = open
            .iter()
            .zip(&pixels)
            .filter(|(_, p)| p.is_some())
            .fold((DVec3::ZERO, 0.0), |(s, n), (o, _)| (s + *o, n + 1.0));
        sum / n
    };
    // A Lambertian table has the same radiance at every pixel of the open view.
    for (o, p) in open.iter().zip(&pixels) {
        if p.is_some() {
            let ratio = o.dot(DVec3::from_array(LUMA)) / open_mean.dot(DVec3::from_array(LUMA));
            assert!(
                (0.9..1.1).contains(&ratio),
                "{name}: open table varies by {ratio}"
            );
        }
    }
    let focused: Vec<DVec3> = full
        .iter()
        .zip(&direct)
        .map(|(f, d)| (*f - *d) / open_mean)
        .collect();
    save(directory, &format!("{name}-full"), size, &full)?;
    save(directory, &format!("{name}-direct"), size, &direct)?;
    save(directory, &format!("{name}-focused"), size, &focused)?;
    let rings = (f64::from(SPEC.measure.half_window_m) / RING_M) as usize;
    Ok(measure(&focused, &pixels, rings))
}

fn capture_directory() -> Result<Option<PathBuf>> {
    let directory = std::env::var_os("SOLARIK_CAUSTIC_CAPTURE").map(PathBuf::from);
    if let Some(path) = &directory {
        fs::create_dir_all(path)?;
    }
    Ok(directory)
}

fn report(name: &str, measured: &Measurement, expected: &Measurement) {
    eprintln!(
        "{name}: power {:.6} vs {:.6} m^2 ({:+.1}%), r50 {:.2} vs {:.2} mm, centroid ({:.2}, {:.2}) vs ({:.2}, {:.2}) mm, u'v' ({:.4}, {:.4}) vs ({:.4}, {:.4})",
        measured.power_m2,
        expected.power_m2,
        100.0 * (measured.power_m2 / expected.power_m2 - 1.0),
        1e3 * measured.r50_m,
        1e3 * expected.r50_m,
        1e3 * measured.centroid_m[0],
        1e3 * measured.centroid_m[1],
        1e3 * expected.centroid_m[0],
        1e3 * expected.centroid_m[1],
        measured.chromaticity_uv[0],
        measured.chromaticity_uv[1],
        expected.chromaticity_uv[0],
        expected.chromaticity_uv[1],
    );
    let rings: Vec<String> = measured
        .profile
        .iter()
        .zip(&expected.profile)
        .take(40)
        .map(|(m, e)| format!("{m:.3}/{e:.3}"))
        .collect();
    eprintln!("{name} power by channel: {:?} m^2", measured.power_rgb);
    eprintln!(
        "{name} profile by mm, measured/reference: {}",
        rings.join(" ")
    );
}

/// For each pixel in the window: whether it lies in the patch, and whether it
/// holds less than 25% of the reference luminance at its distance from the
/// centroid. The patch holds the rings whose reference luminance is at least
/// 25% of the largest ring's.
fn dark_patch(measured: &Measurement, expected: &Measurement) -> Vec<Option<bool>> {
    let peak = expected.profile.iter().copied().fold(0.0, f64::max);
    measured
        .pixel_rings
        .iter()
        .map(|px| {
            px.filter(|(ring, _)| {
                expected
                    .profile
                    .get(*ring)
                    .is_some_and(|r| *r >= 0.25 * peak)
            })
            .map(|(ring, value)| value < 0.25 * expected.profile[ring])
        })
        .collect()
}

#[test]
#[ignore = "renders sunlight focused by glass on an offscreen GPU"]
fn focused_sunlight_matches_the_light_tracer() -> Result<()> {
    let directory = capture_directory()?;
    let reference = reference();
    let mut failures = Vec::new();
    let only = std::env::var("SOLARIK_CAUSTIC_CASE").ok();
    for case in 0..SPEC.cases.len() {
        let name = &SPEC.cases[case].name;
        if only.as_ref().is_some_and(|only| only != name) {
            continue;
        }
        let expected = &reference.cases[name];
        let measured = focused_light(case, 32, &directory)?;
        report(name, &measured, expected);
        let power = measured.power_m2 / expected.power_m2;
        if !(0.9..1.1).contains(&power) {
            failures.push(format!("{name}: power ratio {power:.3}"));
        }
        let width = measured.r50_m / expected.r50_m;
        if !(1.0 / 1.5..1.5).contains(&width) {
            failures.push(format!("{name}: half-power radius ratio {width:.3}"));
        }
        if SPEC.cases[case].continuous {
            let mut patch = dark_patch(&measured, expected);
            // The direct sunlight in the penumbra of the body's shadow is a
            // random estimate in every frame, so the difference of two renders
            // is noisy there. The band is 1.5 penumbra widths on each side.
            let pixels = table_pixels(case, UVec2::from_array(SPEC.dimensions));
            let (center, _) = SPEC.body_bound(case);
            let to_sun = SPEC.to_sun().as_dvec3();
            let radius = f64::from(SPEC.shadow_radius(case));
            let band = 1.5
                * f64::from(SPEC.cases[case].distance_m)
                * f64::from(SPEC.sun.angular_diameter_rad);
            for (entry, px) in patch.iter_mut().zip(&pixels) {
                if let Some((p, _)) = px {
                    let lateral = (center.as_dvec3() - DVec3::new(p.x, 0.0, p.y))
                        .cross(to_sun)
                        .length();
                    if (lateral - radius).abs() < band {
                        *entry = None;
                    }
                }
            }
            let [width, height] = SPEC.dimensions;
            let mask: Vec<DVec3> = patch
                .iter()
                .map(|p| match p {
                    Some(true) => DVec3::X,
                    Some(false) => DVec3::splat(0.2),
                    None => DVec3::ZERO,
                })
                .collect();
            save(
                &directory,
                &format!("{name}-dark"),
                UVec2::new(width, height),
                &mask,
            )?;
            let total = patch.iter().flatten().count();
            let dark = patch.iter().flatten().filter(|d| **d).count() as f64 / total.max(1) as f64;
            if dark > 0.0 {
                failures.push(format!("{name}: {:.1}% of the patch is dark", 100.0 * dark));
            }
        }
        let du = measured.chromaticity_uv[0] - expected.chromaticity_uv[0];
        let dv = measured.chromaticity_uv[1] - expected.chromaticity_uv[1];
        if du.hypot(dv) > 0.02 {
            failures.push(format!("{name}: u'v' distance {:.4}", du.hypot(dv)));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}
