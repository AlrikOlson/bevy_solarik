//! Which face of an emitting surface emits (`Subject::EmitterSides`).
//!
//! One rule holds in the reference path tracer and in the realtime renderer:
//! a surface emits from the face whose vertices run counter-clockwise in world
//! space, which is the face the rasteriser draws under back-face culling. A
//! double-sided material emits from both faces.
//!
//! The scene holds a 6 m square emitter of radiance 1 between a row of five
//! receivers below it and a row above it (`scene/emitter_sides.rs`). For each
//! of the four emitters (single-sided, double-sided, single-sided under a
//! transform that mirrors x, single-sided without back-face culling and seen
//! from behind) and for both renderers, this test measures the mean luminance
//! of the central half of each receiver and of the emitter's face that the
//! camera sees:
//!
//! - the emitter's face is within 2% of radiance 1 when it emits, and at most
//!   0.001 when the camera sees the back face of the single-sided emitter;
//! - a receiver on a side whose face does not emit is at most 0.001;
//! - the reference's diffuse receiver on a side that emits is within 3% of the
//!   radiance computed from the emitter's area, and its mirror is between 0.79
//!   and 0.81 (the mirror's reflectance 0.8 times radiance 1);
//! - each realtime receiver on a side that emits is within the limits of
//!   `REALTIME_LIMITS` times the reference.
//!
//! Two further cases place a window of glass in front of the camera. The same
//! limits hold with one change: the values computed from the emitter's area
//! and from the mirror's reflectance are for a view without glass, so in these
//! cases the reference is checked on the emitter's face, which is within 2% of
//! `window_transmission()` when it emits.
use super::kitchen_sun::luminance;
use super::*;
use bevy::math::DVec3;
use scene::emitter_sides::{
    CASES, EMITTER_SIDE_M, RADIANCE, RECEIVER_COLOUR, RECEIVER_SIDE_M, RECEIVERS, WINDOW_IOR,
    receiver_transform,
};
use std::ops::Range;

const SIZE: UVec2 = UVec2::new(640, 360);
/// Samples per pixel of the reference path tracer.
const SAMPLES: u32 = 512;
/// Realtime frames rendered before the first measured frame.
const SETTLE: usize = 120;
/// Consecutive realtime frames averaged.
const FRAMES: usize = 60;
/// Highest mean luminance of a receiver on a side whose face does not emit,
/// and of the emitter's back face. Without the window every such value is 0.
/// The window reflects 4% of the light that reaches it from the lit row, and
/// part of that light reaches the other row: the largest value measured there
/// is 0.00014.
const DARK: f64 = 0.001;
/// Lowest and highest mean luminance of a lit realtime receiver divided by the
/// reference's, in the order of `RECEIVERS`.
const REALTIME_LIMITS: [(f64, f64); 5] = [
    (0.95, 1.05),
    (0.95, 1.05),
    (0.95, 1.05),
    (0.98, 1.02),
    (0.98, 1.02),
];
/// Share of the light along a ray that a slab of glass passes on when the ray
/// meets it within a few degrees of its normal: (1 - r) / (1 + r), where
/// r = ((n - 1) / (n + 1))^2 is the share that one face reflects. The sum
/// counts every reflection between the two faces.
fn window_transmission() -> f64 {
    let n = f64::from(WINDOW_IOR);
    let r = ((n - 1.0) / (n + 1.0)).powi(2);
    (1.0 - r) / (1.0 + r)
}

/// Rows of receivers: y of their centres in metres, and a name.
const ROWS: [(f32, &str); 2] = [(-1.0, "below"), (1.0, "above")];

/// Image columns and rows.
type Patch = (Range<usize>, Range<usize>);

/// The position in the image, in pixels, of world point `point`.
fn pixel_of(view: &scene::View, point: Vec3) -> Vec2 {
    let local = view.transform.to_matrix().inverse().transform_point3(point);
    let half_height = (0.5 * view.fov_degrees.to_radians()).tan();
    let half = half_height * Vec2::new(SIZE.x as f32 / SIZE.y as f32, 1.0);
    let ndc = Vec2::new(local.x, local.y) / (-local.z * half);
    Vec2::new(0.5 + 0.5 * ndc.x, 0.5 - 0.5 * ndc.y) * SIZE.as_vec2()
}

/// The pixels inside the central half of the receiver at x = `x` metres in the
/// row at y = `side` metres.
fn receiver_patch(view: &scene::View, x: f32, side: f32) -> Patch {
    let transform = receiver_transform(x, side);
    let half = 0.25 * RECEIVER_SIDE_M;
    let corners = [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)].map(|(u, v)| {
        pixel_of(
            view,
            transform.transform_point(Vec3::new(u * half, v * half, 0.0)),
        )
    });
    // The second and third of the four sorted corner coordinates bound the
    // pixels that lie inside the projected square.
    let inner = |mut values: [f32; 4]| {
        values.sort_by(f32::total_cmp);
        values[1].ceil() as usize..values[2].floor() as usize
    };
    (inner(corners.map(|c| c.x)), inner(corners.map(|c| c.y)))
}

/// 41 columns and 13 rows centred on the image of the emitter's centre.
fn emitter_patch(view: &scene::View) -> Patch {
    let centre = pixel_of(view, Vec3::ZERO);
    let (column, row) = (centre.x as usize, centre.y as usize);
    (column - 20..column + 21, row - 6..row + 7)
}

fn patch_mean(image: &[f64], (columns, rows): &Patch) -> f64 {
    let count = rows.len() * columns.len();
    rows.clone()
        .flat_map(|row| {
            columns
                .clone()
                .map(move |column| row * SIZE.x as usize + column)
        })
        .map(|pixel| image[pixel])
        .sum::<f64>()
        / count as f64
}

/// Radiance that the diffuse receiver of the row at y = `side` metres reflects
/// when the emitter's face on its side emits: the receiver's base colour
/// divided by pi, times the irradiance from the emitter. The irradiance is
/// the sum of radiance x cos(angle at the receiver) x cos(angle at the
/// emitter) x area / distance^2 over 1 cm cells of the emitter, as the mean
/// over a 5 x 5 grid of points of the receiver's central half.
fn diffuse_radiance(side: f32) -> f64 {
    let transform = receiver_transform(RECEIVERS[0].x, side);
    let normal = (transform.rotation * Vec3::Z).as_dvec3();
    let step = 0.125 * RECEIVER_SIDE_M;
    let cells = (EMITTER_SIDE_M * 100.0) as usize;
    let cell = f64::from(EMITTER_SIDE_M) / cells as f64;
    let half = 0.5 * f64::from(EMITTER_SIDE_M);
    let mut irradiance = 0.0;
    for i in 0..25 {
        let (u, v) = ((i % 5) as f32 - 2.0, (i / 5) as f32 - 2.0);
        let point = transform
            .transform_point(Vec3::new(u * step, v * step, 0.0))
            .as_dvec3();
        for a in 0..cells {
            for b in 0..cells {
                let on_emitter = DVec3::new(
                    (a as f64 + 0.5) * cell - half,
                    0.0,
                    (b as f64 + 0.5) * cell - half,
                );
                let offset = on_emitter - point;
                let distance_squared = offset.length_squared();
                let direction = offset / distance_squared.sqrt();
                irradiance += f64::from(RADIANCE)
                    * normal.dot(direction).max(0.0)
                    * direction.y.abs()
                    * cell
                    * cell
                    / distance_squared;
            }
        }
    }
    f64::from(RECEIVER_COLOUR) / std::f64::consts::PI * irradiance / 25.0
}

/// Luminance of every pixel of case `case` in the reference path tracer after
/// `SAMPLES` samples per pixel.
fn reference_image(game: &mut Renderer, case: usize) -> Result<Vec<f64>> {
    let run = game.start(
        Subject::EmitterSides(case),
        Mode::Reference,
        SIZE,
        17,
        Coverage::Fixed,
    )?;
    while game.sample_count(&run).unwrap_or(0) < SAMPLES {
        game.frame()?;
    }
    let count = game.sample_count(&run).ok_or("missing reference film")?;
    let image = game
        .linear_frame(&run, count)?
        .iter()
        .map(luminance)
        .collect();
    game.finish(run)?;
    Ok(image)
}

/// Luminance of every pixel of case `case` in the realtime renderer: the mean
/// of `FRAMES` consecutive frames after `SETTLE` frames.
fn realtime_image(game: &mut Renderer, case: usize) -> Result<Vec<f64>> {
    let run = game.start(
        Subject::EmitterSides(case),
        Mode::Realtime,
        SIZE,
        17,
        Coverage::Fixed,
    )?;
    for _ in 0..SETTLE {
        game.frame()?;
    }
    let mut mean = vec![0.0; (SIZE.x * SIZE.y) as usize];
    for _ in 0..FRAMES {
        game.frame()?;
        let count = game.sample_count(&run).ok_or("camera not ready")?;
        for (sum, pixel) in mean.iter_mut().zip(game.linear_frame(&run, count)?.iter()) {
            *sum += luminance(pixel) / FRAMES as f64;
        }
    }
    game.finish(run)?;
    Ok(mean)
}

#[test]
#[ignore = "renders on an offscreen GPU"]
fn a_surface_emits_from_its_front_face_unless_it_is_double_sided() -> Result<()> {
    let mut reference_game = Renderer::new(&[Mode::Reference])?;
    let references = (0..CASES.len())
        .map(|case| reference_image(&mut reference_game, case))
        .collect::<Result<Vec<_>>>()?;
    drop(reference_game);
    let mut realtime_game = Renderer::new(&[Mode::Realtime])?;
    let realtimes = (0..CASES.len())
        .map(|case| realtime_image(&mut realtime_game, case))
        .collect::<Result<Vec<_>>>()?;

    let mut failures = Vec::new();
    for (index, case) in CASES.iter().enumerate() {
        let view = Subject::EmitterSides(index).view()?;
        let (reference, realtime) = (&references[index], &realtimes[index]);
        let face = emitter_patch(&view);
        for (renderer, image) in [("reference", reference), ("realtime", realtime)] {
            let seen = patch_mean(image, &face);
            eprintln!("{}: {renderer}: emitter face {seen:.4}", case.name);
            if case.emitter.camera_sees_emitting_face() {
                let expected = f64::from(RADIANCE)
                    * if case.window {
                        window_transmission()
                    } else {
                        1.0
                    };
                if (seen / expected - 1.0).abs() > 0.02 {
                    failures.push(format!(
                        "{}: {renderer}: the emitter's face has luminance {seen:.4}; the expected value is {expected:.4}",
                        case.name
                    ));
                }
            } else if seen > DARK {
                failures.push(format!(
                    "{}: {renderer}: the emitter's back face has luminance {seen:.4}; the limit is {DARK}",
                    case.name
                ));
            }
        }
        for (side, row) in ROWS {
            let lit = case.emitter.emits_toward(side);
            for (receiver, limits) in RECEIVERS.iter().zip(REALTIME_LIMITS) {
                let patch = receiver_patch(&view, receiver.x, side);
                let expected = patch_mean(reference, &patch);
                let measured = patch_mean(realtime, &patch);
                eprintln!(
                    "{}: {} {row} ({}): columns {:?}, rows {:?}; reference {expected:.5}, realtime {measured:.5}",
                    case.name,
                    receiver.name,
                    if lit { "lit" } else { "dark" },
                    patch.0,
                    patch.1,
                );
                let name = format!("{}: {} {row}", case.name, receiver.name);
                if !lit {
                    for (renderer, value) in [("reference", expected), ("realtime", measured)] {
                        if value > DARK {
                            failures.push(format!(
                                "{name}: {renderer}: luminance {value:.5} on a side whose face does not emit; the limit is {DARK}"
                            ));
                        }
                    }
                    continue;
                }
                match receiver.name {
                    _ if case.window => {}
                    "diffuse" => {
                        let analytic = diffuse_radiance(side);
                        eprintln!("{name}: computed from the emitter's area {analytic:.5}");
                        if (expected / analytic - 1.0).abs() > 0.03 {
                            failures.push(format!(
                                "{name}: reference {expected:.5} is {:.3} of the computed radiance {analytic:.5}",
                                expected / analytic
                            ));
                        }
                    }
                    "mirror" if !(0.79..=0.81).contains(&expected) => failures.push(format!(
                        "{name}: reference {expected:.5}; the mirror reflects 0.8 of radiance {RADIANCE}"
                    )),
                    _ => {}
                }
                let ratio = measured / expected;
                if !(limits.0..=limits.1).contains(&ratio) {
                    failures.push(format!(
                        "{name}: realtime {measured:.5} is {ratio:.3} of the reference {expected:.5}; the limits are {} and {}",
                        limits.0, limits.1
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}
