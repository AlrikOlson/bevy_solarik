//! Renders CC0 benchmark scenes from their own cameras in the reference path
//! tracer and in realtime, and compares both with the image that the Tungsten
//! path tracer rendered of the same scene. Run
//! `python3 tools/reference-capture/benchmark/fetch.py glass-of-water`, then
//! `cargo test --release -p solarik-reference --bins benchmark -- --ignored --nocapture`.
//! `SOLARIK_BENCHMARK_CAPTURE=DIRECTORY` writes the reference, the realtime
//! mean and the reduced Tungsten image as scene-linear EXR files, and a
//! fourth file whose red channel holds each realtime pixel's standard
//! deviation of luminance over consecutive frames and whose green channel
//! holds the pixel's mean luminance.
//! `docs/benchmark-scenes.md` records the measured ratios and their causes.
//!
//! `survey` compares every scene of the manifest. Fetch all scenes with
//! `python3 tools/reference-capture/benchmark/fetch.py`, then run
//! `cargo test --release -p solarik-reference --bins survey -- --ignored --nocapture`.
//! `SOLARIK_BENCHMARK_ONLY=ID,ID` limits the survey to the named scenes, and
//! `SOLARIK_BENCHMARK_SAMPLES=COUNT` sets the reference samples per pixel
//! (1,024 when unset). `SOLARIK_BENCHMARK_COVERAGE` selects where the realtime
//! camera samples each pixel. `fixed` (the default) samples the pixel centre in
//! every frame. `taa` adds Bevy's temporal antialiasing, as the showcase
//! recorder does. `grid` moves the sample position to the four centres of a
//! 2 x 2 grid inside the pixel, one centre per frame, with no antialiasing
//! pass, so the mean of the measured frames is the mean of the four positions.
//! `spatial` adds `SolarikReflectionAntialiasing`.
//! `SOLARIK_BENCHMARK_SETTLE=FRAMES` sets the number of realtime frames
//! rendered before the 60 measured frames (30 when unset). The realtime
//! image of an interior keeps getting brighter for about 300 frames after the
//! scene starts, so the default measures frames 31 to 90 of that rise and a
//! count of 400 measures the final image.
use super::kitchen_sun::luminance;
use super::*;
use crate::output::write_linear;
use std::{path::PathBuf, time::Instant};

/// Solarik renders half the film size in each direction; each of its pixels
/// is compared with the mean of 2 x 2 Tungsten pixels.
const REDUCTION: usize = 2;
/// The image is divided into this many tiles across and down.
const TILES: usize = 8;
/// Realtime frames averaged after the frames that `settle_frames` gives.
const FRAMES: usize = 60;

/// Tungsten's image reduced by `REDUCTION`, as RGBA, and the number of its
/// pixels that are not finite. A reduced pixel is the mean of its finite
/// source pixels. Its alpha is 0 when none of them is finite, and the
/// comparisons leave such a pixel out.
fn tungsten(index: usize) -> Result<(UVec2, Vec<[f32; 4]>, usize)> {
    let (width, height, pixels) =
        scene::benchmark::read_exr(&scene::benchmark::reference_path(index))?;
    let (w, h) = (width / REDUCTION, height / REDUCTION);
    let mut out = vec![[0.0f32; 4]; w * h];
    let mut excluded = 0;
    for y in 0..h {
        for x in 0..w {
            let (mut sum, mut count) = (Vec3::ZERO, 0);
            for dy in 0..REDUCTION {
                for dx in 0..REDUCTION {
                    let pixel = pixels[(y * REDUCTION + dy) * width + x * REDUCTION + dx];
                    if pixel.is_finite() {
                        sum += pixel;
                        count += 1;
                    } else {
                        excluded += 1;
                    }
                }
            }
            if count > 0 {
                let mean = sum / count as f32;
                out[y * w + x] = [mean.x, mean.y, mean.z, 1.0];
            }
        }
    }
    Ok((UVec2::new(w as u32, h as u32), out, excluded))
}

/// Ratios of the mean luminance of an image to that of a base image: the
/// whole image, and each tile whose base mean is at least 5% of the base
/// image's mean. A pixel whose base alpha is 0 counts in neither mean.
struct Comparison {
    whole: f64,
    tiles: Vec<(usize, usize, f64)>,
}

impl Comparison {
    fn new(image: &[[f32; 4]], base: &[[f32; 4]], size: UVec2) -> Self {
        let kept = |pixel: &[f32; 4], base: &[f32; 4]| {
            if base[3] == 0.0 {
                0.0
            } else {
                luminance(pixel)
            }
        };
        let a: Vec<f64> = image.iter().zip(base).map(|(p, b)| kept(p, b)).collect();
        let b: Vec<f64> = base.iter().map(|b| kept(b, b)).collect();
        Self::of(&a, &b, size)
    }

    /// Ratios of the mean of `a` to the mean of `b`, one value per pixel in
    /// each.
    fn of(a: &[f64], b: &[f64], size: UVec2) -> Self {
        let (w, h) = (size.x as usize, size.y as usize);
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let image_mean = mean(b);
        let mut tiles = Vec::new();
        for ty in 0..TILES {
            for tx in 0..TILES {
                let (mut sa, mut sb) = (0.0, 0.0);
                for y in ty * h / TILES..(ty + 1) * h / TILES {
                    for x in tx * w / TILES..(tx + 1) * w / TILES {
                        sa += a[y * w + x];
                        sb += b[y * w + x];
                    }
                }
                let n = ((h / TILES) * (w / TILES)) as f64;
                if sb / n >= 0.05 * image_mean {
                    tiles.push((tx, ty, sa / sb));
                }
            }
        }
        Self {
            whole: mean(a) / image_mean,
            tiles,
        }
    }

    /// The tile with the highest ratio.
    fn highest(&self) -> (usize, usize, f64) {
        self.tiles
            .iter()
            .copied()
            .max_by(|p, q| p.2.total_cmp(&q.2))
            .unwrap_or((0, 0, 0.0))
    }

    /// The median of the tile ratios.
    fn median(&self) -> f64 {
        let mut ratios: Vec<f64> = self.tiles.iter().map(|tile| tile.2).collect();
        ratios.sort_by(f64::total_cmp);
        ratios.get(ratios.len() / 2).copied().unwrap_or(0.0)
    }

    fn worst(&self) -> (usize, usize, f64) {
        self.tiles
            .iter()
            .copied()
            .max_by(|p, q| (p.2.ln().abs()).total_cmp(&q.2.ln().abs()))
            .unwrap_or((0, 0, 1.0))
    }

    fn within(&self, tolerance: f64) -> usize {
        self.tiles
            .iter()
            .filter(|t| (t.2 - 1.0).abs() <= tolerance)
            .count()
    }

    /// The tile ratios as rows of text; `-` marks a tile whose base mean is
    /// below 5% of the base image's mean.
    fn grid(&self) -> String {
        let mut text = String::new();
        for ty in 0..TILES {
            for tx in 0..TILES {
                match self.tiles.iter().find(|t| t.0 == tx && t.1 == ty) {
                    Some(tile) => text += &format!(" {:5.2}", tile.2),
                    None => text += "     -",
                }
            }
            text += "\n";
        }
        text
    }

    fn report(&self, name: &str, base: &str, tolerance: f64) -> String {
        let (x, y, ratio) = self.worst();
        format!(
            "{name}: whole image {:.3} of {base}; {} of {} tiles within {:.0}%; worst tile ({x}, {y}) {ratio:.3}",
            self.whole,
            self.within(tolerance),
            self.tiles.len(),
            tolerance * 100.0
        )
    }
}

fn reference(index: usize, size: UVec2, samples: u32) -> Result<Vec<[f32; 4]>> {
    let mut game = Renderer::new(&[Mode::Reference])?;
    let run = game.start(
        Subject::Benchmark(index),
        Mode::Reference,
        size,
        17,
        Coverage::Fixed,
    )?;
    while game.sample_count(&run).unwrap_or(0) < samples {
        game.frame()?;
    }
    let count = game.sample_count(&run).ok_or("missing reference film")?;
    game.linear_frame(&run, count)
}

/// The realtime renderer's frames of one scene.
struct Realtime {
    /// The mean of `FRAMES` frames.
    mean: Vec<[f32; 4]>,
    /// Each pixel's standard deviation of luminance over the frames.
    deviation: Vec<f64>,
    /// The median frame time in milliseconds.
    frame_ms: f64,
    /// What the importer skipped or approximated.
    notes: Vec<String>,
}

/// How the realtime camera covers each pixel: the mode named by
/// `SOLARIK_BENCHMARK_COVERAGE`, or one fixed sample position per pixel when
/// the variable is unset.
fn coverage() -> Result<Coverage> {
    std::env::var("SOLARIK_BENCHMARK_COVERAGE")
        .map_or(Ok(Coverage::Fixed), |name| Coverage::parse(&name))
}

/// Realtime frames rendered before the measured frames: the count given by
/// `SOLARIK_BENCHMARK_SETTLE`, or 30 when the variable is unset.
fn settle_frames() -> Result<usize> {
    match std::env::var("SOLARIK_BENCHMARK_SETTLE") {
        Ok(value) => value
            .parse()
            .map_err(|_| format!("SOLARIK_BENCHMARK_SETTLE is not a frame count: {value}").into()),
        Err(_) => Ok(30),
    }
}

fn realtime(index: usize, size: UVec2) -> Result<Realtime> {
    let mut game = Renderer::new(&[Mode::Realtime])?;
    let coverage = coverage()?;
    let run = game.start(
        Subject::Benchmark(index),
        Mode::Realtime,
        size,
        17,
        coverage,
    )?;
    let notes = game
        .app
        .world()
        .get_resource::<scene::benchmark::Notes>()
        .map(|notes| notes.0.clone())
        .unwrap_or_default();
    // `Coverage::Grid` takes another sample position in every frame.
    let mut rendered = 0u32;
    let mut render = |game: &mut Renderer| {
        coverage.prepare_frame(&mut game.app.world_mut().entity_mut(run.camera), rendered);
        rendered += 1;
        game.frame()
    };
    for _ in 0..settle_frames()? {
        render(&mut game)?;
    }
    let pixels = (size.x * size.y) as usize;
    let mut sum = vec![[0.0f32; 4]; pixels];
    let (mut light, mut squares) = (vec![0.0f64; pixels], vec![0.0f64; pixels]);
    let mut times = Vec::with_capacity(FRAMES);
    for _ in 0..FRAMES {
        times.push(render(&mut game)?);
        let count = game.sample_count(&run).ok_or("camera not ready")?;
        let frame = game.linear_frame(&run, count)?;
        for (i, pixel) in frame.iter().enumerate() {
            for c in 0..3 {
                sum[i][c] += pixel[c] / FRAMES as f32;
            }
            sum[i][3] = 1.0;
            let value = luminance(pixel);
            light[i] += value;
            squares[i] += value * value;
        }
    }
    let deviation = light
        .iter()
        .zip(&squares)
        .map(|(sum, squares)| {
            let mean = sum / FRAMES as f64;
            (squares / FRAMES as f64 - mean * mean).max(0.0).sqrt()
        })
        .collect();
    times.sort_by(f64::total_cmp);
    Ok(Realtime {
        mean: sum,
        deviation,
        frame_ms: times[FRAMES / 2],
        notes,
    })
}

/// The comparisons of one scene.
struct Comparisons {
    /// The reference path tracer against Tungsten.
    reference: Comparison,
    /// The realtime renderer against Tungsten.
    realtime: Comparison,
    /// The realtime renderer against the reference path tracer.
    realtime_to_reference: Comparison,
    /// The standard deviation of each realtime pixel's luminance over
    /// consecutive frames, summed and divided by the summed mean luminance.
    deviation: Comparison,
    /// Film size in pixels.
    size: UVec2,
    /// The median realtime frame time in milliseconds.
    frame_ms: f64,
    /// What the importer skipped or approximated, and what the comparison
    /// left out.
    notes: Vec<String>,
}

/// Renders scene `id` in both renderers and compares the images.
fn compare(id: &str, samples: u32) -> Result<Comparisons> {
    let index = scene::benchmark::index(id).ok_or("scene missing from benchmark/scenes.json")?;
    let (size, tungsten, excluded) = tungsten(index)?;
    let reference = reference(index, size, samples)?;
    let mut realtime = realtime(index, size)?;
    if excluded > 0 {
        realtime.notes.push(format!(
            "{excluded} pixels of Tungsten's image are not finite and are left out"
        ));
    }
    if let Some(directory) = std::env::var_os("SOLARIK_BENCHMARK_CAPTURE").map(PathBuf::from) {
        std::fs::create_dir_all(&directory)?;
        write_linear(
            &directory.join(format!("{id}-reference.exr")),
            size,
            &reference,
        )?;
        write_linear(
            &directory.join(format!("{id}-realtime.exr")),
            size,
            &realtime.mean,
        )?;
        write_linear(
            &directory.join(format!("{id}-tungsten.exr")),
            size,
            &tungsten,
        )?;
    }
    let mean_light: Vec<f64> = realtime.mean.iter().map(luminance).collect();
    if let Some(directory) = std::env::var_os("SOLARIK_BENCHMARK_CAPTURE").map(PathBuf::from) {
        let change: Vec<[f32; 4]> = realtime
            .deviation
            .iter()
            .zip(&mean_light)
            .map(|(deviation, mean)| [*deviation as f32, *mean as f32, 0.0, 1.0])
            .collect();
        write_linear(
            &directory.join(format!("{id}-deviation.exr")),
            size,
            &change,
        )?;
    }
    Ok(Comparisons {
        reference: Comparison::new(&reference, &tungsten, size),
        realtime: Comparison::new(&realtime.mean, &tungsten, size),
        realtime_to_reference: Comparison::new(&realtime.mean, &reference, size),
        deviation: Comparison::of(&realtime.deviation, &mean_light, size),
        size,
        frame_ms: realtime.frame_ms,
        notes: realtime.notes,
    })
}

/// A glass with water and three ice cubes holding air bubbles, on a rough
/// metal floor in front of a rough metal backdrop, lit by one rectangular
/// light above and behind the camera. The test prints the three comparisons.
/// It asserts that every realtime tile is within 10% of the same tile of the
/// reference path tracer. The known differences from Tungsten, listed in
/// `docs/benchmark-scenes.md`, are open renderer tasks, and each task adds
/// its own tolerance assertion here when it closes its difference.
#[test]
#[ignore = "needs the fetched scene; renders 4,096 reference samples per pixel at 640 x 360"]
fn glass_of_water_against_tungsten() -> Result<()> {
    let result = compare("glass-of-water", 4096)?;
    eprintln!("Importer notes: {:?}", result.notes);
    eprintln!("{}", result.reference.report("Reference", "Tungsten", 0.05));
    eprint!("{}", result.reference.grid());
    eprintln!("{}", result.realtime.report("Realtime", "Tungsten", 0.10));
    eprint!("{}", result.realtime.grid());
    let to_reference = &result.realtime_to_reference;
    eprintln!("{}", to_reference.report("Realtime", "the reference", 0.10));
    eprint!("{}", to_reference.grid());
    assert!(result.reference.whole.is_finite() && result.realtime.whole.is_finite());
    let (x, y, ratio) = to_reference.worst();
    assert_eq!(
        to_reference.within(0.10),
        to_reference.tiles.len(),
        "realtime tile ({x}, {y}) is {ratio:.3} of the reference path tracer's"
    );
    Ok(())
}

/// One row of the survey table for scene `id`, and the scene's notes.
fn survey_row(id: &str, samples: u32) -> Result<(String, Vec<String>)> {
    let index = scene::benchmark::index(id).ok_or("scene missing from benchmark/scenes.json")?;
    let scene = scene::benchmark::read(index)?;
    if scene.shapes.is_empty() {
        return Ok((format!("| `{id}` | no shape was read |"), scene.notes));
    }
    let started = Instant::now();
    let result = compare(id, samples)?;
    let tile = |(x, y, ratio): (usize, usize, f64)| format!("({x}, {y}) {ratio:.2}");
    let (reference, to_reference) = (&result.reference, &result.realtime_to_reference);
    let (x, y, deviation) = result.deviation.highest();
    let row = format!(
        "| `{id}` | {} x {} | {:.3} | {} of {} | {} | {} | {:.3} | {} of {} | {} | {:.1}% | ({x}, {y}) {:.1}% | {:.1} | {:.0} |",
        result.size.x,
        result.size.y,
        reference.whole,
        reference.within(0.05),
        reference.tiles.len(),
        reference.within(0.10),
        tile(reference.worst()),
        to_reference.whole,
        to_reference.within(0.10),
        to_reference.tiles.len(),
        tile(to_reference.worst()),
        100.0 * result.deviation.median(),
        100.0 * deviation,
        result.frame_ms,
        started.elapsed().as_secs_f64(),
    );
    Ok((row, result.notes))
}

/// Compares every scene of the manifest with its Tungsten image in both
/// renderers and prints one table row per scene. The columns are: film size;
/// the reference path tracer's whole-image ratio to Tungsten, its tiles
/// within 5% and within 10%, and its worst tile; the realtime mean's
/// whole-image ratio to the reference, its tiles within 10% and its worst
/// tile; the median and the highest tile value of the realtime standard
/// deviation over consecutive frames, as a percentage of the tile's mean
/// luminance; the median realtime frame time in milliseconds; and the run
/// time of the row in seconds. A scene that fails prints its error. After the
/// table, one line per scene lists what the importer skipped or approximated
/// and what the comparison left out.
#[test]
#[ignore = "needs every fetched scene; renders each scene in both renderers"]
fn survey() -> Result<()> {
    let samples = std::env::var("SOLARIK_BENCHMARK_SAMPLES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(1024);
    let only = std::env::var("SOLARIK_BENCHMARK_ONLY").ok();
    let (mut rows, mut notes) = (Vec::new(), Vec::new());
    for entry in &scene::benchmark::MANIFEST.scenes {
        if let Some(only) = &only
            && !only.split(',').any(|id| id == entry.id)
        {
            continue;
        }
        eprintln!("Survey: {} starts", entry.id);
        let (row, scene_notes) = survey_row(&entry.id, samples)
            .unwrap_or_else(|error| (format!("| `{}` | failed: {error} |", entry.id), Vec::new()));
        eprintln!("{row}");
        rows.push(row);
        if !scene_notes.is_empty() {
            notes.push(format!("- `{}`: {}.", entry.id, scene_notes.join("; ")));
        }
    }
    eprintln!(
        "| Scene | Size | Reference / Tungsten | Tiles within 5% | Within 10% | Worst tile | Realtime / reference | Tiles within 10% | Worst tile | Deviation, median tile | Deviation, highest tile | Frame ms | Seconds |"
    );
    eprintln!("|---|---|---:|---:|---:|---|---:|---:|---|---:|---|---:|---:|");
    for row in rows {
        eprintln!("{row}");
    }
    for note in notes {
        eprintln!("{note}");
    }
    Ok(())
}
