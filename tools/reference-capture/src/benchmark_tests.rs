//! Renders CC0 benchmark scenes from their own cameras in the reference path
//! tracer and in realtime, and compares both with the image that the Tungsten
//! path tracer rendered of the same scene. Run
//! `python3 tools/reference-capture/benchmark/fetch.py glass-of-water`, then
//! `cargo test --release -p solarik-reference --bins benchmark -- --ignored --nocapture`.
//! `SOLARIK_BENCHMARK_CAPTURE=DIRECTORY` writes the reference, the realtime
//! mean and the reduced Tungsten image as scene-linear EXR files.
//! `docs/benchmark-scenes.md` records the measured ratios and their causes.
use super::kitchen_sun::luminance;
use super::*;
use crate::output::write_linear;
use std::path::PathBuf;

/// Solarik renders half the film size in each direction; each of its pixels
/// is compared with the mean of 2 x 2 Tungsten pixels.
const REDUCTION: usize = 2;
/// The image is divided into this many tiles across and down.
const TILES: usize = 8;
/// Realtime frames averaged after 30 frames to settle.
const FRAMES: usize = 60;

/// Tungsten's image reduced by `REDUCTION`, as RGBA.
fn tungsten(index: usize) -> Result<(UVec2, Vec<[f32; 4]>)> {
    let (width, height, pixels) =
        scene::benchmark::read_exr(&scene::benchmark::reference_path(index))?;
    let (w, h) = (width / REDUCTION, height / REDUCTION);
    let mut out = vec![[0.0f32; 4]; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut sum = Vec3::ZERO;
            for dy in 0..REDUCTION {
                for dx in 0..REDUCTION {
                    sum += pixels[(y * REDUCTION + dy) * width + x * REDUCTION + dx];
                }
            }
            let mean = sum / (REDUCTION * REDUCTION) as f32;
            out[y * w + x] = [mean.x, mean.y, mean.z, 1.0];
        }
    }
    Ok((UVec2::new(w as u32, h as u32), out))
}

/// Ratios of the mean luminance of an image to that of a base image: the
/// whole image, and each tile whose base mean is at least 5% of the base
/// image's mean.
struct Comparison {
    whole: f64,
    tiles: Vec<(usize, usize, f64)>,
}

impl Comparison {
    fn new(image: &[[f32; 4]], base: &[[f32; 4]], size: UVec2) -> Self {
        let (w, h) = (size.x as usize, size.y as usize);
        let a: Vec<f64> = image.iter().map(luminance).collect();
        let b: Vec<f64> = base.iter().map(luminance).collect();
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let image_mean = mean(&b);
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
            whole: mean(&a) / image_mean,
            tiles,
        }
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

fn realtime(index: usize, size: UVec2) -> Result<(Vec<[f32; 4]>, Vec<String>)> {
    let mut game = Renderer::new(&[Mode::Realtime])?;
    let run = game.start(
        Subject::Benchmark(index),
        Mode::Realtime,
        size,
        17,
        Coverage::Fixed,
    )?;
    let notes = game
        .app
        .world()
        .get_resource::<scene::benchmark::Notes>()
        .map(|notes| notes.0.clone())
        .unwrap_or_default();
    for _ in 0..30 {
        game.frame()?;
    }
    let mut sum = vec![[0.0f32; 4]; (size.x * size.y) as usize];
    for _ in 0..FRAMES {
        game.frame()?;
        let count = game.sample_count(&run).ok_or("camera not ready")?;
        for (total, pixel) in sum.iter_mut().zip(game.linear_frame(&run, count)?) {
            for c in 0..3 {
                total[c] += pixel[c] / FRAMES as f32;
            }
            total[3] = 1.0;
        }
    }
    Ok((sum, notes))
}

/// The comparisons of one scene.
struct Comparisons {
    /// The reference path tracer against Tungsten.
    reference: Comparison,
    /// The realtime renderer against Tungsten.
    realtime: Comparison,
    /// The realtime renderer against the reference path tracer.
    realtime_to_reference: Comparison,
    /// What the importer skipped or approximated.
    notes: Vec<String>,
}

/// Renders scene `id` in both renderers and compares the images.
fn compare(id: &str, samples: u32) -> Result<Comparisons> {
    let index = scene::benchmark::index(id).ok_or("scene missing from benchmark/scenes.json")?;
    let (size, tungsten) = tungsten(index)?;
    let reference = reference(index, size, samples)?;
    let (realtime, notes) = realtime(index, size)?;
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
            &realtime,
        )?;
        write_linear(
            &directory.join(format!("{id}-tungsten.exr")),
            size,
            &tungsten,
        )?;
    }
    Ok(Comparisons {
        reference: Comparison::new(&reference, &tungsten, size),
        realtime: Comparison::new(&realtime, &tungsten, size),
        realtime_to_reference: Comparison::new(&realtime, &reference, size),
        notes,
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
