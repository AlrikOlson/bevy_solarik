//! Audit of the realtime renderer's world cache against the reference path
//! tracer, one benchmark scene at a time (`audit`).
//!
//! # What the cache does
//!
//! The realtime renderer takes a camera pixel's indirect diffuse light from
//! one ray per frame. Where the ray ends on a surface, the renderer looks up
//! the cache cell of that surface point (`cache_table.rs` describes cells and
//! lookups), multiplies the cell's stored irradiance by the surface's base
//! colour and divides by pi. A cell's stored irradiance is an average of its
//! updates. One update takes one light sample at the cell's stored point and
//! traces one cosine-distributed ray from it; where that ray ends on a
//! surface, the update looks up the cache again. Before each update the
//! stored point moves to the surface point of one of the lookups that reached
//! the cell since the update before.
//!
//! # What the audit measures
//!
//! 1. The realtime renderer renders the scene. After 30 and after 400 frames
//!    the audit copies the whole cache from the GPU. In the 60 frames after
//!    the first copy and the 256 frames after the second it sums every
//!    record's stored irradiance and the square of its luminance, which gives
//!    each cell's mean and standard deviation over time. It reads the cache's
//!    counters in every frame.
//! 2. The audit then resets the cache and the pixel histories and records the
//!    mean luminance of each of the next 300 frames, and it sets every
//!    emitter's radiance, the sky and the camera's sky background to zero and
//!    records 300 more frames.
//! 3. The reference path tracer renders the scene with 1,024 samples per
//!    pixel for the comparison of the images.
//! 4. Ray probes of the path tracer (`probes.rs`) find the surface point of
//!    every second pixel of every second row, trace one cosine-distributed
//!    ray from it and find the point where that ray ends. This is a point
//!    that the pixel's indirect ray reads in some frame.
//! 5. For each such point the audit computes the cell on the CPU twice, each
//!    time with its own random numbers for the level and the jitter, and
//!    looks the cell up in each copy of the cache.
//! 6. Irradiance probes with 4,096 paths measure the irradiance at each point
//!    read, and at the stored point and normal of each cell found.
//! 7. More ray probes test whether each stored point is visible from the point
//!    read, whether it lies on a surface, and where 8 update rays from it end.
//!
//! The report compares a cell's stored irradiance with the path-traced
//! irradiance at the cell's stored point in the copy (the error of the cell's
//! updates, plus the difference between the points of successive updates),
//! the path-traced irradiance at the stored point with that at the point read
//! (the difference of irradiance between two points of one cell), and the
//! stored irradiance with the irradiance at the point read (the error that
//! the pixel receives).
use super::cache_table::{CacheTable, Lookup, Record, cell_size};
use super::probes::Surface;
use super::*;
use bevy_solarik::pathtracer::Probe;
use bevy_solarik::realtime::graphics_debug::buffers;
use std::{
    collections::{BTreeSet, HashMap},
    f32::consts::PI,
    fmt::Write as _,
    ops::Range,
    path::PathBuf,
};

/// Realtime frames rendered before each copy of the cache.
const SETTLE: [usize; 2] = [30, 400];
/// Realtime frames after each copy whose mean image is compared with the
/// reference image, and over which the cells of the first copy are averaged.
const IMAGE_FRAMES: usize = 60;
/// Realtime frames after the second copy over which its cells are averaged.
const MEAN_FRAMES: usize = 256;
/// Frames recorded after the reset and after the lights are switched off.
const LAG_FRAMES: usize = 300;
/// Samples per pixel of the reference image.
const IMAGE_SAMPLES: u32 = 1024;
/// The film is half the size of the scene's own film in each direction, as in
/// the survey of `benchmark_tests.rs`.
const REDUCTION: u32 = 2;
/// The audit follows the indirect ray of every `STRIDE`-th pixel of every
/// `STRIDE`-th row.
const STRIDE: usize = 2;
/// Lookups per point read, each with its own random numbers.
const DRAWS: usize = 2;
/// Paths per irradiance probe.
const PATHS: u32 = 4096;
/// Points whose irradiance is measured twice, which states the deviation
/// between two measurements of 4,096 paths.
const REPEATS: usize = 4096;
/// Rays per cell that repeat the ray of the cell's update.
const UPDATE_RAYS: usize = 8;
/// A ray leaves a surface this far in front of it, in metres (`RAY_T_MIN`).
const RAY_OFFSET_M: f32 = 0.001;
/// An update ray longer than this reads nothing
/// (`WORLD_CACHE_MAX_GI_RAY_DISTANCE`).
const UPDATE_RAY_LIMIT_M: f32 = 50.0;
/// Updates that a cell's stored irradiance averages when every cell is
/// updated in every frame (`cache_blend_amount`).
const HISTORY_UPDATES: f32 = 16.0;
/// The image is divided into this many tiles across and down.
const TILES: u32 = 8;

/// Luminance of a linear RGB value.
fn light(value: Vec3) -> f64 {
    f64::from(0.2126 * value.x + 0.7152 * value.y + 0.0722 * value.z)
}

/// Mean luminance of the finite pixels of a frame.
fn image_mean(pixels: &[[f32; 4]]) -> f64 {
    let finite = pixels
        .iter()
        .map(|p| light(Vec3::new(p[0], p[1], p[2])))
        .filter(|value| value.is_finite());
    finite.clone().sum::<f64>() / finite.count().max(1) as f64
}

/// Mean luminance of `image` over the pixel columns `x` and rows `y`.
fn rectangle_mean(image: &[[f32; 4]], size: UVec2, x: Range<u32>, y: Range<u32>) -> f64 {
    let mut sum = 0.0;
    for row in y.clone() {
        for column in x.clone() {
            let p = image[(row * size.x + column) as usize];
            sum += light(Vec3::new(p[0], p[1], p[2]));
        }
    }
    sum / f64::from((x.end - x.start) * (y.end - y.start)).max(1.0)
}

/// Uniform random numbers in [0, 1) (SplitMix64).
struct Random(u64);

impl Random {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }

    fn four(&mut self) -> [f32; 4] {
        [self.next(), self.next(), self.next(), self.next()]
    }

    /// A direction whose probability density is cos(angle to `normal`) / pi:
    /// the unit vector along `normal` plus a uniform point of the unit sphere,
    /// as `sample_cosine_hemisphere` computes it.
    fn cosine_direction(&mut self, normal: Vec3) -> Vec3 {
        let z = 1.0 - 2.0 * self.next();
        let radius = (1.0 - z * z).max(0.0).sqrt();
        let angle = 2.0 * PI * self.next();
        let sphere = Vec3::new(radius * angle.cos(), radius * angle.sin(), z);
        (normal + sphere).try_normalize().unwrap_or(normal)
    }
}

/// Counters of the cache in one realtime frame.
#[derive(Debug, Clone, Copy, Default)]
struct Counters {
    /// Records in use.
    occupied: u32,
    /// Slots that wait for a record because the record pool is full.
    pending: u32,
    /// Lookups since the cache was created whose 3 slots held other cells.
    probe_misses: u32,
    /// Cells that the frame's update pass could select.
    active: u32,
    /// Cells that the frame's update pass selected.
    selected: u32,
    /// Cells without a completed update.
    unlit: u32,
    /// Largest number of frames since a cell's last update.
    oldest_age: u32,
}

/// Word index of the number of selected cells in the buffer
/// `cache_work_statistics` (`PRIORITY_SELECTED_COUNT`); the number of cells
/// without an update follows at +1 and the oldest age at +4.
const STATISTICS_SELECTED: u64 = 96;

fn read_counters(game: &mut Renderer, run: &CameraRun) -> Result<Counters> {
    let [occupied, pending, probe_misses] = CacheTable::read_counters(game, run.camera)?;
    let named = buffers(game.app.sub_app_mut(RenderApp).world_mut());
    let words = |name: &str, first: u64, count: u64| -> Result<Vec<u32>> {
        let (_, buffer) = named
            .iter()
            .find(|(found, _)| *found == name)
            .ok_or_else(|| format!("the realtime camera has no buffer {name}"))?;
        Ok(game
            .buffer_bytes(buffer, 4 * first, 4 * count)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| u32::from_le_bytes(*bytes))
            .collect())
    };
    let statistics = words("cache_work_statistics", STATISTICS_SELECTED, 5)?;
    Ok(Counters {
        occupied,
        pending,
        probe_misses,
        active: words("cache_active_count", 0, 1)?[0],
        selected: statistics[0],
        unlit: statistics[1],
        oldest_age: statistics[4],
    })
}

/// One copy of the cache and what the realtime renderer did after it.
struct Snapshot {
    /// Realtime frames rendered before the copy.
    frames: usize,
    table: CacheTable,
    /// The mean of the `IMAGE_FRAMES` frames after the copy.
    image: Vec<[f32; 4]>,
    /// Frames after the copy over which `mean` runs.
    window: usize,
    /// For each record of `table`: the sum of its stored irradiance over the
    /// frames of the window in which it held the same cell and a completed
    /// update, and the number of those frames.
    mean: Vec<(Vec3, u32)>,
    /// For each record, over the same frames: the sum of the squared luminance
    /// of its stored irradiance, and the largest luminance.
    spread: Vec<(f64, f64)>,
}

impl Snapshot {
    /// The mean stored irradiance of `record` over the window, or the value
    /// in the copy for a record that the cache freed in the window's first
    /// frame.
    fn mean_of(&self, record: usize) -> Vec3 {
        match self.mean[record] {
            (_, 0) => self.table.records[record].irradiance,
            (sum, frames) => sum / frames as f32,
        }
    }

    /// The standard deviation and the largest value of the luminance of
    /// `record`'s stored irradiance over the window, each divided by the mean
    /// luminance. `None` for a record with fewer than 2 frames in the window
    /// or with a mean of zero.
    fn variation_of(&self, record: usize) -> Option<(f64, f64)> {
        let (sum, frames) = self.mean[record];
        let (squares, largest) = self.spread[record];
        let frames = f64::from(frames);
        let mean = light(sum) / frames.max(1.0);
        (frames >= 2.0 && mean > 0.0).then(|| {
            let variance = (squares / frames - mean * mean).max(0.0);
            (variance.sqrt() / mean, largest / mean)
        })
    }
}

struct Realtime {
    snapshots: Vec<Snapshot>,
    /// Counters of every frame, from the first frame after the warm-up.
    counters: Vec<Counters>,
    /// Mean luminance of each frame of the window after the last copy.
    lit: Vec<f64>,
    /// Mean luminance of each frame after the reset.
    reset: Vec<f64>,
    /// Mean luminance of each frame after the lights are switched off.
    dark: Vec<f64>,
}

fn realtime(subject: Subject, size: UVec2) -> Result<Realtime> {
    let mut game = Renderer::new(&[Mode::Realtime])?;
    let run = game.start(subject, Mode::Realtime, size, 17, Coverage::Fixed)?;
    let frame = |game: &mut Renderer| -> Result<Vec<[f32; 4]>> {
        game.frame()?;
        let count = game
            .sample_count(&run)
            .ok_or("the realtime camera is not ready")?;
        game.linear_frame(&run, count)
    };
    let mut counters = Vec::new();
    let mut snapshots = Vec::new();
    let mut lit = Vec::new();
    for (index, frames) in SETTLE.into_iter().enumerate() {
        while counters.len() < frames {
            game.frame()?;
            counters.push(read_counters(&mut game, &run)?);
        }
        let table = CacheTable::read(&game, run.camera)?;
        let last = index + 1 == SETTLE.len();
        let window = if last { MEAN_FRAMES } else { IMAGE_FRAMES };
        let mut image = vec![[0.0f32; 4]; (size.x * size.y) as usize];
        let mut mean = vec![(Vec3::ZERO, 0u32); table.records.len()];
        let mut spread = vec![(0.0f64, 0.0f64); table.records.len()];
        let mut same = vec![true; table.records.len()];
        let mut earlier = table.records.clone();
        for rendered in 0..window {
            let pixels = frame(&mut game)?;
            counters.push(read_counters(&mut game, &run)?);
            if last {
                lit.push(image_mean(&pixels));
            }
            if rendered < IMAGE_FRAMES {
                for (sum, pixel) in image.iter_mut().zip(&pixels) {
                    for channel in 0..3 {
                        sum[channel] += pixel[channel] / IMAGE_FRAMES as f32;
                    }
                    sum[3] = 1.0;
                }
            }
            let records = CacheTable::read_records(&game, run.camera)?;
            for (record, old) in earlier.iter_mut().enumerate() {
                if !same[record] {
                    continue;
                }
                match records.get(record) {
                    Some(new) if new.continues(old) => {
                        if new.last_traced_frame != 0 {
                            mean[record].0 += new.irradiance;
                            mean[record].1 += 1;
                            let value = light(new.irradiance);
                            spread[record].0 += value * value;
                            spread[record].1 = spread[record].1.max(value);
                        }
                        *old = *new;
                    }
                    _ => same[record] = false,
                }
            }
        }
        snapshots.push(Snapshot {
            frames,
            table,
            image,
            window,
            mean,
            spread,
        });
    }

    game.app
        .world_mut()
        .get_mut::<SolarikLighting>(run.camera)
        .ok_or("the realtime camera lost its lighting component")?
        .reset = true;
    let mut reset = Vec::with_capacity(LAG_FRAMES);
    for _ in 0..LAG_FRAMES {
        reset.push(image_mean(&frame(&mut game)?));
    }

    let world = game.app.world_mut();
    for (_, material) in world.resource_mut::<Assets<StandardMaterial>>().iter_mut() {
        material.emissive = LinearRgba::BLACK;
    }
    if let Some(mut sky) = world.get_resource_mut::<SolarikSkyLight>() {
        sky.intensity = 0.0;
    }
    // The camera draws the sky behind the scene with Bevy's skybox
    // (`spawn_camera`), which does not read `SolarikSkyLight`.
    for mut skybox in world.query::<&mut Skybox>().iter_mut(world) {
        skybox.brightness = 0.0;
    }
    let mut dark = Vec::with_capacity(LAG_FRAMES);
    for _ in 0..LAG_FRAMES {
        dark.push(image_mean(&frame(&mut game)?));
    }
    Ok(Realtime {
        snapshots,
        counters,
        lit,
        reset,
        dark,
    })
}

fn reference_image(subject: Subject, size: UVec2) -> Result<Vec<[f32; 4]>> {
    let mut game = Renderer::new(&[Mode::Reference])?;
    let run = game.start(subject, Mode::Reference, size, 17, Coverage::Fixed)?;
    while game.sample_count(&run).unwrap_or(0) < IMAGE_SAMPLES {
        game.frame()?;
    }
    let count = game.sample_count(&run).ok_or("missing reference film")?;
    game.linear_frame(&run, count)
}

/// The ray of the centre of `pixel` of a film of `size` pixels, for a camera
/// at `camera` with a vertical field of view of `fov_degrees`.
fn camera_ray(camera: &Transform, fov_degrees: f32, size: UVec2, pixel: UVec2) -> (Vec3, Vec3) {
    let half_height = (0.5 * fov_degrees.to_radians()).tan();
    let ndc = (pixel.as_vec2() + 0.5) / size.as_vec2() * 2.0 - 1.0;
    let local = Vec3::new(
        ndc.x * half_height * size.x as f32 / size.y as f32,
        -ndc.y * half_height,
        -1.0,
    );
    (camera.translation, (camera.rotation * local).normalize())
}

/// A point that the indirect ray of an audited pixel reads.
struct Read {
    pixel: UVec2,
    /// Base colour of the pixel's own surface.
    receiver: Vec3,
    /// The surface point where the indirect ray ends. Its `distance` is the
    /// length of the indirect ray.
    surface: Surface,
}

impl Read {
    /// The factor between the irradiance at the point read and the radiance
    /// that the pixel's surface reflects diffusely, times pi: the base colour
    /// of the pixel's surface times the base colour of the point read.
    fn albedo(&self) -> Vec3 {
        self.receiver * self.surface.colour
    }
}

/// What the audited pixels and their indirect rays meet.
#[derive(Debug, Default)]
struct Pixels {
    audited: usize,
    /// The pixel shows no surface.
    sky: usize,
    /// The pixel shows an emitter.
    emitter: usize,
    /// The pixel's ray meets the back of a single-sided triangle.
    back: usize,
    /// The indirect ray meets no surface.
    leaves: usize,
    /// The indirect ray ends on an emitter. The renderer reads no cell there.
    ends_on_emitter: usize,
    /// The indirect ray ends on the back of a single-sided triangle. The
    /// renderer reads the cell of the triangle's front side there.
    ends_on_back: usize,
    /// The indirect ray ends on a surface that transmits light diffusely. The
    /// renderer reads two cells there.
    ends_on_transmitting: usize,
}

/// Where the update rays of one cell end.
#[derive(Debug, Clone, Copy, Default)]
struct UpdateRays {
    /// The ray meets no surface and reads the sky.
    sky: u32,
    /// The ray is longer than 50 m and reads nothing.
    far: u32,
    /// The ray reads a cell with a stored value.
    value: u32,
    /// The ray reads a cell without a completed update, or creates the cell.
    /// The update adds zero for it.
    cold: u32,
    /// The ray's lookup waits for a record or finds 3 foreign cells. The
    /// update traces a path of up to 4 surfaces in place of the read.
    failed: u32,
    /// Rays of the classes above, except `sky`, that hit the back of a
    /// single-sided triangle.
    back: u32,
    /// Rays of `value` whose cell's stored point is hidden from the point
    /// where the ray ends.
    hidden: u32,
}

/// Measurements of one cell that a point read finds.
struct Cell {
    /// Path-traced irradiance at the stored point for the stored normal.
    truth: Vec3,
    /// Whether a surface whose normal is within 25 degrees of the stored
    /// normal lies within 1 cm of the stored point along the stored normal.
    on_surface: bool,
    rays: UpdateRays,
}

/// One lookup of a point read in one copy of the cache.
struct Row {
    read: usize,
    lookup: Lookup,
    /// The level of the cell that the lookup asks for.
    level: u32,
    /// Whether geometry lies between the point read and the stored point of
    /// the cell found.
    hidden: bool,
}

/// Why a lookup's value differs by more than 25% from the path-traced
/// irradiance at the point read. `Row::cause` gives the tests in their order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Cause {
    Within,
    HiddenOtherSurface,
    Hidden,
    Normals,
    Gradient,
    Young,
    ColdUpdates,
    HiddenUpdates,
    OffSurface,
    Low,
    High,
    Product,
}

impl Cause {
    const ALL: [Self; 12] = [
        Self::Within,
        Self::HiddenOtherSurface,
        Self::Hidden,
        Self::Normals,
        Self::Gradient,
        Self::Young,
        Self::ColdUpdates,
        Self::HiddenUpdates,
        Self::OffSurface,
        Self::Low,
        Self::High,
        Self::Product,
    ];

    fn text(self) -> &'static str {
        match self {
            Self::Within => "within 25%",
            Self::HiddenOtherSurface => {
                "stored point differs: hidden from the point read, more than 2 cm off its plane"
            }
            Self::Hidden => {
                "stored point differs: hidden from the point read, within 2 cm of its plane"
            }
            Self::Normals => {
                "stored point differs: its normal is more than 25 degrees from the read normal"
            }
            Self::Gradient => "stored point differs: visible, normals within 25 degrees",
            Self::Young => "cell value differs: fewer than 16 completed updates",
            Self::ColdUpdates => {
                "cell value differs: 2 or more of its 8 update rays read a cell without a value"
            }
            Self::HiddenUpdates => {
                "cell value differs: 2 or more of its 8 update rays read a cell whose stored point is hidden from the ray's end"
            }
            Self::OffSurface => "cell value differs: stored point more than 1 cm off its surface",
            Self::Low => "cell value differs: below the path-traced value, none of the tests above",
            Self::High => {
                "cell value differs: above the path-traced value, none of the tests above"
            }
            Self::Product => "stored point and cell value each within 25%, their product outside",
        }
    }
}

/// Whether `value` differs from `truth` by more than `tolerance` x `truth`.
fn outside(value: f64, truth: f64, tolerance: f64) -> bool {
    (value - truth).abs() > tolerance * truth
}

/// Everything measured for one copy of the cache.
struct Analysis<'a> {
    snapshot: &'a Snapshot,
    reads: &'a [Read],
    /// Path-traced irradiance at each point read.
    truth: &'a [Vec3],
    rows: Vec<Row>,
    cells: HashMap<usize, Cell>,
    /// Whether each record with a slot lies on a surface (`Cell::on_surface`).
    live_on_surface: (usize, usize),
}

impl Analysis<'_> {
    fn record(&self, row: &Row) -> Option<(usize, &Record, &Cell)> {
        let Lookup::Value(record) = row.lookup else {
            return None;
        };
        Some((
            record,
            &self.snapshot.table.records[record],
            self.cells.get(&record)?,
        ))
    }

    /// The first test in this order that applies to a lookup with a value
    /// whose mean over the window differs by more than 25% from the
    /// path-traced irradiance at the point read:
    ///
    /// 1. The path-traced irradiance at the stored point differs by more than
    ///    25% from that at the point read. Then, in order: the stored point is
    ///    hidden from the point read and more than 2 cm off its tangent plane;
    ///    hidden and within 2 cm of the plane; visible with a normal more than
    ///    25 degrees from the read normal; visible with a normal within 25
    ///    degrees.
    /// 2. The cell's mean differs by more than 25% from the path-traced
    ///    irradiance at its stored point. Then, in order: the cell has fewer
    ///    than 16 completed updates in the copy; 2 or more of its 8 update
    ///    rays read a cell without a value; 2 or more of them read a cell
    ///    whose stored point is hidden from the ray's end; its stored point is
    ///    more than 1 cm off its surface; its value is below, or above, the
    ///    path-traced one.
    /// 3. Both ratios are within 25% and their product is not.
    fn cause(&self, row: &Row) -> Option<Cause> {
        let (record, stored, cell) = self.record(row)?;
        let read = &self.reads[row.read];
        let point = light(self.truth[row.read]);
        let value = light(self.snapshot.mean_of(record));
        if !outside(value, point, 0.25) {
            return Some(Cause::Within);
        }
        let at_stored = light(cell.truth);
        if outside(at_stored, point, 0.25) {
            let off_plane = (stored.position - read.surface.position)
                .dot(read.surface.normal)
                .abs();
            return Some(if row.hidden && off_plane > 0.02 {
                Cause::HiddenOtherSurface
            } else if row.hidden {
                Cause::Hidden
            } else if stored.normal.dot(read.surface.normal) < 25f32.to_radians().cos() {
                Cause::Normals
            } else {
                Cause::Gradient
            });
        }
        if !outside(value, at_stored, 0.25) {
            return Some(Cause::Product);
        }
        Some(if stored.samples < HISTORY_UPDATES {
            Cause::Young
        } else if cell.rays.cold >= 2 {
            Cause::ColdUpdates
        } else if cell.rays.hidden >= 2 {
            Cause::HiddenUpdates
        } else if !cell.on_surface {
            Cause::OffSurface
        } else if value < at_stored {
            Cause::Low
        } else {
            Cause::High
        })
    }

    /// Shares of the lookups with a value, among those whose `truth` is at
    /// least 1% of the mean `truth`, whose `value` is within 10% and within
    /// 25% of `truth`; and the share of lookups left out.
    fn shares(&self, pair: impl Fn(&Row, usize, &Cell) -> (f64, f64)) -> [f64; 3] {
        let pairs: Vec<(f64, f64)> = self
            .rows
            .iter()
            .filter_map(|row| {
                let (record, _, cell) = self.record(row)?;
                Some(pair(row, record, cell))
            })
            .collect();
        let floor =
            0.01 * pairs.iter().map(|(_, truth)| truth).sum::<f64>() / pairs.len().max(1) as f64;
        let kept: Vec<_> = pairs.iter().filter(|(_, truth)| *truth >= floor).collect();
        let within = |tolerance: f64| {
            kept.iter()
                .filter(|(value, truth)| !outside(*value, *truth, tolerance))
                .count() as f64
                / kept.len().max(1) as f64
        };
        [
            within(0.1),
            within(0.25),
            1.0 - kept.len() as f64 / pairs.len().max(1) as f64,
        ]
    }

    /// The light that the audited pixels reflect from `value`, divided by the
    /// light that they reflect from the path-traced irradiance at the points
    /// read, over the lookups with a value that `keep` accepts.
    fn light_ratio(
        &self,
        keep: impl Fn(&Row) -> bool,
        value: impl Fn(usize, &Cell) -> Vec3,
    ) -> Option<f64> {
        let (mut cached, mut traced) = (0.0, 0.0);
        for row in self.rows.iter().filter(|row| keep(row)) {
            let Some((record, _, cell)) = self.record(row) else {
                continue;
            };
            let albedo = self.reads[row.read].albedo();
            cached += light(albedo * value(record, cell));
            traced += light(albedo * self.truth[row.read]);
        }
        (traced > 0.0).then_some(cached / traced)
    }
}

fn percent(part: f64) -> String {
    format!("{:.1}%", 100.0 * part)
}

fn ratio(value: Option<f64>) -> String {
    value.map_or("no light".into(), |value| format!("{value:.3}"))
}

/// The value at `share` of the sorted `values`, or 0 for an empty list.
fn quantile(values: &mut [f64], share: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f64::total_cmp);
    values[((values.len() as f64 * share) as usize).min(values.len() - 1)]
}

fn median(values: &mut [f64]) -> f64 {
    quantile(values, 0.5)
}

/// The index of the first value from which every value is within `tolerance`
/// of `target`, or `None` when the last value is not.
fn settled(values: &[f64], target: f64, tolerance: f64) -> Option<usize> {
    let first = values
        .iter()
        .rposition(|value| (value - target).abs() > tolerance)
        .map_or(0, |last| last + 1);
    (first < values.len()).then_some(first)
}

/// Named pixel rectangles (first column, end column, first row, end row) of a
/// scene's film whose image and cache ratios the report states.
fn rectangles(id: &str, size: UVec2) -> Vec<(&'static str, [u32; 4])> {
    match (id, size.x, size.y) {
        ("bathroom", 512, 512) => vec![(
            "wall, columns 200 to 280, rows 20 to 130",
            [200, 280, 20, 130],
        )],
        ("house", 640, 360) => vec![
            (
                "gable wall of the right wing, columns 440 to 500, rows 150 to 230",
                [440, 500, 150, 230],
            ),
            (
                "ground-floor wall and window panes behind the porch, columns 340 to 440, rows 270 to 310",
                [340, 440, 270, 310],
            ),
        ],
        _ => Vec::new(),
    }
}

impl Analysis<'_> {
    fn report(&self, out: &mut String, counters: &[Counters]) -> Result<()> {
        let table = &self.snapshot.table;
        let frames = self.snapshot.frames;
        let window = self.snapshot.window;
        writeln!(
            out,
            "\n-- cache after {frames} frames (cell means over the next {window} frames) --"
        )?;
        let live: Vec<_> = table.live().collect();
        let valued: Vec<&Record> = live
            .iter()
            .map(|(_, _, record)| &table.records[*record])
            .filter(|record| record.last_traced_frame != 0)
            .collect();
        let frame = table.frame();
        let mut samples: Vec<f64> = valued.iter().map(|r| f64::from(r.samples)).collect();
        let mut ages: Vec<f64> = valued
            .iter()
            .map(|r| f64::from(frame - r.last_traced_frame))
            .collect();
        let at_limit = valued.iter().filter(|r| r.samples >= 32.0).count();
        writeln!(
            out,
            "table: {} cells with a record ({} with a completed update), {} slots wait for a record, pool of {} records; {} live slots share their checksum with one of the next 2 slots; {} lookups found 3 foreign cells since the cache was created",
            live.len(),
            valued.len(),
            table.pending,
            table.records.len(),
            table.shared_checksums(),
            table.probe_misses
        )?;
        writeln!(
            out,
            "cells with a completed update: updates counted per cell (limit 32): median {:.0}, {} at 32; frames since the last update: median {:.0}, largest {:.0}",
            median(&mut samples),
            percent(at_limit as f64 / valued.len().max(1) as f64),
            median(&mut ages),
            ages.last().copied().unwrap_or(0.0)
        )?;
        let now = counters[frames - 1];
        writeln!(
            out,
            "update pass of frame {frames}: {} cells could be updated, {} were updated, {} had no completed update, the oldest update was {} frames old",
            now.active, now.selected, now.unlit, now.oldest_age
        )?;
        let mut misses: Vec<f64> = (frames..frames + window)
            .map(|f| f64::from(counters[f].probe_misses - counters[f - 1].probe_misses))
            .collect();
        writeln!(
            out,
            "lookups that found 3 foreign cells, per frame, in the {window} frames after the copy: median {:.0}, largest {:.0}",
            median(&mut misses),
            misses.last().copied().unwrap_or(0.0)
        )?;
        writeln!(
            out,
            "stored points: {} of the {} cells with a record have no surface with a normal within 25 degrees of the stored normal within 1 cm along the stored normal",
            percent(1.0 - self.live_on_surface.0 as f64 / self.live_on_surface.1.max(1) as f64),
            self.live_on_surface.1
        )?;

        let total = self.rows.len().max(1) as f64;
        let count = |test: &dyn Fn(&Lookup) -> bool| {
            self.rows.iter().filter(|row| test(&row.lookup)).count() as f64 / total
        };
        writeln!(
            out,
            "lookups ({DRAWS} per point read, {} in all): {} return a stored value, {} find a cell without a completed update, {} find no cell, {} wait for a record, {} find 3 foreign cells",
            self.rows.len(),
            percent(count(&|l| matches!(l, Lookup::Value(_)))),
            percent(count(&|l| matches!(l, Lookup::Untraced(_)))),
            percent(count(&|l| matches!(l, Lookup::Absent))),
            percent(count(&|l| matches!(l, Lookup::Pending))),
            percent(count(&|l| matches!(l, Lookup::Full))),
        )?;
        let levels: BTreeSet<u32> = self.rows.iter().map(|row| row.level).collect();
        let by_level: Vec<String> = levels
            .iter()
            .map(|level| {
                let share =
                    self.rows.iter().filter(|row| row.level == *level).count() as f64 / total;
                format!("{:.2} m: {}", cell_size(*level), percent(share))
            })
            .collect();
        writeln!(out, "cell edge of the lookups: {}", by_level.join(", "))?;
        let valued_rows: Vec<_> = self
            .rows
            .iter()
            .filter_map(|row| Some((row, self.record(row)?)))
            .collect();
        let of_valued = |test: &dyn Fn(&Row, &Record, &Cell) -> bool| {
            percent(
                valued_rows
                    .iter()
                    .filter(|(row, (_, stored, cell))| test(row, stored, cell))
                    .count() as f64
                    / valued_rows.len().max(1) as f64,
            )
        };
        writeln!(
            out,
            "the lookups with a value find {} distinct cells; {} of these lookups find a cell with fewer than 16 counted updates, {} a cell whose stored point is hidden from the point read, {} a cell whose stored point is more than 1 cm off its surface",
            self.cells.len(),
            of_valued(&|_, stored, _| stored.samples < HISTORY_UPDATES),
            of_valued(&|row, _, _| row.hidden),
            of_valued(&|_, _, cell| !cell.on_surface),
        )?;

        writeln!(
            out,
            "lookups with a value: share within 10% / within 25% (lookups whose path-traced irradiance is below 1% of the mean are left out):"
        )?;
        let snapshot = self.snapshot;
        let mut line = |name: &str, shares: [f64; 3]| {
            writeln!(
                out,
                "  {name}: {} / {} ({} left out)",
                percent(shares[0]),
                percent(shares[1]),
                percent(shares[2])
            )
        };
        line(
            "cell value in the copy against path-traced irradiance at the stored point",
            self.shares(|_, record, cell| {
                (
                    light(snapshot.table.records[record].irradiance),
                    light(cell.truth),
                )
            }),
        )?;
        line(
            "cell mean over the window against path-traced irradiance at the stored point",
            self.shares(|_, record, cell| (light(snapshot.mean_of(record)), light(cell.truth))),
        )?;
        line(
            "path-traced irradiance at the stored point against that at the point read",
            self.shares(|row, _, cell| (light(cell.truth), light(self.truth[row.read]))),
        )?;
        line(
            "cell value in the copy against path-traced irradiance at the point read",
            self.shares(|row, record, _| {
                (
                    light(snapshot.table.records[record].irradiance),
                    light(self.truth[row.read]),
                )
            }),
        )?;
        line(
            "cell mean over the window against path-traced irradiance at the point read",
            self.shares(|row, record, _| {
                (light(snapshot.mean_of(record)), light(self.truth[row.read]))
            }),
        )?;

        writeln!(
            out,
            "light that the audited pixels reflect from the lookups with a value, divided by the light from path-traced irradiance at the points read: cell values in the copy {}, cell means over the window {}, path-traced irradiance at the stored points {}",
            ratio(self.light_ratio(
                |_| true,
                |record, _| snapshot.table.records[record].irradiance
            )),
            ratio(self.light_ratio(|_| true, |record, _| snapshot.mean_of(record))),
            ratio(self.light_ratio(|_| true, |_, cell| cell.truth)),
        )?;

        for level in levels {
            let keep = |row: &Row| row.level == level;
            writeln!(
                out,
                "  the same three ratios for the lookups with a cell edge of {:.2} m: {}, {}, {}",
                cell_size(level),
                ratio(
                    self.light_ratio(keep, |record, _| snapshot.table.records[record].irradiance)
                ),
                ratio(self.light_ratio(keep, |record, _| snapshot.mean_of(record))),
                ratio(self.light_ratio(keep, |_, cell| cell.truth)),
            )?;
        }
        for (name, hidden) in [("hidden from", true), ("visible from", false)] {
            let keep = |row: &Row| row.hidden == hidden;
            writeln!(
                out,
                "  the same three ratios for the lookups whose cell's stored point is {name} the point read: {}, {}, {}",
                ratio(
                    self.light_ratio(keep, |record, _| snapshot.table.records[record].irradiance)
                ),
                ratio(self.light_ratio(keep, |record, _| snapshot.mean_of(record))),
                ratio(self.light_ratio(keep, |_, cell| cell.truth)),
            )?;
        }

        // Change of each cell's value from frame to frame.
        let variations: Vec<(f64, f64, f64, f64)> = valued_rows
            .iter()
            .filter_map(|(_, (record, _, cell))| {
                let (deviation, largest) = snapshot.variation_of(*record)?;
                Some((
                    deviation,
                    largest,
                    light(snapshot.mean_of(*record)),
                    light(cell.truth),
                ))
            })
            .collect();
        let mut deviations: Vec<f64> = variations.iter().map(|v| v.0).collect();
        let mut largest: Vec<f64> = variations.iter().map(|v| v.1).collect();
        writeln!(
            out,
            "each cell's stored irradiance in the {window} frames after the copy, over the lookups with a value: standard deviation / mean of its luminance: median {:.3}, 90th percentile {:.3}; largest value / mean: median {:.2}, 90th percentile {:.2}; {} of these lookups find a cell whose largest value is more than 4 times its mean",
            quantile(&mut deviations, 0.5),
            quantile(&mut deviations, 0.9),
            quantile(&mut largest, 0.5),
            quantile(&mut largest, 0.9),
            percent(
                variations.iter().filter(|v| v.1 > 4.0).count() as f64
                    / variations.len().max(1) as f64
            ),
        )?;
        writeln!(
            out,
            "cell mean over the window divided by path-traced irradiance at the stored point, summed over lookups, by the cell's standard deviation / mean:"
        )?;
        for (name, range) in [
            ("below 0.1", 0.0..0.1),
            ("0.1 to 0.2", 0.1..0.2),
            ("0.2 to 0.4", 0.2..0.4),
            ("0.4 and above", 0.4..f64::INFINITY),
        ] {
            let inside: Vec<_> = variations.iter().filter(|v| range.contains(&v.0)).collect();
            let (cached, truth) = inside
                .iter()
                .fold((0.0, 0.0), |sum, v| (sum.0 + v.2, sum.1 + v.3));
            writeln!(
                out,
                "  {name}: {} of the lookups, ratio {}",
                percent(inside.len() as f64 / variations.len().max(1) as f64),
                ratio((truth > 0.0).then_some(cached / truth))
            )?;
        }

        // Causes.
        let mut by_cause: HashMap<Cause, (f64, f64, f64)> = HashMap::new();
        let (mut with_value, mut traced) = (0.0, 0.0);
        for row in &self.rows {
            let (Some(cause), Some((record, _, _))) = (self.cause(row), self.record(row)) else {
                continue;
            };
            let albedo = self.reads[row.read].albedo();
            let error =
                light(albedo * snapshot.mean_of(record)) - light(albedo * self.truth[row.read]);
            traced += light(albedo * self.truth[row.read]);
            with_value += 1.0;
            let entry = by_cause.entry(cause).or_default();
            entry.0 += 1.0;
            entry.1 += error;
            entry.2 += error.abs();
        }
        writeln!(
            out,
            "lookups with a value by the first test that applies (share of lookups; their summed error; their summed absolute error; both as a share of the light from path-traced irradiance):"
        )?;
        for cause in Cause::ALL {
            let (count, error, absolute) = by_cause.get(&cause).copied().unwrap_or_default();
            writeln!(
                out,
                "  {}: {}; {:+.1}%; {:.1}%",
                cause.text(),
                percent(count / f64::max(with_value, 1.0)),
                100.0 * error / f64::max(traced, 1e-30),
                100.0 * absolute / f64::max(traced, 1e-30)
            )?;
        }

        // Update rays.
        let mut rays = UpdateRays::default();
        for cell in self.cells.values() {
            rays.sky += cell.rays.sky;
            rays.far += cell.rays.far;
            rays.value += cell.rays.value;
            rays.cold += cell.rays.cold;
            rays.failed += cell.rays.failed;
            rays.back += cell.rays.back;
            rays.hidden += cell.rays.hidden;
        }
        let all = f64::from(rays.sky + rays.far + rays.value + rays.cold + rays.failed).max(1.0);
        writeln!(
            out,
            "update rays ({UPDATE_RAYS} from the stored point of each cell found): {} leave the scene, {} are longer than 50 m, {} read a stored value, {} read a cell without a value, {} wait for a record or find 3 foreign cells; {} hit the back of a single-sided triangle; {} of the rays that read a stored value read a cell whose stored point is hidden from the ray's end",
            percent(f64::from(rays.sky) / all),
            percent(f64::from(rays.far) / all),
            percent(f64::from(rays.value) / all),
            percent(f64::from(rays.cold) / all),
            percent(f64::from(rays.failed) / all),
            percent(f64::from(rays.back) / all),
            percent(f64::from(rays.hidden) / f64::from(rays.value).max(1.0)),
        )?;
        writeln!(
            out,
            "cell mean over the window divided by path-traced irradiance at the stored point, summed over lookups, by the number of the cell's 8 update rays that read a cell without a value:"
        )?;
        for (name, range) in [("0", 0..1), ("1", 1..2), ("2 or 3", 2..4), ("4 to 8", 4..9)] {
            let (mut cached, mut truth, mut lookups) = (0.0, 0.0, 0usize);
            for row in &self.rows {
                let Some((record, _, cell)) = self.record(row) else {
                    continue;
                };
                if range.contains(&cell.rays.cold) {
                    cached += light(snapshot.mean_of(record));
                    truth += light(cell.truth);
                    lookups += 1;
                }
            }
            writeln!(
                out,
                "  {name}: {} of the lookups, ratio {}",
                percent(lookups as f64 / f64::max(with_value, 1.0)),
                ratio((truth > 0.0).then_some(cached / truth))
            )?;
        }
        Ok(())
    }
}

/// A cell that a lookup of the last copy of the cache found.
struct AuditedCell {
    /// The cell's stored point and normal.
    position: Vec3,
    normal: Vec3,
    /// Luminance of the cell's mean stored irradiance over the window.
    value: f64,
    /// Luminance of the path-traced irradiance at the stored point.
    truth: f64,
}

/// The measurements of one scene.
struct Audit {
    report: String,
    /// The cells that the lookups of the copy after the last settle period found.
    cells: Vec<AuditedCell>,
}

/// Audits the benchmark scene `id` at half of its film size and returns the report.
fn audit(id: &str) -> Result<String> {
    let index = scene::benchmark::index(id).ok_or("scene missing from benchmark/scenes.json")?;
    let size = scene::benchmark::view(&scene::benchmark::read(index)?).size / REDUCTION;
    Ok(audit_subject(Subject::Benchmark(index), id, size, 0x5EED + index as u64)?.report)
}

/// Renders `subject` in both renderers on a film of `size` pixels and
/// measures its world cache. `id` names the scene in the report, and `seed`
/// starts the random numbers of the audit's own rays. With
/// `SOLARIK_CACHE_AUDIT_CAPTURE` set to a directory, it also writes there the
/// report, both images, and one CSV row per lookup.
fn audit_subject(subject: Subject, id: &str, size: UVec2, seed: u64) -> Result<Audit> {
    let realtime = realtime(subject, size)?;
    let reference = reference_image(subject, size)?;
    let view = subject.view()?;
    let camera = view.transform.translation;
    let mut random = Random(seed);

    let mut game = Renderer::new(&[Mode::Reference])?;
    let run = game.start_probes(subject)?;

    // The surface of every audited pixel, and the point where its indirect ray ends.
    let audited: Vec<UVec2> = (0..size.y)
        .step_by(STRIDE)
        .flat_map(|y| (0..size.x).step_by(STRIDE).map(move |x| UVec2::new(x, y)))
        .collect();
    let camera_rays: Vec<_> = audited
        .iter()
        .map(|pixel| camera_ray(&view.transform, view.fov_degrees, size, *pixel))
        .collect();
    let mut pixels = Pixels {
        audited: audited.len(),
        ..default()
    };
    let (mut receivers, mut rays) = (Vec::new(), Vec::new());
    // Hits that `first_surfaces` rejects.
    let mut rejected = 0;
    for (pixel, surface) in
        audited
            .iter()
            .zip(game.first_surfaces(&run, &camera_rays, &mut rejected)?)
    {
        let Some(surface) = surface else {
            pixels.sky += 1;
            continue;
        };
        if surface.has(Probe::EMITS) {
            pixels.emitter += 1;
        } else if surface.has(Probe::SINGLE_SIDED_BACK) {
            pixels.back += 1;
        } else {
            rays.push((
                surface.position + surface.normal * RAY_OFFSET_M,
                random.cosine_direction(surface.normal),
            ));
            receivers.push((*pixel, surface.colour));
        }
    }
    let mut reads = Vec::new();
    for ((pixel, receiver), surface) in
        receivers
            .into_iter()
            .zip(game.first_surfaces(&run, &rays, &mut rejected)?)
    {
        let Some(surface) = surface else {
            pixels.leaves += 1;
            continue;
        };
        if surface.has(Probe::EMITS) {
            pixels.ends_on_emitter += 1;
        } else if surface.has(Probe::SINGLE_SIDED_BACK) {
            pixels.ends_on_back += 1;
        } else if surface.transmission > 0.0 {
            pixels.ends_on_transmitting += 1;
        } else {
            reads.push(Read {
                pixel,
                receiver,
                surface,
            });
        }
    }
    if reads.is_empty() {
        return Err(format!("{id}: no indirect ray of an audited pixel reads the cache").into());
    }

    // Each point read asks every copy of the cache for the same cells.
    let draws: Vec<[[f32; 4]; DRAWS]> = reads
        .iter()
        .map(|_| std::array::from_fn(|_| random.four()))
        .collect();
    let mut analyses: Vec<Analysis> = Vec::new();
    let mut irradiance: Vec<Probe> = reads
        .iter()
        .map(|read| Probe::irradiance(read.surface.position, read.surface.normal))
        .collect();
    // For each copy: the index in `irradiance` of the probe at each cell's stored point.
    let mut stored_probes: Vec<HashMap<usize, usize>> = Vec::new();
    for snapshot in &realtime.snapshots {
        let table = &snapshot.table;
        let mut rows = Vec::with_capacity(reads.len() * DRAWS);
        let mut probes = HashMap::new();
        let mut visibility = Vec::new();
        for (index, (read, draws)) in reads.iter().zip(&draws).enumerate() {
            for u in draws {
                let (lookup, level) = table.query(
                    read.surface.position,
                    read.surface.normal,
                    camera,
                    read.surface.distance,
                    true,
                    *u,
                );
                if let Lookup::Value(record) = lookup {
                    let stored = &table.records[record];
                    probes.entry(record).or_insert_with(|| {
                        irradiance.push(Probe::irradiance(stored.position, stored.normal));
                        irradiance.len() - 1
                    });
                    let from = read.surface.position + read.surface.normal * RAY_OFFSET_M;
                    let to = stored.position + stored.normal * RAY_OFFSET_M;
                    if let Some(direction) = (to - from).try_normalize() {
                        visibility.push((rows.len(), from, direction, from.distance(to)));
                    }
                }
                rows.push(Row {
                    read: index,
                    lookup,
                    level,
                    hidden: false,
                });
            }
        }
        let blockers = game.probe(
            &run,
            &visibility
                .iter()
                .map(|(_, from, direction, _)| Probe::surface(*from, *direction))
                .collect::<Vec<_>>(),
            1,
        )?;
        for ((row, _, _, length), blocker) in visibility.iter().zip(blockers) {
            rows[*row].hidden = blocker.z >= 0.0 && blocker.z < length - RAY_OFFSET_M;
        }
        stored_probes.push(probes);
        analyses.push(Analysis {
            snapshot,
            reads: &reads,
            truth: &[],
            rows,
            cells: HashMap::new(),
            live_on_surface: (0, 0),
        });
    }
    let first_repeat = irradiance.len();
    let repeats = REPEATS.min(reads.len());
    let repeated: Vec<Probe> = (0..repeats)
        .map(|i| irradiance[i * reads.len() / repeats])
        .collect();
    irradiance.extend(repeated);
    eprintln!(
        "{id}: {} points read, {} irradiance probes of {PATHS} paths",
        reads.len(),
        irradiance.len()
    );
    let measured = game.probe(&run, &irradiance, PATHS)?;
    let truth = &measured[..reads.len()];

    for ((analysis, probes), snapshot) in analyses
        .iter_mut()
        .zip(&stored_probes)
        .zip(&realtime.snapshots)
    {
        let table = &snapshot.table;
        analysis.truth = truth;
        let live: Vec<usize> = table
            .live()
            .map(|(_, _, record)| record)
            .filter(|record| table.records[*record].normal.is_normalized())
            .collect();
        let live_on_surface = table.on_surfaces(&mut game, &run, &live, &mut rejected)?;
        analysis.live_on_surface = (live_on_surface.iter().filter(|on| **on).count(), live.len());
        let on_surface: HashMap<usize, bool> = live.iter().copied().zip(live_on_surface).collect();

        // Where the update rays of each cell found end.
        let found: Vec<usize> = probes.keys().copied().collect();
        let update_rays: Vec<_> = found
            .iter()
            .flat_map(|record| {
                let stored = table.records[*record];
                std::iter::repeat_n(stored, UPDATE_RAYS)
            })
            .map(|stored| {
                (
                    stored.position + stored.normal * RAY_OFFSET_M,
                    random.cosine_direction(stored.normal),
                )
            })
            .collect();
        let ends = game.first_surfaces(&run, &update_rays, &mut rejected)?;
        let mut counts = vec![UpdateRays::default(); found.len()];
        // For each ray that reads a stored value: its cell, and the ray from
        // its end to the stored point of the cell it reads.
        let mut visibility = Vec::new();
        for (cell, ends) in ends.as_chunks::<UPDATE_RAYS>().0.iter().enumerate() {
            let rays = &mut counts[cell];
            for end in ends {
                let Some(end) = end else {
                    rays.sky += 1;
                    continue;
                };
                rays.back += u32::from(end.has(Probe::SINGLE_SIDED_BACK));
                if end.distance > UPDATE_RAY_LIMIT_M {
                    rays.far += 1;
                    continue;
                }
                let (lookup, _) = table.query(
                    end.position,
                    end.normal,
                    camera,
                    end.distance,
                    false,
                    random.four(),
                );
                match lookup {
                    Lookup::Value(read) => {
                        rays.value += 1;
                        let stored = &table.records[read];
                        let from = end.position + end.normal * RAY_OFFSET_M;
                        let to = stored.position + stored.normal * RAY_OFFSET_M;
                        if let Some(direction) = (to - from).try_normalize() {
                            visibility.push((cell, from, direction, from.distance(to)));
                        }
                    }
                    Lookup::Untraced(_) | Lookup::Absent => rays.cold += 1,
                    Lookup::Pending | Lookup::Full => rays.failed += 1,
                }
            }
        }
        let blockers = game.probe(
            &run,
            &visibility
                .iter()
                .map(|(_, from, direction, _)| Probe::surface(*from, *direction))
                .collect::<Vec<_>>(),
            1,
        )?;
        for ((cell, _, _, length), blocker) in visibility.iter().zip(blockers) {
            counts[*cell].hidden +=
                u32::from(blocker.z >= 0.0 && blocker.z < length - RAY_OFFSET_M);
        }
        for (record, rays) in found.iter().zip(counts) {
            analysis.cells.insert(
                *record,
                Cell {
                    truth: measured[probes[record]],
                    on_surface: on_surface.get(record).copied().unwrap_or(false),
                    rays,
                },
            );
        }
    }

    // The report.
    let mut out = String::new();
    writeln!(
        out,
        "\n==== {id}{}, film of {} x {} pixels ====",
        if scene::benchmark::diffuse_variant() {
            " with every opaque material a diffuse reflector (SOLARIK_BENCHMARK_DIFFUSE)"
        } else {
            ""
        },
        size.x,
        size.y
    )?;
    let share = |count: usize, of: usize| percent(count as f64 / of.max(1) as f64);
    let traced = pixels.audited - pixels.sky - pixels.emitter - pixels.back;
    writeln!(
        out,
        "audited pixels: {}; {} show no surface, {} show an emitter, {} show the back of a single-sided triangle",
        pixels.audited,
        share(pixels.sky, pixels.audited),
        share(pixels.emitter, pixels.audited),
        share(pixels.back, pixels.audited)
    )?;
    writeln!(
        out,
        "indirect rays: {traced}; {} leave the scene, {} end on an emitter, {} end on the back of a single-sided triangle, {} end on a surface that transmits light diffusely, {} read the cache ({} points read)",
        share(pixels.leaves, traced),
        share(pixels.ends_on_emitter, traced),
        share(pixels.ends_on_back, traced),
        share(pixels.ends_on_transmitting, traced),
        share(reads.len(), traced),
        reads.len()
    )?;
    let pairs: Vec<(f64, f64)> = (0..repeats)
        .map(|i| {
            (
                light(measured[first_repeat + i]),
                light(measured[i * reads.len() / repeats]),
            )
        })
        .collect();
    let floor = 0.01 * truth.iter().map(|value| light(*value)).sum::<f64>() / truth.len() as f64;
    let kept: Vec<_> = pairs.iter().filter(|(_, b)| *b >= floor).collect();
    let agree = |tolerance: f64| {
        kept.iter()
            .filter(|(a, b)| !outside(*a, *b, tolerance))
            .count() as f64
            / kept.len().max(1) as f64
    };
    writeln!(
        out,
        "two path-traced measurements of {PATHS} paths at one point, {} points: {} within 10%, {} within 25%",
        kept.len(),
        percent(agree(0.1)),
        percent(agree(0.25))
    )?;
    writeln!(
        out,
        "ray probes whose reported position is not at the reported distance on the ray, counted as rays without a surface: {rejected}"
    )?;
    for analysis in &analyses {
        analysis.report(&mut out, &realtime.counters)?;
    }

    // Images.
    writeln!(out, "\n-- images --")?;
    let whole = [0, size.x, 0, size.y];
    let mut named = vec![("whole image", whole)];
    named.extend(rectangles(id, size));
    for (name, [x0, x1, y0, y1]) in named {
        let base = rectangle_mean(&reference, size, x0..x1, y0..y1);
        let mut line = format!("{name}: realtime mean of {IMAGE_FRAMES} frames / reference:");
        for analysis in &analyses {
            let image = rectangle_mean(&analysis.snapshot.image, size, x0..x1, y0..y1);
            let inside = |row: &Row| {
                let pixel = analysis.reads[row.read].pixel;
                (x0..x1).contains(&pixel.x) && (y0..y1).contains(&pixel.y)
            };
            let snapshot = analysis.snapshot;
            write!(
                line,
                " {:.3} after {} frames (cache light ratio of this rectangle's lookups: copy {}, mean {}, path-traced at the stored points {});",
                image / base,
                snapshot.frames,
                ratio(analysis.light_ratio(inside, |record, _| {
                    snapshot.table.records[record].irradiance
                })),
                ratio(analysis.light_ratio(inside, |record, _| snapshot.mean_of(record))),
                ratio(analysis.light_ratio(inside, |_, cell| cell.truth)),
            )?;
        }
        writeln!(out, "{line}")?;
    }
    let last = analyses.last().ok_or("no copy of the cache")?;
    let mut tiles = Vec::new();
    for ty in 0..TILES {
        for tx in 0..TILES {
            let (x, y) = (
                tx * size.x / TILES..(tx + 1) * size.x / TILES,
                ty * size.y / TILES..(ty + 1) * size.y / TILES,
            );
            let base = rectangle_mean(&reference, size, x.clone(), y.clone());
            let image = rectangle_mean(&last.snapshot.image, size, x.clone(), y.clone());
            if base < 0.05 * image_mean(&reference) || !outside(image, base, 0.2) {
                continue;
            }
            let inside = |row: &Row| {
                let pixel = last.reads[row.read].pixel;
                x.contains(&pixel.x) && y.contains(&pixel.y)
            };
            tiles.push(format!(
                "column {tx} row {ty}: image {:.2}, cache mean {}, path-traced at the stored points {}",
                image / base,
                ratio(last.light_ratio(inside, |record, _| last.snapshot.mean_of(record))),
                ratio(last.light_ratio(inside, |_, cell| cell.truth)),
            ));
        }
    }
    writeln!(
        out,
        "tiles ({TILES} x {TILES}) whose realtime mean after {} frames is more than 20% from the reference, with the cache light ratio of the tile's lookups: {}",
        last.snapshot.frames,
        if tiles.is_empty() {
            "none".into()
        } else {
            format!("\n  {}", tiles.join("\n  "))
        }
    )?;

    // Lag.
    writeln!(out, "\n-- response --")?;
    let mut lit = realtime.lit.clone();
    let lit_mean = lit.iter().sum::<f64>() / lit.len() as f64;
    let deviation =
        (lit.iter().map(|v| (v - lit_mean).powi(2)).sum::<f64>() / lit.len() as f64).sqrt();
    writeln!(
        out,
        "mean luminance of the {MEAN_FRAMES} frames after frame {}: {lit_mean:.5}, standard deviation between frames {} of it, median {:.5}",
        SETTLE[SETTLE.len() - 1],
        percent(deviation / lit_mean),
        median(&mut lit)
    )?;
    let tail = &realtime.reset[LAG_FRAMES - IMAGE_FRAMES..];
    let level = tail.iter().sum::<f64>() / tail.len() as f64;
    let frame = |frames: Option<usize>| {
        frames.map_or(format!("no frame of the {LAG_FRAMES}"), |frame| {
            format!("frame {frame}")
        })
    };
    writeln!(
        out,
        "after a reset of the cache and of the pixel histories: the frame mean stays within 5% of the mean of frames {} to {LAG_FRAMES} ({:.3} of the mean before the reset) from {}; frame 0 has {} of it, frame 10 {}, frame 30 {}",
        LAG_FRAMES - IMAGE_FRAMES,
        level / lit_mean,
        frame(settled(&realtime.reset, level, 0.05 * level)),
        percent(realtime.reset[0] / level),
        percent(realtime.reset[10] / level),
        percent(realtime.reset[30] / level),
    )?;
    writeln!(
        out,
        "after every emitter, the sky and the camera's sky background are set to zero: the frame mean stays below 5% of the lit mean from {}; frame 0 has {} of the lit mean, frame 10 {}, frame 30 {}, frame 100 {}, frame {} {}",
        frame(settled(&realtime.dark, 0.0, 0.05 * lit_mean)),
        percent(realtime.dark[0] / lit_mean),
        percent(realtime.dark[10] / lit_mean),
        percent(realtime.dark[30] / lit_mean),
        percent(realtime.dark[100] / lit_mean),
        LAG_FRAMES - 1,
        percent(realtime.dark[LAG_FRAMES - 1] / lit_mean),
    )?;

    if let Some(directory) = std::env::var_os("SOLARIK_CACHE_AUDIT_CAPTURE").map(PathBuf::from) {
        std::fs::create_dir_all(&directory)?;
        std::fs::write(directory.join(format!("{id}.txt")), &out)?;
        crate::output::write_linear(
            &directory.join(format!("{id}-reference.exr")),
            size,
            &reference,
        )?;
        for analysis in &analyses {
            let frames = analysis.snapshot.frames;
            crate::output::write_linear(
                &directory.join(format!("{id}-realtime-{frames}.exr")),
                size,
                &analysis.snapshot.image,
            )?;
            std::fs::write(
                directory.join(format!("{id}-{frames}.csv")),
                analysis.csv()?,
            )?;
        }
        let mut series = String::from("frame,reset,dark\n");
        for (frame, (reset, dark)) in realtime.reset.iter().zip(&realtime.dark).enumerate() {
            writeln!(series, "{frame},{reset},{dark}")?;
        }
        std::fs::write(directory.join(format!("{id}-response.csv")), series)?;
        let mut series =
            String::from("frame,occupied,pending,probe_misses,active,selected,unlit,oldest_age\n");
        for (frame, c) in realtime.counters.iter().enumerate() {
            writeln!(
                series,
                "{frame},{},{},{},{},{},{},{}",
                c.occupied, c.pending, c.probe_misses, c.active, c.selected, c.unlit, c.oldest_age
            )?;
        }
        std::fs::write(directory.join(format!("{id}-counters.csv")), series)?;
    }
    let cells = analyses.last().map_or_else(Vec::new, |analysis| {
        analysis
            .cells
            .iter()
            .map(|(record, cell)| {
                let stored = &analysis.snapshot.table.records[*record];
                AuditedCell {
                    position: stored.position,
                    normal: stored.normal,
                    value: light(analysis.snapshot.mean_of(*record)),
                    truth: light(cell.truth),
                }
            })
            .collect()
    });
    Ok(Audit { report: out, cells })
}

impl Analysis<'_> {
    /// One row per lookup: the point read, the cell found and every
    /// measurement of it.
    fn csv(&self) -> Result<String> {
        let mut out = String::from(
            "pixel_x,pixel_y,lookup,level,record,hidden,cause,\
             read_x,read_y,read_z,read_nx,read_ny,read_nz,ray_m,\
             receiver_r,receiver_g,receiver_b,colour_r,colour_g,colour_b,\
             read_e_r,read_e_g,read_e_b,\
             stored_x,stored_y,stored_z,stored_nx,stored_ny,stored_nz,samples,last_traced_frame,on_surface,\
             copy_r,copy_g,copy_b,mean_r,mean_g,mean_b,mean_frames,\
             stored_e_r,stored_e_g,stored_e_b,\
             rays_sky,rays_far,rays_value,rays_cold,rays_failed,rays_back,rays_hidden,\
             window_deviation,window_largest\n",
        );
        let v = |value: Vec3| format!("{},{},{}", value.x, value.y, value.z);
        for row in &self.rows {
            let read = &self.reads[row.read];
            let name = match row.lookup {
                Lookup::Value(_) => "value",
                Lookup::Untraced(_) => "no_update",
                Lookup::Absent => "absent",
                Lookup::Pending => "pending",
                Lookup::Full => "full",
            };
            write!(
                out,
                "{},{},{name},{},",
                read.pixel.x, read.pixel.y, row.level
            )?;
            let found = self.record(row);
            write!(
                out,
                "{},{},{},",
                found.map_or(-1, |(record, _, _)| record as i64),
                u8::from(row.hidden),
                self.cause(row)
                    .map_or(String::new(), |cause| format!("{cause:?}")),
            )?;
            write!(
                out,
                "{},{},{},{},{},{}",
                v(read.surface.position),
                v(read.surface.normal),
                read.surface.distance,
                v(read.receiver),
                v(read.surface.colour),
                v(self.truth[row.read]),
            )?;
            match found {
                Some((record, stored, cell)) => writeln!(
                    out,
                    ",{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                    v(stored.position),
                    v(stored.normal),
                    stored.samples,
                    stored.last_traced_frame,
                    u8::from(cell.on_surface),
                    v(stored.irradiance),
                    v(self.snapshot.mean_of(record)),
                    self.snapshot.mean[record].1,
                    v(cell.truth),
                    cell.rays.sky,
                    cell.rays.far,
                    cell.rays.value,
                    cell.rays.cold,
                    cell.rays.failed,
                    cell.rays.back,
                    cell.rays.hidden,
                    self.snapshot
                        .variation_of(record)
                        .map_or(",".into(), |(deviation, largest)| format!(
                            "{deviation},{largest}"
                        )),
                )?,
                None => writeln!(out, "{}", ",".repeat(28))?,
            }
        }
        Ok(out)
    }
}

/// Audits the world cache in the scenes that `SOLARIK_CACHE_AUDIT_SCENES`
/// names (comma-separated ids of `benchmark/scenes.json`), or in cornell-box,
/// veach-ajar, veach-bidir, bathroom, bedroom, lamp and house, and prints one
/// report per scene. The reports are measurements: the test fails only when a
/// step of the measurement fails.
///
/// With `SOLARIK_BENCHMARK_DIFFUSE` set, both renderers render a variant of
/// each scene in which every opaque material reflects diffusely only
/// (`scene::benchmark::diffuse_variant`). A cell's update multiplies the
/// irradiance that it reads by the base colour of the surface read, which is
/// the reflected light of a diffuse reflector. In the variant this product is
/// exact, so a remaining difference between a cell and the path-traced
/// irradiance at its stored point comes from the update rule and not from
/// specular reflection that the product leaves out.
#[test]
#[ignore = "needs a GPU with ray queries and the benchmark scenes; several minutes per scene"]
fn world_cache_against_path_traced_irradiance() -> Result<()> {
    let scenes = std::env::var("SOLARIK_CACHE_AUDIT_SCENES").unwrap_or_else(|_| {
        "cornell-box,veach-ajar,veach-bidir,bathroom,bedroom,lamp,house".into()
    });
    for id in scenes.split(',').map(str::trim).filter(|id| !id.is_empty()) {
        eprintln!("{}", audit(id)?);
    }
    Ok(())
}

/// Tolerance of the summed cell values of the far wall of `Subject::GlossyRoom`
/// against the summed path-traced irradiance at the cells' stored points.
/// Measured: 0.925 to 0.936 in three runs. In a test build whose cells keep a
/// history of 16 updates at all times it is 0.996: a cell shortens its
/// history after a large change of its value, a bright update is such a
/// change, and the updates after it then replace it sooner than they replace
/// other updates (`cache_blend_amount` in `world_cache_update.wesl`).
const GLOSSY_ROOM_TOLERANCE: f64 = 0.10;

/// The far end wall of `Subject::GlossyRoom` receives the light of the strip
/// directly and again by reflection from the metal floor. That light meets
/// the floor at 2 to 21 degrees from its plane, and the floor reflects it
/// within a narrow cone around the mirror direction.
/// A cache update that treats the floor as a diffuse reflector of its base
/// colour leaves most of the reflected part out: the cells of the far wall
/// then hold 0.706 of the path-traced irradiance. An update follows the
/// floor's specular lobe (`specular_bounce` in `world_cache_update.wesl`).
/// This test audits the room and compares the cells whose stored point lies
/// on the far wall with the path-traced irradiance at those points.
#[test]
#[ignore = "needs a GPU with ray queries; several minutes"]
fn cells_of_a_wall_lit_by_way_of_a_metal_floor_hold_the_path_traced_light() -> Result<()> {
    let audit = audit_subject(
        Subject::GlossyRoom,
        "glossy-room",
        UVec2::new(320, 180),
        0x5EED,
    )?;
    eprintln!("{}", audit.report);
    let far = -scene::GLOSSY_ROOM_HALF_LENGTH;
    let wall: Vec<_> = audit
        .cells
        .iter()
        .filter(|cell| (cell.position.z - far).abs() < 0.02 && cell.normal.z > 0.9)
        .collect();
    assert!(
        wall.len() >= 40,
        "only {} cells on the far wall",
        wall.len()
    );
    let value: f64 = wall.iter().map(|cell| cell.value).sum();
    let truth: f64 = wall.iter().map(|cell| cell.truth).sum();
    eprintln!(
        "glossy-room: {} cells on the far wall hold {:.3} of the path-traced irradiance at their stored points",
        wall.len(),
        value / truth
    );
    assert!(
        (value / truth - 1.0).abs() <= GLOSSY_ROOM_TOLERANCE,
        "the cells of the far wall hold {:.3} of the path-traced irradiance",
        value / truth
    );
    Ok(())
}

/// The first frame from which a series stays within a tolerance of a target.
#[test]
fn settled_names_the_first_frame_that_stays_within_the_tolerance() {
    assert_eq!(
        settled(&[1.0, 0.5, 0.2, 0.04, 0.2, 0.03, 0.01], 0.0, 0.05),
        Some(5)
    );
    assert_eq!(settled(&[0.01, 0.02], 0.0, 0.05), Some(0));
    assert_eq!(settled(&[0.01, 0.2], 0.0, 0.05), None);
    assert_eq!(settled(&[0.8, 0.97, 1.02], 1.0, 0.05), Some(1));
}

/// 10,000 directions from `Random::cosine_direction` have a mean cosine to
/// the normal of 2/3 within 1%, which is the mean of a density proportional
/// to the cosine, and none points below the surface.
#[test]
fn cosine_directions_have_a_mean_cosine_of_two_thirds() {
    let mut random = Random(7);
    let normal = Vec3::new(0.3, -0.5, 0.8).normalize();
    let cosines: Vec<f32> = (0..10_000)
        .map(|_| random.cosine_direction(normal).dot(normal))
        .collect();
    assert!(cosines.iter().all(|cosine| *cosine >= -1.0e-6));
    let mean = cosines.iter().sum::<f32>() / cosines.len() as f32;
    assert!(
        (mean / (2.0 / 3.0) - 1.0).abs() < 0.01,
        "mean cosine {mean}"
    );
}

/// The camera ray of a pixel on the film's vertical centre line at a quarter
/// of the height makes half the tangent of the half field of view with the
/// camera's forward axis.
#[test]
fn camera_rays_follow_the_vertical_field_of_view() {
    let camera = Transform::from_xyz(1.0, 2.0, 3.0).looking_to(Vec3::X, Vec3::Y);
    // Pixel rows 249 and 250 of 1,000 meet at ndc y = 0.5; row 250's centre is at 0.499.
    let (origin, direction) =
        camera_ray(&camera, 60.0, UVec2::new(2000, 1000), UVec2::new(1000, 250));
    assert_eq!(origin, Vec3::new(1.0, 2.0, 3.0));
    let expected = 0.499 * 30f32.to_radians().tan();
    assert!(
        (direction.y / direction.x - expected).abs() < 1.0e-4,
        "{direction}"
    );
    // Column 1000's centre is half a pixel right of the centre line: 0.0005 x aspect 2.
    let sideways = 0.0005 * 2.0 * 30f32.to_radians().tan();
    assert!(
        (direction.z / direction.x - sideways).abs() < 1.0e-4,
        "{direction}"
    );
}
