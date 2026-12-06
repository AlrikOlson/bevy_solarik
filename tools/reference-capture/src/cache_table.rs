//! A CPU copy of one camera's world cache (`CacheTable`) and the cell that the
//! cache's shaders assign to a point (`cell_of`).
//!
//! The world cache of the realtime renderer stores irradiance per cell. A cell
//! is a cube of a grid in world space together with one of the bins that
//! `floor(2 n)` gives for a unit normal n, and a level: the grid of level L
//! has cubes of 0.15 m x 2^L. A hash table of 1,048,576 slots maps a cell to a
//! record. A lookup computes the cell's first slot and a 32-bit checksum, and
//! searches 3 consecutive slots for the checksum
//! (`src/realtime/world_cache_query.wesl`).
//!
//! A lookup of a surface point reads one of two cells: the cell of the point
//! moved in the surface's plane by up to half a cell in each of two
//! directions, when that cell holds irradiance, and the cell of the point
//! itself otherwise. Every lookup offers its point to the cell of the point.
//! Each update of a cell traces its rays from the point of one of the lookups
//! that reached the cell since the update before, each with the same chance.
//! So a record's stored point lies on a surface and inside the record's cell.
//!
//! `CacheTable::read` copies the table and every record from the GPU.
//! `cell_of` and `moved_cell` repeat the shader's arithmetic on the CPU, and
//! `CacheTable::query` repeats a lookup without changing the table, so a test
//! can ask which record a lookup at any point would return. The first test of
//! this module checks the CPU arithmetic against the GPU: the stored point
//! and normal of every live record must give the checksum that the GPU wrote
//! into the record's slot. The second test checks with ray probes of the
//! reference path tracer that every stored point lies on a surface.
use super::*;
use bevy_solarik::realtime::graphics_debug::{CACHE_LAYOUT, cache_pool};

/// Edge length in metres of a cell of level 0
/// (`WORLD_CACHE_POSITION_BASE_CELL_SIZE`).
pub(super) const BASE_CELL_M: f32 = 0.15;
/// The level of a lookup at distance d from the camera is near
/// log2(1 + d / `LEVEL_DISTANCE_M`) (`WORLD_CACHE_POSITION_LOD_SCALE`).
const LEVEL_DISTANCE_M: f32 = 15.0;
/// Slots that a lookup searches (`WORLD_CACHE_MAX_SEARCH_STEPS`).
pub(super) const SEARCH_SLOTS: u32 = 3;
/// The life word of a slot whose record the full pool could not supply
/// (`CACHE_RECORD_PENDING`).
const PENDING: u32 = u32::MAX;
/// Highest level that `CacheTable::level_of_record` tries: cells of 0.15 m x
/// 2^12 = 614 m.
const MAX_LEVEL: u32 = 12;

/// The first hash slot and the checksum of one cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Cell {
    pub key: u32,
    pub checksum: u32,
}

/// One record of the cache.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Record {
    /// The point from which the cache traced the cell's last update: the
    /// point of one of the lookups that reached the cell before that update,
    /// or the point of the lookup that created the cell.
    pub position: Vec3,
    /// The surface normal of that lookup.
    pub normal: Vec3,
    /// The stored irradiance.
    pub irradiance: Vec3,
    /// Updates that the stored irradiance averages, at most 32.
    pub samples: f32,
    /// The render frame of the last update; 0 before the first update.
    pub last_traced_frame: u32,
    /// The slot that holds this record.
    pub hash_slot: u32,
    /// Edge length in metres of the cube of the record's cell.
    pub cell_size: f32,
}

impl Record {
    /// Whether this record, read one frame after `earlier`, still holds the
    /// cell that `earlier` held: the same slot, at least as many averaged
    /// updates, and a completed update if `earlier` had one. The cache sets
    /// the update count and the frame of the last update to zero when it
    /// frees a record.
    pub(super) fn continues(&self, earlier: &Self) -> bool {
        self.hash_slot == earlier.hash_slot
            && self.samples >= earlier.samples
            && (earlier.last_traced_frame == 0 || self.last_traced_frame != 0)
    }
}

/// What a lookup of a cell finds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Lookup {
    /// The record at this index holds irradiance.
    Value(usize),
    /// The record at this index exists and no update has completed for it.
    Untraced(usize),
    /// The cell has a slot and the full record pool has not supplied a record.
    Pending,
    /// None of the 3 searched slots holds the cell and at least one of them
    /// is empty, so the shader's lookup creates the cell.
    Absent,
    /// The 3 searched slots hold other cells.
    Full,
}

pub(super) struct CacheTable {
    checksums: Vec<u32>,
    life: Vec<u32>,
    /// Every record of the pool, live or free.
    pub records: Vec<Record>,
    /// Records in use.
    pub occupied: u32,
    /// Slots that wait for a record.
    pub pending: u32,
    /// Lookups since the cache was created whose 3 slots held other cells.
    pub probe_misses: u32,
}

fn pcg_hash(input: u32) -> u32 {
    let state = input.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

/// Edge length in metres of the cells of `level`.
pub(super) fn cell_size(level: u32) -> f32 {
    BASE_CELL_M * (level as f32).exp2()
}

/// The level of a lookup at `distance` metres from the camera. With
/// l = log2(1 + distance / 15 m), the level is floor(l) + 1 when the uniform
/// random number `u` is below fract(l)^3, and floor(l) otherwise
/// (`get_cell_size`).
pub(super) fn level_of(distance: f32, u: f32) -> u32 {
    let l = (1.0 + distance / LEVEL_DISTANCE_M).log2();
    l.floor() as u32 + u32::from(u < l.fract().powi(3))
}

/// The cell of `level` that holds `position` for a surface with unit normal
/// `normal` (`quantize_position`, `quantize_normal`, `compute_key`,
/// `compute_checksum`).
pub(super) fn cell_of(position: Vec3, normal: Vec3, level: u32) -> Cell {
    let size = cell_size(level);
    let cube = (position / size + 0.0001)
        .floor()
        .to_array()
        .map(f32::to_bits);
    let mut bin = (normal * 2.0 + 0.0001).floor().to_array().map(f32::to_bits);
    // The shader stores the level in the low bits of the z bin: the difference
    // of the bit patterns of the cell size and of 0.15, shifted by 23.
    bin[2] |= (size.to_bits() - BASE_CELL_M.to_bits()) >> 23;
    let chain = |first: u32| {
        [cube[1], cube[2], bin[0], bin[1], bin[2]]
            .iter()
            .fold(pcg_hash(first), |hash, word| {
                pcg_hash(hash.wrapping_add(*word))
            })
    };
    Cell {
        key: chain(cube[0]) & (CACHE_LAYOUT.slots as u32 - 1),
        checksum: chain(cube[0] ^ 0x9E37_79B9).max(1),
    }
}

/// Two unit vectors perpendicular to `normal` and to each other
/// (`orthonormalize` in `bevy_render::maths`).
fn tangents(normal: Vec3) -> (Vec3, Vec3) {
    let sign = 1.0f32.copysign(normal.z);
    let a = -1.0 / (sign + normal.z);
    let b = normal.x * normal.y * a;
    (
        Vec3::new(
            1.0 + sign * normal.x * normal.x * a,
            sign * b,
            -sign * normal.x,
        ),
        Vec3::new(b, sign + normal.y * normal.y * a, -normal.y),
    )
}

/// The cell of the moved point of a lookup.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct MovedCell {
    pub cell: Cell,
    pub level: u32,
    /// The lookup's point moved in the surface's plane by up to half a cell
    /// in each of two directions.
    pub point: Vec3,
}

/// The cell of the moved point of a lookup of `position` on a surface with
/// unit normal `normal`, seen from a camera at `camera`, with the four uniform
/// random numbers `u` in place of the shader's
/// (`query_world_cache_with_support`). `ray_length` is the length of the ray
/// that ends at `position`. `first_bounce` is true for the lookup of a camera
/// pixel's indirect ray: there a ray shorter than the cell limits the move of
/// the point to half a cell of level 0.
pub(super) fn moved_cell(
    position: Vec3,
    normal: Vec3,
    camera: Vec3,
    ray_length: f32,
    first_bounce: bool,
    u: [f32; 4],
) -> MovedCell {
    let mut size = cell_size(level_of(position.distance(camera), u[0]));
    if first_bounce && ray_length < size {
        size = BASE_CELL_M;
    }
    let (tangent, bitangent) = tangents(normal);
    let offset = (Vec2::new(u[1], u[2]) * 2.0 - 1.0) * size * 0.5;
    let point = position + offset.x * tangent + offset.y * bitangent;
    let level = level_of(point.distance(camera), u[3]);
    MovedCell {
        cell: cell_of(point, normal, level),
        level,
        point,
    }
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn vec3(bytes: &[u8], offset: usize) -> Vec3 {
    Vec3::from_array([0, 4, 8].map(|i| f32::from_bits(word(bytes, offset + i))))
}

/// Bytes of one record in the cache's buffer.
const RECORD_BYTES: usize = CACHE_LAYOUT.record_bytes as usize;

/// The records in `bytes`, which start with the record at index 0.
fn records(bytes: &[u8]) -> Vec<Record> {
    bytes
        .as_chunks::<RECORD_BYTES>()
        .0
        .iter()
        .map(|bytes| Record {
            position: vec3(bytes, 0),
            last_traced_frame: word(bytes, 12),
            normal: vec3(bytes, 16),
            irradiance: vec3(bytes, 32),
            samples: f32::from_bits(word(bytes, 44)),
            hash_slot: word(bytes, 60),
            cell_size: f32::from_bits(word(bytes, 92)),
        })
        .collect()
}

/// The buffer of the world cache of `camera` and the number of its records.
fn pool(game: &Renderer, camera: Entity) -> Result<(bevy::render::render_resource::Buffer, u64)> {
    let view = game
        .render_entity(camera)
        .ok_or("camera lost its render entity")?;
    let (buffer, _, capacity) =
        cache_pool(game.app.sub_app(RenderApp).world(), view).ok_or("camera has no world cache")?;
    Ok((buffer, u64::from(capacity)))
}

impl CacheTable {
    /// Copies the world cache of `camera` from the GPU. Call it between frames.
    pub(super) fn read(game: &Renderer, camera: Entity) -> Result<Self> {
        let (buffer, capacity) = pool(game, camera)?;
        let layout = CACHE_LAYOUT;
        let size = layout.records_offset + capacity * layout.record_bytes;
        let bytes = game.buffer_bytes(&buffer, 0, size)?;
        let words = |offset: u64| -> Vec<u32> {
            (0..layout.slots as usize)
                .map(|slot| word(&bytes, offset as usize + 4 * slot))
                .collect()
        };
        let counters = layout.counters_offset as usize;
        Ok(Self {
            checksums: words(0),
            life: words(layout.life_offset),
            records: records(&bytes[layout.records_offset as usize..]),
            occupied: word(&bytes, counters),
            pending: word(&bytes, counters + 4),
            probe_misses: word(&bytes, counters + 8),
        })
    }

    /// Copies only the records of the world cache of `camera` from the GPU,
    /// in the order of `CacheTable::records`.
    pub(super) fn read_records(game: &Renderer, camera: Entity) -> Result<Vec<Record>> {
        let (buffer, capacity) = pool(game, camera)?;
        let layout = CACHE_LAYOUT;
        let bytes = game.buffer_bytes(
            &buffer,
            layout.records_offset,
            capacity * layout.record_bytes,
        )?;
        Ok(records(&bytes))
    }

    /// Records in use, slots that wait for a record, and lookups since the
    /// cache was created whose 3 slots held other cells.
    pub(super) fn read_counters(game: &Renderer, camera: Entity) -> Result<[u32; 3]> {
        let (buffer, _) = pool(game, camera)?;
        let bytes = game.buffer_bytes(&buffer, CACHE_LAYOUT.counters_offset, 12)?;
        Ok([0, 4, 8].map(|offset| word(&bytes, offset)))
    }

    /// The record of a slot that holds a cell with a record.
    fn record_of(&self, slot: usize) -> Option<usize> {
        let life = self.life[slot];
        (life != 0 && life != PENDING).then_some((life >> 8) as usize)
    }

    /// Every slot that holds a cell with a record: the slot, the frames the
    /// cell lives without another lookup, and the index of its record.
    pub(super) fn live(&self) -> impl Iterator<Item = (usize, u32, usize)> + '_ {
        (0..self.life.len())
            .filter_map(|slot| Some((slot, self.life[slot] & 255, self.record_of(slot)?)))
    }

    /// The first of the 3 searched slots that holds `cell` (`find_cell`).
    fn find(&self, cell: Cell) -> Option<usize> {
        let mask = self.checksums.len() - 1;
        (0..SEARCH_SLOTS as usize)
            .map(|step| (cell.key as usize + step) & mask)
            .find(|slot| self.checksums[*slot] == cell.checksum)
    }

    /// What the shader's lookup of the point `position` finds in this table,
    /// and the level of the cell that it reads
    /// (`query_world_cache_with_support`). The arguments are those of
    /// `moved_cell`. The table is not changed.
    pub(super) fn query(
        &self,
        position: Vec3,
        normal: Vec3,
        camera: Vec3,
        ray_length: f32,
        first_bounce: bool,
        u: [f32; 4],
    ) -> (Lookup, u32) {
        let moved = moved_cell(position, normal, camera, ray_length, first_bounce, u);
        // The cell of the moved point is read only when it holds irradiance.
        let value = self
            .find(moved.cell)
            .and_then(|slot| self.record_of(slot))
            .filter(|record| self.records[*record].last_traced_frame != 0);
        if let Some(record) = value {
            return (Lookup::Value(record), moved.level);
        }
        let level = level_of(position.distance(camera), u[0]);
        (self.lookup(cell_of(position, normal, level)), level)
    }

    /// What the shader finds when it reads `cell` as the cell of a lookup's
    /// own point (`read_or_create_cell`): all 3 slots are searched for the
    /// cell before an empty slot counts. The table is not changed.
    pub(super) fn lookup(&self, cell: Cell) -> Lookup {
        let mask = self.checksums.len() - 1;
        match self.find(cell) {
            Some(slot) => match self.record_of(slot) {
                None if self.life[slot] == PENDING => Lookup::Pending,
                None => Lookup::Absent,
                Some(record) if self.records[record].last_traced_frame == 0 => {
                    Lookup::Untraced(record)
                }
                Some(record) => Lookup::Value(record),
            },
            None if (0..SEARCH_SLOTS as usize)
                .any(|step| self.checksums[(cell.key as usize + step) & mask] == 0) =>
            {
                Lookup::Absent
            }
            None => Lookup::Full,
        }
    }

    /// Live slots whose checksum also stands in one of the next 2 slots with a
    /// record: two records of one cell.
    pub(super) fn shared_checksums(&self) -> usize {
        let mask = self.checksums.len() - 1;
        self.live()
            .filter(|(slot, _, _)| {
                (1..SEARCH_SLOTS as usize).any(|step| {
                    let next = (slot + step) & mask;
                    self.checksums[next] == self.checksums[*slot] && self.record_of(next).is_some()
                })
            })
            .count()
    }

    /// The level of the cell of the record in `slot`: the level at which the
    /// record's stored point and normal give the slot's checksum and a first
    /// slot at most 2 slots before `slot`. `None` when no level from 0 to 12
    /// does, which means that the CPU arithmetic of `cell_of` and the GPU's
    /// differ for this record.
    pub(super) fn level_of_record(&self, slot: usize, record: usize) -> Option<u32> {
        let mask = self.checksums.len() - 1;
        let stored = &self.records[record];
        (0..=MAX_LEVEL).find(|level| {
            let cell = cell_of(stored.position, stored.normal, *level);
            cell.checksum == self.checksums[slot]
                && (slot.wrapping_sub(cell.key as usize) & mask) < SEARCH_SLOTS as usize
        })
    }

    /// Whether the stored point of each record in `records` lies on a
    /// surface: a surface whose normal is within 25 degrees of the stored
    /// normal lies at most 1 cm from the stored point along the stored
    /// normal. `SURFACE_RAYS` rays test each record. Ray k (1 to 8) starts
    /// k x 1.25 mm in front of the stored point and runs against the stored
    /// normal to 1 cm behind the point. One ray that meets such a surface is
    /// enough. A single ray from 1 cm fails in two cases that are no error of
    /// the cache: a surface with partial coverage lets a ray pass with the
    /// probability 1 - coverage (a hash of the ray's origin and direction
    /// decides), and a mesh with triangles less than 1 cm apart (carpet
    /// fibres) puts another triangle between the ray's origin and the stored
    /// point. `run` is a probe camera of the reference path tracer
    /// (`Renderer::start_probes`). `rejected` counts the rays whose hit
    /// `Renderer::first_surfaces` rejects.
    pub(super) fn on_surfaces(
        &self,
        game: &mut Renderer,
        run: &CameraRun,
        records: &[usize],
        rejected: &mut usize,
    ) -> Result<Vec<bool>> {
        let rays: Vec<_> = records
            .iter()
            .flat_map(|record| {
                let stored = &self.records[*record];
                (1..=SURFACE_RAYS).map(move |ray| {
                    let start = ray as f32 * SURFACE_RAY_STEP_M;
                    (stored.position + stored.normal * start, -stored.normal)
                })
            })
            .collect();
        Ok(game
            .first_surfaces(run, &rays, rejected)?
            .chunks(SURFACE_RAYS)
            .zip(records)
            .map(|(surfaces, record)| {
                let normal = self.records[*record].normal;
                surfaces.iter().zip(1..).any(|(surface, ray)| {
                    surface.is_some_and(|surface| {
                        surface.distance <= ray as f32 * SURFACE_RAY_STEP_M + 0.01
                            && surface.normal.dot(normal) >= 25f32.to_radians().cos()
                    })
                })
            })
            .collect())
    }

    /// The render frame of the most recent update of any record.
    pub(super) fn frame(&self) -> u32 {
        self.live()
            .map(|(_, _, record)| self.records[record].last_traced_frame)
            .max()
            .unwrap_or(0)
    }
}

/// Rays per stored point in `CacheTable::on_surfaces`.
const SURFACE_RAYS: usize = 8;
/// Distance between the starts of two successive rays of one stored point.
const SURFACE_RAY_STEP_M: f32 = 0.00125;

/// Realtime frames rendered before the table is read.
const FRAMES: usize = 60;

/// After 60 realtime frames of the board scene under a uniform sky, the CPU
/// arithmetic gives the GPU's checksum and slot for at least 99.9% of the live
/// records, each record's level is one of the two levels that its distance
/// from the camera allows, each record stores the cell size of its level, a
/// lookup of each record's own cell returns the record, and no cell has two
/// records.
#[test]
#[ignore = "needs a GPU with ray queries"]
fn cpu_cells_match_the_gpu_table() -> Result<()> {
    let subject = Subject::LowBoard;
    let mut game = Renderer::new(&[Mode::Realtime])?;
    let run = game.start(
        subject,
        Mode::Realtime,
        UVec2::new(640, 360),
        17,
        Coverage::Fixed,
    )?;
    for _ in 0..FRAMES {
        game.frame()?;
    }
    let table = CacheTable::read(&game, run.camera)?;
    let camera = subject.view()?.transform.translation;
    let live: Vec<_> = table.live().collect();
    assert!(live.len() > 500, "only {} live records", live.len());
    assert_eq!(
        live.len() as u32,
        table.occupied,
        "live slots and records in use"
    );
    let (mut matched, mut level_allowed, mut sized, mut found) = (0, 0, 0, 0);
    for (slot, _, record) in &live {
        let stored = &table.records[*record];
        assert_eq!(
            stored.hash_slot as usize, *slot,
            "record {record} names another slot"
        );
        assert!(
            (stored.normal.length() - 1.0).abs() < 1.0e-3,
            "record {record} has normal {}",
            stored.normal
        );
        let Some(level) = table.level_of_record(*slot, *record) else {
            continue;
        };
        matched += 1;
        let l = (1.0 + stored.position.distance(camera) / LEVEL_DISTANCE_M).log2();
        level_allowed += usize::from(level == l.floor() as u32 || level == l.floor() as u32 + 1);
        sized += usize::from(stored.cell_size == cell_size(level));
        let own = table.lookup(cell_of(stored.position, stored.normal, level));
        found += usize::from(matches!(
            own,
            Lookup::Value(index) | Lookup::Untraced(index) if index == *record
        ));
    }
    let shared = table.shared_checksums();
    eprintln!(
        "{} live records: {matched} reproduce their checksum and slot, {level_allowed} have an allowed level, {sized} store the cell size of their level, {found} are found by a lookup of their own cell; {shared} slots share a checksum; frame {}",
        live.len(),
        table.frame()
    );
    let share = |count: usize| count as f64 / live.len() as f64;
    assert!(
        share(matched) >= 0.999,
        "{matched} of {} records reproduce their checksum",
        live.len()
    );
    assert!(
        level_allowed == matched,
        "{level_allowed} of {matched} records have an allowed level"
    );
    assert!(
        sized == matched,
        "{sized} of {matched} records store the cell size of their level"
    );
    assert!(
        found == matched,
        "{found} of {matched} records are found by a lookup of their cell"
    );
    assert_eq!(
        shared, 0,
        "slots that share their checksum with a later slot"
    );
    Ok(())
}

/// After 60 realtime frames of the board scene, the stored point of at least
/// 99.5% of the live records lies on a surface (`CacheTable::on_surfaces`).
/// The scene has a 6 m floor and a board of 2.4 m x 0.1 m x 0.6 m. A stored
/// point beyond an edge of the floor or the board, or above or below one of
/// the board's 0.1 m sides, receives light that no surface point receives.
#[test]
#[ignore = "needs a GPU with ray queries"]
fn every_cell_stores_a_point_on_a_surface() -> Result<()> {
    let subject = Subject::LowBoard;
    let table = {
        let mut game = Renderer::new(&[Mode::Realtime])?;
        let run = game.start(
            subject,
            Mode::Realtime,
            UVec2::new(640, 360),
            17,
            Coverage::Fixed,
        )?;
        for _ in 0..FRAMES {
            game.frame()?;
        }
        CacheTable::read(&game, run.camera)?
    };
    let live: Vec<usize> = table.live().map(|(_, _, record)| record).collect();
    assert!(live.len() > 500, "only {} live records", live.len());
    let mut game = Renderer::new(&[Mode::Reference])?;
    let run = game.start_probes(subject)?;
    let mut rejected = 0;
    let on = table.on_surfaces(&mut game, &run, &live, &mut rejected)?;
    let off = on.iter().filter(|on| !**on).count();
    eprintln!(
        "{} live records: {off} store a point off every surface ({:.1}%); {rejected} probe rays rejected",
        live.len(),
        100.0 * off as f64 / live.len() as f64
    );
    assert!(
        off as f64 <= 0.005 * live.len() as f64,
        "{off} of {} live records store a point that is more than 1 cm from a surface",
        live.len()
    );
    Ok(())
}

/// Level 0 has cells of 0.15 m and each level doubles the edge. Two points in
/// one cube and one normal bin share a cell; a point in the next cube, a
/// normal in another bin and another level give other cells.
#[test]
fn cells_follow_the_grid_the_normal_bin_and_the_level() {
    assert_eq!(cell_size(0), 0.15);
    assert_eq!(cell_size(3), 1.2);
    assert_eq!(level_of(0.0, 0.5), 0);
    // log2(1 + 15 / 15) = 1.
    assert_eq!(level_of(15.0, 0.999), 1);
    // log2(1 + 10 / 15) = 0.737, and 0.737^3 = 0.40.
    assert_eq!(level_of(10.0, 0.39), 1);
    assert_eq!(level_of(10.0, 0.41), 0);
    let (up, point) = (Vec3::Y, Vec3::new(0.31, 0.0, 0.31));
    let cell = cell_of(point, up, 0);
    assert_eq!(cell, cell_of(Vec3::new(0.44, 0.0, 0.44), up, 0));
    assert_ne!(cell, cell_of(Vec3::new(0.46, 0.0, 0.44), up, 0));
    assert_ne!(cell, cell_of(point, Vec3::X, 0));
    assert_ne!(cell, cell_of(point, up, 1));
    // floor(2 n) gives one bin to two normals 14 degrees apart whose
    // components stay inside [0, 0.5), [0.5, 1) and [0, 0.5). A normal with a
    // component of 1 has a bin of its own: floor(2 x 1) = 2.
    let a = Vec3::new(0.2, 0.9, 0.1).normalize();
    let b = Vec3::new(0.4, 0.85, 0.2).normalize();
    assert!(a.angle_between(b).to_degrees() > 13.0);
    assert_eq!(cell_of(point, a, 0), cell_of(point, b, 0));
    assert_ne!(cell, cell_of(point, a, 0));
    assert_ne!(cell.checksum, 0);
}
