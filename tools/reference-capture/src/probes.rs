//! Probes of the reference path tracer
//! (`bevy_solarik::pathtracer::PathtracerProbes`).
//!
//! A probe replaces a camera pixel: the path tracer starts the pixel's paths at
//! a point that the caller gives, in place of the camera. An irradiance probe
//! measures the light that arrives at a surface point from the hemisphere
//! around its normal, each direction weighted by the cosine of its angle to
//! the normal. A ray probe reports the first surface on a ray.
//! `Renderer::probe` measures a list of probes and returns one RGB value per
//! probe.
//!
//! The tests compare irradiance probes with values that follow from each
//! scene's description:
//!
//! - under a square emitter of radiance 1, the sum of radiance x cos(angle at
//!   the probe) x cos(angle at the emitter) x area / distance^2 over 1 cm
//!   cells of the emitter, and 0 behind the emitter's face that does not emit;
//! - under a sky of radiance 1 in every direction, pi;
//! - under a sun of 10 lux straight above, 10 in the sun and 0 in the shadow
//!   of a black plate;
//! - under a sky image that holds one disc, the sum of radiance x cos(angle at
//!   the probe) x solid angle over the image's texels, and 0 where the plate
//!   hides a disc of 1.5 degrees half-angle on a black background.
use super::*;
use bevy::math::DVec3;
use bevy_solarik::pathtracer::{PathtracerProbes, PathtracerSamplesPerFrame, Probe, film_probes};
use scene::emitter_sides::{EMITTER_SIDE_M, RADIANCE, RECEIVER_COLOUR, RECEIVERS};
use std::{f64::consts::PI, num::NonZeroU32, sync::Arc};

/// Width and height of the film whose texels hold probe results. One
/// measurement holds at most 1,024 x 256 = 262,144 probes; `Renderer::probe`
/// measures a longer list in several parts.
const FILM: UVec2 = UVec2::new(1024, 256);
/// Paths that each probe traces per frame.
const PATHS_PER_FRAME: u32 = 64;

impl Renderer {
    /// Starts a reference camera on `subject` whose film holds probe results.
    pub(super) fn start_probes(&mut self, subject: Subject) -> Result<CameraRun> {
        self.start(subject, Mode::Reference, FILM, 17, Coverage::Fixed)
    }

    /// Measures `probes` with `paths` paths each and returns one value per
    /// probe, in the order of `probes`. `paths` is 1 or a multiple of 64. A ray
    /// probe gives the same value on every path, so 1 path measures it.
    pub(super) fn probe(
        &mut self,
        run: &CameraRun,
        probes: &[Probe],
        paths: u32,
    ) -> Result<Vec<Vec3>> {
        let batch = paths.min(PATHS_PER_FRAME);
        if paths == 0 || !paths.is_multiple_of(batch) {
            return Err(format!("{paths} paths per probe is not 1 or a multiple of 64").into());
        }
        let view = self
            .render_entity(run.camera)
            .ok_or("camera lost its render entity")?;
        let mut values = Vec::with_capacity(probes.len());
        for part in probes.chunks((FILM.x * FILM.y) as usize) {
            let list: Arc<[Probe]> = part.into();
            self.app.world_mut().entity_mut(run.camera).insert((
                PathtracerProbes(list.clone()),
                PathtracerSamplesPerFrame(NonZeroU32::new(batch).ok_or("zero paths per frame")?),
            ));
            // The film restarts in the first frame that traces the new list.
            let mut frames = 0;
            let count = loop {
                self.frame()?;
                frames += 1;
                let world = self.app.sub_app(RenderApp).world();
                let current =
                    film_probes(world, view).is_some_and(|film| Arc::ptr_eq(&film, &list));
                let count = self.sample_count(run).unwrap_or(0);
                if current && count == paths {
                    break count;
                }
                if (current && count > paths) || frames > paths / batch + 240 {
                    return Err(format!(
                        "the probe film holds {count} paths per probe after {frames} frames; {paths} were requested"
                    )
                    .into());
                }
            };
            let film = self.linear_frame(run, count)?;
            values.extend(
                film[..part.len()]
                    .iter()
                    .map(|p| Vec3::new(p[0], p[1], p[2])),
            );
        }
        Ok(values)
    }
}

/// The first surface on a ray.
#[derive(Debug, Clone, Copy)]
pub(super) struct Surface {
    pub position: Vec3,
    /// The unit geometric normal as a ray hit reports it.
    pub normal: Vec3,
    pub colour: Vec3,
    /// Flags of `Probe::surface`.
    pub flags: u32,
    /// Share of light that the surface transmits diffusely.
    pub transmission: f32,
    /// Distance from the ray's origin in metres.
    pub distance: f32,
}

impl Surface {
    pub(super) fn has(&self, flag: u32) -> bool {
        self.flags & flag != 0
    }
}

impl Renderer {
    /// The first surface on each ray (origin, unit direction), or `None` for
    /// a ray that meets no surface. A hit whose reported position is more
    /// than 1 cm plus 0.1% of the ray's length from the point at the reported
    /// distance on the ray, or whose normal has no direction, counts as no
    /// surface and adds 1 to `rejected`.
    pub(super) fn first_surfaces(
        &mut self,
        run: &CameraRun,
        rays: &[(Vec3, Vec3)],
        rejected: &mut usize,
    ) -> Result<Vec<Option<Surface>>> {
        let probes: Vec<Probe> = rays
            .iter()
            .flat_map(|(origin, direction)| Probe::hit(*origin, *direction))
            .collect();
        let values = self.probe(run, &probes, 1)?;
        Ok(values
            .as_chunks::<4>()
            .0
            .iter()
            .zip(rays)
            .map(|(value, (origin, direction))| {
                let distance = value[3].z;
                if distance < 0.0 {
                    return None;
                }
                let on_ray = origin + direction * distance;
                let surface = value[1]
                    .try_normalize()
                    .filter(|_| value[0].distance(on_ray) <= 0.01 + 0.001 * distance)
                    .map(|normal| Surface {
                        position: value[0],
                        normal,
                        colour: value[2],
                        flags: value[3].x as u32,
                        transmission: value[3].y,
                        distance,
                    });
                *rejected += usize::from(surface.is_none());
                surface
            })
            .collect())
    }
}

/// Paths per irradiance probe in these tests.
const PATHS: u32 = 4096;
/// Probes with the same point and normal whose mean each test compares. Each
/// probe draws its own random numbers, so the mean of 64 probes of 4,096 paths
/// has the deviation of one probe of 262,144 paths.
const COPIES: usize = 64;

fn mean(values: &[Vec3]) -> DVec3 {
    values.iter().map(|v| v.as_dvec3()).sum::<DVec3>() / values.len() as f64
}

/// Irradiance from the emitter of `scene/emitter_sides.rs` (a square of side
/// `EMITTER_SIDE_M` in the plane y = 0 that emits radiance `RADIANCE` toward
/// -y) at `point` below the plane on a surface with unit normal `normal`: the
/// sum of radiance x cos(angle at the point) x cos(angle at the emitter) x
/// area / distance^2 over 1 cm cells of the emitter.
fn emitter_irradiance(point: DVec3, normal: DVec3) -> f64 {
    let cells = (EMITTER_SIDE_M * 100.0) as usize;
    let cell = f64::from(EMITTER_SIDE_M) / cells as f64;
    let half = 0.5 * f64::from(EMITTER_SIDE_M);
    let mut sum = 0.0;
    for i in 0..cells {
        for j in 0..cells {
            let on_emitter = DVec3::new(
                -half + (i as f64 + 0.5) * cell,
                0.0,
                -half + (j as f64 + 0.5) * cell,
            );
            let to_emitter = on_emitter - point;
            let distance_squared = to_emitter.length_squared();
            let direction = to_emitter / distance_squared.sqrt();
            // The emitting face points to -y.
            let at_emitter = direction.y.max(0.0);
            let at_point = normal.dot(direction).max(0.0);
            sum += at_point * at_emitter * cell * cell / distance_squared;
        }
    }
    f64::from(RADIANCE) * sum
}

/// Irradiance probes 0.5 m and 0.1 m below the single-sided emitter are within
/// 1% of the sum over the emitter's area, with the normal toward the emitter
/// and with the normal of the receivers (45 degrees from the emitter's plane).
/// A probe above the emitter that faces its back measures 0.
#[test]
#[ignore = "needs a GPU with ray queries; traces 4,096 paths at 320 probes"]
fn irradiance_probes_match_the_emitter_area_sum() -> Result<()> {
    let mut game = Renderer::new(&[Mode::Reference])?;
    let run = game.start_probes(Subject::EmitterSides(0))?;
    let tilted = Vec3::new(0.0, 1.0, 1.0).normalize();
    // The receivers of the lower row lie in the plane y + z + 1 = 0 and face
    // (0, 1, 1). A probe in front of that plane with the same normal, or a
    // probe above y = -0.75 that faces +y, has no receiver in its hemisphere.
    let cases = [
        ("centre, 0.5 m below", Vec3::new(0.0, -0.5, 0.0), Vec3::Y),
        (
            "off centre, 0.5 m below",
            Vec3::new(2.0, -0.5, 1.5),
            Vec3::Y,
        ),
        ("centre, 0.1 m below", Vec3::new(0.0, -0.1, 0.0), Vec3::Y),
        (
            "centre, normal at 45 degrees",
            Vec3::new(0.0, -0.5, 0.0),
            tilted,
        ),
    ];
    let behind = (Vec3::new(0.0, 0.5, 0.0), -Vec3::Y);
    let probes: Vec<Probe> = cases
        .iter()
        .map(|(_, point, normal)| (*point, *normal))
        .chain([behind])
        .flat_map(|(point, normal)| vec![Probe::irradiance(point, normal); COPIES])
        .collect();
    let values = game.probe(&run, &probes, PATHS)?;
    for (case, (name, point, normal)) in cases.iter().enumerate() {
        let measured = mean(&values[case * COPIES..(case + 1) * COPIES]);
        let expected = emitter_irradiance(point.as_dvec3(), normal.as_dvec3());
        eprintln!(
            "{name}: probe {:.5} {:.5} {:.5}, area sum {expected:.5}",
            measured.x, measured.y, measured.z
        );
        for channel in measured.to_array() {
            assert!(
                (channel / expected - 1.0).abs() < 0.01,
                "{name}: the probe measures {channel}, the emitter's area gives {expected}"
            );
        }
    }
    let dark = mean(&values[cases.len() * COPIES..]);
    assert!(
        dark.max_element() == 0.0,
        "a probe that faces the emitter's back measures {dark}"
    );
    Ok(())
}

/// Under a sky of radiance 1 in every direction, a probe 3 m above the floor
/// that faces up measures pi within 0.1%.
#[test]
#[ignore = "needs a GPU with ray queries; traces 4,096 paths at 64 probes"]
fn irradiance_probe_under_a_uniform_sky_measures_pi() -> Result<()> {
    let mut game = Renderer::new(&[Mode::Reference])?;
    let run = game.start_probes(Subject::LowBoard)?;
    let probes = vec![Probe::irradiance(Vec3::new(0.0, 3.0, 0.0), Vec3::Y); COPIES];
    let measured = mean(&game.probe(&run, &probes, PATHS)?);
    eprintln!("uniform sky: probe {measured:.5}, pi {PI:.5}");
    for channel in measured.to_array() {
        assert!(
            (channel / PI - 1.0).abs() < 0.001,
            "the probe measures {channel} under a sky of radiance 1; pi is {PI}"
        );
    }
    Ok(())
}

/// Under a sun of 10 lux straight above, a probe on the floor that faces up
/// measures 10 within 1% in the sun and 0 under the black plate, for a
/// point-like sun and for a sun disk of 0.0093 rad.
#[test]
#[ignore = "needs a GPU with ray queries; traces 4,096 paths at 128 probes per case"]
fn irradiance_probes_measure_the_sun() -> Result<()> {
    for case in [0, 1] {
        let name = scene::shadow_edge::CASES[case].name;
        let mut game = Renderer::new(&[Mode::Reference])?;
        let run = game.start_probes(Subject::ShadowEdge(case))?;
        let mut probes = vec![Probe::irradiance(Vec3::new(0.5, 0.01, 0.2), Vec3::Y); COPIES];
        probes.extend(vec![
            Probe::irradiance(Vec3::new(-0.5, 0.01, 0.2), Vec3::Y);
            COPIES
        ]);
        let values = game.probe(&run, &probes, PATHS)?;
        let (lit, shadowed) = (mean(&values[..COPIES]), mean(&values[COPIES..]));
        eprintln!("{name}: probe in the sun {lit:.5}, probe under the plate {shadowed:.5}");
        for channel in lit.to_array() {
            assert!(
                (channel / 10.0 - 1.0).abs() < 0.01,
                "{name}: the probe in the sun measures {channel}; the sun gives 10"
            );
        }
        assert!(
            shadowed.max_element() == 0.0,
            "{name}: the probe under the plate measures {shadowed}"
        );
    }
    Ok(())
}

/// Under a sky image that holds one disc, an irradiance probe that faces up
/// measures the sum over the image's texels within 2%, as the mean of 64
/// probes of 4,096 paths.
///
/// Case 0 is a disc of 1.5 degrees half-angle on a black background, which a
/// cosine-distributed ray meets with a probability of 0.05%. Each single
/// probe of 4,096 paths must be within 10% of the sum, and a floor point from
/// which the plate hides the disc must measure 0. Case 1 is a cap of 25
/// degrees half-angle on a background of radiance 0.25, which
/// cosine-distributed rays alone measure within the same limits.
#[test]
#[ignore = "needs a GPU with ray queries; traces 4,096 paths at up to 128 probes per case"]
fn irradiance_probes_measure_a_disc_in_a_sky_image() -> Result<()> {
    use scene::sky_disc::{ABOVE, CASES, LIT, SHADOWED};
    for (index, case) in CASES.iter().enumerate() {
        // The texel sum does not hold a lamp's light.
        if case.lamp_lumens > 0.0 {
            continue;
        }
        let mut game = Renderer::new(&[Mode::Reference])?;
        let run = game.start_probes(Subject::SkyDisc(index))?;
        let expected = case.irradiance(DVec3::Y);
        // On a black background the plate changes nothing at the lit floor
        // point. With a background the probe stands above the plate.
        let point = if case.background == 0.0 { LIT } else { ABOVE };
        let mut probes = vec![Probe::irradiance(point, Vec3::Y); COPIES];
        if case.background == 0.0 {
            probes.extend(vec![Probe::irradiance(SHADOWED, Vec3::Y); COPIES]);
        }
        let values = game.probe(&run, &probes, PATHS)?;
        let lit = mean(&values[..COPIES]);
        let (lowest, highest) = values[..COPIES]
            .iter()
            .fold((f32::MAX, f32::MIN), |(low, high), value| {
                (low.min(value.min_element()), high.max(value.max_element()))
            });
        eprintln!(
            "{}: sum over the texels {expected:.5}, mean of {COPIES} probes {lit:.5}, single probes {lowest:.5} to {highest:.5}",
            case.name
        );
        for channel in lit.to_array() {
            assert!(
                (channel / expected - 1.0).abs() < 0.02,
                "{}: the probes measure {channel}; the texels sum to {expected}",
                case.name
            );
        }
        assert!(
            f64::from(lowest) > 0.9 * expected && f64::from(highest) < 1.1 * expected,
            "{}: single probes measure {lowest} to {highest}; the texels sum to {expected}",
            case.name
        );
        if case.background == 0.0 {
            let shadowed = mean(&values[COPIES..]);
            eprintln!("{}: probes under the plate {shadowed:.5}", case.name);
            assert!(
                shadowed.max_element() == 0.0,
                "{}: the probes under the plate measure {shadowed}",
                case.name
            );
        }
    }
    Ok(())
}

/// Ray probes report the position, normal, base colour and surface class of
/// the first surface on a ray: the emitter's front face, the back face of a
/// single-sided receiver (whose normal stays the front face's normal), and no
/// surface.
#[test]
#[ignore = "needs a GPU with ray queries"]
fn ray_probes_report_the_first_surface() -> Result<()> {
    let mut game = Renderer::new(&[Mode::Reference])?;
    let run = game.start_probes(Subject::EmitterSides(0))?;
    let diffuse_x = RECEIVERS[0].x;
    let rays = [
        (Vec3::new(0.5, -3.0, 1.0), Vec3::Y),
        (Vec3::new(diffuse_x, -3.0, 0.0), Vec3::Y),
        (Vec3::new(0.5, -3.0, 1.0), -Vec3::Y),
    ];
    let probes: Vec<Probe> = rays
        .iter()
        .flat_map(|(origin, direction)| Probe::hit(*origin, *direction))
        .collect();
    let values = game.probe(&run, &probes, 1)?;
    let close = |a: Vec3, b: Vec3| (a - b).abs().max_element() < 1.0e-4;
    let [position, normal, colour, surface] = [values[0], values[1], values[2], values[3]];
    assert!(
        close(position, Vec3::new(0.5, 0.0, 1.0)),
        "emitter position {position}"
    );
    assert!(close(normal, -Vec3::Y), "emitter normal {normal}");
    assert!(close(colour, Vec3::ZERO), "emitter base colour {colour}");
    // Emits, front face, no diffuse transmission, 3 m along the ray.
    let emits = Probe::EMITS as f32;
    assert!(
        close(surface, Vec3::new(emits, 0.0, 3.0)),
        "emitter surface {surface}"
    );
    let [position, normal, colour, surface] = [values[4], values[5], values[6], values[7]];
    assert!(
        close(position, Vec3::new(diffuse_x, -1.0, 0.0)),
        "receiver position {position}"
    );
    assert!(
        close(normal, Vec3::new(0.0, 1.0, 1.0).normalize()),
        "receiver normal {normal}"
    );
    assert!(
        close(colour, Vec3::splat(RECEIVER_COLOUR)),
        "receiver base colour {colour}"
    );
    // The back of a single-sided triangle, no diffuse transmission, 2 m along the ray.
    let back = Probe::SINGLE_SIDED_BACK as f32;
    assert!(
        close(surface, Vec3::new(back, 0.0, 2.0)),
        "receiver surface {surface}"
    );
    let [position, normal, colour, surface] = [values[8], values[9], values[10], values[11]];
    assert!(
        position == Vec3::splat(Probe::MISS),
        "position without a surface {position}"
    );
    assert!(normal == Vec3::ZERO, "normal without a surface {normal}");
    assert!(
        colour == Vec3::ZERO,
        "base colour without a surface {colour}"
    );
    assert!(
        surface == Vec3::new(0.0, 0.0, -1.0),
        "surface class without a surface {surface}"
    );
    Ok(())
}
