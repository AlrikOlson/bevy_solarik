//! Capture the reference film and the realtime HDR target through Bevy's game-facing plugins.
mod capture;
mod coverage;
mod gpu_time;
mod output;
use solarik_reference::scene;

use bevy::prelude::UVec2;
use bevy_solarik::realtime::SolarikDenoising;
use capture::{EXPOSURE, Mode, Renderer};
use coverage::Coverage;
use output::Replicates;
use scene::Subject;
use serde_json::{Value, json};
use std::{
    env,
    error::Error,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const USAGE: &str = concat!(
    "solarik-reference --out DIRECTORY [--scene calibration|desk|arcade|vanity|kitchen|kitchen-panes|kitchen-counter|actor|actor-baked|mirrors|subsurface|studio|studio-opaque|sun-fence|all] ",
    "[--mode reference|realtime|both|geometry] [--coverage fixed|grid|taa|spatial] [--size WIDTHxHEIGHT] [--samples N | --gpu-ms N | --frame-ms N] ",
    "[--seeds 17,811,...] [--replay] [--video] [--frames] [--motion-reference-spp N] [--denoising raw|spatiotemporal]\n--video also encodes the first replay trajectory as MP4 and WebM (needs ffmpeg).\n--frames also saves every frame of the first replay trajectory as linear EXR.\nDefaults: calibration and desk, both renderers, 256x160, ",
    "16 samples, two seeds (17,811). Output must be a new directory."
);

#[derive(Clone, Copy)]
enum SamplingBudget {
    Samples(u32),
    LightingMilliseconds(f64),
    FrameMilliseconds(f64),
}

struct Options {
    out: PathBuf,
    scenes: Vec<Subject>,
    replay: bool,
    video: bool,
    frames: bool,
    motion_reference_spp: std::num::NonZeroU32,
    denoising: SolarikDenoising,
    modes: Vec<Mode>,
    coverage: Coverage,
    size: UVec2,
    budget: SamplingBudget,
    seeds: Vec<u32>,
}
impl Options {
    fn parse() -> Result<Option<Self>> {
        let mut args = env::args().skip(1);
        let mut out = None;
        let mut replay = false;
        let mut video = false;
        let mut frames = false;
        let mut denoising = SolarikDenoising::default();
        let mut motion_reference_spp = std::num::NonZeroU32::MIN;
        let mut scenes = vec![Subject::Calibration, Subject::Desk];
        let mut modes = vec![Mode::Reference, Mode::Realtime];
        let mut size = UVec2::new(256, 160);
        let mut coverage = Coverage::default();
        let mut budget = None;
        let mut seeds = vec![17, 811];
        while let Some(key) = args.next() {
            if key == "--help" || key == "-h" {
                println!("{USAGE}");
                return Ok(None);
            }
            if key == "--replay" {
                replay = true;
                continue;
            }
            if key == "--video" {
                video = true;
                continue;
            }
            if key == "--frames" {
                frames = true;
                continue;
            }
            let value = args
                .next()
                .ok_or_else(|| format!("missing value for {key}\n{USAGE}"))?;
            match key.as_str() {
                "--out" => out = Some(PathBuf::from(value)),
                "--scene" => {
                    scenes = match value.as_str() {
                        "calibration" => vec![Subject::Calibration],
                        "desk" => vec![Subject::Desk],
                        "arcade" => vec![Subject::Arcade],
                        "vanity" => vec![Subject::Vanity],
                        "actor" => vec![Subject::Actor],
                        "mirrors" => vec![Subject::Mirrors],
                        "actor-baked" => vec![Subject::ActorBaked],
                        "studio" => vec![Subject::Studio],
                        "studio-opaque" => vec![Subject::StudioOpaque],
                        "sun-fence" => vec![Subject::SunFence],
                        "kitchen" => vec![Subject::Kitchen],
                        "kitchen-panes" => vec![Subject::KitchenPanes],
                        "kitchen-counter" => vec![Subject::KitchenCounter],
                        "subsurface" => (0..scene::subsurface::SPEC.cases.len())
                            .map(Subject::Subsurface)
                            .collect(),
                        "shadow-edge" => (0..scene::shadow_edge::CASES.len())
                            .map(Subject::ShadowEdge)
                            .collect(),
                        "all" => vec![
                            Subject::Calibration,
                            Subject::Desk,
                            Subject::Arcade,
                            Subject::Vanity,
                            Subject::Kitchen,
                            Subject::Actor,
                            Subject::Mirrors,
                        ],
                        _ => return Err("unknown scene".into()),
                    }
                }
                "--mode" => {
                    modes = match value.as_str() {
                        "reference" => vec![Mode::Reference],
                        "realtime" => vec![Mode::Realtime],
                        "both" => vec![Mode::Reference, Mode::Realtime],
                        "geometry" => Vec::new(),
                        _ => return Err("unknown renderer".into()),
                    }
                }
                "--denoising" => {
                    denoising = match value.as_str() {
                        "raw" => SolarikDenoising::Raw,
                        "spatiotemporal" => SolarikDenoising::Spatiotemporal,
                        _ => return Err("expected raw or spatiotemporal denoising".into()),
                    }
                }
                "--motion-reference-spp" => {
                    motion_reference_spp = value.parse()?;
                    if motion_reference_spp.get() > 65536 {
                        return Err("motion reference samples must be in 1..=65536".into());
                    }
                }
                "--coverage" => coverage = Coverage::parse(&value)?,
                "--size" => {
                    let (w, h) = value.split_once('x').ok_or("expected WIDTHxHEIGHT")?;
                    size = UVec2::new(w.parse()?, h.parse()?);
                    if size.min_element() < 8 || size.max_element() > 4096 {
                        return Err("dimensions must be in 8..=4096".into());
                    }
                }
                "--samples" | "--gpu-ms" | "--frame-ms" => {
                    if budget.is_some() {
                        return Err("choose one sampling budget".into());
                    }
                    budget = Some(if key == "--samples" {
                        let samples = value.parse()?;
                        if !(1..=65536).contains(&samples) {
                            return Err("samples must be in 1..=65536".into());
                        }
                        SamplingBudget::Samples(samples)
                    } else {
                        let ms: f64 = value.parse()?;
                        if !ms.is_finite() || ms <= 0.0 {
                            return Err("time budget must be positive and finite".into());
                        }
                        if key == "--frame-ms" {
                            SamplingBudget::FrameMilliseconds(ms)
                        } else {
                            SamplingBudget::LightingMilliseconds(ms)
                        }
                    });
                }
                "--seeds" => {
                    seeds = value
                        .split(',')
                        .map(str::parse)
                        .collect::<std::result::Result<Vec<_>, _>>()?;
                    let distinct: std::collections::HashSet<_> = seeds.iter().collect();
                    if seeds.len() < 2 || distinct.len() != seeds.len() {
                        return Err("supply at least two distinct u32 seeds".into());
                    }
                }
                _ => return Err(format!("unknown option {key}\n{USAGE}").into()),
            }
        }
        let out = out.ok_or(USAGE)?;
        let arcade_export = !replay && modes.is_empty() && scenes.as_slice() == [Subject::Arcade];
        if !arcade_export
            && (replay || modes.is_empty())
            && !matches!(
                scenes.as_slice(),
                [Subject::Kitchen
                    | Subject::Actor
                    | Subject::ActorBaked
                    | Subject::Mirrors
                    | Subject::Studio
                    | Subject::StudioOpaque
                    | Subject::SunFence]
            )
        {
            return Err(
                "replay supports kitchen, actor, actor-baked, mirrors, studio, studio-opaque and sun-fence. Geometry export also supports arcade".into(),
            );
        }
        if video && !replay {
            return Err("--video applies to replays".into());
        }
        if frames && !replay {
            return Err("--frames applies to replays".into());
        }
        if motion_reference_spp.get() > 1 && (!replay || !modes.contains(&Mode::Reference)) {
            return Err("--motion-reference-spp applies to reference replays".into());
        }
        Ok(Some(Self {
            replay,
            video,
            frames,
            motion_reference_spp,
            denoising,
            out,
            scenes,
            modes,
            coverage,
            size,
            budget: budget.unwrap_or(SamplingBudget::Samples(16)),
            seeds,
        }))
    }
}

fn checkout_revision() -> Value {
    let git = |args: &[&str]| {
        Command::new("git")
            .args(args)
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .output()
            .ok()
            .filter(|out| out.status.success())
            .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_string())
    };
    let status = git(&["status", "--porcelain", "--untracked-files=normal"]);
    json!({
        "git_head": git(&["rev-parse", "HEAD"]),
        "dirty": status.map(|changes| !changes.is_empty())
    })
}

fn main() -> Result<()> {
    let Some(options) = Options::parse()? else {
        return Ok(());
    };
    if options.out.exists() {
        return Err(format!("output already exists: {}", options.out.display()).into());
    }
    let parent = options
        .out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let staging = tempfile::Builder::new()
        .prefix(".solarik-capture-")
        .tempdir_in(parent)?;
    if options.modes.is_empty() {
        capture::export_poses(options.scenes[0], options.size, staging.path())?;
        fs::rename(staging.path(), &options.out)?;
        return Ok(());
    }
    let mut renderer = Renderer::new(&options.modes)?;
    renderer.denoising = options.denoising;
    let mut images = Vec::new();
    let mut uncertainty = Vec::new();
    let revision = checkout_revision();
    for &mode in &options.modes {
        for &subject in &options.scenes {
            // Changing away from the warm-up seed resets history on the first measured frame.
            let warm_seed = !options.seeds[0];
            let run = renderer.start(subject, mode, options.size, warm_seed, options.coverage)?;
            if options.replay {
                renderer.replay(
                    &run,
                    capture::ReplayRequest {
                        size: options.size,
                        seeds: &options.seeds,
                        budget: options.budget,
                        reference_spp: options.motion_reference_spp,
                        video: options.video,
                        frames: options.frames,
                    },
                    staging.path(),
                )?;
                renderer.finish(run)?;
                continue;
            }
            let mut replicates = Replicates::default();
            for &seed in &options.seeds {
                let film = renderer.measure(&run, seed, options.budget)?;
                let samples = film.frame_ms.len() as u32;
                let stem = format!("{}-{}-{seed}", subject.name(), mode.name());
                let control = if subject == Subject::Calibration {
                    Some(output::calibration(&film, options.size, samples, mode)?)
                } else {
                    None
                };
                output::save(staging.path(), &stem, options.size, &film)?;
                replicates.add(&film.pixels);
                let (eye, look, fov) = subject.camera();
                let stats = output::statistics(&film);
                eprintln!(
                    "Captured {stem}: peak {}, median frame {} ms",
                    stats["peak_channel"], stats["frame_ms_median"]
                );
                images.push(json!({
                    "file": format!("{stem}.exr"),
                    "preview": format!("{stem}.png"),
                    "display_frame": format!("{stem}-display.png"),
                    "scene": subject.name(),
                    "renderer": mode.name(),
                    "coverage": if mode == Mode::Realtime { options.coverage.name() } else { "path-traced" },
                    "last_realtime_frame": film.last_realtime.as_ref().map(|_| format!("{stem}-last.exr")),
                    "seed": seed,
                    "samples": samples,
                    "eye": eye.to_array(),
                    "look_at": look.to_array(),
                    "vertical_fov_degrees": fov,
                    "measurements": stats,
                    "analytic_control": control
                }));
            }
            uncertainty.push(json!({
                "scene": subject.name(),
                "renderer": mode.name(),
                "seeds": options.seeds,
                "rms_standard_error_of_seed_mean": replicates.standard_error()
            }));
            renderer.finish(run)?;
        }
    }
    let budget = match options.budget {
        SamplingBudget::Samples(n) => json!({ "samples_per_seed": n }),
        SamplingBudget::LightingMilliseconds(ms) => json!({ "lighting_gpu_ms_per_seed": ms }),
        SamplingBudget::FrameMilliseconds(ms) => json!({ "completed_frame_ms_per_seed": ms }),
    };
    let manifest = json!({
        "schema": 1,
        "budget": budget,
        "adapter": renderer.adapter,
        "replay": options.replay,
        "realtime_denoising": match options.denoising {
            SolarikDenoising::Raw => "raw", SolarikDenoising::Spatiotemporal => "spatiotemporal",
        },
        "scenes": options.scenes.iter().map(|subject| subject.name()).collect::<Vec<_>>(),
        "source_checkout": revision,
        "dimensions": options.size.to_array(),
        "ev100": EXPOSURE.ev100,
        "exposure": EXPOSURE.exposure(),
        "rgb": "scene-linear Rec.709/sRGB primaries, FLOAT EXR channels; unclamped",
        "reference_samples": "per-pixel path count from RGBA32Float accumulation alpha, UINT in EXR",
        "realtime_samples": "count of completed base lighting frames in the exported temporal mean; RGB read from RGBA16Float before display mapping and divided by camera exposure",
        "timing": "wall milliseconds for one Bevy app update plus GPU queue completion, excluding capture readback and encoding; modes run separately",
        "lighting_gpu_time": "hardware pass-boundary timestamps for the reference compute pass or the realtime base lighting compute pass; null on adapters without timestamp queries",
        "display_frame": "final frame from the actual RGBA8 sRGB camera target, Tonemapping::None, dithering disabled",
        "preview": "per-channel Reinhard x/(1+x), then sRGB transfer",
        "images": images,
        "uncertainty": uncertainty
    });
    fs::write(
        staging.path().join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    fs::rename(staging.path(), &options.out)?;
    println!("Saved {}", options.out.join("manifest.json").display());
    Ok(())
}
