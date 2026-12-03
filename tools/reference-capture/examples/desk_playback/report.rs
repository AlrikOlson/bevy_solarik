use crate::replay::{CUT, EDIT, FRAMES, Options, Profile, SHOTS};
use bevy::prelude::*;
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    fs,
    process::Command,
    sync::{Arc, Mutex, MutexGuard, OnceLock},
    time::Instant,
};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Clone, Resource)]
pub struct Recorder(Arc<Mutex<Run>>);

impl Recorder {
    pub fn new(options: Options, entered: Instant) -> Self {
        Self(Arc::new(Mutex::new(Run {
            options,
            entered,
            frame_started: entered,
            current: None,
            rows: Vec::new(),
            shots: Vec::new(),
            gpu_ms: Vec::new(),
            adapter: Value::Null,
            first_lit_ms: Arc::new(OnceLock::new()),
            first_submitted: false,
            expected_instances: 0,
            last_dispatch: 0,
            edit_ms: None,
            peak_bytes: None,
            memory_method: "",
            sizes: None,
            error: None,
        })))
    }

    pub fn lock(&self) -> MutexGuard<'_, Run> {
        self.0.lock().expect("playback record lock")
    }
}

#[derive(Serialize)]
pub struct Row {
    pub frame: u32,
    pub render_frame: u32,
    pub cpu_ms: f64,
    pub present_submit_ms: f64,
    pub completed_lighting: u32,
    pub ray_instances: usize,
    pub allocated_bytes: Option<u64>,
}

#[derive(Serialize)]
pub struct Shot {
    pub requested: u32,
    pub source_render_frame: u32,
    pub file: String,
    pub dimensions: [u32; 2],
    #[serde(skip)]
    pub pixels: Vec<u8>,
    pub paper_rgb: [f64; 3],
    pub edge_x: Option<i32>,
}

pub struct Run {
    pub options: Options,
    pub entered: Instant,
    pub frame_started: Instant,
    pub current: Option<u32>,
    pub rows: Vec<Row>,
    pub shots: Vec<Shot>,
    pub gpu_ms: Vec<f64>,
    pub adapter: Value,
    pub first_lit_ms: Arc<OnceLock<f64>>,
    pub expected_instances: usize,
    pub first_submitted: bool,
    pub last_dispatch: u32,
    pub edit_ms: Option<f64>,
    pub peak_bytes: Option<u64>,
    pub memory_method: &'static str,
    pub sizes: Option<([u32; 2], [u32; 2])>,
    pub error: Option<String>,
}

pub fn elapsed(from: Instant) -> f64 {
    from.elapsed().as_secs_f64() * 1000.0
}

pub fn command_output(program: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(program).args(args).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

fn distribution(mut values: Vec<f64>) -> Value {
    values.sort_by(f64::total_cmp);
    let q = |p: usize| values[(values.len() * p).div_ceil(100) - 1];
    json!({"samples":values.len(), "p50":q(50), "p95":q(95), "p99":q(99), "max":values.last()})
}

impl Run {
    pub fn complete(&self) -> bool {
        self.rows.len() == FRAMES as usize
            && self.gpu_ms.len() == self.rows.len()
            && self.first_lit_ms.get().is_some()
            && (!self.options.capture || self.shots.len() == SHOTS.len())
    }

    fn paper_response(&self) -> Result<Value> {
        if !self.options.capture {
            return Ok(Value::Null);
        }
        // Match the image to the render frame supplied by Bevy when it copied the window.
        let shot = |n: u32| -> Result<&Shot> {
            let row = self.rows.get(n as usize).ok_or("missing game frame")?;
            self.shots
                .iter()
                .find(|s| s.source_render_frame == row.render_frame)
                .ok_or_else(|| format!("missing window image for game frame {n}").into())
        };
        let chroma = |s: &Shot| s.paper_rgb[2] - s.paper_rgb[0];
        let before = chroma(shot(EDIT - 1)?);
        let settled = chroma(shot(45)?);
        let mut response = Value::Null;
        if settled - before >= 20.0 {
            let threshold = before + (settled - before) * 0.5;
            for &n in SHOTS.iter().filter(|&&n| (EDIT..=45).contains(&n)) {
                if chroma(shot(n)?) >= threshold {
                    let row = &self.rows[n as usize];
                    response = json!({"frame":n, "frames_after_input":n-EDIT,
                        "input_to_present_submit_ms":row.present_submit_ms-self.edit_ms.ok_or("paper edit did not run")?});
                    break;
                }
            }
        }
        let moved = shot(CUT + 4)?
            .edge_x
            .zip(shot(90)?.edge_x)
            .map(|(a, b)| a.abs_diff(b));
        Ok(
            json!({"color_before_blue_minus_red":before, "color_settled_blue_minus_red":settled,
            "first_half_change":response, "edge_error_four_frames_after_cut_px":moved,
            "edge_at_cut_plus_four":shot(CUT+4)?.edge_x, "edge_at_settled_camera":shot(90)?.edge_x}),
        )
    }

    pub fn write(&self) -> Result<()> {
        if let Some(error) = &self.error {
            return Err(error.clone().into());
        }
        if !self.complete() {
            return Err(format!(
                "playback ended with {} CPU frames, {} GPU times and {} window images",
                self.rows.len(),
                self.gpu_ms.len(),
                self.shots.len()
            )
            .into());
        }
        for (i, row) in self.rows.iter().enumerate() {
            if row.frame as usize != i
                || row.ray_instances != self.expected_instances
                || row.completed_lighting == 0
                || i > 0
                    && (row.completed_lighting
                        != self.rows[i - 1].completed_lighting.wrapping_add(1)
                        || row.render_frame != self.rows[i - 1].render_frame.wrapping_add(1))
            {
                return Err(format!("game frame {i} did not advance a complete window render of all {} ray instances",self.expected_instances).into());
            }
        }
        let (output, internal) = self.sizes.ok_or("window dimensions unavailable")?;
        let (w, h) = self.options.profile.dimensions();
        if output != [w, h] || internal != [w, h] {
            return Err(format!(
                "expected {w} by {h}, got output {output:?} and internal {internal:?}"
            )
            .into());
        }
        let cpu = distribution(self.rows.iter().map(|r| r.cpu_ms).collect());
        let gpu = distribution(self.gpu_ms.clone());
        let cadence = distribution(
            self.rows
                .windows(2)
                .map(|r| r[1].present_submit_ms - r[0].present_submit_ms)
                .collect(),
        );
        let input = self.paper_response()?;
        let full = self.options.profile == Profile::Full;
        let (budget, tail, memory, latency) = if full {
            (1000.0 / 60.0, 1250.0 / 60.0, 1536_u64, 50.0)
        } else {
            (1000.0 / 30.0, 1250.0 / 30.0, 1024_u64, 100.0)
        };
        let cold = self.options.launch == "cold";
        let pass = |v: &Value, key: &str, limit: f64| v[key].as_f64().is_some_and(|n| n <= limit);
        // File encoding runs after the last measured present. The captured pixels still come from the actual window.
        let encoding_started = Instant::now();
        let mut capture_bytes = 0usize;
        for shot in &self.shots {
            if shot.dimensions != output {
                return Err(format!("screenshot {} has the wrong dimensions", shot.file).into());
            }
            let out = std::io::BufWriter::new(fs::File::create(self.options.out.join(&shot.file))?);
            let mut encoder = png::Encoder::new(out, output[0], output[1]);
            encoder.set_color(png::ColorType::Rgb);
            encoder.set_depth(png::BitDepth::Eight);
            encoder.write_header()?.write_image_data(&shot.pixels)?;
            capture_bytes += shot.pixels.len();
        }
        let encoding_ms = elapsed(encoding_started);
        let allocation_method = if self.memory_method.is_empty() {
            String::new()
        } else {
            format!(
                "{} sampled after every render, including startup",
                self.memory_method
            )
        };
        let mut report = json!({
            "schema":1, "subject":"drafting desk",
            "revision": command_output("git",&["rev-parse","HEAD"]),
            "tracked_changes":command_output("git",&["status","--porcelain","--untracked-files=no"]),
            "build":if cfg!(debug_assertions) {"development"} else {"optimized"},
            "adapter":self.adapter, "os":std::env::consts::OS,
            "macos_version":command_output("sw_vers",&["-productVersion"]),
            "macos_build":command_output("sw_vers",&["-buildVersion"]),
            "profile":self.options.profile.name(), "path":self.options.path.name(), "seed":self.options.path.seed(),
            "launch":self.options.launch, "capture":self.options.capture,
            "quality":"Solarik defaults, Bevy TAA, native resolution, MSAA off",
            "output_px":output, "internal_px":internal, "present_mode_requested":"AutoNoVsync",
            "cpu_frame_ms":cpu, "gpu_frame_ms":gpu, "present_interval_ms":cadence,
            "cpu_method":"main schedule start through window present submission, including CPU waits, single render schedule",
            "gpu_method":"device queue timestamps before renderer preparation and after present submission, including queue idle gaps",
            "startup_first_lit_gpu_complete_ms":self.first_lit_ms.get(),
            "startup_method":"process entry to observed queue completion of the first dispatched window frame with the whole scene bound",
            "peak_gpu_bytes":self.peak_bytes, "gpu_allocation_method":allocation_method,
            "edit_input_ms":self.edit_ms,"image_response":input, "capture_frames":self.shots,
            "targets_met":{
                "cpu_p95":pass(&cpu,"p95",budget), "cpu_p99":pass(&cpu,"p99",tail),
                "gpu_p95":pass(&gpu,"p95",budget), "gpu_p99":pass(&gpu,"p99",tail),
                "present_p95":pass(&cadence,"p95",budget),
                "memory":self.peak_bytes.map(|n| n<=memory*1024*1024),
                "startup":self.first_lit_ms.get().map(|&n|n<=if cold {4000.0}else{2000.0}),
                "paper":self.options.capture.then(|| pass(&input["first_half_change"],"input_to_present_submit_ms",latency)
                      && input["first_half_change"]["frames_after_input"].as_u64().is_some_and(|n| n<=2)),
                "motion":self.options.capture.then(|| input["edge_error_four_frames_after_cut_px"].as_u64().is_some_and(|n|n<=2)),
            },
            "frames":self.rows, "gpu_frame_samples_ms":self.gpu_ms
        });
        report["snapshot_rgb_bytes_held_until_exit"] = json!(capture_bytes);
        report["png_encoding_ms_after_play"] = json!(encoding_ms);
        let tmp = self.options.out.join("report.json.tmp");
        fs::write(&tmp, serde_json::to_vec_pretty(&report)?)?;
        fs::rename(tmp, self.options.out.join("report.json"))?;
        println!(
            "{} / {}: CPU p95 {:.2} ms, GPU p95 {:.2} ms. Saved {}",
            self.options.profile.name(),
            self.options.path.name(),
            cpu["p95"].as_f64().unwrap_or_default(),
            gpu["p95"].as_f64().unwrap_or_default(),
            self.options.out.join("report.json").display()
        );
        Ok(())
    }
}
