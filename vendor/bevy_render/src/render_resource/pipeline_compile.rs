//! Parallel pipeline compilation and a report of its progress.
//!
//! A ray tracing pipeline can spend seconds to minutes between its shader source and a
//! usable GPU object. Pipelines compile on a dedicated pool of threads, each shader module is
//! parsed and validated outside the lock that the shader cache shares between pipelines, and a
//! reporter thread logs what is compiling, in which stage and for how long, whenever a batch of
//! pipelines takes longer than [`REPORT_AFTER`].
//!
//! `BEVY_PIPELINE_COMPILE_THREADS` sets the number of compile threads. `BEVY_PIPELINE_PROGRESS`
//! sets the seconds between progress lines; `0` turns the report off. `BEVY_SHADER_DUMP` names a
//! folder that receives each pipeline's composed WGSL.

use crate::{
    render_resource::{ShaderModule, ShaderModuleDescriptor, ShaderSource},
    renderer::{RenderDevice, wgpu_wrapper},
};
use alloc::{
    borrow::Cow,
    sync::{Arc, Weak},
};
use bevy_platform::{collections::HashMap, time::Instant};
use bevy_shader::{CachedPipelineId, ShaderCacheError, ShaderCacheSource, ValidateShader};
use core::{cmp::Reverse, fmt::Write as _, future::Future, time::Duration};
use std::sync::{Mutex, OnceLock, PoisonError};

/// A batch shorter than this logs nothing.
const REPORT_AFTER: Duration = Duration::from_secs(2);
/// Time between progress lines unless `BEVY_PIPELINE_PROGRESS` names another.
const DEFAULT_REPORT_INTERVAL: Duration = Duration::from_secs(5);
/// A batch ends when no pipeline has compiled for this long.
const QUIET_PERIOD: Duration = Duration::from_secs(1);
/// How often the reporter thread looks at the batch.
const REPORTER_TICK: Duration = Duration::from_millis(250);
/// Upper bound on the default thread count. Each thread can hold a driver compiler's working
/// memory, which for a large ray tracing shader runs to gigabytes.
const MAX_DEFAULT_COMPILE_THREADS: usize = 16;
/// Pipelines named in a progress line.
const LONGEST_SHOWN: usize = 4;
/// Pipelines named in a batch summary.
const SLOWEST_SHOWN: usize = 6;

wgpu_wrapper! {
    struct WgpuShaderModule(ShaderModule);
}

/// A composed shader whose GPU module is created the first time a pipeline needs it.
///
/// The shader cache composes shaders under one lock that every pipeline shares. Creating the
/// GPU module parses and validates the whole composed source, so it happens after that lock is
/// released, and pipelines that share a module wait only for that module.
pub(crate) struct LazyShaderModule {
    source: Mutex<Option<ComposedSource>>,
    validate: ValidateShader,
    module: OnceLock<Result<WgpuShaderModule, String>>,
}

enum ComposedSource {
    Wgsl(String),
    #[cfg_attr(
        not(feature = "shader_format_spirv"),
        expect(
            dead_code,
            reason = "SPIR-V shaders need the shader_format_spirv feature"
        )
    )]
    SpirV(Vec<u8>),
}

/// Keeps a composed shader for the shader cache without creating its GPU module.
pub(crate) fn compose_module(
    _device: &RenderDevice,
    source: ShaderCacheSource,
    validate: &ValidateShader,
) -> Result<LazyShaderModule, ShaderCacheError> {
    let source = match source {
        ShaderCacheSource::SpirV(data) => ComposedSource::SpirV(data.to_vec()),
        ShaderCacheSource::Wgsl(source) => ComposedSource::Wgsl(source),
    };
    Ok(LazyShaderModule {
        source: Mutex::new(Some(source)),
        validate: validate.clone(),
        module: OnceLock::new(),
    })
}

/// `BEVY_SHADER_DUMP`, the folder that receives composed shaders.
fn dump_folder() -> Option<&'static std::path::Path> {
    static FOLDER: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    FOLDER
        .get_or_init(|| std::env::var_os("BEVY_SHADER_DUMP").map(Into::into))
        .as_deref()
}

impl LazyShaderModule {
    /// Writes the composed WGSL to `BEVY_SHADER_DUMP/<label>.<stage>.wgsl` when that is set and
    /// the GPU module is not created yet.
    pub(crate) fn dump(&self, label: Option<&str>, stage: &str) {
        let Some(folder) = dump_folder() else {
            return;
        };
        let source = self.source.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(ComposedSource::Wgsl(text)) = source.as_ref() else {
            return;
        };
        let name: String = label
            .unwrap_or("unnamed")
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let path = folder.join(format!("{name}.{stage}.wgsl"));
        if let Err(error) =
            std::fs::create_dir_all(folder).and_then(|()| std::fs::write(&path, text))
        {
            bevy_log::warn!("could not write {}: {error}", path.display());
        }
    }

    /// The GPU module, created on the first call.
    pub(crate) fn module(&self, device: &RenderDevice) -> Result<&ShaderModule, ShaderCacheError> {
        match self.module.get_or_init(|| self.create(device)) {
            Ok(module) => Ok(module),
            Err(description) => Err(ShaderCacheError::CreateShaderModule(description.clone())),
        }
    }

    fn create(&self, device: &RenderDevice) -> Result<WgpuShaderModule, String> {
        let source = self
            .source
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
            .ok_or_else(|| String::from("shader source was already consumed"))?;
        let source = match &source {
            #[cfg(feature = "shader_format_spirv")]
            ComposedSource::SpirV(data) => wgpu::util::make_spirv(data),
            #[cfg(not(feature = "shader_format_spirv"))]
            ComposedSource::SpirV(_) => {
                unimplemented!("Enable feature \"shader_format_spirv\" to use SPIR-V shaders")
            }
            ComposedSource::Wgsl(source) => ShaderSource::Wgsl(Cow::Borrowed(source)),
        };
        let descriptor = ShaderModuleDescriptor {
            label: None,
            source,
        };
        let scope = device
            .wgpu_device()
            .push_error_scope(wgpu::ErrorFilter::Validation);
        let module = WgpuShaderModule::new(match self.validate {
            ValidateShader::Enabled => device.create_and_validate_shader_module(descriptor),
            // SAFETY: we are interfacing with shader code, which may contain undefined behavior,
            // such as indexing out of bounds.
            // The checks required are prohibitively expensive and a poor default for game engines.
            ValidateShader::Disabled => unsafe { device.create_shader_module(descriptor) },
        });
        // On native platforms wgpu reports the error at once; on the web it may come later
        // and is then handled by wgpu.
        if let Some(Some(wgpu::Error::Validation { description, .. })) =
            bevy_tasks::futures::now_or_never(scope.pop())
        {
            return Err(description);
        }
        Ok(module)
    }
}

/// The threads that compile pipelines.
#[cfg(all(
    not(target_arch = "wasm32"),
    not(target_os = "macos"),
    feature = "multi_threaded"
))]
pub(crate) fn compile_pool() -> &'static bevy_tasks::TaskPool {
    static POOL: OnceLock<bevy_tasks::TaskPool> = OnceLock::new();
    POOL.get_or_init(|| {
        bevy_tasks::TaskPoolBuilder::new()
            .num_threads(compile_threads())
            .thread_name("pipeline compile".into())
            .build()
    })
}

/// `BEVY_PIPELINE_COMPILE_THREADS`, or half the logical processors up to
/// [`MAX_DEFAULT_COMPILE_THREADS`], which leaves the main and render threads room.
fn compile_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        std::env::var("BEVY_PIPELINE_COMPILE_THREADS")
            .ok()
            .and_then(|threads| threads.trim().parse::<usize>().ok())
            .filter(|threads| *threads > 0)
            .unwrap_or_else(|| {
                std::thread::available_parallelism().map_or(1, |threads| {
                    (threads.get() / 2).clamp(1, MAX_DEFAULT_COMPILE_THREADS)
                })
            })
    })
}

/// `BEVY_PIPELINE_PROGRESS` in seconds; `0`, `off` or `false` turn the report off.
fn report_interval() -> Option<Duration> {
    let Ok(setting) = std::env::var("BEVY_PIPELINE_PROGRESS") else {
        return Some(DEFAULT_REPORT_INTERVAL);
    };
    match setting.trim() {
        "0" | "off" | "false" => None,
        seconds => Some(
            seconds
                .parse::<f64>()
                .ok()
                .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
                .map_or(DEFAULT_REPORT_INTERVAL, Duration::from_secs_f64),
        ),
    }
}

/// Where a pipeline is between being queued and being ready.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PipelineCompileStage {
    /// Waiting for a compile thread.
    Queued,
    /// Waiting for the shader cache, which composes one shader at a time.
    WaitingForShaderCache,
    /// Composing the pipeline's WESL shaders into WGSL.
    Composing,
    /// Parsing and validating the composed shader modules.
    CreatingModules,
    /// Translating the shaders for the backend and compiling them in the driver.
    Driver,
}

const STAGES: [PipelineCompileStage; 5] = [
    PipelineCompileStage::Queued,
    PipelineCompileStage::WaitingForShaderCache,
    PipelineCompileStage::Composing,
    PipelineCompileStage::CreatingModules,
    PipelineCompileStage::Driver,
];

impl PipelineCompileStage {
    /// A short description for a log line.
    pub fn describe(self) -> &'static str {
        match self {
            Self::Queued => "waiting for a thread",
            Self::WaitingForShaderCache => "waiting for the shader cache",
            Self::Composing => "composing",
            Self::CreatingModules => "creating shader modules",
            Self::Driver => "in the driver",
        }
    }

    fn index(self) -> usize {
        self as usize
    }
}

/// The pipelines of the current compile batch; see `PipelineCache::compile_progress`.
#[derive(Clone, Debug, Default)]
pub struct PipelineCompileProgress {
    /// Time since the batch's first pipeline was queued.
    pub elapsed: Duration,
    /// Pipelines of the batch that are ready.
    pub done: usize,
    /// Pipelines of the batch whose compilation failed.
    pub failed: usize,
    /// Pipelines compiling now, longest running first, with their stage and time so far.
    pub compiling: Vec<(Arc<str>, PipelineCompileStage, Duration)>,
}

struct Active {
    label: Arc<str>,
    started: Instant,
    stage: PipelineCompileStage,
    since: Instant,
    spent: [Duration; STAGES.len()],
}

struct Finished {
    label: Arc<str>,
    total: Duration,
    spent: [Duration; STAGES.len()],
}

#[derive(Default)]
struct Batch {
    start: Option<Instant>,
    last_end: Option<Instant>,
    last_report: Option<Instant>,
    active: HashMap<CachedPipelineId, Active>,
    finished: Vec<Finished>,
    failed: usize,
}

/// Compile progress shared by the pipeline cache, its compile tasks and the reporter thread.
#[derive(Clone)]
pub(crate) struct CompileProgress(Arc<Mutex<Batch>>);

impl CompileProgress {
    /// Starts the reporter thread unless `BEVY_PIPELINE_PROGRESS` turns it off.
    pub(crate) fn new() -> Self {
        let progress = Self(Arc::default());
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(interval) = report_interval() {
            let batch = Arc::downgrade(&progress.0);
            let spawned = std::thread::Builder::new()
                .name("pipeline progress".into())
                .spawn(move || report(&batch, interval));
            if let Err(error) = spawned {
                bevy_log::warn!("pipeline progress reporter did not start: {error}");
            }
        }
        progress
    }

    /// Records a pipeline queued for compilation.
    pub(crate) fn start(
        &self,
        id: CachedPipelineId,
        label: Option<&str>,
        kind: &str,
    ) -> CompileTicket {
        let now = Instant::now();
        let label: Arc<str> = match label {
            Some(label) => label.into(),
            None => format!("unnamed {kind} pipeline").into(),
        };
        let mut batch = self.lock();
        batch.start.get_or_insert(now);
        batch.active.insert(
            id,
            Active {
                label,
                started: now,
                stage: PipelineCompileStage::Queued,
                since: now,
                spent: Default::default(),
            },
        );
        CompileTicket {
            progress: self.clone(),
            id,
        }
    }

    /// The current batch.
    pub(crate) fn snapshot(&self) -> PipelineCompileProgress {
        self.lock().snapshot(Instant::now())
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Batch> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// One pipeline's entry in the compile progress.
#[derive(Clone)]
pub(crate) struct CompileTicket {
    progress: CompileProgress,
    id: CachedPipelineId,
}

impl CompileTicket {
    /// Records that the pipeline entered `stage`.
    pub(crate) fn enter(&self, stage: PipelineCompileStage) {
        let now = Instant::now();
        if let Some(active) = self.progress.lock().active.get_mut(&self.id) {
            active.spent[active.stage.index()] += now - active.since;
            active.stage = stage;
            active.since = now;
        }
    }

    /// Records the outcome. A shader that is not loaded yet is retried later and counts as
    /// neither done nor failed.
    pub(crate) fn end<T>(&self, result: &Result<T, ShaderCacheError>) {
        let now = Instant::now();
        let mut batch = self.progress.lock();
        batch.last_end = Some(now);
        let Some(mut active) = batch.active.remove(&self.id) else {
            return;
        };
        match result {
            Ok(_) => {
                active.spent[active.stage.index()] += now - active.since;
                batch.finished.push(Finished {
                    label: active.label,
                    total: now - active.started,
                    spent: active.spent,
                });
            }
            Err(ShaderCacheError::ShaderNotLoaded(_))
            | Err(ShaderCacheError::ShaderImportNotYetAvailable) => {}
            Err(_) => batch.failed += 1,
        }
    }

    /// Runs `task` and records its outcome.
    pub(crate) async fn track<T>(
        self,
        task: impl Future<Output = Result<T, ShaderCacheError>>,
    ) -> Result<T, ShaderCacheError> {
        let result = task.await;
        self.end(&result);
        result
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn report(batch: &Weak<Mutex<Batch>>, interval: Duration) {
    loop {
        std::thread::sleep(REPORTER_TICK);
        let Some(batch) = batch.upgrade() else {
            return;
        };
        let line = batch
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .tick(Instant::now(), interval);
        if let Some(line) = line {
            bevy_log::info!("{line}");
        }
    }
}

impl Batch {
    /// The line to log at `now`, if any. Closes the batch after a quiet period.
    fn tick(&mut self, now: Instant, interval: Duration) -> Option<String> {
        let start = self.start?;
        if self.active.is_empty() {
            let end = self.last_end.unwrap_or(start);
            if now - end < QUIET_PERIOD {
                return None;
            }
            let summary = (end - start >= REPORT_AFTER).then(|| self.summary(end - start));
            *self = Self::default();
            return summary;
        }
        if now - start < REPORT_AFTER || self.last_report.is_some_and(|last| now - last < interval)
        {
            return None;
        }
        self.last_report = Some(now);
        Some(self.progress_line(now))
    }

    fn snapshot(&self, now: Instant) -> PipelineCompileProgress {
        let mut compiling: Vec<_> = self
            .active
            .values()
            .map(|active| (active.label.clone(), active.stage, now - active.started))
            .collect();
        compiling.sort_by_key(|compiling| Reverse(compiling.2));
        PipelineCompileProgress {
            elapsed: self.start.map_or(Duration::ZERO, |start| now - start),
            done: self.finished.len(),
            failed: self.failed,
            compiling,
        }
    }

    fn progress_line(&self, now: Instant) -> String {
        let progress = self.snapshot(now);
        let mut line = format!(
            "Compiling pipelines for {:.1} s: {} ready, {} in progress (",
            progress.elapsed.as_secs_f64(),
            progress.done,
            progress.compiling.len()
        );
        let mut first = true;
        for stage in STAGES.iter().rev() {
            let count = progress.compiling.iter().filter(|c| c.1 == *stage).count();
            if count > 0 {
                let separator = if first { "" } else { ", " };
                let _ = write!(line, "{separator}{count} {}", stage.describe());
                first = false;
            }
        }
        line.push(')');
        if progress.failed > 0 {
            let _ = write!(line, ", {} failed", progress.failed);
        }
        line.push_str(". Longest:");
        for (label, stage, time) in progress.compiling.iter().take(LONGEST_SHOWN) {
            let _ = write!(
                line,
                " {label} {:.1} s ({});",
                time.as_secs_f64(),
                stage.describe()
            );
        }
        line.pop();
        line
    }

    fn summary(&self, elapsed: Duration) -> String {
        let mut line = format!(
            "Compiled {} pipelines in {:.1} s on {} threads",
            self.finished.len(),
            elapsed.as_secs_f64(),
            compile_threads()
        );
        if self.failed > 0 {
            let _ = write!(line, ", {} failed", self.failed);
        }
        line.push_str(". Summed over pipelines:");
        for stage in STAGES {
            let total: Duration = self.finished.iter().map(|f| f.spent[stage.index()]).sum();
            let _ = write!(line, " {:.1} s {},", total.as_secs_f64(), stage.describe());
        }
        line.pop();
        line.push_str(". Slowest:");
        let mut slowest: Vec<&Finished> = self.finished.iter().collect();
        slowest.sort_by_key(|finished| Reverse(finished.total));
        for finished in slowest.into_iter().take(SLOWEST_SHOWN) {
            let _ = write!(
                line,
                " {} {:.1} s (",
                finished.label,
                finished.total.as_secs_f64()
            );
            for stage in STAGES {
                let spent = finished.spent[stage.index()];
                if spent >= Duration::from_millis(100) {
                    let _ = write!(line, "{} {:.1} s, ", stage.describe(), spent.as_secs_f64());
                }
            }
            if line.ends_with(", ") {
                line.truncate(line.len() - 2);
            } else {
                line.pop();
            }
            line.push_str(");");
        }
        line.pop();
        line
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seconds(s: u64) -> Duration {
        Duration::from_secs(s)
    }

    fn batch_with_one_slow_pipeline(start: Instant) -> Batch {
        let mut batch = Batch {
            start: Some(start),
            ..Default::default()
        };
        batch.active.insert(
            7,
            Active {
                label: "solarik_restir_di".into(),
                started: start,
                stage: PipelineCompileStage::Driver,
                since: start + seconds(1),
                spent: [seconds(0), seconds(0), seconds(1), seconds(0), seconds(0)],
            },
        );
        batch
    }

    #[test]
    fn a_slow_batch_names_its_longest_pipeline_and_stage() {
        let start = Instant::now();
        let mut batch = batch_with_one_slow_pipeline(start);
        assert_eq!(batch.tick(start + seconds(1), seconds(5)), None);
        let line = batch.tick(start + seconds(3), seconds(5)).unwrap();
        assert!(line.contains("1 in the driver"), "{line}");
        assert!(
            line.contains("solarik_restir_di 3.0 s (in the driver)"),
            "{line}"
        );
        assert_eq!(batch.tick(start + seconds(4), seconds(5)), None);
    }

    #[test]
    fn a_finished_batch_reports_where_the_time_went_and_resets() {
        let start = Instant::now();
        let mut batch = batch_with_one_slow_pipeline(start);
        let active = batch.active.remove(&7).unwrap();
        let mut spent = active.spent;
        spent[PipelineCompileStage::Driver.index()] = seconds(9);
        batch.finished.push(Finished {
            label: active.label,
            total: seconds(10),
            spent,
        });
        batch.last_end = Some(start + seconds(10));
        assert_eq!(batch.tick(start + seconds(10), seconds(5)), None);
        let line = batch.tick(start + seconds(12), seconds(5)).unwrap();
        assert!(line.starts_with("Compiled 1 pipelines in 10.0 s"), "{line}");
        assert!(line.contains("9.0 s in the driver"), "{line}");
        assert!(
            line.contains("solarik_restir_di 10.0 s (composing 1.0 s, in the driver 9.0 s)"),
            "{line}"
        );
        assert!(batch.start.is_none());
    }

    #[test]
    fn a_quick_batch_logs_nothing() {
        let start = Instant::now();
        let mut batch = Batch {
            start: Some(start),
            last_end: Some(start + Duration::from_millis(500)),
            ..Default::default()
        };
        assert_eq!(batch.tick(start + seconds(2), seconds(5)), None);
        assert!(batch.start.is_none());
    }
}
