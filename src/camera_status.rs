//! What a game camera did during the last render graph.
use crate::{
    SolarikAvailability, SolarikDeviceStatus, pathtracer::Pathtracer, realtime::SolarikLighting,
    scene::RaytracingSceneBindings,
};
use alloc::sync::Arc;
use bevy_app::{App, Plugin};
use bevy_camera::{Camera, NormalizedRenderTarget, RenderTarget};
use bevy_diagnostic::FrameCount;
use bevy_ecs::{entity::ContainsEntity, prelude::*, query::QueryItem};
use bevy_render::{
    RenderApp,
    camera::ExtractedCamera,
    extract_component::{ExtractComponent, ExtractComponentPlugin},
    render_resource::{
        CachedComputePipelineId, CachedPipelineState, ComputePipeline, PipelineCache,
    },
    renderer::{RenderGraph, RenderGraphSystems},
    sync_component::SyncComponent,
    sync_world::MainEntity,
    view::{ExtractedWindow, ViewTarget},
};
use bevy_shader::ShaderCacheError;
use std::sync::{PoisonError, RwLock};

/// What Bevy could acquire for this camera's output on a given frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolarikCameraTarget {
    /// The camera was switched off with `Camera::is_active`.
    Inactive,
    /// The requested image or view has not been prepared.
    WaitingForTarget,
    /// The window had no presentable texture this frame. Its entity is included when resolved.
    WindowWithoutDrawable(Option<Entity>),
    /// The render world had a view target and, for a window, a drawable.
    Ready,
}

impl core::fmt::Display for SolarikCameraTarget {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Inactive => {
                f.write_str("The camera is inactive. Set Camera::is_active to true to resume.")
            }
            Self::WaitingForTarget => {
                f.write_str("Waiting for the camera’s image or view target to become available.")
            }
            Self::WindowWithoutDrawable(window) => {
                if let Some(window) = window {
                    write!(f, "Window {window:?} has no drawable this frame. ")?;
                } else {
                    f.write_str("The requested window has no drawable this frame. ")?;
                }
                f.write_str("Check that the window exists and is visible.")
            }
            Self::Ready => f.write_str("The camera’s output texture is ready."),
        }
    }
}

/// How far the selected lighting path got during the camera's render graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SolarikViewState {
    /// The camera has no component requesting this path.
    NotRequested,
    /// See the reason for the device flag, limit or texture format that the path needs.
    DeviceUnavailable(SolarikAvailability),
    /// The game requested the camera component but did not add the matching plugin.
    PluginMissing,
    /// The view, its textures or uniforms are still being prepared.
    PreparingView,
    /// No scene bindings have been published. Check the mesh and material on the subject.
    WaitingForScene,
    /// More ray instances were requested than this opened device can hold.
    SceneCapacity { requested: usize, limit: u32 },
    /// A selected compute pipeline or its shader imports are still loading.
    WaitingForPipeline,
    /// Bevy could not build a selected pipeline. The message includes its shader error.
    PipelineFailed { label: String, reason: String },
    /// The node encoded its lighting dispatch for this view.
    Dispatched,
}

impl core::fmt::Display for SolarikViewState {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NotRequested => f.write_str("This camera did not request the path."),
            Self::DeviceUnavailable(why) => write!(f, "{why}"),
            Self::PluginMissing => {
                f.write_str("Add the plugin for this camera’s lighting path to the app.")
            }
            Self::PreparingView => {
                f.write_str("Waiting for the camera target, textures or uniforms.")
            }
            Self::WaitingForScene => {
                f.write_str("Waiting for scene bindings. Check the subject’s mesh and material.")
            }
            Self::SceneCapacity { requested, limit } => write!(
                f,
                "The scene requests {requested} ray instances. Reduce that count to the device limit of {limit} or raise max_tlas_instance_count on a capable adapter."
            ),
            Self::WaitingForPipeline => {
                f.write_str("Bevy is preparing the selected shader pipeline.")
            }
            Self::PipelineFailed { label, reason } => {
                write!(f, "Pipeline {label} failed. {reason}")
            }
            Self::Dispatched => {
                f.write_str("The render graph submitted this camera’s lighting pass.")
            }
        }
    }
}

/// A snapshot of the camera's most recently completed render graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SolarikCameraFrame {
    /// Entity of this camera in the game world.
    pub camera: Entity,
    /// Bevy frame count when this graph ran.
    pub frame: u32,
    /// Bevy's resolved output, including the image handle or window entity when available.
    pub target: Option<NormalizedRenderTarget>,
    /// Whether the output could receive this frame.
    pub output: SolarikCameraTarget,
    /// The shared scene had a published geometry and material bind group for this frame.
    pub scene_ready: bool,
    /// Active material and texture descriptors, including any surfaces deferred by capacity.
    pub material_residency: crate::scene::SceneMaterialResidency,
    /// Scene edit generation available to this frame. Check the path state for a completed draw.
    pub scene_revision: Option<u64>,
    /// Realtime lighting work for this camera.
    pub realtime: SolarikViewState,
    /// Progressive lighting work for this camera.
    pub reference: SolarikViewState,
}

/// Query this component on a game camera with `SolarikLighting` or `Pathtracer`.
/// The snapshot is published after Bevy submits the render graph. Reading it
/// does not wait on the GPU or copy pixels back to the CPU.
#[derive(Component, Default)]
pub struct SolarikCameraStatus(Arc<RwLock<Option<SolarikCameraFrame>>>);

impl SolarikCameraStatus {
    /// Returns the last complete report. A newly spawned camera has no report yet.
    pub fn latest(&self) -> Option<SolarikCameraFrame> {
        self.0
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

/// Set during preparation when this viewport's reservoir exceeds the opened device.
#[derive(Component)]
pub(crate) struct ViewStorageLimit(pub(crate) SolarikAvailability);

#[derive(Component)]
pub struct ExtractedCameraStatus {
    published: Arc<RwLock<Option<SolarikCameraFrame>>>,
    requested: RenderTarget,
    active: bool,
    realtime: bool,
    reference: bool,
    current: Option<SolarikCameraFrame>,
}

impl SyncComponent<RenderApp> for SolarikCameraStatus {
    type Target = ExtractedCameraStatus;
}
impl ExtractComponent<RenderApp> for SolarikCameraStatus {
    type QueryData = (
        &'static Self,
        &'static Camera,
        &'static RenderTarget,
        Has<SolarikLighting>,
        Has<Pathtracer>,
    );
    type QueryFilter = ();
    type Out = ExtractedCameraStatus;

    fn extract_component(
        (status, camera, target, realtime, reference): QueryItem<'_, '_, Self::QueryData>,
    ) -> Option<Self::Out> {
        Some(ExtractedCameraStatus {
            published: status.0.clone(),
            requested: target.clone(),
            active: camera.is_active,
            realtime,
            reference,
            current: None,
        })
    }
}

#[derive(Resource, Default)]
struct InstalledPaths {
    realtime: bool,
    reference: bool,
}

pub(crate) struct CameraStatusPlugin;
impl Plugin for CameraStatusPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(ExtractComponentPlugin::<SolarikCameraStatus>::default());
        if let Some(render) = app.get_sub_app_mut(RenderApp) {
            render
                .add_systems(RenderGraph, begin_frame.in_set(RenderGraphSystems::Begin))
                .add_systems(RenderGraph, publish.in_set(RenderGraphSystems::Finish));
        }
    }

    fn finish(&self, app: &mut App) {
        let device = crate::device::resolve(app);
        let paths = InstalledPaths {
            realtime: app.is_plugin_added::<crate::realtime::SolarikLightingPlugin>(),
            reference: app.is_plugin_added::<crate::pathtracer::PathtracingPlugin>(),
        };
        if let Some(render) = app.get_sub_app_mut(RenderApp) {
            render.insert_resource(device).insert_resource(paths);
        }
    }
}

fn begin_frame(
    frame: Res<FrameCount>,
    device: Res<SolarikDeviceStatus>,
    paths: Res<InstalledPaths>,
    scene: Option<Res<RaytracingSceneBindings>>,
    windows: Query<(MainEntity, &ExtractedWindow)>,
    mut cameras: Query<(
        MainEntity,
        &mut ExtractedCameraStatus,
        Option<&ExtractedCamera>,
        Has<ViewTarget>,
        Option<&ViewStorageLimit>,
    )>,
) {
    for (camera, mut status, extracted, has_view, storage_limit) in &mut cameras {
        let target = extracted
            .and_then(|c| c.target.clone())
            .or_else(|| status.requested.normalize(None));
        let output = if !status.active {
            SolarikCameraTarget::Inactive
        } else if matches!(status.requested, RenderTarget::Window(_)) {
            let window = match &target {
                Some(NormalizedRenderTarget::Window(w)) => Some(w.entity()),
                _ => None,
            };
            let drawable = windows
                .iter()
                .any(|(id, w)| Some(id) == window && w.swap_chain_texture.is_some());
            if !drawable {
                SolarikCameraTarget::WindowWithoutDrawable(window)
            } else if has_view && extracted.is_some() {
                SolarikCameraTarget::Ready
            } else {
                SolarikCameraTarget::WaitingForTarget
            }
        } else if has_view && extracted.is_some() {
            SolarikCameraTarget::Ready
        } else {
            SolarikCameraTarget::WaitingForTarget
        };
        let initial = |requested: bool, installed: bool, available: SolarikAvailability| {
            if !requested {
                SolarikViewState::NotRequested
            } else if !installed {
                SolarikViewState::PluginMissing
            } else if !available.is_available() {
                SolarikViewState::DeviceUnavailable(available)
            } else if output != SolarikCameraTarget::Ready {
                SolarikViewState::PreparingView
            } else if let Some((requested, limit)) =
                scene.as_ref().and_then(|s| s.instance_capacity_exceeded)
            {
                SolarikViewState::SceneCapacity { requested, limit }
            } else if scene.as_ref().is_none_or(|s| s.bind_group.is_none()) {
                SolarikViewState::WaitingForScene
            } else {
                SolarikViewState::PreparingView
            }
        };
        status.current = Some(SolarikCameraFrame {
            camera,
            frame: frame.0,
            target,
            output,
            scene_ready: scene.as_ref().is_some_and(|s| s.bind_group.is_some()),
            material_residency: scene
                .as_ref()
                .map_or_else(Default::default, |s| s.material_residency),
            scene_revision: scene
                .as_ref()
                .filter(|s| s.bind_group.is_some())
                .map(|s| s.history_generation),
            realtime: initial(
                status.realtime,
                paths.realtime,
                storage_limit.map_or(device.realtime, |l| l.0),
            ),
            reference: initial(status.reference, paths.reference, device.reference),
        });
    }
}

fn publish(mut cameras: Query<&mut ExtractedCameraStatus>) {
    for mut status in &mut cameras {
        if let Some(frame) = status.current.take() {
            *status
                .published
                .write()
                .unwrap_or_else(PoisonError::into_inner) = Some(frame);
        }
    }
}

impl ExtractedCameraStatus {
    pub(crate) fn realtime_mut(&mut self) -> Option<&mut SolarikViewState> {
        self.current.as_mut().map(|frame| &mut frame.realtime)
    }
    pub(crate) fn reference_mut(&mut self) -> Option<&mut SolarikViewState> {
        self.current.as_mut().map(|frame| &mut frame.reference)
    }
}

/// Read the state of the actual pipeline selected by the lighting node.
pub(crate) fn pipeline<'a>(
    cache: &'a PipelineCache,
    id: CachedComputePipelineId,
    status: Option<&mut SolarikViewState>,
) -> Option<&'a ComputePipeline> {
    let ready = cache.get_compute_pipeline(id);
    if ready.is_none()
        && let Some(state) = status
        && matches!(
            state,
            SolarikViewState::PreparingView | SolarikViewState::WaitingForPipeline
        )
    {
        *state = match cache.get_compute_pipeline_state(id) {
            CachedPipelineState::Err(err)
                if !matches!(
                    err,
                    ShaderCacheError::ShaderNotLoaded(_)
                        | ShaderCacheError::ShaderImportNotYetAvailable
                ) =>
            {
                let descriptor = cache.get_compute_pipeline_descriptor(id);
                SolarikViewState::PipelineFailed {
                    label: descriptor
                        .label
                        .as_deref()
                        .unwrap_or("unnamed compute pipeline")
                        .to_owned(),
                    reason: err.to_string(),
                }
            }
            _ => SolarikViewState::WaitingForPipeline,
        };
    }
    ready
}
