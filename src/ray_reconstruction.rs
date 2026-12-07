//! DLSS Ray Reconstruction only where NGX can create it.
//!
//! Bevy's `DlssPlugin` inserts `DlssRayReconstructionSupported` from the GPU and the
//! driver alone; it does not load `nvngx_dlssd.dll`. It then creates the feature for a
//! camera on that camera's first frame with `expect`, so a library NGX cannot load panics
//! the render thread. An empty `nvngx_dlssd.dll` did this, with
//! `Failed to create DlssRenderContext: OutOfDate`.
//!
//! Solarik creates the same feature once, through `dlss_wgpu`, before any camera can ask
//! for it. Where NGX cannot create it, Solarik removes `DlssRayReconstructionSupported`,
//! keeps NGX's error in [`RayReconstructionTrial`] and logs it. A game that adds
//! `Dlss<DlssRayReconstructionFeature>` only where that resource exists then keeps
//! Solarik's own denoiser instead of crashing.
//!
//! [`crate::realtime::SolarikLightingPlugin`] runs the trial in its `finish` when the
//! realtime path is available. A game that decides from Ray Reconstruction earlier, in the
//! `finish` of a plugin added before [`crate::SolarikPlugins`], calls
//! [`try_ray_reconstruction`] itself; the trial runs once per app.
//!
//! The trial opens its own NGX handle on Bevy's device under Bevy's `DlssProjectId`, as
//! `bevy_dlss5` does beside Bevy's DLSS, and keeps it for the life of the process:
//! dropping a `DlssSdk` shuts NGX down for the whole device, Bevy's own handle included.

use alloc::{string::String, sync::Arc};
use bevy_anti_alias::dlss::{DlssProjectId, DlssRayReconstructionSupported};
use bevy_app::App;
use bevy_ecs::{resource::Resource, world::World};
use bevy_render::renderer::{RenderDevice, RenderQueue};
use dlss_wgpu::ray_reconstruction::{
    DlssRayReconstruction, DlssRayReconstructionDepthMode, DlssRayReconstructionRoughnessMode,
};
use dlss_wgpu::{DlssFeatureFlags, DlssPerfQualityMode, DlssSdk};

/// The trial feature's output in pixels. Any size shows that NGX loads the library and
/// creates the feature; a small one keeps the trial short.
const TRIAL_OUTPUT: [u32; 2] = [1280, 720];

/// What Solarik found when it created a Ray Reconstruction feature as a trial.
#[derive(Resource, Clone, Debug, PartialEq, Eq)]
pub enum RayReconstructionTrial {
    /// NGX created the feature, and Solarik released it again.
    Created,
    /// NGX could not create it; the text says why. Solarik removed
    /// `DlssRayReconstructionSupported`.
    Failed(String),
}

/// Whether a camera may use Ray Reconstruction: Bevy reports it supported and NGX created
/// it as a trial. Call it from a plugin's `finish`, once Bevy has opened the device; the
/// trial runs at most once per app, and only where Bevy reports support, which also means
/// the device is on Vulkan, the one backend `dlss_wgpu` opens.
pub fn try_ray_reconstruction(app: &mut App) -> bool {
    if let Some(trial) = app.world().get_resource::<RayReconstructionTrial>() {
        return *trial == RayReconstructionTrial::Created;
    }
    if !app
        .world()
        .contains_resource::<DlssRayReconstructionSupported>()
    {
        return false;
    }
    let trial = match create(app.world()) {
        Ok(()) => {
            let [width, height] = TRIAL_OUTPUT;
            tracing::info!("NGX created a {width}x{height} Ray Reconstruction trial feature");
            RayReconstructionTrial::Created
        }
        Err(reason) => {
            tracing::warn!(
                %reason,
                "NGX cannot create Ray Reconstruction; cameras keep Solarik's own denoiser"
            );
            app.world_mut()
                .remove_resource::<DlssRayReconstructionSupported>();
            RayReconstructionTrial::Failed(reason)
        }
    };
    let created = trial == RayReconstructionTrial::Created;
    app.insert_resource(trial);
    created
}

/// Creates and releases one feature with the settings Bevy's `prepare_dlss` gives a
/// camera.
fn create(world: &World) -> Result<(), String> {
    let (Some(project), Some(device), Some(queue)) = (
        world.get_resource::<DlssProjectId>(),
        world.get_resource::<RenderDevice>(),
        world.get_resource::<RenderQueue>(),
    ) else {
        return Err("no DLSS project id or render device in the main world".into());
    };
    let sdk = DlssSdk::new(project.0, device.wgpu_device().clone()).map_err(|e| e.to_string())?;
    let feature = DlssRayReconstruction::new(
        TRIAL_OUTPUT,
        DlssPerfQualityMode::Dlaa,
        // Bevy's flags, less automatic exposure, which Ray Reconstruction refuses.
        DlssFeatureFlags::LowResolutionMotionVectors
            | DlssFeatureFlags::InvertedDepth
            | DlssFeatureFlags::HighDynamicRange,
        DlssRayReconstructionRoughnessMode::Packed,
        DlssRayReconstructionDepthMode::Hardware,
        Arc::clone(&sdk),
        device.wgpu_device(),
        queue,
    );
    // Kept, never dropped: see the module documentation.
    core::mem::forget(sdk);
    feature.map(drop).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_trial_where_bevy_reports_no_support() {
        let mut app = App::new();
        assert!(!try_ray_reconstruction(&mut app));
        assert!(!app.world().contains_resource::<RayReconstructionTrial>());
    }

    #[test]
    fn a_recorded_trial_is_answered_without_another() {
        let mut app = App::new();
        app.insert_resource(DlssRayReconstructionSupported);
        app.insert_resource(RayReconstructionTrial::Created);
        assert!(try_ray_reconstruction(&mut app));
        app.insert_resource(RayReconstructionTrial::Failed("an empty library".into()));
        assert!(!try_ray_reconstruction(&mut app));
    }

    #[test]
    fn a_failed_trial_takes_ray_reconstruction_away_from_cameras() {
        let mut app = App::new();
        app.insert_resource(DlssRayReconstructionSupported);
        assert!(!try_ray_reconstruction(&mut app));
        assert!(
            !app.world()
                .contains_resource::<DlssRayReconstructionSupported>()
        );
        assert!(matches!(
            app.world().get_resource::<RayReconstructionTrial>(),
            Some(RayReconstructionTrial::Failed(_))
        ));
    }
}
