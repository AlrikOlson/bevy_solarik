mod extract;
mod node;
mod prepare;
#[cfg(feature = "graphics_debug")]
mod probes;

#[cfg(feature = "graphics_debug")]
pub use probes::{PathtracerProbes, Probe};

/// Borrow the retained scene-linear RGBA32F film and the number of submitted
/// samples for this render-world view. Alpha stores the GPU's per-pixel count.
#[cfg(feature = "graphics_debug")]
pub fn reference_film(
    world: &bevy_ecs::world::World,
    view: bevy_ecs::entity::Entity,
) -> Option<(&bevy_render::render_resource::TextureView, u32)> {
    let history = world.get::<prepare::PathtracerHistory>(view)?;
    Some((&history.view, history.samples))
}

/// The probe list whose results the film of this render-world view holds, or
/// `None` when the film holds the camera's image. `reference_film` reports 0
/// samples from the frame that adopts a new list until the film has restarted.
#[cfg(feature = "graphics_debug")]
pub fn film_probes(
    world: &bevy_ecs::world::World,
    view: bevy_ecs::entity::Entity,
) -> Option<alloc::sync::Arc<[Probe]>> {
    world
        .get::<prepare::PathtracerHistory>(view)?
        .probe_source()
}

#[cfg(test)]
#[path = "../../tests/support/reference_view_history.rs"]
mod history_tests;

use bevy_app::{App, Plugin};
use bevy_asset::embedded_asset;
use bevy_camera::Hdr;
use bevy_core_pipeline::{
    schedule::{Core3d, Core3dSystems},
    tonemapping::tonemapping,
};
use bevy_ecs::{component::Component, reflect::ReflectComponent, schedule::IntoScheduleConfigs};
use bevy_reflect::{Reflect, std_traits::ReflectDefault};
use bevy_render::{
    Render, RenderApp, RenderStartup, RenderSystems, extract_component::ExtractComponentPlugin,
    view::ResolveCompositingSpaces,
};
use node::{init_pathtracer_pipelines, pathtracer};
use prepare::prepare_pathtracer_history;

/// Accumulates samples over many frames to produce a reference image.
///
/// Add this plugin and put [`Pathtracer`] on a camera when you want to check
/// how closely the realtime renderer reproduces the light in that scene.
pub struct PathtracingPlugin;

impl Plugin for PathtracingPlugin {
    fn build(&self, app: &mut App) {
        if !app.is_plugin_added::<crate::camera_status::CameraStatusPlugin>() {
            app.add_plugins(crate::camera_status::CameraStatusPlugin);
        }
        app.init_resource::<crate::SolarikDeviceStatus>();
        embedded_asset!(app, "pathtracer.wesl");
        app.add_plugins((
            ExtractComponentPlugin::<Pathtracer>::default(),
            ExtractComponentPlugin::<PathtracerSamplesPerFrame>::default(),
        ));
        #[cfg(feature = "graphics_debug")]
        app.add_plugins(ExtractComponentPlugin::<PathtracerProbes>::default());
    }

    fn finish(&self, app: &mut App) {
        if !crate::device::resolve(app).reference.is_available() {
            return;
        }

        app.sub_app_mut(RenderApp)
            .add_systems(RenderStartup, init_pathtracer_pipelines)
            .add_systems(
                Render,
                prepare_pathtracer_history
                    .in_set(RenderSystems::CreateViews)
                    .before(ResolveCompositingSpaces),
            )
            .add_systems(
                Core3d,
                pathtracer
                    .after(Core3dSystems::MainPass)
                    .after(bevy_pbr::VolumetricFogPass)
                    .before(crate::atmosphere::AtmosphereComposite)
                    .before(tonemapping),
            );
    }
}

#[derive(Component, Reflect, Default, Clone)]
#[reflect(Component, Default, Clone)]
#[require(Hdr, crate::SolarikCameraStatus)]
pub struct Pathtracer {
    /// Start a new estimate on the next dispatch. Set this after changing the scene.
    pub reset: bool,
}

/// Number of independent paths per pixel in one completed reference frame.
/// An unconfigured camera traces one. Changing the batch preserves the current film.
#[derive(Component, Clone, Copy, bevy_render::extract_component::ExtractComponent)]
#[extract_app(RenderApp)]
pub struct PathtracerSamplesPerFrame(pub core::num::NonZeroU32);
