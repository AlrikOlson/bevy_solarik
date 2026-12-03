mod extract;
mod node;
mod prepare;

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

#[cfg(test)]
#[path = "../../tests/support/reference_view_history.rs"]
mod history_tests;

use crate::SolarikPlugins;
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
    renderer::RenderDevice, view::ResolveCompositingSpaces,
};
use node::{init_pathtracer_pipelines, pathtracer};
use prepare::prepare_pathtracer_history;
use tracing::warn;

/// Accumulates samples over many frames to produce a reference image.
///
/// Add this plugin and put [`Pathtracer`] on a camera when you want to check
/// how closely the realtime renderer reproduces the light in that scene.
pub struct PathtracingPlugin;

impl Plugin for PathtracingPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "pathtracer.wesl");
        app.add_plugins(ExtractComponentPlugin::<Pathtracer>::default());
    }

    fn finish(&self, app: &mut App) {
        let render_app = app.sub_app_mut(RenderApp);

        let render_device = render_app.world().resource::<RenderDevice>();
        let features = render_device.features();
        if !features.contains(SolarikPlugins::required_wgpu_features()) {
            warn!(
                "PathtracingPlugin not loaded. GPU lacks support for required features: {:?}.",
                SolarikPlugins::required_wgpu_features().difference(features)
            );
            return;
        }

        render_app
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
                    .before(crate::atmosphere::AtmosphereComposite)
                    .before(tonemapping),
            );
    }
}

#[derive(Component, Reflect, Default, Clone)]
#[reflect(Component, Default, Clone)]
#[require(Hdr)]
pub struct Pathtracer {
    /// Start a new estimate on the next dispatch. Set this after changing the scene.
    pub reset: bool,
}
