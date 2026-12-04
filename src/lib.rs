#![expect(missing_docs, reason = "Not all docs are written yet, see #3492.")]

//! Solarik is a realtime renderer for Bevy games. A game camera combines Bevy’s
//! rasterized surfaces with ray-traced light, then applies the camera’s exposure
//! and tone mapping. Move a lamp during play to see its shadow cross the floor.
//!
//! Add [`SolarikPlugins`] for realtime rendering. For a reference image, add
//! [`pathtracer::PathtracingPlugin`] and let the same camera accumulate samples.
//!
//! **1. Run the desk scene.** The green lamp lights the paper beneath its shade.
//!
//! ![Green drafting lamp lighting paper on a wooden desk](https://raw.githubusercontent.com/AlrikOlson/bevy_solarik/0eb64911be6f72aabde61d6b8a097d4cb4dfcd91/docs/images/first-desk-display.png)
//!
//! **2. Try a light you can move.** The small game in the README gives the block a
//! shadow you can move across the floor with Space. Here the lamp starts on the left.
//!
//! ![A block lit by one point light casts a shadow to the right](https://raw.githubusercontent.com/AlrikOlson/bevy_solarik/0eb64911be6f72aabde61d6b8a097d4cb4dfcd91/docs/images/guide-lamp-left.png)

extern crate alloc;

pub(crate) fn load_cloud_field(app: &mut bevy_app::App) {
    bevy_shader::load_shader_library!(app, "cloud_field.wesl");
}

pub mod atmosphere;
mod camera_status;
pub use camera_status::{
    SolarikCameraFrame, SolarikCameraStatus, SolarikCameraTarget, SolarikViewState,
};
pub mod coarse_appearance;
pub mod coarse_cache;
pub mod coarse_region;
pub mod coarse_scene;
pub mod coarse_spatial;
pub mod coarse_spatial_material;
pub mod coarse_spatial_scene;
pub mod coarse_transport;
pub mod depth_probe;
mod device;
pub use device::{SolarikAvailability, SolarikDeviceStatus};
pub mod filtered_canopy;
pub mod gaussian;
pub mod lommel;
pub mod material;
pub mod optics;
pub mod pathtracer;
pub mod point_sky;
pub mod publication;
pub mod radiance_sky;
pub mod realtime;
pub mod rings;
pub mod scene;
pub mod stellar_disks;
pub mod surface_detail;
pub mod thin_volume;

/// Plugins and components for adding a Solarik camera and ray-traced meshes to a Bevy app.
pub mod prelude {
    pub use super::{
        SolarikAvailability, SolarikCameraFrame, SolarikCameraStatus, SolarikCameraTarget,
        SolarikDeviceStatus, SolarikPlugins, SolarikSamplingSeed, SolarikViewState,
    };
    pub use crate::realtime::{SolarikDenoising, SolarikLighting, SolarikReflectionAntialiasing};
    pub use crate::scene::{
        RaytracingAssembly3d, RaytracingAssemblyPart, RaytracingMesh3d, SolarikAlphaTesting,
        SolarikRaySettings, SolarikSkyLight, prepare_raytracing_mesh,
    };
}

use crate::realtime::SolarikLightingPlugin;
use crate::scene::RaytracingScenePlugin;
use bevy_app::{PluginGroup, PluginGroupBuilder};
use bevy_render::settings::WgpuFeatures;

/// Adds ray-traced scene preparation and realtime lighting to a Bevy app.
///
/// Attach [`realtime::SolarikLighting`] to the camera. Give participating meshes
/// a [`scene::RaytracingMesh3d`] and a Bevy `MeshMaterial3d<StandardMaterial>`.
/// [`RaytracingScenePlugin`] prepares the geometry and light bindings that
/// [`SolarikLightingPlugin`] reads each frame. Add [`pathtracer::PathtracingPlugin`]
/// separately when you want to compare a frame with a converged reference.
pub struct SolarikPlugins;

/// Selects a reproducible sampling sequence for one camera. Changing the seed
/// starts fresh histories. Omit this component to keep the normal frame sequence.
#[derive(
    bevy_ecs::component::Component, Clone, Copy, bevy_render::extract_component::ExtractComponent,
)]
#[extract_app(bevy_render::RenderApp)]
pub struct SolarikSamplingSeed(pub u32);

/// Slots 0–1 time reference or opaque lighting. Optional slots 2–3 time the realtime primary compositor.
/// Insert on the render entity when the device supports pass-boundary timestamps.
#[cfg(feature = "graphics_debug")]
#[derive(bevy_ecs::component::Component)]
pub struct SolarikPassTimestamps(pub wgpu::QuerySet);

#[cfg(feature = "graphics_debug")]
impl SolarikPassTimestamps {
    fn writes(&self) -> wgpu::ComputePassTimestampWrites<'_> {
        self.pass_writes(0)
    }

    fn primary_writes(&self) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        (self.0.count() >= 4).then(|| self.pass_writes(2))
    }

    fn pass_writes(&self, first: u32) -> wgpu::ComputePassTimestampWrites<'_> {
        wgpu::ComputePassTimestampWrites {
            query_set: &self.0,
            beginning_of_pass_write_index: Some(first),
            end_of_pass_write_index: Some(first + 1),
        }
    }
}

impl SolarikSamplingSeed {
    pub(crate) fn offset(self) -> u32 {
        self.0.wrapping_mul(0x9e37_79b9)
    }
}

impl PluginGroup for SolarikPlugins {
    fn build(self) -> PluginGroupBuilder {
        PluginGroupBuilder::start::<Self>()
            .add(RaytracingScenePlugin)
            .add(SolarikLightingPlugin)
    }
}

impl SolarikPlugins {
    /// GPU feature flags used by the realtime path. Bevy’s default device
    /// settings enable the features the adapter provides. Read [`SolarikDeviceStatus`]
    /// at startup to see which paths the game can use on that device.
    pub fn required_wgpu_features() -> WgpuFeatures {
        device::scene_features() | WgpuFeatures::IMMEDIATES
    }
}
