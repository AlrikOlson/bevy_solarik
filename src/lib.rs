#![expect(missing_docs, reason = "Not all docs are written yet, see #3492.")]

//! Ray-traced lighting for Bevy: a fork of `bevy_solari` 0.19.1 with a sky term,
//! alpha-tested and light-transparent geometry, and a reference pathtracer that
//! accumulates.
//!
//! See [`SolarikPlugins`] for more info.

extern crate alloc;

pub(crate) fn load_cloud_field(app: &mut bevy_app::App) {
    bevy_shader::load_shader_library!(app, "cloud_field.wesl");
}

pub mod atmosphere;
pub mod coarse_appearance;
pub mod coarse_cache;
pub mod coarse_region;
pub mod coarse_scene;
pub mod coarse_spatial;
pub mod coarse_spatial_material;
pub mod coarse_spatial_scene;
pub mod coarse_transport;
pub mod depth_probe;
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

/// The solarik prelude.
///
/// This includes the most common types in this crate, re-exported for your convenience.
pub mod prelude {
    pub use super::{SolarikPlugins, SolarikSamplingSeed};
    pub use crate::realtime::{SolarikLighting, SolarikReflectionAntialiasing};
    pub use crate::scene::{
        RaytracingAssembly3d, RaytracingAssemblyPart, RaytracingMesh3d, SolarikAlphaTesting,
        SolarikRaySettings, SolarikSkyLight,
    };
}

use crate::realtime::SolarikLightingPlugin;
use crate::scene::RaytracingScenePlugin;
use bevy_app::{PluginGroup, PluginGroupBuilder};
use bevy_render::settings::WgpuFeatures;

/// An experimental set of plugins for raytraced lighting.
///
/// This plugin group provides:
/// * [`SolarikLightingPlugin`] - Raytraced direct and indirect lighting.
/// * [`RaytracingScenePlugin`] - BLAS building, resource and lighting binding.
///
/// There's also:
/// * [`pathtracer::PathtracingPlugin`] - A non-realtime pathtracer for validation purposes (not added by default).
///
/// To get started, add this plugin to your app, and then add `RaytracingMesh3d` and `MeshMaterial3d::<StandardMaterial>` to your entities.
pub struct SolarikPlugins;

/// Selects a reproducible sampling sequence for one camera. Changing the seed
/// starts fresh histories. Omit this component to keep the normal frame sequence.
#[derive(
    bevy_ecs::component::Component, Clone, Copy, bevy_render::extract_component::ExtractComponent,
)]
#[extract_app(bevy_render::RenderApp)]
pub struct SolarikSamplingSeed(pub u32);

/// Two timestamp slots for a diagnostic capture of this render-world view's lighting pass.
/// Insert on the render entity when the device supports pass-boundary timestamps.
#[cfg(feature = "graphics_debug")]
#[derive(bevy_ecs::component::Component)]
pub struct SolarikPassTimestamps(pub wgpu::QuerySet);

#[cfg(feature = "graphics_debug")]
impl SolarikPassTimestamps {
    fn writes(&self) -> wgpu::ComputePassTimestampWrites<'_> {
        wgpu::ComputePassTimestampWrites {
            query_set: &self.0,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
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
    /// [`WgpuFeatures`] required for these plugins to function.
    pub fn required_wgpu_features() -> WgpuFeatures {
        WgpuFeatures::EXPERIMENTAL_RAY_QUERY
            | WgpuFeatures::BUFFER_BINDING_ARRAY
            | WgpuFeatures::TEXTURE_BINDING_ARRAY
            | WgpuFeatures::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING
            | WgpuFeatures::PARTIALLY_BOUND_BINDING_ARRAY
    }
}
