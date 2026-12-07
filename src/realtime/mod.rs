mod camera_visibility;
mod caustics;
mod denoise;
mod optical_reconstruction;
pub use denoise::{SolarikDenoising, SolarikLightingRate};
mod alternating_history;
mod direct_light;
mod extract;
#[cfg(feature = "graphics_debug")]
pub mod graphics_debug;
mod light_change;
mod node;
mod pass_bindings;
mod prepare;
mod sky_history;
mod subsurface_history;
mod world_cache;
pub(crate) use world_cache::{WORLD_CACHE_BYTES, WORLD_CACHE_SIZE};
pub(crate) const CACHE_WORKGROUP_SIZE: u32 = prepare::LIGHT_TILE_SAMPLES_PER_BLOCK as u32;
#[cfg(feature = "graphics_debug")]
pub mod query_capture;
mod view_pipelines;

use bevy_app::{App, Plugin, PostUpdate};
use bevy_asset::embedded_asset;
use bevy_camera::{Camera, Hdr};
use bevy_core_pipeline::{
    core_3d::{main_opaque_pass_3d, main_transparent_pass_3d},
    prepass::{DeferredPrepass, DepthPrepass, MotionVectorPrepass},
    schedule::{Core3d, Core3dSystems},
};
use bevy_ecs::{prelude::*, reflect::ReflectComponent};
use bevy_pbr::DefaultOpaqueRendererMethod;
use bevy_reflect::{Reflect, std_traits::ReflectDefault};
use bevy_render::{ExtractSchedule, Render, RenderApp, RenderStartup, RenderSystems};
use bevy_shader::load_shader_library;
use extract::extract_solari_lighting;
use node::{
    PrimaryGlassViews, init_solari_lighting_pipelines, prepare_primary_glass,
    restore_primary_glass, solarik_lighting,
};
use prepare::prepare_solari_lighting_resources;

/// Raytraced direct and indirect lighting.
///
/// Solarik tests visibility with rays. A game that also uses raster lighting can enable
/// `shadow_maps_enabled` on its lights so those cameras see cast shadows. For a scene lit
/// entirely by Solarik, leave shadow maps off to save the cost of drawing them.
pub struct SolarikLightingPlugin;

#[derive(bevy_ecs::resource::Resource)]
struct OpaqueChoiceAtInstall(Option<bevy_ecs::change_detection::Tick>);

impl OpaqueChoiceAtInstall {
    fn remember(app: &mut App) {
        let changed = app
            .world()
            .get_resource_change_ticks::<DefaultOpaqueRendererMethod>()
            .map(|t| t.changed);
        // A later insert_resource in the same setup function must get its own tick.
        app.world_mut().increment_change_tick();
        app.insert_resource(Self(changed));
    }

    fn finish(app: &mut App, supported: bool) {
        let previous = app.world_mut().remove_resource::<Self>();
        let current = app
            .world()
            .get_resource_change_ticks::<DefaultOpaqueRendererMethod>()
            .map(|t| t.changed);
        if supported && previous.is_some_and(|choice| choice.0 == current) {
            app.insert_resource(DefaultOpaqueRendererMethod::deferred());
        }
    }
}

fn configure_game_cameras(
    mut commands: Commands,
    cameras: Query<
        Entity,
        (
            With<Camera>,
            With<SolarikLighting>,
            Or<(Added<Camera>, Added<SolarikLighting>)>,
        ),
    >,
) {
    for camera in &cameras {
        // Bevy requires single-sample visibility for its deferred prepass.
        commands
            .entity(camera)
            .insert_if_new((Hdr, DeferredPrepass, DepthPrepass, MotionVectorPrepass))
            .insert(bevy_render::view::Msaa::Off);
    }
}

impl Plugin for SolarikLightingPlugin {
    fn build(&self, app: &mut App) {
        load_shader_library!(app, "camera_visibility.wesl");
        load_shader_library!(app, "caustics.wesl");
        load_shader_library!(app, "caustic_screen.wesl");
        embedded_asset!(app, "caustic_trace.wesl");
        embedded_asset!(app, "caustic_resolve.wesl");
        embedded_asset!(app, "subsurface_light.wesl");
        embedded_asset!(app, "direct_light.wesl");
        load_shader_library!(app, "gbuffer_utils.wesl");
        load_shader_library!(app, "primary_light_trace.wesl");
        load_shader_library!(app, "realtime_bindings.wesl");
        load_shader_library!(app, "presample_light_tiles.wesl");
        embedded_asset!(app, "restir_di.wesl");
        embedded_asset!(app, "restir_gi.wesl");
        load_shader_library!(app, "sky_sampling.wesl");
        load_shader_library!(app, "mirror_motion.wesl");
        embedded_asset!(app, "mirror_visibility.wesl");
        load_shader_library!(app, "specular_gi.wesl");
        load_shader_library!(app, "optical_denoise.wesl");
        load_shader_library!(app, "opaque_sampling.wesl");
        load_shader_library!(app, "surface_light.wesl");
        load_shader_library!(app, "optical_lighting.wesl");
        load_shader_library!(app, "direct_receiver.wesl");
        load_shader_library!(app, "analytic_direct.wesl");
        load_shader_library!(app, "history_confidence.wesl");
        load_shader_library!(app, "light_change.wesl");
        embedded_asset!(app, "light_confidence.wesl");
        load_shader_library!(app, "primary_glass.wesl");
        embedded_asset!(app, "optical_reconstruction.wesl");
        embedded_asset!(app, "opaque_filter.wesl");
        embedded_asset!(app, "compose.wesl");
        embedded_asset!(app, "primary_foliage.wesl");
        load_shader_library!(app, "foliage_math.wesl");
        load_shader_library!(app, "surface_path.wesl");
        load_shader_library!(app, "world_cache_query.wesl");
        embedded_asset!(app, "world_cache_compact.wesl");
        load_shader_library!(app, "world_cache_priority.wesl");
        embedded_asset!(app, "world_cache_update.wesl");

        load_shader_library!(app, "resolve_dlss_rr_textures.wesl");

        app.add_plugins(bevy_render::extract_component::ExtractComponentPlugin::<
            SolarikReflectionAntialiasing,
        >::default());
        if !app.is_plugin_added::<crate::camera_status::CameraStatusPlugin>() {
            app.add_plugins(crate::camera_status::CameraStatusPlugin);
        }
        app.init_resource::<crate::SolarikDeviceStatus>();
        app.add_plugins(bevy_render::extract_component::ExtractComponentPlugin::<
            SolarikDenoising,
        >::default());
        app.add_plugins(bevy_render::extract_component::ExtractComponentPlugin::<
            SolarikLightingRate,
        >::default());
        OpaqueChoiceAtInstall::remember(app);
    }

    fn finish(&self, app: &mut App) {
        let supported = crate::device::resolve(app).realtime.is_available();
        OpaqueChoiceAtInstall::finish(app, supported);
        if !supported {
            return;
        }
        // Before any camera can ask Bevy for the feature, which Bevy creates with `expect`.
        #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
        crate::ray_reconstruction::try_ray_reconstruction(app);
        app.add_systems(
            PostUpdate,
            configure_game_cameras.before(bevy_core_pipeline::core_3d::check_msaa),
        );

        app.sub_app_mut(RenderApp)
            .init_resource::<PrimaryGlassViews>()
            .add_systems(
                Render,
                restore_primary_glass
                    .after(RenderSystems::PrepareViews)
                    .before(RenderSystems::Queue),
            )
            .add_systems(
                Render,
                prepare_primary_glass
                    .after(RenderSystems::PrepareResources)
                    .before(RenderSystems::PrepareResourcesBatchPhases),
            )
            .add_systems(RenderStartup, init_solari_lighting_pipelines)
            .add_systems(
                bevy_render::renderer::RenderGraph,
                caustics::update.in_set(bevy_render::renderer::RenderGraphSystems::Begin),
            )
            .add_systems(ExtractSchedule, extract_solari_lighting)
            .add_systems(
                Render,
                (
                    extract::reset_reconstruction,
                    prepare::prepare_camera_target
                        .before(bevy_render::view::ResolveCompositingSpaces),
                )
                    .in_set(RenderSystems::CreateViews),
            )
            .add_systems(
                Render,
                (prepare_solari_lighting_resources, denoise::prepare)
                    .in_set(RenderSystems::PrepareResources),
            )
            .add_systems(Core3d, submit_preceding_view.before(Core3dSystems::Prepass))
            .add_systems(
                Core3d,
                (solarik_lighting::<false>, solarik_lighting::<true>)
                    // Bevy 0.19 queues deferred alpha masks in the forward main
                    // pass too. Resolve after it so raster lighting cannot
                    // overwrite masked pixels. Depth-zero pixels retain sky.
                    .chain()
                    .after(main_opaque_pass_3d)
                    .after(crate::atmosphere::AtmosphereBackground)
                    .before(main_transparent_pass_3d)
                    .in_set(Core3dSystems::MainPass),
            );
    }
}

// The preceding view has already finished recording. Its GPU work can overlap
// recording the next view, including the first frame of a new camera.
fn submit_preceding_view(
    view: bevy_render::renderer::ViewQuery<Has<SolarikLighting>>,
    sorted: Res<bevy_render::camera::SortedCameras>,
    mut commands: bevy_render::renderer::FlushCommands,
) {
    if sorted.0.len() > 1 && sorted.0[0].entity != view.entity() && view.into_inner() {
        commands.flush();
    }
}

/// Samples four positions per pixel for sharp opaque reflections within each frame.
/// Insert alongside [`SolarikLighting`] on a camera. Each sample traces current
/// geometry. Cameras with [`bevy_render::camera::TemporalJitter`] delegate
/// subpixel coverage to their existing projection and reconstruction instead.
#[derive(
    Component, Clone, Copy, Default, Reflect, bevy_render::extract_component::ExtractComponent,
)]
#[reflect(Component, Default, Clone)]
#[extract_app(RenderApp)]
pub struct SolarikReflectionAntialiasing;

/// Enables ray-traced lighting on a 3D camera.
///
/// On an admitted device Solarik prepares a single-sample HDR target, depth,
/// motion vectors and the deferred prepass. Read [`crate::SolarikCameraStatus`]
/// on this entity to see what its latest render graph submitted.
///
/// **1. Place a point light to the left of a block.** Its shadow falls to the right.
///
/// ![A block casting a shadow to the right](https://raw.githubusercontent.com/AlrikOlson/bevy_solarik/0eb64911be6f72aabde61d6b8a097d4cb4dfcd91/docs/images/guide-lamp-left.png)
///
/// **2. Move the light to the right.** The next capture shows the shadow on the left
/// from the same camera. The README game binds this move to Space.
///
/// ![The same block with its shadow on the left](https://raw.githubusercontent.com/AlrikOlson/bevy_solarik/0eb64911be6f72aabde61d6b8a097d4cb4dfcd91/docs/images/guide-lamp-right.png)
///
/// ```
/// use bevy_camera::Camera3d;
/// use bevy_solarik::prelude::SolarikLighting;
///
/// # let mut world = bevy_ecs::world::World::new();
/// world.spawn((Camera3d::default(), SolarikLighting::default()));
/// ```
#[derive(Component, Reflect, Clone)]
#[reflect(Component, Default, Clone)]
#[require(crate::SolarikCameraStatus)]
pub struct SolarikLighting {
    /// Set to true to delete the saved temporal history (past frames).
    ///
    /// Useful for preventing ghosting when the history is no longer
    /// representative of the current frame, such as in sudden camera cuts.
    /// Discards both screen-space reservoirs and world-cache history, so it is
    /// also suitable after coordinate-origin or material discontinuities.
    /// Active Bevy TAA or DLSS reconstruction also resets on that frame.
    /// GPU allocations and the camera entity are retained.
    ///
    /// After setting this to true, it will automatically be toggled
    /// back to false at the end of the frame.
    pub reset: bool,
}

impl Default for SolarikLighting {
    fn default() -> Self {
        Self {
            reset: true, // No temporal history on the first frame
        }
    }
}
