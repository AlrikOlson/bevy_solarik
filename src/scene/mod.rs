mod assembly;
mod input_roots;
mod instance_rows;
pub use assembly::{RaytracingAssembly3d, RaytracingAssemblyPart};
mod binder;
mod blas;
mod coating;
pub mod collimated;
mod dependencies;
mod descendants;
pub use descendants::{RaytraceDescendants, RaytracingImportError};
mod extract;
mod fog;
pub(crate) mod history;
mod instance_changes;
pub mod placement;

/// Enable full active-index receipts only for an explicit diagnostic capture.
#[derive(bevy_ecs::resource::Resource)]
pub struct CaptureSceneIndices;

#[cfg(feature = "graphics_debug")]
pub mod graphics_debug;
mod light_sampling;
mod material_residency;
mod medium_index;
pub use bevy_render::texture::StreamedImageAssets;
pub use material_residency::{MaterialTextureCapacity, SceneMaterialResidency};
mod mesh;
mod mesh_edits;
pub mod paging;
pub use mesh_edits::{MeshRevision, SolarikMeshRevisions};
mod pose;
pub use mesh::{MeshPreparationError, prepare_raytracing_mesh};
#[cfg(feature = "graphics_debug")]
mod memory_profile;
mod ray_settings;
mod scene_users;
mod sky_table;
mod tlas;
mod types;

use bevy_shader::load_shader_library;
pub(crate) use binder::{
    RayScenePipelineKey, RaySceneVariant, SCENE_ARRAY_ELEMENTS, SCENE_SAMPLER_ELEMENTS,
};
pub use binder::{RaytracingSceneBindings, SolarikAlphaTesting, SolarikSkyLight};
pub use ray_settings::SolarikRaySettings;
pub(crate) use sky_table::SkyTable;
pub use types::{RaytracingMesh3d, RaytracingShadowOnly};

use bevy_app::{App, Plugin};
use bevy_ecs::schedule::IntoScheduleConfigs;
use bevy_render::{
    ExtractSchedule, GpuResourceAppExt, Render, RenderApp, RenderStartup, RenderSystems,
    extract_resource::ExtractResourcePlugin,
    mesh::{
        RenderMesh,
        allocator::{MeshAllocatorSettings, allocate_and_free_meshes},
    },
    render_asset::prepare_assets,
    render_resource::BufferUsages,
};
use binder::prepare_raytracing_scene_bindings;
use blas::{BlasManager, compact_raytracing_blas, prepare_raytracing_blas};
use extract::{StandardMaterialAssets, extract_raytracing_scene, extract_standard_materials};

/// Creates acceleration structures and binding arrays of resources for raytracing.
pub struct RaytracingScenePlugin;

impl Plugin for RaytracingScenePlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<crate::SolarikDeviceStatus>();
        app.add_plugins(bevy_render::extract_component::ExtractComponentPlugin::<
            RaytracingShadowOnly,
        >::default());
        app.add_plugins(bevy_render::extract_component::ExtractComponentPlugin::<
            crate::SolarikSamplingSeed,
        >::default());
        if !app.is_plugin_added::<crate::surface_detail::SurfaceDetailPlugin>() {
            app.add_plugins(crate::surface_detail::SurfaceDetailPlugin);
        }
        if !app.is_plugin_added::<collimated::CollimatedEmissionPlugin>() {
            app.add_plugins(collimated::CollimatedEmissionPlugin);
        }
        app.add_plugins(crate::gaussian::GaussianDielectricPlugin);
        app.add_plugins(crate::lommel::LommelSeeligerPlugin);
        app.add_plugins(crate::subsurface::SubsurfacePlugin);
        app.add_plugins(crate::material::MaterialRegistrationPlugin);
        app.add_plugins(crate::publication::PublicationPlugin);
        app.add_plugins(paging::GeometryPagingPlugin);
        app.add_plugins(crate::rings::RingPlugin);
        app.add_plugins(crate::filtered_canopy::CanopyPlugin);
        crate::coarse_scene::load_shader(app);
        crate::load_cloud_field(app);
        load_shader_library!(app, "coating.wesl");
        load_shader_library!(app, "brdf.wesl");
        load_shader_library!(app, "path_roulette.wesl");
        load_shader_library!(app, "motion_vectors.wesl");
        load_shader_library!(app, "light_medium.wesl");
        load_shader_library!(app, "texture_bindings.wesl");
        load_shader_library!(app, "fog.wesl");
        load_shader_library!(app, "thin_glass.wesl");
        load_shader_library!(app, "dielectric.wesl");
        load_shader_library!(app, "solid_boundary.wesl");
        load_shader_library!(app, "subsurface.wesl");
        load_shader_library!(app, "scene_hit.wesl");
        load_shader_library!(app, "raytracing_scene_bindings.wesl");
        load_shader_library!(app, "sampling.wesl");
        load_shader_library!(app, "sky_table.wesl");
        bevy_asset::embedded_asset!(app, "sky_table_build.wesl");
        bevy_asset::embedded_asset!(app, "sky_table_update.wesl");
        load_shader_library!(app, "sky_light.wesl");

        // The sky is optional; the resource exists so the binder can read it
        // (no image = no sky, upstream behaviour).
        app.add_systems(bevy_app::First, assembly::previous_transforms);
        app.add_systems(
            bevy_app::PostUpdate,
            (
                descendants::find_descendant_meshes,
                descendants::prepare_descendant_meshes,
            )
                .chain(),
        );
        app.init_resource::<bevy_render::scene_readiness::SceneGeometryReadiness>();
        app.init_resource::<SolarikMeshRevisions>();
        app.init_resource::<SolarikSkyLight>();
        app.init_resource::<SolarikAlphaTesting>();
        app.init_resource::<SolarikRaySettings>();
    }

    fn finish(&self, app: &mut App) {
        let availability = crate::device::resolve(app).scene;
        let readiness = app
            .world()
            .resource::<bevy_render::scene_readiness::SceneGeometryReadiness>()
            .clone();
        let mesh_revisions = app.world().resource::<SolarikMeshRevisions>().clone();
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        // Raster meshes and canopy assets also publish readiness to the game.
        render_app.insert_resource(readiness);
        if !availability.is_available() {
            return;
        }
        app.add_systems(
            bevy_app::PostUpdate,
            // Installing or removing the resident mesh changes its vertex layout.
            // Publish before Bevy gathers mesh changes for material specialization.
            pose::update
                .before(bevy_mesh::mark_3d_meshes_as_changed_if_their_assets_changed)
                .after(bevy_camera::visibility::VisibilitySystems::CalculateBounds)
                .before(bevy_camera::visibility::VisibilitySystems::CheckVisibility),
        );
        app.add_plugins((
            ExtractResourcePlugin::<SolarikSkyLight>::default(),
            ExtractResourcePlugin::<SolarikAlphaTesting>::default(),
            ExtractResourcePlugin::<SolarikRaySettings>::default(),
        ));

        let render_app = app.sub_app_mut(RenderApp);

        render_app
            .world_mut()
            .resource_mut::<MeshAllocatorSettings>()
            .extra_buffer_usages |= BufferUsages::BLAS_INPUT | BufferUsages::STORAGE;
        #[cfg(feature = "graphics_debug")]
        render_app.init_resource::<graphics_debug::PoseBuildStats>();
        render_app.init_resource::<SolarikSkyLight>();
        render_app.init_resource::<SolarikAlphaTesting>();
        render_app.init_resource::<SolarikRaySettings>();

        render_app
            .insert_resource(mesh_revisions)
            .init_resource::<bevy_render::texture::ImageMipDemand>()
            .init_resource::<mesh_edits::PendingMeshEdits>()
            .init_resource::<pose::PoseFrames>()
            .init_gpu_resource::<coating::CoatingTable>()
            .init_gpu_resource::<BlasManager>()
            .init_gpu_resource::<StandardMaterialAssets>()
            .insert_resource(RaytracingSceneBindings::new())
            .add_systems(RenderStartup, sky_table::init)
            .add_systems(
                bevy_render::renderer::RenderGraph,
                sky_table::update.in_set(bevy_render::renderer::RenderGraphSystems::Begin),
            )
            .add_systems(
                ExtractSchedule,
                (
                    extract_raytracing_scene,
                    pose::extract_frames,
                    extract_standard_materials,
                    assembly::extract,
                ),
            )
            .add_systems(
                Render,
                (
                    material_residency::request_mips
                        .in_set(RenderSystems::PrepareAssets)
                        .before(bevy_render::texture::PrepareStreamedImages),
                    mesh_edits::validate
                        .in_set(RenderSystems::PrepareAssets)
                        .after(bevy_render::mesh::allocator::admit_mesh_uploads)
                        .before(allocate_and_free_meshes),
                    mesh_edits::publish
                        .in_set(RenderSystems::PrepareResources)
                        .after(prepare_raytracing_scene_bindings),
                    prepare_raytracing_blas
                        .in_set(RenderSystems::PrepareAssets)
                        .before(prepare_assets::<RenderMesh>)
                        .after(allocate_and_free_meshes),
                    blas::update_posed_blas
                        .in_set(RenderSystems::PrepareAssets)
                        .after(prepare_raytracing_blas),
                    compact_raytracing_blas
                        .in_set(RenderSystems::PrepareAssets)
                        .after(prepare_raytracing_blas),
                    prepare_raytracing_scene_bindings
                        .in_set(RenderSystems::PrepareResources)
                        .after(crate::filtered_canopy::PrepareCanopy),
                    blas::publish_readiness
                        .in_set(RenderSystems::PrepareResources)
                        .after(prepare_raytracing_scene_bindings),
                ),
            );
    }
}
