use super::SolarikLighting;
use super::world_cache::{ViewWorldCache, initialization_encoder};
use crate::camera_status::ViewStorageLimit;
use alloc::sync::{Arc, Weak};
#[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
use bevy_anti_alias::dlss::{
    Dlss, DlssRayReconstructionFeature, ViewDlssRayReconstructionTextures,
};
use bevy_camera::{CameraMainTextureUsages, MainPassResolutionOverride};
#[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
use bevy_ecs::query::Has;
use bevy_ecs::{
    change_detection::DetectChanges,
    component::Component,
    entity::Entity,
    query::With,
    system::{Commands, Local, Query, Res},
};
use bevy_image::ToExtents;
use bevy_math::UVec2;
use bevy_platform::collections::HashMap;
#[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
use bevy_render::texture::CachedTexture;
use bevy_render::{
    camera::ExtractedCamera,
    render_resource::{
        Buffer, BufferDescriptor, BufferUsages, TextureDescriptor, TextureDimension, TextureFormat,
        TextureUsages, TextureView, TextureViewDescriptor,
    },
    renderer::{RenderAdapter, RenderDevice, RenderQueue},
};

/// The lighting pass writes the single-sample HDR target. Keep the game’s other texture uses.
pub(super) fn prepare_camera_target(
    mut cameras: Query<&mut CameraMainTextureUsages, With<SolarikLighting>>,
) {
    for mut usage in &mut cameras {
        usage.0.insert(TextureUsages::STORAGE_BINDING);
    }
}

/// Size of the `LightSample` shader struct in bytes.
const LIGHT_SAMPLE_STRUCT_SIZE: u64 = 8;

/// Size of the two aligned vectors in the shader's `PackedReservoir`.
const GI_RESERVOIR_STRUCT_SIZE: u64 = 32;
fn gi_reservoir_size() -> u64 {
    if std::env::var("SOLARIK_REGIONAL_HISTORY").is_ok_and(|v| v == "1") {
        // The optional full-precision support radius occupies a third aligned lane.
        48
    } else {
        GI_RESERVOIR_STRUCT_SIZE
    }
}

pub const LIGHT_TILE_SAMPLES_PER_BLOCK: u64 = 1024;

/// One bank supplies 1,024 independent emitters. The bank count scales with the
/// receiving area while each receiver retains its full number of candidates.
pub(super) fn light_tile_count(size: UVec2) -> u32 {
    let pixels = u64::from(size.x) * u64::from(size.y);
    pixels.div_ceil(32_768).clamp(16, 128) as u32
}

/// Bevy records the base and primary lighting passes of each camera in order.
/// These intermediate results can be reused by the next matching viewport.
pub(super) struct ViewLightingScratch {
    // Direct spatial reuse finishes before indirect temporal reuse overwrites
    // its inputs. Both passes address this allocation at native pixel coordinates.
    pub records: Buffer,
    pub camera_hits: super::camera_visibility::CameraHits,
    /// Diffuse and specular light of each pixel's opaque surface, divided by
    /// the surface's colour factors (`surface_light.wesl`). The lighting
    /// passes write it; the opaque denoiser and the compose pass of the same
    /// view read it: 16 bytes per pixel, 33.2 MB at 1920 × 1080.
    pub surface_light: TextureView,
}

/// Internal rendering resources used for Solarik lighting.
#[derive(Component)]
pub struct SolarikLightingResources {
    pub light_tile_samples: Buffer,
    pub light_tile_resolved_samples: TextureView,
    pub di_reservoirs_a: TextureView,
    pub(super) scratch: Arc<ViewLightingScratch>,
    pub(super) previous_surface: TextureView,
    /// Lighting change measurement and history confidence: 4 bytes per pixel
    /// and 28 bytes per 3 × 3 pixel block, 14.8 MB at 1920 × 1080.
    pub(super) light_change: super::light_change::ViewLightChange,
    /// Walk estimates and histories of the subsurface passes. Created the
    /// first time this view renders a scene with a subsurface material.
    pub(super) subsurface: std::sync::OnceLock<super::subsurface_history::SubsurfaceTargets>,
    /// Samples and histories of analytic direct light. Created the first time
    /// this view runs the opaque denoiser.
    pub(super) direct_light: std::sync::OnceLock<super::direct_light::DirectLightTargets>,
    /// Screen pyramid of focused sunlight, see [`super::caustics::pyramid_bytes`].
    /// Created the first time this view renders a scene with sun caustics.
    pub(super) caustic_pyramid: std::sync::OnceLock<Buffer>,
    #[cfg(feature = "graphics_debug")]
    pub(super) optical_shading: super::camera_visibility::OpticalShading,
    pub gi_reservoirs_a: Buffer,
    pub(super) world_cache: ViewWorldCache,
    pub(super) sky_history: super::sky_history::ViewSkyHistory,
    pub world_cache_b: Buffer,
    pub world_cache_active_cells_count: Buffer,
    pub world_cache_active_cells_dispatch: Buffer,
    pub(super) world_cache_priority_dispatch: Buffer,
    pub view_size: UVec2,
    pub(crate) seed: Option<u32>,
    pub(crate) completed_frames: core::sync::atomic::AtomicU32,
    #[cfg(feature = "graphics_debug")]
    pub(super) reflection_samples: core::sync::atomic::AtomicU32,
    pub(crate) history: crate::scene::history::ViewHistory,
}

pub(super) fn prepare_solari_lighting_resources(
    #[cfg(any(not(feature = "dlss"), feature = "force_disable_dlss"))] mut query: Query<
        (
            Entity,
            &ExtractedCamera,
            &SolarikLighting,
            Option<&mut SolarikLightingResources>,
            Option<&MainPassResolutionOverride>,
            Option<&crate::SolarikSamplingSeed>,
        ),
        With<SolarikLighting>,
    >,
    #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))] mut query: Query<
        (
            Entity,
            &ExtractedCamera,
            &SolarikLighting,
            Option<&mut SolarikLightingResources>,
            Option<&MainPassResolutionOverride>,
            Option<&crate::SolarikSamplingSeed>,
            Has<Dlss<DlssRayReconstructionFeature>>,
            Has<ViewDlssRayReconstructionTextures>,
        ),
        With<SolarikLighting>,
    >,
    render_device: Res<RenderDevice>,
    adapter: Res<RenderAdapter>,
    render_queue: Res<RenderQueue>,
    mut scratch: Local<HashMap<(UVec2, u64), Weak<ViewLightingScratch>>>,
    mut commands: Commands,
) {
    if render_device.is_changed() {
        scratch.clear();
    }
    let mut initialization = None;
    for query_item in &mut query {
        #[cfg(any(not(feature = "dlss"), feature = "force_disable_dlss"))]
        let (entity, camera, lighting, solarik_lighting_resources, resolution_override, seed) =
            query_item;
        #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
        let (
            entity,
            camera,
            lighting,
            solarik_lighting_resources,
            resolution_override,
            seed,
            has_dlss_rr,
            has_rr_textures,
        ) = query_item;

        let Some(mut view_size) = camera.physical_viewport_size else {
            continue;
        };
        if let Some(MainPassResolutionOverride(resolution_override)) = resolution_override {
            view_size = *resolution_override;
        }

        let seed = seed.map(|s| s.offset());
        #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
        let provider_changed = has_dlss_rr != has_rr_textures;
        #[cfg(any(not(feature = "dlss"), feature = "force_disable_dlss"))]
        let provider_changed = false;
        if let Some(mut resources) = solarik_lighting_resources
            && resources.view_size == view_size
            && !render_device.is_changed()
            && !provider_changed
        {
            resources
                .world_cache
                .resize(&render_device, &mut initialization, lighting.reset);
            if resources.seed != seed {
                resources.seed = seed;
                *resources.completed_frames.get_mut() = 0;
                resources.history.invalidate();
            }
            continue;
        }

        let stride = gi_reservoir_size();
        let pixels = u64::from(view_size.x) * u64::from(view_size.y);
        let reservoir_bytes = pixels.saturating_mul(stride);
        if let Some(limit) =
            crate::device::view_storage_limit(reservoir_bytes, &render_device.limits(), || {
                adapter.limits()
            })
        {
            commands
                .entity(entity)
                .remove::<SolarikLightingResources>()
                .insert(ViewStorageLimit(limit));
            continue;
        }
        commands.entity(entity).remove::<ViewStorageLimit>();

        let light_tiles = u64::from(light_tile_count(view_size));
        let light_tile_samples = render_device.create_buffer(&BufferDescriptor {
            label: Some("solarik_lighting_light_tile_samples"),
            size: light_tiles * LIGHT_TILE_SAMPLES_PER_BLOCK * LIGHT_SAMPLE_STRUCT_SIZE,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        // Each proposal occupies three RGBA32Uint texels in presample_light_tiles.wesl.
        let light_tile_resolved_samples = render_device
            .create_texture(&TextureDescriptor {
                label: Some("solarik_resolved_light_tiles"),
                size: UVec2::new(
                    LIGHT_TILE_SAMPLES_PER_BLOCK as u32,
                    (3 * light_tiles) as u32,
                )
                .to_extents(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba32Uint,
                usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());

        let uint_storage = |name, usage| {
            render_device
                .create_texture(&TextureDescriptor {
                    label: Some(name),
                    size: view_size.to_extents(),
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: TextureFormat::Rgba32Uint,
                    usage: TextureUsages::STORAGE_BINDING | usage,
                    view_formats: &[],
                })
                .create_view(&TextureViewDescriptor::default())
        };
        let di_reservoirs_a =
            uint_storage("solarik_lighting_di_reservoirs_a", TextureUsages::empty());
        let previous_surface = uint_storage("solarik_previous_surface", TextureUsages::empty());

        let gi_reservoirs = |name| {
            render_device.create_buffer(&BufferDescriptor {
                label: Some(name),
                size: reservoir_bytes,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let gi_reservoirs_a = gi_reservoirs("solarik_lighting_gi_reservoirs_a");
        let key = (view_size, stride);
        let view_scratch = scratch
            .get(&key)
            .and_then(Weak::upgrade)
            .unwrap_or_else(|| {
                scratch.retain(|_, storage| storage.strong_count() > 0);
                let storage = Arc::new(ViewLightingScratch {
                    records: gi_reservoirs("solarik_lighting_spatial_input"),
                    camera_hits: Default::default(),
                    // The opaque denoiser binds it as a sampled texture.
                    surface_light: uint_storage(
                        "solarik_surface_light",
                        TextureUsages::TEXTURE_BINDING,
                    ),
                });
                scratch.insert(key, Arc::downgrade(&storage));
                storage
            });

        let world_cache = ViewWorldCache::new(&render_device);
        let encoder = initialization_encoder(&render_device, &mut initialization);
        encoder.clear_buffer(&gi_reservoirs_a, 0, None);
        encoder.clear_buffer(&world_cache.buffer, 0, None);
        let world_cache_b = render_device.create_buffer(&BufferDescriptor {
            label: Some("solarik_lighting_world_cache_b"),
            size: 1024 * size_of::<u32>() as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let world_cache_active_cells_count = render_device.create_buffer(&BufferDescriptor {
            label: Some("solarik_lighting_world_cache_active_cells_count"),
            size: size_of::<u32>() as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let indirect = |label| {
            render_device.create_buffer(&BufferDescriptor {
                label: Some(label),
                // Metal storage vec3 occupies four words; indirect dispatch reads the first three.
                size: size_of::<[u32; 4]>() as u64,
                usage: BufferUsages::INDIRECT
                    | BufferUsages::STORAGE
                    | if cfg!(feature = "graphics_debug") {
                        BufferUsages::COPY_SRC
                    } else {
                        BufferUsages::empty()
                    },
                mapped_at_creation: false,
            })
        };

        commands.entity(entity).insert(SolarikLightingResources {
            light_tile_samples,
            light_tile_resolved_samples,
            di_reservoirs_a,
            scratch: view_scratch,
            previous_surface,
            light_change: super::light_change::ViewLightChange::new(&render_device, view_size),
            subsurface: Default::default(),
            direct_light: Default::default(),
            caustic_pyramid: Default::default(),
            #[cfg(feature = "graphics_debug")]
            optical_shading: Default::default(),
            gi_reservoirs_a,
            world_cache,
            sky_history: Default::default(),
            world_cache_b,
            world_cache_active_cells_count,
            world_cache_active_cells_dispatch: indirect("solarik_world_cache_selected_dispatch"),
            world_cache_priority_dispatch: indirect("solarik_world_cache_active_dispatch"),
            view_size,
            seed,
            completed_frames: Default::default(),
            #[cfg(feature = "graphics_debug")]
            reflection_samples: Default::default(),
            history: Default::default(),
        });

        #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
        if has_dlss_rr {
            let diffuse_albedo = render_device.create_texture(&TextureDescriptor {
                label: Some("solarik_lighting_diffuse_albedo"),
                size: view_size.to_extents(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            });
            let diffuse_albedo_view = diffuse_albedo.create_view(&TextureViewDescriptor::default());

            let specular_albedo = render_device.create_texture(&TextureDescriptor {
                label: Some("solarik_lighting_specular_albedo"),
                size: view_size.to_extents(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            });
            let specular_albedo_view =
                specular_albedo.create_view(&TextureViewDescriptor::default());

            let normal_roughness = render_device.create_texture(&TextureDescriptor {
                label: Some("solarik_lighting_normal_roughness"),
                size: view_size.to_extents(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba16Float,
                usage: TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            });
            let normal_roughness_view =
                normal_roughness.create_view(&TextureViewDescriptor::default());

            // Bevy 0.20 reads RR depth separately from the raster depth attachment.
            let dlss_rr_depth = render_device.create_texture(&TextureDescriptor {
                label: Some("solarik_lighting_dlss_rr_depth"),
                size: view_size.to_extents(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::R32Float,
                usage: TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            });
            let dlss_rr_depth_view = dlss_rr_depth.create_view(&TextureViewDescriptor::default());

            let specular_motion_vectors = render_device.create_texture(&TextureDescriptor {
                label: Some("solarik_lighting_specular_motion_vectors"),
                size: view_size.to_extents(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rg16Float,
                usage: TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            });
            let specular_motion_vectors_view =
                specular_motion_vectors.create_view(&TextureViewDescriptor::default());

            commands
                .entity(entity)
                .insert(ViewDlssRayReconstructionTextures {
                    diffuse_albedo: CachedTexture {
                        texture: diffuse_albedo,
                        default_view: diffuse_albedo_view,
                    },
                    specular_albedo: CachedTexture {
                        texture: specular_albedo,
                        default_view: specular_albedo_view,
                    },
                    normal_roughness: CachedTexture {
                        texture: normal_roughness,
                        default_view: normal_roughness_view,
                    },
                    depth: CachedTexture {
                        texture: dlss_rr_depth,
                        default_view: dlss_rr_depth_view,
                    },
                    specular_motion_vectors: CachedTexture {
                        texture: specular_motion_vectors,
                        default_view: specular_motion_vectors_view,
                    },
                });
        } else if has_rr_textures {
            commands
                .entity(entity)
                .remove::<ViewDlssRayReconstructionTextures>();
        }
    }
    if let Some(encoder) = initialization {
        render_queue.submit([encoder.finish()]);
    }
}
