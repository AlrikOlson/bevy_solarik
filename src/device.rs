//! Inspect the adapter and the device the game actually opened. A GPU can
//! support ray queries even when the game's device settings leave them disabled.
#[cfg(test)]
#[path = "device_tests.rs"]
mod tests;

use bevy_app::App;
use bevy_ecs::resource::Resource;
use bevy_render::{
    RenderApp,
    render_resource::{DownlevelFlags, TextureFormat, TextureFormatFeatureFlags},
    renderer::{RenderAdapter, RenderDevice},
    settings::{WgpuFeatures, WgpuLimits},
};
use core::fmt;

/// Availability of one Solarik rendering path on the current device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SolarikAvailability {
    /// Bevy is still finishing renderer setup.
    #[default]
    Initializing,
    /// The app did not create a render device.
    NoRenderDevice,
    /// The game turned this path off before Solarik's plugins finished, for example to
    /// draw with Bevy's raster path alone. See [`SolarikDeviceStatus::declined`].
    Declined,
    /// This device can prepare the path's GPU resources.
    Available,
    /// The physical adapter lacks some flags, or the game left supported flags disabled.
    MissingFeatures {
        /// Features unavailable through the selected adapter and backend.
        unsupported: WgpuFeatures,
        /// Features advertised by the adapter and omitted from the device.
        disabled: WgpuFeatures,
    },
    /// One device limit is smaller than the path's buffers, layouts or workgroups require.
    Limit {
        /// wgpu field a game can look up in its device settings.
        name: &'static str,
        /// Smallest value this implementation uses.
        required: u64,
        /// Limit on the device the game opened.
        enabled: u64,
        /// Maximum exposed by the selected adapter.
        adapter: u64,
    },
    /// The device cannot use this texture format with the required storage access.
    StorageFormat {
        /// Format of the film, HDR colour or reservoir texture.
        format: TextureFormat,
        /// Storage operations used by the shader.
        access: TextureFormatFeatureFlags,
        /// Whether this adapter advertises the operations outside WebGPU's format guarantees.
        adapter_supports: bool,
    },
}

impl SolarikAvailability {
    /// Returns true when this path can start preparing the scene or camera.
    pub fn is_available(self) -> bool {
        self == Self::Available
    }
}

impl fmt::Display for SolarikAvailability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Initializing => write!(f, "waiting for Bevy to finish renderer setup"),
            Self::NoRenderDevice => write!(
                f,
                "No render device. Start the game with Bevy's renderer enabled."
            ),
            Self::Declined => f.write_str("turned off by the game"),
            Self::Available => f.write_str("available"),
            Self::MissingFeatures {
                unsupported,
                disabled,
            } => {
                if !unsupported.is_empty() {
                    write!(
                        f,
                        "The adapter lacks {unsupported}. Choose a compatible adapter or use Bevy raster rendering."
                    )?;
                }
                if !disabled.is_empty() {
                    if !unsupported.is_empty() {
                        f.write_str(" ")?;
                    }
                    write!(
                        f,
                        "The device left {disabled} disabled. Check WgpuSettings for this game."
                    )?;
                }
                Ok(())
            }
            Self::Limit {
                name,
                required,
                enabled,
                adapter,
            } => {
                write!(
                    f,
                    "{name} is {enabled}. This path needs {required} (adapter maximum {adapter}). "
                )?;
                if adapter >= required {
                    f.write_str("Raise the configured device limit.")
                } else {
                    f.write_str("Use a compatible adapter or the raster path.")
                }
            }
            Self::StorageFormat {
                format,
                access,
                adapter_supports,
            } => {
                write!(f, "{format:?} needs {access:?}. ")?;
                if *adapter_supports {
                    f.write_str(
                        "Enable TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES in the device settings.",
                    )
                } else {
                    f.write_str("Select an adapter that supports this storage format or use the raster path.")
                }
            }
        }
    }
}

/// Read this resource from a startup or update system to choose a rendering path.
/// The progressive path can run on a device with smaller compute workgroups
/// than the realtime lighting path. Bevy can still draw ordinary raster materials.
///
/// A game can also choose for Solarik. Insert a status from the `finish` of a plugin
/// added before [`crate::SolarikPlugins`]: Bevy finishes plugins in the order they were
/// added, after it has opened the device. Solarik then takes that status in place of its
/// own check and installs only the paths it marks available. [`Self::declined`] turns
/// every path off, so Solarik compiles no pipelines, publishes no geometry and leaves
/// Bevy's opaque renderer as the game set it.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SolarikDeviceStatus {
    /// Geometry publication and shared scene bindings.
    pub scene: SolarikAvailability,
    /// Realtime lighting and reconstruction inputs.
    pub realtime: SolarikAvailability,
    /// Progressive path tracing into a floating-point film.
    pub reference: SolarikAvailability,
}

pub(crate) fn scene_features() -> WgpuFeatures {
    WgpuFeatures::EXPERIMENTAL_RAY_QUERY
        | WgpuFeatures::BUFFER_BINDING_ARRAY
        | WgpuFeatures::STORAGE_RESOURCE_BINDING_ARRAY
        | WgpuFeatures::TEXTURE_BINDING_ARRAY
        | WgpuFeatures::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING
        | WgpuFeatures::PARTIALLY_BOUND_BINDING_ARRAY
}

/// Full-resolution GI is sized per viewport, independently of the sparse cache.
pub(crate) fn view_storage_limit(
    bytes: u64,
    device: &WgpuLimits,
    adapter: impl FnOnce() -> WgpuLimits,
) -> Option<SolarikAvailability> {
    let (name, enabled, physical) = if bytes > device.max_storage_buffer_binding_size {
        (
            "max_storage_buffer_binding_size",
            device.max_storage_buffer_binding_size,
            adapter().max_storage_buffer_binding_size,
        )
    } else if bytes > device.max_buffer_size {
        (
            "max_buffer_size",
            device.max_buffer_size,
            adapter().max_buffer_size,
        )
    } else {
        return None;
    };
    Some(SolarikAvailability::Limit {
        name,
        required: bytes,
        enabled,
        adapter: physical,
    })
}

fn missing(
    required: WgpuFeatures,
    adapter: WgpuFeatures,
    device: WgpuFeatures,
) -> Option<SolarikAvailability> {
    let absent = required - device;
    (!absent.is_empty()).then_some(SolarikAvailability::MissingFeatures {
        unsupported: absent - adapter,
        disabled: absent & adapter,
    })
}

impl SolarikDeviceStatus {
    /// Every path turned off by the game. Insert it before Solarik's plugins finish to
    /// keep Solarik idle on a device it could otherwise use.
    pub fn declined() -> Self {
        Self {
            scene: SolarikAvailability::Declined,
            realtime: SolarikAvailability::Declined,
            reference: SolarikAvailability::Declined,
        }
    }

    /// Check a device before installing any Solarik plugins. For a normal game the
    /// plugins run this once and put the result in the main world.
    pub fn from_device(adapter: &RenderAdapter, device: &RenderDevice) -> Self {
        let supported = adapter.features();
        let enabled = device.features();
        let physical = adapter.limits();
        let limits = device.limits();
        let native_formats = enabled
            .contains(WgpuFeatures::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
            || !adapter
                .get_downlevel_capabilities()
                .flags
                .contains(DownlevelFlags::WEBGPU_TEXTURE_FORMAT_SUPPORT);
        let format_support = |format: TextureFormat, access| {
            let native = adapter.get_texture_format_features(format).flags;
            let flags = if native_formats {
                native
            } else {
                format.guaranteed_format_features(enabled).flags
            };
            (!flags.contains(access)).then_some(SolarikAvailability::StorageFormat {
                format,
                access,
                adapter_supports: native.contains(access),
            })
        };
        Self::assess(supported, enabled, &physical, &limits, format_support)
    }

    fn assess(
        supported: WgpuFeatures,
        enabled: WgpuFeatures,
        physical: &WgpuLimits,
        limits: &WgpuLimits,
        format_support: impl Fn(TextureFormat, TextureFormatFeatureFlags) -> Option<SolarikAvailability>,
    ) -> Self {
        use crate::scene::{SCENE_ARRAY_ELEMENTS, SCENE_SAMPLER_ELEMENTS};
        use TextureFormat::{Rgba16Float, Rgba32Float, Rgba32Uint};
        // Array entries and ordinary storage buffers count towards different wgpu limits.
        macro_rules! limit {
            ($name:ident, $required:expr) => {{
                let required = u64::from($required);
                let enabled = u64::from(limits.$name);
                (enabled < required).then_some(SolarikAvailability::Limit {
                    name: stringify!($name),
                    required,
                    enabled,
                    adapter: u64::from(physical.$name),
                })
            }};
        }
        let scene = missing(scene_features(), supported, enabled)
            .or_else(|| {
                limit!(
                    max_binding_array_elements_per_shader_stage,
                    SCENE_ARRAY_ELEMENTS
                )
            })
            .or_else(|| {
                limit!(
                    max_binding_array_sampler_elements_per_shader_stage,
                    SCENE_SAMPLER_ELEMENTS
                )
            })
            .or_else(|| limit!(max_storage_buffers_per_shader_stage, 16u32))
            .or_else(|| limit!(max_acceleration_structures_per_shader_stage, 1u32))
            .or_else(|| limit!(max_blas_geometry_count, 1u32))
            .or_else(|| limit!(max_tlas_instance_count, 1u32));
        let read_write = TextureFormatFeatureFlags::STORAGE_READ_WRITE;
        // Both camera paths shade 8 × 8 pixels per workgroup.
        let camera = scene
            .or_else(|| limit!(max_compute_workgroup_size_x, 8u32))
            .or_else(|| limit!(max_compute_workgroup_size_y, 8u32))
            .or_else(|| limit!(max_compute_invocations_per_workgroup, 64u32));
        let realtime = camera
            .or_else(|| missing(WgpuFeatures::IMMEDIATES, supported, enabled))
            .or_else(|| limit!(max_immediate_size, 16u32))
            .or_else(|| {
                limit!(
                    max_compute_workgroup_size_x,
                    crate::realtime::CACHE_WORKGROUP_SIZE
                )
            })
            .or_else(|| {
                limit!(
                    max_compute_invocations_per_workgroup,
                    crate::realtime::CACHE_WORKGROUP_SIZE
                )
            })
            // The cache prefix scan alternates between two arrays of 1,024 u32 values.
            .or_else(|| limit!(max_compute_workgroup_storage_size, 8192u32))
            .or_else(|| {
                limit!(
                    max_compute_workgroups_per_dimension,
                    (crate::realtime::WORLD_CACHE_SIZE / 256) as u32
                )
            })
            .or_else(|| limit!(max_storage_textures_per_shader_stage, 4u32))
            .or_else(|| limit!(max_storage_buffers_per_shader_stage, 21u32))
            .or_else(|| {
                limit!(
                    max_storage_buffer_binding_size,
                    crate::realtime::WORLD_CACHE_BYTES
                )
            })
            .or_else(|| limit!(max_buffer_size, crate::realtime::WORLD_CACHE_BYTES))
            .or_else(|| format_support(Rgba16Float, read_write))
            .or_else(|| format_support(Rgba32Uint, read_write));
        let reference = camera
            .or_else(|| limit!(max_storage_textures_per_shader_stage, 2u32))
            .or_else(|| format_support(Rgba32Float, read_write))
            .or_else(|| format_support(Rgba16Float, TextureFormatFeatureFlags::STORAGE_WRITE_ONLY));
        Self {
            scene: scene.unwrap_or(SolarikAvailability::Available),
            realtime: realtime.unwrap_or(SolarikAvailability::Available),
            reference: reference.unwrap_or(SolarikAvailability::Available),
        }
    }
}

pub(crate) fn resolve(app: &mut App) -> SolarikDeviceStatus {
    if let Some(status) = app.world().get_resource::<SolarikDeviceStatus>()
        && status.scene != SolarikAvailability::Initializing
    {
        return *status;
    }
    let status = app
        .get_sub_app(RenderApp)
        .and_then(|render| {
            let world = render.world();
            Some(SolarikDeviceStatus::from_device(
                world.get_resource::<RenderAdapter>()?,
                world.get_resource::<RenderDevice>()?,
            ))
        })
        .unwrap_or(SolarikDeviceStatus {
            scene: SolarikAvailability::NoRenderDevice,
            realtime: SolarikAvailability::NoRenderDevice,
            reference: SolarikAvailability::NoRenderDevice,
        });
    if !status.realtime.is_available() || !status.reference.is_available() {
        tracing::warn!(
            realtime = %status.realtime,
            progressive = %status.reference,
            "Some rendering paths are unavailable on the opened device"
        );
    }
    app.insert_resource(status);
    status
}
