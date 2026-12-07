use super::*;

fn assess(
    supported: WgpuFeatures,
    enabled: WgpuFeatures,
    limits: WgpuLimits,
) -> SolarikDeviceStatus {
    SolarikDeviceStatus::assess(supported, enabled, &limits, &limits, |_, _| None)
}

fn desktop_limits() -> WgpuLimits {
    WgpuLimits {
        max_binding_array_elements_per_shader_stage: crate::scene::SCENE_ARRAY_ELEMENTS,
        max_binding_array_sampler_elements_per_shader_stage: crate::scene::SCENE_SAMPLER_ELEMENTS,
        max_storage_buffers_per_shader_stage: 24,
        max_acceleration_structures_per_shader_stage: 1,
        max_blas_geometry_count: 1,
        max_tlas_instance_count: 4096,
        max_immediate_size: 16,
        max_compute_workgroup_size_x: 1024,
        max_compute_invocations_per_workgroup: 1024,
        ..Default::default()
    }
}

#[test]
fn missing_hardware_and_disabled_device_flags_have_different_remedies() {
    let all = crate::SolarikPlugins::required_wgpu_features();
    let ray = WgpuFeatures::EXPERIMENTAL_RAY_QUERY;
    let data = WgpuFeatures::STORAGE_RESOURCE_BINDING_ARRAY;
    let status = assess(all - ray, all - ray - data, desktop_limits());
    assert_eq!(
        status.scene,
        SolarikAvailability::MissingFeatures {
            unsupported: ray,
            disabled: data,
        }
    );
    assert!(status.scene.to_string().contains("EXPERIMENTAL_RAY_QUERY"));
    assert!(!status.scene.to_string().contains("FeaturesWGPU"));
    assert_eq!(status.scene, status.reference);
    assert_eq!(status.scene, status.realtime);
    let status = assess(all, all - ray, desktop_limits());
    assert_eq!(
        status.realtime,
        SolarikAvailability::MissingFeatures {
            unsupported: WgpuFeatures::empty(),
            disabled: ray,
        }
    );
}

#[test]
fn the_reference_film_can_run_below_the_realtime_workgroup_limit() {
    let all = crate::SolarikPlugins::required_wgpu_features();
    let mut limits = desktop_limits();
    limits.max_tlas_instance_count = 43;
    assert!(assess(all, all, limits.clone()).realtime.is_available());
    limits.max_compute_invocations_per_workgroup = 256;
    let status = assess(all, all, limits);
    assert!(status.scene.is_available() && status.reference.is_available());
    assert_eq!(
        status.realtime,
        SolarikAvailability::Limit {
            name: "max_compute_invocations_per_workgroup",
            required: 1024,
            enabled: 256,
            adapter: 256,
        }
    );
    let reference_only = assess(all, all - WgpuFeatures::IMMEDIATES, desktop_limits());
    assert!(reference_only.reference.is_available());
    assert!(!reference_only.realtime.is_available());
}

#[test]
fn camera_workgroups_and_cache_scratch_space_respect_the_opened_device() {
    let features = crate::SolarikPlugins::required_wgpu_features();
    let physical = desktop_limits();
    macro_rules! check_limit {
        ($field:ident, $required:expr, reference_available: $reference:expr) => {{
            let mut enabled = physical.clone();
            enabled.$field = $required - 1;
            let status =
                SolarikDeviceStatus::assess(features, features, &physical, &enabled, |_, _| None);
            assert!(status.scene.is_available());
            assert_eq!(
                status.realtime,
                SolarikAvailability::Limit {
                    name: stringify!($field),
                    required: $required,
                    enabled: u64::from(enabled.$field),
                    adapter: u64::from(physical.$field),
                }
            );
            assert_eq!(status.reference.is_available(), $reference);
        }};
    }
    check_limit!(max_compute_workgroup_size_x, 8, reference_available: false);
    check_limit!(max_compute_workgroup_size_y, 8, reference_available: false);
    check_limit!(max_compute_invocations_per_workgroup, 64, reference_available: false);
    check_limit!(max_compute_workgroup_storage_size, 8192, reference_available: true);
    check_limit!(max_compute_workgroups_per_dimension, 4096, reference_available: true);
    check_limit!(max_storage_textures_per_shader_stage, 4, reference_available: true);
}

#[test]
fn a_film_format_or_a_binding_limit_names_the_affected_path() {
    let all = crate::SolarikPlugins::required_wgpu_features();
    let physical = desktop_limits();
    let status = SolarikDeviceStatus::assess(all, all, &physical, &physical, |format, access| {
        (format == TextureFormat::Rgba32Float).then_some(SolarikAvailability::StorageFormat {
            format,
            access,
            adapter_supports: true,
        })
    });
    assert!(status.realtime.is_available());
    assert!(matches!(
        status.reference,
        SolarikAvailability::StorageFormat { .. }
    ));
    let mut enabled = physical.clone();
    enabled.max_binding_array_sampler_elements_per_shader_stage = 32;
    let status = SolarikDeviceStatus::assess(all, all, &physical, &enabled, |_, _| None);
    assert!(matches!(
        status.scene,
        SolarikAvailability::Limit {
            name: "max_binding_array_sampler_elements_per_shader_stage",
            enabled: 32,
            adapter,
            ..
        } if adapter == u64::from(crate::scene::SCENE_SAMPLER_ELEMENTS)
    ));
}

#[test]
fn measured_scene_array_counts_stay_in_step_with_the_bind_group() {
    use bevy_render::render_resource::BindingType;
    let scene = crate::scene::RaytracingSceneBindings::new();
    let entries = &scene.bind_group_layout.entries;
    let arrays = entries
        .iter()
        .filter_map(|e| e.count.map(core::num::NonZeroU32::get))
        .sum::<u32>();
    let samplers = entries
        .iter()
        .filter(|e| matches!(e.ty, BindingType::Sampler(_)))
        .filter_map(|e| e.count.map(core::num::NonZeroU32::get))
        .sum::<u32>();
    assert_eq!(
        (arrays, samplers),
        (
            crate::scene::SCENE_ARRAY_ELEMENTS,
            crate::scene::SCENE_SAMPLER_ELEMENTS
        )
    );
}

#[test]
fn a_status_the_game_inserted_is_taken_in_place_of_the_device_check() {
    let mut app = App::new();
    app.insert_resource(SolarikDeviceStatus::declined());
    let status = resolve(&mut app);
    assert_eq!(status, SolarikDeviceStatus::declined());
    assert!(!status.scene.is_available());
    assert!(!status.realtime.is_available());
    assert!(!status.reference.is_available());
    assert_eq!(status.realtime.to_string(), "turned off by the game");
}

#[test]
fn a_viewport_can_exceed_its_binding_while_the_shared_cache_still_fits() {
    let physical = desktop_limits();
    let mut device = physical.clone();
    device.max_storage_buffer_binding_size = 32 << 20;
    let bytes = 1920 * 1080 * 32;
    assert!(view_storage_limit(1280 * 720 * 32, &device, || physical.clone()).is_none());
    assert_eq!(
        view_storage_limit(bytes, &device, || physical.clone()),
        Some(SolarikAvailability::Limit {
            name: "max_storage_buffer_binding_size",
            required: bytes,
            enabled: 32 << 20,
            adapter: physical.max_storage_buffer_binding_size
        })
    );
    device.max_storage_buffer_binding_size = physical.max_storage_buffer_binding_size;
    device.max_buffer_size = bytes - 1;
    assert!(matches!(
        view_storage_limit(bytes, &device, || physical.clone()),
        Some(SolarikAvailability::Limit {
            name: "max_buffer_size",
            ..
        })
    ));
}
