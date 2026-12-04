use super::{SolarikLighting, prepare::SolarikLightingResources};
use bevy_camera::Camera;
use bevy_ecs::system::{Commands, Query, ResMut};
use bevy_pbr::deferred::SkipDeferredLighting;
use bevy_render::{MainWorld, sync_world::RenderEntity};

pub fn extract_solari_lighting(
    mut main_world: ResMut<MainWorld>,
    mut commands: Commands,
    resources: Query<&SolarikLightingResources>,
) {
    let mut cameras_3d = main_world.query::<(
        RenderEntity,
        &Camera,
        Option<&mut SolarikLighting>,
        Option<&crate::SolarikSamplingSeed>,
    )>();

    for (entity, camera, solarik_lighting, seed) in cameras_3d.iter_mut(&mut main_world) {
        let mut entity_commands = commands
            .get_entity(entity)
            .expect("Camera entity wasn't synced.");
        if let Some(mut solarik_lighting) = solarik_lighting
            && camera.is_active
        {
            let previous = resources.get(entity).ok();
            let reset = solarik_lighting.reset
                || previous.is_none_or(|r| r.seed != seed.map(|s| s.offset()));
            if reset && let Some(previous) = previous {
                previous.history.invalidate();
            }
            entity_commands.insert((SolarikLighting { reset }, SkipDeferredLighting));
            solarik_lighting.reset = false;
        } else {
            entity_commands.remove::<(
                SolarikLighting,
                SolarikLightingResources,
                super::denoise::History,
                SkipDeferredLighting,
            )>();
        }
    }
}

/// Extraction has consumed each main-world reset. Forward the rendered camera's
/// discontinuity before its reconstruction provider prepares this frame.
pub(super) fn reset_reconstruction(
    mut taa: Query<(
        &SolarikLighting,
        &mut bevy_anti_alias::taa::TemporalAntiAliasing,
    )>,
    #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))] mut sr: Query<(
        &SolarikLighting,
        &mut bevy_anti_alias::dlss::Dlss,
    )>,
    #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))] mut rr: Query<(
        &SolarikLighting,
        &mut bevy_anti_alias::dlss::Dlss<bevy_anti_alias::dlss::DlssRayReconstructionFeature>,
    )>,
) {
    for (lighting, mut settings) in &mut taa {
        if lighting.reset {
            settings.reset = true;
        }
    }
    #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
    {
        for (lighting, mut settings) in &mut sr {
            if lighting.reset {
                settings.reset = true;
            }
        }
        for (lighting, mut settings) in &mut rr {
            if lighting.reset {
                settings.reset = true;
            }
        }
    }
}
