use super::{Pathtracer, prepare::PathtracerHistory};
use bevy_camera::Camera;
use bevy_ecs::query::QueryItem;
use bevy_render::{RenderApp, extract_component::ExtractComponent, sync_component::SyncComponent};

impl SyncComponent<RenderApp> for Pathtracer {
    type Target = (Self, PathtracerHistory);
}

impl ExtractComponent<RenderApp> for Pathtracer {
    type QueryData = (&'static Self, Option<&'static Camera>);
    type QueryFilter = ();
    type Out = Self;

    fn extract_component((settings, camera): QueryItem<'_, '_, Self::QueryData>) -> Option<Self> {
        let camera = camera?;
        (camera.is_active
            && camera.physical_viewport_size()?.min_element() > 0
            && camera.physical_target_size()?.min_element() > 0)
            .then(|| settings.clone())
    }
}
