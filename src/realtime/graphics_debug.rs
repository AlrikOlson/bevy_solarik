//! Bounded lighting counter handles for opt-in native capture readbacks.
use alloc::vec::Vec;
use bevy_ecs::world::World;
use bevy_render::render_resource::Buffer;

/// Number of base lighting passes recorded since this render-world view was prepared.
pub fn completed_frames(world: &World, view: bevy_ecs::entity::Entity) -> Option<u32> {
    let resources = world.get::<super::prepare::SolarikLightingResources>(view)?;
    Some(
        resources
            .completed_frames
            .load(core::sync::atomic::Ordering::Relaxed),
    )
}

/// Whether the realtime compositor can render every admitted glass material for this view.
pub fn primary_glass_ready(world: &World, view: bevy_ecs::entity::Entity) -> bool {
    let Some(scene) = world.get_resource::<crate::scene::RaytracingSceneBindings>() else {
        return false;
    };
    if scene.glass_entities.is_empty() {
        return true;
    }
    world
        .get::<bevy_render::view::ExtractedView>(view)
        .is_some_and(|v| {
            world
                .get_resource::<super::node::PrimaryGlassViews>()
                .is_some_and(|p| p.ready.contains_key(&v.retained_view_entity))
        })
}

/// Last reconstructed scene-linear signal. Alpha is its effective history length.
pub fn denoised_signal(
    world: &World,
    view: bevy_ecs::entity::Entity,
) -> Option<&bevy_render::render_resource::TextureView> {
    world.get::<super::denoise::History>(view)?.signal()
}

/// Width of the dispatched shading cell in native pixels, and whether optical lighting used separate passes.
pub fn optical_shading(world: &World, view: bevy_ecs::entity::Entity) -> Option<(u32, bool)> {
    let resources = world.get::<super::prepare::SolarikLightingResources>(view)?;
    resources
        .camera_hits
        .shading(world.get_resource::<bevy_diagnostic::FrameCount>()?.0)
}

/// Number of samples per sharp reflection pixel submitted in the latest base pass.
pub fn reflection_samples(world: &World, view: bevy_ecs::entity::Entity) -> Option<u32> {
    let resources = world.get::<super::prepare::SolarikLightingResources>(view)?;
    Some(
        resources
            .reflection_samples
            .load(core::sync::atomic::Ordering::Relaxed),
    )
}

/// Return production cache counters and indirect dispatches, without changing lighting.
pub fn buffers(world: &mut World) -> Vec<(&'static str, Buffer)> {
    let mut result = Vec::new();
    for resources in world
        .query::<&super::prepare::SolarikLightingResources>()
        .iter(world)
    {
        result.extend([
            (
                "cache_active_count",
                resources.world_cache_active_cells_count.clone(),
            ),
            ("cache_work_statistics", resources.world_cache_b.clone()),
            (
                "cache_dispatch",
                resources.world_cache_active_cells_dispatch.clone(),
            ),
        ]);
    }
    result
}
