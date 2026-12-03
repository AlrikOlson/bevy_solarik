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
