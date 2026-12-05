//! Forward power transport shared by every realtime view of the published scene.
use super::{SolarikLighting, prepare::SolarikLightingResources, view_pipelines::ScenePipelines};
use crate::scene::RaytracingSceneBindings;
use bevy_ecs::prelude::*;
use bevy_render::{
    render_resource::{
        BindGroup, BindGroupEntries, BindGroupLayoutDescriptor, Buffer, BufferDescriptor,
        BufferUsages, CachedComputePipelineId, ComputePassDescriptor, PipelineCache,
    },
    renderer::{RenderContext, RenderDevice},
};

// The layout and dispatch match caustics.wesl and caustic_trace.wesl.
const SIDE: u32 = 256;
const HEAD_BYTES: u64 = 16 + 32_768 * 4;
const MAP_BYTES: u64 = HEAD_BYTES + SIDE as u64 * SIDE as u64 * 32;

#[derive(Resource)]
pub(super) struct Caustics {
    pub map: Buffer,
    writer: BindGroup,
    emit: ScenePipelines,
}

impl Caustics {
    pub fn new(
        device: &RenderDevice,
        cache: &PipelineCache,
        layout: &BindGroupLayoutDescriptor,
        emit: ScenePipelines,
    ) -> Self {
        let map = device.create_buffer(&BufferDescriptor {
            label: Some("solarik_scene_caustic_photons"),
            size: MAP_BYTES,
            usage: BufferUsages::STORAGE
                | BufferUsages::COPY_DST
                | if cfg!(feature = "graphics_debug") {
                    BufferUsages::COPY_SRC
                } else {
                    BufferUsages::empty()
                },
            mapped_at_creation: false,
        });
        let writer = device.create_bind_group(
            "solarik_caustic_emission",
            &cache.get_bind_group_layout(layout),
            &BindGroupEntries::single(map.as_entire_binding()),
        );
        Self { map, writer, emit }
    }

    pub fn pending(
        &self,
        scene: &RaytracingSceneBindings,
        cache: &PipelineCache,
    ) -> Option<CachedComputePipelineId> {
        if !scene.has_sun_caustics {
            return None;
        }
        let id = self.emit.select(scene.shader_variant()).id(cache);
        cache.get_compute_pipeline(id).is_none().then_some(id)
    }
}

pub(super) fn update(
    field: Res<Caustics>,
    scene: Res<RaytracingSceneBindings>,
    views: Query<(), (With<SolarikLighting>, With<SolarikLightingResources>)>,
    cache: Res<PipelineCache>,
    #[cfg(feature = "graphics_debug")] omit: Option<Res<super::graphics_debug::EmptyCausticField>>,
    mut ctx: RenderContext,
) {
    if !scene.has_sun_caustics || views.is_empty() {
        return;
    }
    let Some(group) = scene.bind_group.as_ref() else {
        return;
    };
    let Some(emit) =
        cache.get_compute_pipeline(field.emit.select(scene.shader_variant()).id(&cache))
    else {
        return;
    };
    let encoder = ctx.command_encoder();
    encoder.clear_buffer(&field.map, 0, Some(HEAD_BYTES));
    #[cfg(feature = "graphics_debug")]
    if omit.is_some() {
        return;
    }
    let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
        label: Some("solarik_caustic_light_paths"),
        timestamp_writes: None,
    });
    pass.set_pipeline(emit);
    pass.set_bind_group(0, group, &[]);
    pass.set_bind_group(1, &field.writer, &[]);
    pass.dispatch_workgroups(SIDE / 8, SIDE / 8, 1);
}
