//! Forward power transport shared by every realtime view of the published scene.
use super::{SolarikLighting, prepare::SolarikLightingResources, view_pipelines::ScenePipelines};
use crate::scene::RaytracingSceneBindings;
use bevy_ecs::prelude::*;
use bevy_math::UVec2;
#[cfg(feature = "graphics_debug")]
use bevy_render::renderer::RenderQueue;
use bevy_render::{
    render_resource::{
        BindGroup, BindGroupEntries, BindGroupLayoutDescriptor, Buffer, BufferDescriptor,
        BufferUsages, CachedComputePipelineId, ComputePassDescriptor, PipelineCache,
    },
    renderer::{RenderContext, RenderDevice},
};

// The layout and dispatch match caustics.wesl and caustic_trace.wesl: one
// header word and a record count and an end index for each of 65,536 hash
// buckets, padded to 16 bytes. Then per record:
// 48 bytes of stored light sorted by bucket, 48 bytes of stored light in
// launch order, a 16-byte footprint and a 4-byte tag. One launched path
// stores up to three records.
const SIDE: u32 = 256;
const RECORDS: u64 = SIDE as u64 * SIDE as u64 * 3;
const HEAD_BYTES: u64 = (4 + 2 * 65_536 * 4_u64).div_ceil(16) * 16;
const MAP_BYTES: u64 = HEAD_BYTES + RECORDS * (48 + 48 + 16 + 4);

/// Entry points of `caustic_trace.wesl` in dispatch order, with their pipeline
/// labels and workgroup counts. Each pass reads what the previous ones wrote.
pub(super) const PASSES: [(&str, &str, u32); 6] = [
    ("solarik_caustic_light_paths", "emit_photons", SIDE / 8),
    // A footprint depends on the records of the neighbouring paths.
    ("solarik_caustic_footprints", "shape_footprints", SIDE / 8),
    // A merge decision depends on the levels that its block allows.
    ("solarik_caustic_merges", "plan_merges", SIDE / 8),
    // A merged record depends on the footprints of its block.
    ("solarik_caustic_storage", "store_photons", SIDE / 8),
    // One workgroup turns the bucket counts into ranges.
    ("solarik_caustic_buckets", "place_buckets", 1),
    ("solarik_caustic_sort", "sort_photons", SIDE / 8),
];

/// Levels of the screen pyramid in `caustic_resolve.wesl`; level m has one
/// texel per 2^m x 2^m pixels.
pub(super) const PYRAMID_LEVELS: u32 = 12;

/// Entry points of `caustic_resolve.wesl` in dispatch order, with their
/// pipeline labels. `collapse_level` runs once per level from the coarsest to
/// level 2.
pub(super) const RECEIVER_PASSES: [(&str, &str); 4] = [
    ("solarik_caustic_pyramid_clear", "clear_pyramid"),
    ("solarik_caustic_splat", "splat_footprints"),
    ("solarik_caustic_collapse", "collapse_level"),
    ("solarik_caustic_receivers", "resolve_caustics"),
];

/// Texels of `level` for a view of `size` pixels.
pub(super) fn pyramid_level_size(size: UVec2, level: u32) -> UVec2 {
    (size + UVec2::splat((1 << level) - 1)) >> level
}

/// Three 4-byte words per texel over all levels: 33 MB at 1920 x 1080.
pub(super) fn pyramid_bytes(size: UVec2) -> u64 {
    (0..PYRAMID_LEVELS)
        .map(|level| {
            let texels = pyramid_level_size(size, level);
            u64::from(texels.x) * u64::from(texels.y) * 12
        })
        .sum()
}

/// Workgroups of `splat_footprints`: eight threads per stored record, which
/// share its texels.
pub(super) const SPLAT_GROUPS: [u32; 2] = [(RECORDS / 64) as u32, 8];

#[derive(Resource)]
pub(super) struct Caustics {
    pub map: Buffer,
    writer: BindGroup,
    passes: Vec<ScenePipelines>,
}

impl Caustics {
    /// `passes` holds one pipeline set for each entry of [`PASSES`], in order.
    pub fn new(
        device: &RenderDevice,
        cache: &PipelineCache,
        layout: &BindGroupLayoutDescriptor,
        passes: Vec<ScenePipelines>,
    ) -> Self {
        assert_eq!(
            passes.len(),
            PASSES.len(),
            "one pipeline set per caustic pass"
        );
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
        Self {
            map,
            writer,
            passes,
        }
    }

    pub fn pending(
        &self,
        scene: &RaytracingSceneBindings,
        cache: &PipelineCache,
    ) -> Option<CachedComputePipelineId> {
        if !scene.has_sun_caustics {
            return None;
        }
        // Queue every pass before looking for one that is not ready, so they
        // compile side by side.
        let ids: Vec<_> = self
            .passes
            .iter()
            .map(|pipelines| pipelines.select(scene.shader_variant()).id(cache))
            .collect();
        ids.into_iter()
            .find(|&id| cache.get_compute_pipeline(id).is_none())
    }
}

pub(super) fn update(
    field: Res<Caustics>,
    scene: Res<RaytracingSceneBindings>,
    views: Query<(), (With<SolarikLighting>, With<SolarikLightingResources>)>,
    cache: Res<PipelineCache>,
    #[cfg(feature = "graphics_debug")] omit: Option<Res<super::graphics_debug::EmptyCausticField>>,
    #[cfg(feature = "graphics_debug")] queue: Res<RenderQueue>,
    mut ctx: RenderContext,
) {
    if !scene.has_sun_caustics || views.is_empty() {
        return;
    }
    let Some(group) = scene.bind_group.as_ref() else {
        return;
    };
    let variant = scene.shader_variant();
    let Some(pipelines) = field
        .passes
        .iter()
        .map(|p| cache.get_compute_pipeline(p.select(variant).id(&cache)))
        .collect::<Option<Vec<_>>>()
    else {
        return;
    };
    let encoder = ctx.command_encoder();
    #[cfg(feature = "graphics_debug")]
    if omit.is_some() {
        // One occupied level and no records: every gather returns zero.
        encoder.clear_buffer(&field.map, 4, Some(HEAD_BYTES - 4));
        queue.write_buffer(&field.map, 0, &(1u32 << 15).to_le_bytes());
        return;
    }
    encoder.clear_buffer(&field.map, 0, Some(HEAD_BYTES));
    let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
        label: Some("solarik_caustic_light_paths"),
        timestamp_writes: None,
    });
    pass.set_bind_group(0, group, &[]);
    pass.set_bind_group(1, &field.writer, &[]);
    for (pipeline, (_, _, groups)) in pipelines.into_iter().zip(PASSES) {
        pass.set_pipeline(pipeline);
        pass.dispatch_workgroups(groups, groups, 1);
    }
}
