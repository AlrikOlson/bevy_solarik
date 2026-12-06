//! The sampling table of the scene's sky image (`sky_table.wesl`).
//!
//! The table lets a renderer draw directions with a probability density that
//! follows the sky's brightness. It has one cell per texel of the cube image,
//! and at most 1,024 cells per face edge. A renderer that samples the sky
//! calls [`SkyTable::update`] before its pass and binds
//! [`SkyTable::buffer`] at [`SkyTable::BINDING`] of its second bind group.
use super::RaytracingSceneBindings;
use bevy_asset::{AssetServer, load_embedded_asset};
use bevy_ecs::prelude::*;
use bevy_render::{
    render_resource::{
        BindGroup, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries,
        BindGroupLayoutEntryBuilder, Buffer, BufferDescriptor, BufferUsages,
        CachedComputePipelineId, ComputePassDescriptor, ComputePipelineDescriptor, PipelineCache,
        SamplerId, ShaderStages, TextureViewId, binding_types::storage_buffer_sized,
    },
    renderer::{RenderDevice, RenderQueue},
};

/// The largest number of cells per edge of a cube face. A cube image with
/// more texels per edge gets cells of several texels.
const MAX_SIDE: u32 = 1024;
/// Bytes of the two words before the sums: cells per edge, taps per cell edge.
const HEADER_BYTES: u64 = 8;

/// Bytes of a table with `side` cells per face edge: the header, one sum per
/// cell and one sum per row of cells.
const fn table_bytes(side: u32) -> u64 {
    let rows = 6 * side as u64;
    HEADER_BYTES + 4 * (rows * side as u64 + rows)
}

/// Cells per face edge and taps per cell edge for a cube image with `texels`
/// texels per face edge. The taps of one cell lie at the quarter points of
/// each texel that the cell covers.
const fn cells_and_taps(texels: u32) -> (u32, u32) {
    let texels = if texels == 0 { 1 } else { texels };
    let side = if texels < MAX_SIDE { texels } else { MAX_SIDE };
    (side, 2 * texels.div_ceil(side))
}

#[derive(Resource)]
pub(crate) struct SkyTable {
    buffer: Buffer,
    side: u32,
    layout: BindGroupLayoutDescriptor,
    group: BindGroup,
    pipelines: [CachedComputePipelineId; 2],
    /// The sky that the sums were built from: the bound view, its sampler
    /// and the bits of the intensity. `None` before the first build and for
    /// a scene without a sky, whose table holds zeros.
    source: Option<(TextureViewId, SamplerId, u32)>,
}

impl SkyTable {
    /// The table's binding index in the second bind group of every pipeline
    /// whose shader imports `sky_table.wesl`.
    pub(crate) const BINDING: u32 = 24;

    /// The layout entry of the table: the build passes write the buffer, so
    /// every pipeline declares it as a read-write storage buffer.
    pub(crate) fn layout_entry() -> BindGroupLayoutEntryBuilder {
        storage_buffer_sized(false, None)
    }

    pub(crate) fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    fn new(
        device: &RenderDevice,
        queue: &RenderQueue,
        cache: &PipelineCache,
        assets: &AssetServer,
        scene: &BindGroupLayoutDescriptor,
    ) -> Self {
        let layout = BindGroupLayoutDescriptor::new(
            "solarik_sky_table",
            &BindGroupLayoutEntries::with_indices(
                ShaderStages::COMPUTE,
                ((Self::BINDING, Self::layout_entry()),),
            ),
        );
        let shader = load_embedded_asset!(assets, "sky_table.wesl");
        let pipelines = ["build_sky_table_rows", "build_sky_table_marginal"].map(|name| {
            cache.queue_compute_pipeline(ComputePipelineDescriptor {
                label: Some(name.into()),
                layout: vec![scene.clone(), layout.clone()],
                shader: shader.clone(),
                entry_point: Some(name.into()),
                ..Default::default()
            })
        });
        let (buffer, group) = Self::allocate(device, queue, cache, &layout, 1, 1);
        Self {
            buffer,
            side: 1,
            layout,
            group,
            pipelines,
            source: None,
        }
    }

    /// A zeroed table with `side` cells per face edge, and the bind group
    /// that the build passes use.
    fn allocate(
        device: &RenderDevice,
        queue: &RenderQueue,
        cache: &PipelineCache,
        layout: &BindGroupLayoutDescriptor,
        side: u32,
        taps: u32,
    ) -> (Buffer, BindGroup) {
        let buffer = device.create_buffer(&BufferDescriptor {
            label: Some("solarik_sky_table"),
            size: table_bytes(side),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buffer, 0, bytemuck::bytes_of(&[side, taps]));
        let group = device.create_bind_group(
            "solarik_sky_table",
            &cache.get_bind_group_layout(layout),
            &BindGroupEntries::with_indices(((Self::BINDING, buffer.as_entire_binding()),)),
        );
        (buffer, group)
    }

    /// Makes the table describe the scene's present sky. The sums are built
    /// when the bound sky image, its sampler or its intensity differ from the
    /// ones that the table was built from, and when `rebuild` is set: a
    /// renderer sets it when it starts a new estimate, because a program can
    /// have written new texels into the same image.
    ///
    /// Returns false when the sums could not be built because a build pass is
    /// not compiled yet or the scene has no bind group. The caller must then
    /// skip its own pass in this frame.
    pub(crate) fn update(
        &mut self,
        device: &RenderDevice,
        queue: &RenderQueue,
        cache: &PipelineCache,
        scene: &RaytracingSceneBindings,
        encoder: &mut wgpu::CommandEncoder,
        rebuild: bool,
    ) -> bool {
        let Some(scene_group) = &scene.bind_group else {
            return false;
        };
        let Some((image, intensity)) = &scene.environment else {
            if self.source.take().is_some() || self.side != 1 {
                (self.buffer, self.group) =
                    Self::allocate(device, queue, cache, &self.layout, 1, 1);
                self.side = 1;
            }
            return true;
        };
        let key = (
            image.texture_view.id(),
            image.sampler.id(),
            intensity.to_bits(),
        );
        let base_level = image
            .texture_view_descriptor
            .as_ref()
            .map_or(0, |view| view.base_mip_level);
        let (side, taps) = cells_and_taps(image.texture.width() >> base_level);
        if self.source == Some(key) && self.side == side && !rebuild {
            return true;
        }
        let [Some(rows), Some(marginal)] = self.pipelines.map(|id| cache.get_compute_pipeline(id))
        else {
            return false;
        };
        if self.side != side {
            (self.buffer, self.group) =
                Self::allocate(device, queue, cache, &self.layout, side, taps);
            self.side = side;
        }
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("solarik_sky_table"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, scene_group, &[]);
        pass.set_bind_group(1, &self.group, &[]);
        pass.set_pipeline(rows);
        pass.dispatch_workgroups((6 * side).div_ceil(64), 1, 1);
        pass.set_pipeline(marginal);
        pass.dispatch_workgroups(1, 1, 1);
        drop(pass);
        self.source = Some(key);
        true
    }
}

pub(super) fn init(
    mut commands: Commands,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    cache: Res<PipelineCache>,
    assets: Res<AssetServer>,
    scene: Res<RaytracingSceneBindings>,
) {
    commands.insert_resource(SkyTable::new(
        &device,
        &queue,
        &cache,
        &assets,
        &scene.bind_group_layout,
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_table_has_one_cell_per_texel_up_to_1024_per_face_edge() {
        assert_eq!(cells_and_taps(0), (1, 2));
        assert_eq!(cells_and_taps(4), (4, 2));
        assert_eq!(cells_and_taps(512), (512, 2));
        assert_eq!(cells_and_taps(1024), (1024, 2));
        // 2 x 2 texels per cell: 4 taps per cell edge at the quarter points.
        assert_eq!(cells_and_taps(2048), (1024, 4));
        assert_eq!(cells_and_taps(1500), (1024, 4));
    }

    #[test]
    fn a_table_of_1024_cells_per_edge_takes_24_mib() {
        assert_eq!(table_bytes(1), 8 + 4 * 12);
        assert_eq!(table_bytes(512), 8 + 4 * (6 * 512 * 512 + 6 * 512));
        assert_eq!(table_bytes(1024), 25_190_408);
    }
}
