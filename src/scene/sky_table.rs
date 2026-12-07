//! The sampling table of the scene's sky image (`sky_table.wesl`).
//!
//! The table lets a renderer draw directions with a probability density that
//! follows the sky's brightness. It has one cell per texel of the cube image,
//! and at most 1,024 cells per face edge. The scene holds one table, and every
//! renderer reads it: a pipeline whose shader imports `sky_table.wesl` binds
//! [`SkyTable::view`] at [`SkyTable::BINDING`] of its second bind group and
//! runs only in a frame in which [`SkyTable::ready`] is true.
//!
//! The table is a texture of one 32-bit float per texel. A texture takes none
//! of the 31 buffer slots that Metal offers a pipeline; the realtime
//! renderer's world cache passes use all of them.
//!
//! [`update`] runs once per frame before the render graph's nodes. It compares
//! a signature of every texel of the sky image with the signature of the
//! frame before (`sky_table_update.wesl`). The two passes that build the table
//! (`sky_table_build.wesl`) run only in a frame in which a signature differs, the scene bound another
//! image, sampler or intensity, or a pass was recompiled. Each such frame adds
//! 1 to the table's revision, which a renderer compares with the revision
//! that its own history was built from.
use super::RaytracingSceneBindings;
use bevy_asset::{AssetServer, load_embedded_asset};
use bevy_ecs::prelude::*;
use bevy_render::{
    diagnostic::RecordDiagnostics as _,
    render_resource::{
        BindGroup, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries,
        BindGroupLayoutEntryBuilder, Buffer, BufferDescriptor, BufferUsages,
        CachedComputePipelineId, ComputePassDescriptor, ComputePipeline, ComputePipelineDescriptor,
        ComputePipelineId, Extent3d, PipelineCache, SamplerId, ShaderStages, StorageTextureAccess,
        Texture, TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType,
        TextureUsages, TextureView, TextureViewDimension, TextureViewId,
        binding_types::{storage_buffer_sized, texture_2d, texture_2d_array, texture_storage_2d},
    },
    renderer::{RenderContext, RenderDevice},
    texture::GpuImage,
};

/// The largest number of cells per edge of a cube face. A cube image with
/// more texels per edge gets cells of several texels.
const MAX_SIDE: u32 = 1024;
/// Invocations per workgroup of the pass that sums the table's rows.
const ROW_GROUP: u32 = 64;
/// One 32-bit float per texel.
const FORMAT: TextureFormat = TextureFormat::R32Float;

/// Rows of the table's texture for `side` cells per face edge: one per row of
/// cells, 6 for the sums over rows, 6 for the squared sums, and 1 for the
/// variance. The texture is `side` texels wide.
const fn texture_rows(side: u32) -> u32 {
    6 * side + 13
}

/// Bytes of a table with `side` cells per face edge.
#[cfg(test)]
const fn table_bytes(side: u32) -> u64 {
    4 * side as u64 * texture_rows(side) as u64
}

/// Cells per face edge for a cube image with `texels` texels per face edge.
const fn cells_per_edge(texels: u32) -> u32 {
    if texels == 0 {
        1
    } else if texels < MAX_SIDE {
        texels
    } else {
        MAX_SIDE
    }
}

/// The sky that the table describes.
struct Source {
    /// The bound view, its sampler and the bits of the intensity.
    key: (TextureViewId, SamplerId, u32),
    /// Workgroups per image axis of the pass that compares texel signatures.
    groups: u32,
    /// The image's faces, the stored signatures, the change counter and the
    /// dispatch records of the build passes.
    bindings: BindGroup,
}

#[derive(Resource)]
pub(crate) struct SkyTable {
    texture: Texture,
    view: TextureView,
    side: u32,
    /// Two words: a flag that a texel signature changed, and the revision.
    changes: Buffer,
    /// Two indirect dispatch records, for the two build passes.
    commands: Buffer,
    source_layout: BindGroupLayoutDescriptor,
    /// The table as the texture that the build passes write.
    build_layout: BindGroupLayoutDescriptor,
    group: BindGroup,
    /// Signature comparison, publication, row sums, sum over rows.
    pipelines: [CachedComputePipelineId; 4],
    compiled: Option<[ComputePipelineId; 4]>,
    /// `None` for a scene without a sky image; the table then holds zeros.
    source: Option<Source>,
    ready: bool,
}

impl SkyTable {
    /// The table's binding index in the second bind group of every pipeline
    /// whose shader imports `sky_table.wesl`.
    pub(crate) const BINDING: u32 = 24;
    /// Byte offset of the revision in [`Self::changes`].
    pub(crate) const REVISION_OFFSET: u64 = 4;

    /// The layout entry of the table for a pipeline that reads it.
    pub(crate) fn layout_entry() -> BindGroupLayoutEntryBuilder {
        texture_2d(TextureSampleType::Float { filterable: false })
    }

    /// The table, for the binding [`Self::BINDING`].
    pub(crate) fn view(&self) -> &TextureView {
        &self.view
    }

    /// The table's texture: `side` texels wide, one 32-bit float per texel.
    #[cfg(feature = "graphics_debug")]
    pub(crate) fn texture(&self) -> &Texture {
        &self.texture
    }

    /// Cells per edge of a cube face.
    #[cfg(feature = "graphics_debug")]
    pub(crate) fn side(&self) -> u32 {
        self.side
    }

    /// The buffer that holds the revision at [`Self::REVISION_OFFSET`]: the
    /// number of frames in which the table was built.
    pub(crate) fn changes(&self) -> &Buffer {
        &self.changes
    }

    /// The table describes the scene's sky of this frame. False while a pass
    /// is not compiled yet or the scene has no bind group; a renderer then
    /// skips its own passes that read the table.
    pub(crate) fn ready(&self) -> bool {
        self.ready
    }

    /// The scene has a sky image.
    pub(crate) fn has_sky(&self) -> bool {
        self.source.is_some()
    }

    /// The first of the table's passes that is not compiled yet.
    pub(crate) fn pending(&self, cache: &PipelineCache) -> Option<CachedComputePipelineId> {
        self.pipelines
            .into_iter()
            .find(|id| cache.get_compute_pipeline(*id).is_none())
    }

    fn new(
        device: &RenderDevice,
        cache: &PipelineCache,
        assets: &AssetServer,
        scene: &BindGroupLayoutDescriptor,
    ) -> Self {
        let storage = BufferUsages::STORAGE;
        let changes = small_buffer(
            device,
            "solarik_sky_table_changes",
            8,
            storage | BufferUsages::COPY_SRC,
        );
        let commands = small_buffer(
            device,
            "solarik_sky_table_work",
            24,
            storage | BufferUsages::INDIRECT,
        );
        let source_layout = BindGroupLayoutDescriptor::new(
            "solarik_sky_source",
            &BindGroupLayoutEntries::sequential(
                ShaderStages::COMPUTE,
                (
                    texture_2d_array(TextureSampleType::Float { filterable: false }),
                    storage_buffer_sized(false, None),
                    storage_buffer_sized(false, None),
                    storage_buffer_sized(false, None),
                ),
            ),
        );
        let build_layout = BindGroupLayoutDescriptor::new(
            "solarik_sky_table_build",
            &BindGroupLayoutEntries::sequential(
                ShaderStages::COMPUTE,
                (texture_storage_2d(FORMAT, StorageTextureAccess::ReadWrite),),
            ),
        );
        let update = load_embedded_asset!(assets, "sky_table_update.wesl");
        let build = load_embedded_asset!(assets, "sky_table_build.wesl");
        let pipeline = |name: &'static str, shader, layout, immediate_size| {
            cache.queue_compute_pipeline(ComputePipelineDescriptor {
                label: Some(name.into()),
                layout,
                shader,
                entry_point: Some(name.into()),
                immediate_size,
                ..Default::default()
            })
        };
        let pipelines = [
            pipeline("observe", update.clone(), vec![source_layout.clone()], 8),
            pipeline("publish", update, vec![source_layout.clone()], 8),
            pipeline(
                "build_sky_table_rows",
                build.clone(),
                vec![scene.clone(), build_layout.clone()],
                0,
            ),
            pipeline(
                "build_sky_table_marginal",
                build,
                vec![scene.clone(), build_layout.clone()],
                0,
            ),
        ];
        let (texture, view, group) = Self::allocate(device, cache, &build_layout, 1);
        Self {
            texture,
            view,
            side: 1,
            changes,
            commands,
            source_layout,
            build_layout,
            group,
            pipelines,
            compiled: None,
            source: None,
            ready: false,
        }
    }

    /// A zeroed table with `side` cells per face edge, its view, and the
    /// bind group that the build passes use.
    fn allocate(
        device: &RenderDevice,
        cache: &PipelineCache,
        build_layout: &BindGroupLayoutDescriptor,
        side: u32,
    ) -> (Texture, TextureView, BindGroup) {
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("solarik_sky_table"),
            size: Extent3d {
                width: side,
                height: texture_rows(side),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: FORMAT,
            usage: TextureUsages::STORAGE_BINDING
                | TextureUsages::TEXTURE_BINDING
                | TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let group = device.create_bind_group(
            "solarik_sky_table_build",
            &cache.get_bind_group_layout(build_layout),
            &BindGroupEntries::single(&view),
        );
        (texture, view, group)
    }

    /// Replaces the table by a zeroed one with `side` cells per face edge.
    fn resize(&mut self, device: &RenderDevice, cache: &PipelineCache, side: u32) {
        (self.texture, self.view, self.group) =
            Self::allocate(device, cache, &self.build_layout, side);
        self.side = side;
    }

    /// The bind group of the signature comparison for the sky image `image`.
    fn bind(
        &self,
        device: &RenderDevice,
        cache: &PipelineCache,
        image: &GpuImage,
        intensity: f32,
    ) -> Source {
        let mut desc = image.texture_view_descriptor.clone().unwrap_or_default();
        desc.dimension = Some(TextureViewDimension::D2Array);
        desc.array_layer_count = Some(6);
        desc.mip_level_count = Some(1);
        let texels = (image.texture.width() >> desc.base_mip_level).max(1);
        let groups = texels.div_ceil(8).min(64);
        let signatures = small_buffer(
            device,
            "solarik_sky_texel_signatures",
            6 * u64::from(groups).pow(2) * 8,
            BufferUsages::STORAGE,
        );
        let view = image.texture.create_view(&desc);
        let bindings = device.create_bind_group(
            "solarik_sky_source",
            &cache.get_bind_group_layout(&self.source_layout),
            &BindGroupEntries::sequential((
                &view,
                signatures.as_entire_binding(),
                self.changes.as_entire_binding(),
                self.commands.as_entire_binding(),
            )),
        );
        Source {
            key: (
                image.texture_view.id(),
                image.sampler.id(),
                intensity.to_bits(),
            ),
            groups,
            bindings,
        }
    }
}

fn small_buffer(
    device: &RenderDevice,
    label: &'static str,
    size: u64,
    usage: BufferUsages,
) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

pub(super) fn init(
    mut commands: Commands,
    device: Res<RenderDevice>,
    cache: Res<PipelineCache>,
    assets: Res<AssetServer>,
    scene: Res<RaytracingSceneBindings>,
) {
    commands.insert_resource(SkyTable::new(
        &device,
        &cache,
        &assets,
        &scene.bind_group_layout,
    ));
}

/// Makes the table describe the scene's sky of this frame.
pub(super) fn update(
    mut table: ResMut<SkyTable>,
    scene: Res<RaytracingSceneBindings>,
    device: Res<RenderDevice>,
    cache: Res<PipelineCache>,
    #[cfg(feature = "graphics_debug")] timer: Option<Res<super::graphics_debug::SkyPassTimer>>,
    #[cfg(feature = "graphics_debug")] frame: Res<bevy_diagnostic::FrameCount>,
    mut ctx: RenderContext,
) {
    table.ready = false;
    let (Some(scene_group), Some((image, intensity))) = (&scene.bind_group, &scene.environment)
    else {
        // No sky image: a table of one cell per face without light.
        if table.source.take().is_some() || table.side != 1 {
            table.resize(&device, &cache, 1);
        }
        table.ready = scene.bind_group.is_some();
        return;
    };
    let [Some(observe), Some(publish), Some(rows), Some(marginal)] =
        table.pipelines.map(|id| cache.get_compute_pipeline(id))
    else {
        return;
    };
    let key = (
        image.texture_view.id(),
        image.sampler.id(),
        intensity.to_bits(),
    );
    let new_binding = table.source.as_ref().is_none_or(|source| source.key != key);
    let compiled = [observe, publish, rows, marginal].map(ComputePipeline::id);
    let recompiled = table.compiled.replace(compiled) != Some(compiled);
    if new_binding {
        let base_level = image
            .texture_view_descriptor
            .as_ref()
            .map_or(0, |view| view.base_mip_level);
        let side = cells_per_edge(image.texture.width() >> base_level);
        if table.side != side {
            table.resize(&device, &cache, side);
        }
        table.source = Some(table.bind(&device, &cache, image, *intensity));
    }
    let Some(source) = &table.source else {
        return;
    };
    #[cfg(feature = "graphics_debug")]
    let timestamp_writes = timer.as_deref().map(|t| t.begin(frame.0));
    #[cfg(not(feature = "graphics_debug"))]
    let timestamp_writes = None;
    let publication = [
        u32::from(new_binding || recompiled),
        (6 * table.side).div_ceil(ROW_GROUP),
    ];
    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let mut pass = ctx
        .command_encoder()
        .begin_compute_pass(&ComputePassDescriptor {
            label: Some("solarik_sky_table"),
            timestamp_writes,
        });
    let span = diagnostics.time_span(&mut pass, "solarik_scene/sky_table");
    pass.set_bind_group(0, &source.bindings, &[]);
    pass.set_pipeline(observe);
    pass.set_immediates(0, bytemuck::bytes_of(&publication));
    pass.dispatch_workgroups(source.groups, source.groups, 6);
    pass.set_pipeline(publish);
    pass.set_immediates(0, bytemuck::bytes_of(&publication));
    pass.dispatch_workgroups(1, 1, 1);
    pass.set_bind_group(0, scene_group, &[]);
    pass.set_bind_group(1, &table.group, &[]);
    pass.set_pipeline(rows);
    pass.dispatch_workgroups_indirect(&table.commands, 0);
    pass.set_pipeline(marginal);
    pass.dispatch_workgroups_indirect(&table.commands, 12);
    span.end(&mut pass);
    drop(pass);
    table.ready = true;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_table_has_one_cell_per_texel_up_to_1024_per_face_edge() {
        assert_eq!(cells_per_edge(0), 1);
        assert_eq!(cells_per_edge(4), 4);
        assert_eq!(cells_per_edge(512), 512);
        assert_eq!(cells_per_edge(1024), 1024);
        assert_eq!(cells_per_edge(2048), 1024);
        assert_eq!(cells_per_edge(1500), 1024);
    }

    #[test]
    fn a_table_of_1024_cells_per_edge_takes_24_mib() {
        assert_eq!(texture_rows(1), 19);
        assert_eq!(table_bytes(1), 4 * 19);
        assert_eq!(table_bytes(512), 4 * 512 * (6 * 512 + 13));
        assert_eq!(table_bytes(1024), 25_219_072);
    }
}
