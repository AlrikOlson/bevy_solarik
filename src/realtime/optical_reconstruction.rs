//! Schedule native optical paths, rough endpoint lighting and camera composition.
//! A view reuses a bounded number of scanlines for its two optical endpoints.
use super::view_pipelines::{DeferredPipeline, ScenePipelines};
use crate::scene::{RayScenePipelineKey, RaySceneVariant};
use bevy_math::UVec2;
use bevy_render::{
    render_resource::{
        BindGroup, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries,
        ComputePass, ComputePipeline, ComputePipelineDescriptor, Extent3d, PipelineCache,
        ShaderStages, StorageTextureAccess, TextureDescriptor, TextureDimension, TextureFormat,
        TextureSampleType, TextureUsages,
        binding_types::{
            texture_2d, texture_2d_array, texture_storage_2d, texture_storage_2d_array,
        },
    },
    renderer::RenderDevice,
};
use std::sync::OnceLock;

// Dispatch a complete view when it fits. Larger targets reuse the same scratch
// after each group-aligned band has published its pixels.
const MAX_PATH_PIXELS: u32 = 2_097_152;
fn band_height(size: UVec2) -> u32 {
    let rows = MAX_PATH_PIXELS / size.x.max(1);
    if size.y <= rows {
        size.y.max(1)
    } else {
        (rows / 64).max(1) * 64
    }
}
const LAYERS_PER_ENDPOINT: u32 = 7;

pub(super) struct Sampling {
    pub geometry: u32,
    pub lighting: u32,
}

impl Sampling {
    pub fn new(native_width: u32, variant: RayScenePipelineKey) -> Self {
        let geometry = if variant.geometry == RaySceneVariant::UntexturedTriangles {
            native_width
        } else {
            1
        };
        Self {
            geometry,
            lighting: native_width,
        }
    }
}

pub(super) struct Pipelines {
    record_layout: BindGroupLayoutDescriptor,
    subdivision_layout: BindGroupLayoutDescriptor,
    refine_layout: BindGroupLayoutDescriptor,
    light_layout: BindGroupLayoutDescriptor,
    filter_layout: BindGroupLayoutDescriptor,
    compose_layout: BindGroupLayoutDescriptor,
    stages: [ScenePipelines; 9],
}

pub(super) struct Scratch {
    record: BindGroup,
    subdivide: BindGroup,
    refine: BindGroup,
    light: BindGroup,
    rows: BindGroup,
    columns: BindGroup,
    compose: BindGroup,
}

impl Pipelines {
    pub fn new(
        mut descriptor: impl FnMut(
            &'static str,
            &BindGroupLayoutDescriptor,
        ) -> ComputePipelineDescriptor,
    ) -> Self {
        let write = StorageTextureAccess::WriteOnly;
        let compute = ShaderStages::COMPUTE;
        let record_layout = BindGroupLayoutDescriptor::new(
            "solarik_optical_record",
            &BindGroupLayoutEntries::with_indices(
                compute,
                (
                    (
                        0,
                        texture_storage_2d_array(TextureFormat::Rgba32Uint, write),
                    ),
                    (
                        4,
                        texture_storage_2d_array(TextureFormat::Rgba32Uint, write),
                    ),
                ),
            ),
        );
        let subdivision_layout = BindGroupLayoutDescriptor::new(
            "solarik_optical_subdivision",
            &BindGroupLayoutEntries::with_indices(
                compute,
                (
                    (
                        0,
                        texture_storage_2d_array(TextureFormat::Rgba32Uint, write),
                    ),
                    (5, texture_2d_array(TextureSampleType::Uint)),
                    (8, texture_storage_2d(TextureFormat::R32Uint, write)),
                ),
            ),
        );
        let refine_layout = BindGroupLayoutDescriptor::new(
            "solarik_optical_refine",
            &BindGroupLayoutEntries::with_indices(
                compute,
                (
                    (
                        0,
                        texture_storage_2d_array(TextureFormat::Rgba32Uint, write),
                    ),
                    (5, texture_2d_array(TextureSampleType::Uint)),
                    (9, texture_2d(TextureSampleType::Uint)),
                ),
            ),
        );
        let light_layout = BindGroupLayoutDescriptor::new(
            "solarik_optical_light",
            &BindGroupLayoutEntries::with_indices(
                compute,
                (
                    (1, texture_2d_array(TextureSampleType::Uint)),
                    (
                        2,
                        texture_storage_2d_array(TextureFormat::Rgba32Float, write),
                    ),
                    (
                        6,
                        texture_storage_2d_array(TextureFormat::Rgba32Float, write),
                    ),
                ),
            ),
        );
        let filter_layout = BindGroupLayoutDescriptor::new(
            "solarik_optical_filter",
            &BindGroupLayoutEntries::with_indices(
                compute,
                (
                    (1, texture_2d_array(TextureSampleType::Uint)),
                    (
                        2,
                        texture_storage_2d_array(TextureFormat::Rgba32Float, write),
                    ),
                    (
                        7,
                        texture_2d_array(TextureSampleType::Float { filterable: false }),
                    ),
                ),
            ),
        );
        let compose_layout = BindGroupLayoutDescriptor::new(
            "solarik_optical_compose",
            &BindGroupLayoutEntries::with_indices(
                compute,
                (
                    (1, texture_2d_array(TextureSampleType::Uint)),
                    (
                        3,
                        texture_2d_array(TextureSampleType::Float { filterable: false }),
                    ),
                ),
            ),
        );
        let stages = [
            ("record_paths", &record_layout),
            ("subdivide_paths", &subdivision_layout),
            ("refine_paths", &refine_layout),
            ("shade_cells", &light_layout),
            ("filter_rows", &filter_layout),
            ("filter_columns", &filter_layout),
            ("shade_edges", &light_layout),
            ("compose_paths", &compose_layout),
            ("reconstruct_paths", &compose_layout),
        ]
        .map(|(entry, layout)| {
            let mut d = descriptor(entry, layout);
            d.immediate_size = 28;
            ScenePipelines::new(DeferredPipeline::new(d))
        });
        Self {
            record_layout,
            subdivision_layout,
            refine_layout,
            light_layout,
            filter_layout,
            compose_layout,
            stages,
        }
    }

    pub fn selected<'a>(
        &self,
        cache: &'a PipelineCache,
        variant: RayScenePipelineKey,
    ) -> Option<[&'a ComputePipeline; 9]> {
        let [
            record,
            subdivide,
            refine,
            light,
            rows,
            columns,
            edges,
            compose,
            reconstruct,
        ] = self
            .stages
            .each_ref()
            .map(|stage| cache.get_compute_pipeline(stage.select(variant).id(cache)));
        Some([
            record?,
            subdivide?,
            refine?,
            light?,
            rows?,
            columns?,
            edges?,
            compose?,
            reconstruct?,
        ])
    }

    fn scratch(&self, device: &RenderDevice, cache: &PipelineCache, size: UVec2) -> Scratch {
        let texture = |label, format, layers, spacing: u32| {
            device
                .create_texture(&TextureDescriptor {
                    label: Some(label),
                    size: Extent3d {
                        width: size.x.div_ceil(spacing),
                        height: band_height(size).div_ceil(spacing),
                        depth_or_array_layers: layers,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format,
                    usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let paths = texture(
            "solarik_view_optical_paths",
            TextureFormat::Rgba32Uint,
            2 * LAYERS_PER_ENDPOINT,
            1,
        );
        let samples = texture(
            "solarik_view_optical_scattering",
            TextureFormat::Rgba32Float,
            2,
            1,
        );
        let raw = texture(
            "solarik_optical_raw_receivers",
            TextureFormat::Rgba32Float,
            2,
            2,
        );
        let row_samples = texture(
            "solarik_optical_filtered_rows",
            TextureFormat::Rgba32Float,
            2,
            2,
        );
        let fine = texture(
            "solarik_optical_fine_coverage",
            TextureFormat::R32Uint,
            1,
            2,
        );
        let topology = texture("solarik_optical_topology", TextureFormat::Rgba32Uint, 4, 2);
        Scratch {
            record: device.create_bind_group(
                "solarik_optical_path_writer",
                &cache.get_bind_group_layout(&self.record_layout),
                &BindGroupEntries::with_indices(((0, &paths), (4, &topology))),
            ),
            subdivide: device.create_bind_group(
                "solarik_optical_subdivision",
                &cache.get_bind_group_layout(&self.subdivision_layout),
                &BindGroupEntries::with_indices(((0, &paths), (5, &topology), (8, &fine))),
            ),
            refine: device.create_bind_group(
                "solarik_optical_refinement",
                &cache.get_bind_group_layout(&self.refine_layout),
                &BindGroupEntries::with_indices(((0, &paths), (5, &topology), (9, &fine))),
            ),
            light: device.create_bind_group(
                "solarik_optical_scattering_writer",
                &cache.get_bind_group_layout(&self.light_layout),
                &BindGroupEntries::with_indices(((1, &paths), (2, &samples), (6, &raw))),
            ),
            rows: device.create_bind_group(
                "solarik_optical_receiver_rows",
                &cache.get_bind_group_layout(&self.filter_layout),
                &BindGroupEntries::with_indices(((1, &paths), (2, &row_samples), (7, &raw))),
            ),
            columns: device.create_bind_group(
                "solarik_optical_receiver_columns",
                &cache.get_bind_group_layout(&self.filter_layout),
                &BindGroupEntries::with_indices(((1, &paths), (2, &samples), (7, &row_samples))),
            ),
            compose: device.create_bind_group(
                "solarik_optical_composition",
                &cache.get_bind_group_layout(&self.compose_layout),
                &BindGroupEntries::with_indices(((1, &paths), (3, &samples))),
            ),
        }
    }

    pub fn encode(
        &self,
        pass: &mut ComputePass,
        stages: [&ComputePipeline; 9],
        storage: &OnceLock<Scratch>,
        device: &RenderDevice,
        cache: &PipelineCache,
        size: UVec2,
        sampling: &Sampling,
        constants: [u32; 4],
    ) {
        let scratch = storage.get_or_init(|| self.scratch(device, cache, size));
        let [
            record,
            subdivide,
            refine,
            light,
            rows,
            columns,
            edges,
            compose,
            reconstruct,
        ] = stages;
        let geometry_width = sampling.geometry;
        let stride = sampling.lighting;
        let height = band_height(size);
        for y in (0..size.y).step_by(height as usize) {
            let x_groups = size.x.div_ceil(8);
            let y_groups = (size.y - y).min(height).div_ceil(8);
            let [index, flags, frame, radius] = constants;
            let band = [index, flags, frame, radius, y, geometry_width, stride];
            pass.set_pipeline(record);
            pass.set_bind_group(2, &scratch.record, &[]);
            pass.set_immediates(0, bytemuck::cast_slice(&band));
            pass.dispatch_workgroups(
                x_groups.div_ceil(geometry_width),
                y_groups.div_ceil(geometry_width),
                1,
            );
            if geometry_width > 2 {
                pass.set_pipeline(subdivide);
                pass.set_bind_group(2, &scratch.subdivide, &[]);
                pass.set_immediates(0, bytemuck::cast_slice(&band));
                pass.dispatch_workgroups(x_groups.div_ceil(4), y_groups.div_ceil(4), 1);
            }
            if geometry_width > 1 {
                pass.set_pipeline(refine);
                pass.set_bind_group(2, &scratch.refine, &[]);
                pass.set_immediates(0, bytemuck::cast_slice(&band));
                pass.dispatch_workgroups(x_groups.div_ceil(2), y_groups.div_ceil(2), 1);
            }

            pass.set_pipeline(light);
            pass.set_bind_group(2, &scratch.light, &[]);
            pass.set_immediates(0, bytemuck::cast_slice(&band));
            // Wide-angle shading interleaves neighboring 8x8 groups.
            let alignment = if stride == 1 { 2 } else { 1 };
            pass.dispatch_workgroups(
                x_groups.div_ceil(stride).next_multiple_of(alignment),
                y_groups.div_ceil(stride).next_multiple_of(alignment),
                1,
            );
            if stride > 1 {
                for (stage, group) in [(rows, &scratch.rows), (columns, &scratch.columns)] {
                    pass.set_pipeline(stage);
                    pass.set_bind_group(2, group, &[]);
                    pass.set_immediates(0, bytemuck::cast_slice(&band));
                    pass.dispatch_workgroups(
                        x_groups.div_ceil(stride),
                        y_groups.div_ceil(stride),
                        2,
                    );
                }
                pass.set_pipeline(edges);
                pass.set_bind_group(2, &scratch.light, &[]);
                pass.set_immediates(0, bytemuck::cast_slice(&band));
                pass.dispatch_workgroups(x_groups.div_ceil(2), y_groups.div_ceil(2), 1);
            }
            pass.set_pipeline(compose);
            pass.set_bind_group(2, &scratch.compose, &[]);
            pass.set_immediates(0, bytemuck::cast_slice(&band));
            pass.dispatch_workgroups(x_groups, y_groups, 1);
            if geometry_width > 1 {
                pass.set_pipeline(reconstruct);
                let mut level = band;
                while level[5] >= 2 {
                    pass.set_immediates(0, bytemuck::cast_slice(&level));
                    let spacing = level[5] / 2;
                    pass.dispatch_workgroups(
                        x_groups.div_ceil(spacing),
                        y_groups.div_ceil(spacing),
                        1,
                    );
                    level[5] /= 2;
                }
            }
        }
    }
}
