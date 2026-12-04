//! Rendering of fog volumes.

use core::array;

use bevy_asset::{AssetId, AssetServer, Handle, load_embedded_asset};
use bevy_camera::{
    Camera3d,
    primitives::{Aabb, Frustum},
};
use bevy_color::ColorToComponents as _;
use bevy_derive::{Deref, DerefMut};
use bevy_ecs::{
    component::Component,
    entity::Entity,
    query::With,
    resource::Resource,
    system::{Commands, Local, Query, Res, ResMut},
};
use bevy_image::Image;
use bevy_light::{FogVolume, VolumetricFog, VolumetricLight};
use bevy_math::{Affine3A, Mat4, Vec3, vec4};
use bevy_mesh::{Mesh, MeshVertexBufferLayoutRef};
use bevy_render::{
    Extract,
    diagnostic::RecordDiagnostics,
    mesh::{RenderMesh, RenderMeshBufferInfo, allocator::MeshAllocator},
    render_asset::RenderAssets,
    render_resource::{
        BindGroupLayoutDescriptor, BindGroupLayoutEntries, BindingResource, BlendComponent,
        BlendFactor, BlendOperation, BlendState, CachedRenderPipelineId, ColorTargetState,
        ColorWrites, DynamicBindGroupEntries, DynamicUniformBuffer, Face, FragmentState, LoadOp,
        Operations, PipelineCache, PrimitiveState, RenderPassColorAttachment, RenderPassDescriptor,
        RenderPipelineDescriptor, SamplerBindingType, ShaderStages, ShaderType,
        SpecializedRenderPipeline, SpecializedRenderPipelines, StoreOp, TextureFormat,
        TextureSampleType, TextureUsages, VertexState,
        binding_types::{
            sampler, texture_3d, texture_depth_2d, texture_depth_2d_multisampled, uniform_buffer,
        },
    },
    renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery},
    sync_world::RenderEntity,
    texture::GpuImage,
    view::{ExtractedView, Msaa, ViewDepthStencilTexture, ViewTarget},
};
use bevy_shader::Shader;
use bevy_transform::components::GlobalTransform;
use bevy_utils::prelude::default;
use bitflags::bitflags;

use crate::{MeshPipelineViewLayoutKey, MeshPipelineViewLayouts, MeshViewBindGroup, ViewKeyCache};

use super::{
    FogAssets, FogScattering,
    light_grid::{FogPassTimestamps, GRID_FORMAT, GRID_SIDE, GridLayouts, ViewLightGrid},
};

bitflags! {
    /// Flags that describe the bind group layout used to render volumetric fog.
    #[derive(Clone, Copy, PartialEq)]
    struct VolumetricFogBindGroupLayoutKey: u8 {
        /// The framebuffer is multisampled.
        const MULTISAMPLED = 0x1;
        /// The volumetric fog has a 3D voxel density texture.
        const DENSITY_TEXTURE = 0x2;
    }
}

/// The total number of bind group layouts.
///
/// This is the total number of combinations of all
/// [`VolumetricFogBindGroupLayoutKey`] flags.
const VOLUMETRIC_FOG_BIND_GROUP_LAYOUT_COUNT: usize =
    VolumetricFogBindGroupLayoutKey::all().bits() as usize + 1;

/// A matrix that converts from local 1×1×1 space to UVW 3D density texture
/// space.
static UVW_FROM_LOCAL: Mat4 = Mat4::from_cols(
    vec4(1.0, 0.0, 0.0, 0.0),
    vec4(0.0, 1.0, 0.0, 0.0),
    vec4(0.0, 0.0, 1.0, 0.0),
    vec4(0.5, 0.5, 0.5, 1.0),
);

/// The GPU pipeline for the volumetric fog postprocessing effect.
#[derive(Resource)]
pub struct VolumetricFogPipeline {
    /// A reference to the shared set of mesh pipeline view layouts.
    mesh_view_layouts: MeshPipelineViewLayouts,

    /// All bind group layouts.
    ///
    /// Since there aren't too many of these, we precompile them all.
    volumetric_view_bind_group_layouts:
        [BindGroupLayoutDescriptor; VOLUMETRIC_FOG_BIND_GROUP_LAYOUT_COUNT],

    pub(super) grids: GridLayouts,

    // The shader asset handle.
    shader: Handle<Shader>,
}

/// Fog pipelines compatible with this view's output and bind group layout.
#[derive(Component, PartialEq, Eq)]
pub struct ViewVolumetricFogPipelines {
    view: FogViewKey,
    mode: FogScattering,
    // Rows distinguish absorbing and scattering media. Columns are indexed by FogDensity.
    variants: [[Option<FogPipelines>; 3]; 2],
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct FogPipelines {
    view: CachedRenderPipelineId,
    inject: Option<CachedRenderPipelineId>,
    scatter: Option<CachedRenderPipelineId>,
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
enum FogStage {
    Raymarched,
    Cached,
    Inject { second_order: bool },
    Scatter,
}

/// Identifies a single specialization of the volumetric fog shader.
#[derive(PartialEq, Eq, Hash, Clone)]
pub struct VolumetricFogPipelineKey {
    view: FogViewKey,
    density: FogDensity,
    stage: FogStage,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct FogViewKey {
    /// The layout of the view, which is needed for the raymarching.
    mesh_pipeline_view_key: MeshPipelineViewLayoutKey,

    /// The vertex buffer layout of the primitive.
    ///
    /// Both planes (used when the camera is inside the fog volume) and cubes
    /// (used when the camera is outside the fog volume) use identical vertex
    /// buffer layouts, so we only need one of them.
    vertex_buffer_layout: MeshVertexBufferLayoutRef,

    /// Texture format of the view target
    target_format: TextureFormat,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum FogDensity {
    Uniform,
    Textured,
    Sparse,
}

impl FogDensity {
    const ALL: [Self; 3] = [Self::Uniform, Self::Textured, Self::Sparse];

    fn from_image(image: Option<&GpuImage>) -> Self {
        match image {
            Some(image) if image.sparse_red_volume => Self::Sparse,
            Some(_) => Self::Textured,
            None => Self::Uniform,
        }
    }
}

/// The same as [`VolumetricFog`] and [`FogVolume`], but formatted for
/// the GPU.
///
/// See the documentation of those structures for more information on these
/// fields.
#[derive(ShaderType)]
pub struct VolumetricFogUniform {
    clip_from_local: Mat4,

    /// The transform from world space to 3D density texture UVW space.
    uvw_from_world: Mat4,
    world_from_uvw: Mat4,

    fog_color: Vec3,
    light_tint: Vec3,
    ambient_color: Vec3,
    ambient_intensity: f32,
    step_count: u32,

    grid_side: u32,

    absorption: f32,
    scattering: f32,
    density: f32,
    filter_mode: u32,
    density_texture_offset: Vec3,
    scattering_asymmetry: f32,
    light_intensity: f32,
    jitter_strength: f32,
}

/// Specifies the offset within the [`VolumetricFogUniformBuffer`] of the
/// [`VolumetricFogUniform`] for a specific view.
#[derive(Component, Deref, DerefMut)]
pub struct ViewVolumetricFog(Vec<ViewFogVolume>);

impl ViewVolumetricFog {
    pub(super) fn has_scattering(&self) -> bool {
        self.iter().any(|volume| volume.scattering)
    }
}

/// Information that the render world needs to maintain about each fog volume.
pub struct ViewFogVolume {
    /// The 3D voxel density texture for this volume, if present.
    density_texture: Option<AssetId<Image>>,
    /// The offset of this view's [`VolumetricFogUniform`] structure within the
    /// [`VolumetricFogUniformBuffer`].
    uniform_buffer_offset: u32,
    /// Draw the projected cube when its front faces survive near-plane clipping.
    use_hull: bool,
    scattering: bool,
}

/// The GPU buffer that stores the [`VolumetricFogUniform`] data.
#[derive(Resource, Default, Deref, DerefMut)]
pub struct VolumetricFogUniformBuffer(pub DynamicUniformBuffer<VolumetricFogUniform>);

pub fn init_volumetric_fog_pipeline(
    mut commands: Commands,
    mesh_view_layouts: Res<MeshPipelineViewLayouts>,
    asset_server: Res<AssetServer>,
    device: Res<RenderDevice>,
) {
    // Create the bind group layout entries common to all bind group
    // layouts.
    let base_bind_group_layout_entries = &BindGroupLayoutEntries::single(
        ShaderStages::VERTEX_FRAGMENT,
        // `volumetric_fog`
        uniform_buffer::<VolumetricFogUniform>(true),
    );

    // For every combination of `VolumetricFogBindGroupLayoutKey` bits,
    // create a bind group layout.
    let bind_group_layouts = array::from_fn(|bits| {
        let flags = VolumetricFogBindGroupLayoutKey::from_bits_retain(bits as u8);

        let mut bind_group_layout_entries = base_bind_group_layout_entries.to_vec();

        // `depth_texture`
        bind_group_layout_entries.extend_from_slice(&BindGroupLayoutEntries::with_indices(
            ShaderStages::FRAGMENT,
            ((
                1,
                if flags.contains(VolumetricFogBindGroupLayoutKey::MULTISAMPLED) {
                    texture_depth_2d_multisampled()
                } else {
                    texture_depth_2d()
                },
            ),),
        ));

        // `density_texture` and `density_sampler`
        if flags.contains(VolumetricFogBindGroupLayoutKey::DENSITY_TEXTURE) {
            bind_group_layout_entries.extend_from_slice(&BindGroupLayoutEntries::with_indices(
                ShaderStages::FRAGMENT,
                (
                    (2, texture_3d(TextureSampleType::Float { filterable: true })),
                    (3, sampler(SamplerBindingType::Filtering)),
                ),
            ));
        }

        // Create the bind group layout.
        let description = flags.bind_group_layout_description();
        BindGroupLayoutDescriptor::new(description, &bind_group_layout_entries)
    });

    commands.insert_resource(VolumetricFogPipeline {
        grids: GridLayouts::new(&device),
        mesh_view_layouts: mesh_view_layouts.clone(),
        volumetric_view_bind_group_layouts: bind_group_layouts,
        shader: load_embedded_asset!(asset_server.as_ref(), "volumetric_fog.wesl"),
    });
}

/// Extracts [`VolumetricFog`], [`FogVolume`], and [`VolumetricLight`]s
/// from the main world to the render world.
pub fn extract_volumetric_fog(
    mut commands: Commands,
    view_targets: Extract<Query<(RenderEntity, &VolumetricFog, Option<&FogScattering>)>>,
    fog_volumes: Extract<Query<(RenderEntity, &FogVolume, &GlobalTransform)>>,
    volumetric_lights: Extract<Query<(RenderEntity, &VolumetricLight)>>,
) {
    // A purely absorbing medium still obscures the background without a volumetric light.
    for (entity, volumetric_fog, scattering) in view_targets.iter() {
        commands
            .get_entity(entity)
            .expect("Volumetric fog entity wasn't synced.")
            .insert((*volumetric_fog, scattering.copied().unwrap_or_default()));
    }

    for (entity, fog_volume, fog_transform) in fog_volumes.iter() {
        commands
            .get_entity(entity)
            .expect("Fog volume entity wasn't synced.")
            .insert((*fog_volume).clone())
            .insert(*fog_transform);
    }

    for (entity, volumetric_light) in volumetric_lights.iter() {
        commands
            .get_entity(entity)
            .expect("Volumetric light entity wasn't synced.")
            .insert(*volumetric_light);
    }
}

pub(super) fn volumetric_fog(
    view: ViewQuery<(
        &ViewTarget,
        &ViewDepthStencilTexture,
        &ViewVolumetricFogPipelines,
        &ViewVolumetricFog,
        &MeshViewBindGroup,
        Option<&ViewLightGrid>,
        Option<&FogPassTimestamps>,
        &VolumetricFog,
        &Msaa,
    )>,
    pipeline_cache: Res<PipelineCache>,
    volumetric_lighting_pipeline: Res<VolumetricFogPipeline>,
    volumetric_lighting_uniform_buffers: Res<VolumetricFogUniformBuffer>,
    image_assets: Res<RenderAssets<GpuImage>>,
    mesh_allocator: Res<MeshAllocator>,
    fog_assets: Res<FogAssets>,
    render_meshes: Res<RenderAssets<RenderMesh>>,
    mut ctx: RenderContext,
) {
    let (
        view_target,
        view_depth_texture,
        view_volumetric_lighting_pipelines,
        view_fog_volumes,
        view_bind_group,
        grid,
        timer,
        _,
        msaa,
    ) = view.into_inner();

    let Some(volumetric_lighting_uniform_buffer_binding) =
        volumetric_lighting_uniform_buffers.binding()
    else {
        return;
    };
    let Some(depth_view) = view_depth_texture
        .attachment
        .depth_stencil_views()
        .depth_only_view()
    else {
        return;
    };
    let timer = timer.filter(|_| view_fog_volumes.len() == 1);

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let time_span = diagnostics.time_span(ctx.command_encoder(), "volumetric_lighting");

    let command_encoder = ctx.command_encoder();
    command_encoder.push_debug_group("volumetric_lighting");

    for view_fog_volume in view_fog_volumes.iter() {
        // If the camera is outside the fog volume, pick the cube mesh;
        // otherwise, pick the plane mesh. In the latter case we'll be
        // effectively rendering a full-screen quad.
        let mesh_handle = if view_fog_volume.use_hull {
            fog_assets.cube_mesh.clone()
        } else {
            fog_assets.plane_mesh.clone()
        };

        let Some(vertex_buffer_slice) = mesh_allocator.mesh_vertex_slice(&mesh_handle.id()) else {
            continue;
        };

        let density_image = view_fog_volume
            .density_texture
            .and_then(|density_texture| image_assets.get(density_texture));

        // Both textured variants produce the same pixels. Keep drawing with a ready variant
        // while a live density edit requests a different one.
        let variants =
            &view_volumetric_lighting_pipelines.variants[usize::from(view_fog_volume.scattering)];
        let density = FogDensity::from_image(density_image);
        let fallback = match density {
            FogDensity::Textured => variants[FogDensity::Sparse as usize],
            FogDensity::Sparse => variants[FogDensity::Textured as usize],
            FogDensity::Uniform => None,
        };
        let choices = [variants[density as usize], fallback];
        let ready = |id| pipeline_cache.get_render_pipeline(id);
        let Some((ids, pipeline, inject, scatter)) =
            choices.into_iter().flatten().find_map(|ids| {
                let pipeline = ready(ids.view)?;
                let inject = ids.inject.and_then(ready);
                let scatter = ids.scatter.and_then(ready);
                (ids.inject.is_none() || inject.is_some()).then_some(())?;
                (ids.scatter.is_none() || scatter.is_some())
                    .then_some((ids, pipeline, inject, scatter))
            })
        else {
            continue;
        };
        if ids.inject.is_some() && grid.is_none() {
            continue;
        }

        // This should always succeed, but if the asset was unloaded don't
        // panic.
        let Some(render_mesh) = render_meshes.get(&mesh_handle) else {
            continue;
        };

        // Create the bind group for the view.
        //
        // TODO: Cache this.

        let mut bind_group_layout_key = VolumetricFogBindGroupLayoutKey::empty();
        bind_group_layout_key.set(
            VolumetricFogBindGroupLayoutKey::MULTISAMPLED,
            !matches!(*msaa, Msaa::Off),
        );

        // Create the bind group entries. The ones relating to the density
        // texture will only be filled in if that texture is present.
        let mut bind_group_entries = DynamicBindGroupEntries::sequential((
            volumetric_lighting_uniform_buffer_binding.clone(),
            BindingResource::TextureView(depth_view),
        ));
        if let Some(density_image) = density_image {
            bind_group_layout_key.insert(VolumetricFogBindGroupLayoutKey::DENSITY_TEXTURE);
            bind_group_entries = bind_group_entries.extend_sequential((
                BindingResource::TextureView(&density_image.texture_view),
                BindingResource::Sampler(&density_image.sampler),
            ));
        }

        let volumetric_view_bind_group_layout = &volumetric_lighting_pipeline
            .volumetric_view_bind_group_layouts[bind_group_layout_key.bits() as usize];

        let volumetric_view_bind_group = ctx.render_device().create_bind_group(
            None,
            &pipeline_cache.get_bind_group_layout(volumetric_view_bind_group_layout),
            &bind_group_entries,
        );

        if view_fog_volume.scattering
            && let Some(inject) = inject
        {
            grid.unwrap().illuminate(
                &mut ctx,
                inject,
                scatter,
                view_bind_group,
                &volumetric_view_bind_group,
                view_fog_volume.uniform_buffer_offset,
                timer,
            );
        }

        let render_pass_descriptor = RenderPassDescriptor {
            label: Some("volumetric lighting pass"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: view_target.main_texture_view(),
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: timer.and_then(|t| t.pair(0)),
            occlusion_query_set: None,
            multiview_mask: None,
        };

        let command_encoder = ctx.command_encoder();
        let mut render_pass = command_encoder.begin_render_pass(&render_pass_descriptor);

        render_pass.set_vertex_buffer(0, *vertex_buffer_slice.buffer.slice(..));
        render_pass.set_pipeline(pipeline);

        render_pass.set_bind_group(0, &view_bind_group.main, &view_bind_group.main_offsets);
        render_pass.set_bind_group(
            1,
            &volumetric_view_bind_group,
            &[view_fog_volume.uniform_buffer_offset],
        );

        if let Some(grid) = grid
            && ids.inject.is_some()
        {
            render_pass.set_bind_group(2, &grid.sampled, &[]);
        }

        // Draw elements or arrays, as appropriate.
        match &render_mesh.buffer_info {
            RenderMeshBufferInfo::Indexed {
                index_format,
                count,
            } => {
                let Some(index_buffer_slice) = mesh_allocator.mesh_index_slice(&mesh_handle.id())
                else {
                    continue;
                };

                render_pass.set_index_buffer(*index_buffer_slice.buffer.slice(..), *index_format);
                render_pass.draw_indexed(
                    index_buffer_slice.range.start..(index_buffer_slice.range.start + count),
                    vertex_buffer_slice.range.start as i32,
                    0..1,
                );
            }
            RenderMeshBufferInfo::NonIndexed => {
                render_pass.draw(vertex_buffer_slice.range, 0..1);
            }
        }
    }

    ctx.command_encoder().pop_debug_group();
    time_span.end(ctx.command_encoder());
}

impl SpecializedRenderPipeline for VolumetricFogPipeline {
    type Key = VolumetricFogPipelineKey;

    fn specialize(&self, key: Self::Key) -> RenderPipelineDescriptor {
        // We always use hardware 2x2 filtering for sampling the shadow map; the
        // more accurate versions with percentage-closer filtering aren't worth
        // the overhead.
        let mut shader_defs = vec!["SHADOW_FILTER_METHOD_HARDWARE_2X2".into()];

        // We need a separate layout for MSAA and non-MSAA, as well as one for
        // the presence or absence of the density texture.
        let mut bind_group_layout_key = VolumetricFogBindGroupLayoutKey::empty();
        bind_group_layout_key.set(
            VolumetricFogBindGroupLayoutKey::MULTISAMPLED,
            key.view
                .mesh_pipeline_view_key
                .contains(MeshPipelineViewLayoutKey::MULTISAMPLED),
        );
        bind_group_layout_key.set(
            VolumetricFogBindGroupLayoutKey::DENSITY_TEXTURE,
            key.density != FogDensity::Uniform,
        );

        let volumetric_view_bind_group_layout =
            self.volumetric_view_bind_group_layouts[bind_group_layout_key.bits() as usize].clone();

        // Both the cube and plane have the same vertex layout, so we don't need
        // to distinguish between the two.
        let vertex_format = key
            .view
            .vertex_buffer_layout
            .0
            .get_layout(&[Mesh::ATTRIBUTE_POSITION.at_shader_location(0)])
            .expect("Failed to get vertex layout for volumetric fog hull");

        if key
            .view
            .mesh_pipeline_view_key
            .contains(MeshPipelineViewLayoutKey::MULTISAMPLED)
        {
            shader_defs.push("MULTISAMPLED".into());
        }

        if key
            .view
            .mesh_pipeline_view_key
            .contains(MeshPipelineViewLayoutKey::ATMOSPHERE)
        {
            shader_defs.push("ATMOSPHERE".into());
        }

        if key.density != FogDensity::Uniform {
            shader_defs.push("DENSITY_TEXTURE".into());
        }
        if key.density == FogDensity::Sparse {
            shader_defs.push("SPARSE_FOG".into());
        }

        let layout = self
            .mesh_view_layouts
            .get_view_layout(key.view.mesh_pipeline_view_key);
        let mut layout = vec![layout.main_layout, volumetric_view_bind_group_layout];
        let vertex_entry = match key.stage {
            FogStage::Raymarched | FogStage::Cached => "vertex",
            _ => "grid_vertex",
        };
        let fragment_entry = match key.stage {
            FogStage::Raymarched => {
                shader_defs.push("FOG_EYE".into());
                "fragment"
            }
            FogStage::Cached => {
                shader_defs.push("FOG_EYE".into());
                shader_defs.push("CACHED_FOG".into());
                layout.push(self.grids.sampled.clone());
                "fragment"
            }
            FogStage::Inject { second_order } => {
                shader_defs.push("FOG_INJECTION".into());
                layout.push(self.grids.emitters.clone());
                if second_order {
                    shader_defs.push("SECOND_ORDER".into());
                }
                "inject"
            }
            FogStage::Scatter => {
                shader_defs.push("FOG_SCATTER".into());
                layout.push(self.grids.scatter.clone());
                "scatter"
            }
        };

        let targets = match key.stage {
            FogStage::Inject { second_order } => {
                vec![Some(GRID_FORMAT.into()); 1 + usize::from(second_order)]
            }
            FogStage::Scatter => vec![Some(GRID_FORMAT.into())],
            _ => vec![Some(ColorTargetState {
                format: key.view.target_format,
                blend: Some(BlendState {
                    color: BlendComponent {
                        src_factor: BlendFactor::One,
                        dst_factor: BlendFactor::OneMinusSrcAlpha,
                        operation: BlendOperation::Add,
                    },
                    alpha: BlendComponent {
                        src_factor: BlendFactor::Zero,
                        dst_factor: BlendFactor::One,
                        operation: BlendOperation::Add,
                    },
                }),
                write_mask: ColorWrites::ALL,
            })],
        };
        let draws_hull = matches!(key.stage, FogStage::Cached | FogStage::Raymarched);
        RenderPipelineDescriptor {
            label: Some(format!("volumetric fog {fragment_entry}").into()),
            layout,
            vertex: VertexState {
                shader: self.shader.clone(),
                shader_defs: shader_defs.clone(),
                entry_point: Some(vertex_entry.into()),
                buffers: if draws_hull {
                    vec![vertex_format]
                } else {
                    vec![]
                },
                ..default()
            },
            primitive: PrimitiveState {
                cull_mode: draws_hull.then_some(Face::Back),
                ..default()
            },
            fragment: Some(FragmentState {
                shader: self.shader.clone(),
                shader_defs,
                entry_point: Some(fragment_entry.into()),
                targets,
                ..default()
            }),
            ..default()
        }
    }
}

/// Prepare the densities present in the scene when a camera opts into fog. A volume can
/// become visible or gain density without a new shader compilation on that frame.
pub fn prepare_volumetric_fog_pipelines(
    mut commands: Commands,
    pipeline_cache: Res<PipelineCache>,
    mut pipelines: ResMut<SpecializedRenderPipelines<VolumetricFogPipeline>>,
    fog_pipeline: Res<VolumetricFogPipeline>,
    fog_assets: Res<FogAssets>,
    view_targets: Query<
        (
            Entity,
            &ExtractedView,
            &FogScattering,
            Option<&ViewVolumetricFogPipelines>,
        ),
        With<VolumetricFog>,
    >,
    volumes: Query<&FogVolume>,
    meshes: Res<RenderAssets<RenderMesh>>,
    view_key_cache: Res<ViewKeyCache>,
    images: Res<RenderAssets<GpuImage>>,
) {
    if view_targets.is_empty() || volumes.is_empty() {
        return;
    }
    let Some(mesh) = meshes.get(&fog_assets.plane_mesh) else {
        return;
    };
    let mut requested = [[false; 3]; 2];
    for volume in &volumes {
        if volume.absorption + volume.scattering <= 0.0 {
            continue;
        }
        let image = volume
            .density_texture
            .as_ref()
            .and_then(|h| images.get(h.id()));
        requested[usize::from(volume.scattering > 0.0)][FogDensity::from_image(image) as usize] =
            true;
    }
    for (entity, view, &mode, previous) in &view_targets {
        let Some(mesh_key) = view_key_cache.get(&view.retained_view_entity) else {
            continue;
        };
        let view = FogViewKey {
            mesh_pipeline_view_key: (*mesh_key).into(),
            vertex_buffer_layout: mesh.layout.clone(),
            target_format: view.target_format,
        };
        let mut variants = previous
            .filter(|old| old.view == view && old.mode == mode)
            .map_or([[None; 3]; 2], |old| old.variants);
        let mut specialize = |density, stage| {
            pipelines.specialize(
                &pipeline_cache,
                &fog_pipeline,
                VolumetricFogPipelineKey {
                    view: view.clone(),
                    density,
                    stage,
                },
            )
        };
        for (scattering, row) in requested.iter().enumerate() {
            let cached = scattering == 1 && mode != FogScattering::Raymarched;
            let second_order = mode == FogScattering::SecondOrder;
            for density in FogDensity::ALL {
                let slot = &mut variants[scattering][density as usize];
                if !row[density as usize] || slot.is_some() {
                    continue;
                }
                // Sparse skipping only specializes the eye march. The grid samples both
                // kinds of textured fields with the same shader and bind group.
                let grid_density = if density == FogDensity::Sparse {
                    FogDensity::Textured
                } else {
                    density
                };
                *slot = Some(FogPipelines {
                    view: specialize(
                        density,
                        if cached {
                            FogStage::Cached
                        } else {
                            FogStage::Raymarched
                        },
                    ),
                    inject: cached
                        .then(|| specialize(grid_density, FogStage::Inject { second_order })),
                    scatter: (cached && second_order)
                        .then(|| specialize(grid_density, FogStage::Scatter)),
                });
            }
        }
        let next = ViewVolumetricFogPipelines {
            view,
            mode,
            variants,
        };
        if previous != Some(&next) {
            commands.entity(entity).insert(next);
        }
    }
}

/// A system that converts [`VolumetricFog`] into [`VolumetricFogUniform`]s.
pub fn prepare_volumetric_fog_uniforms(
    mut commands: Commands,
    mut volumetric_lighting_uniform_buffer: ResMut<VolumetricFogUniformBuffer>,
    images: Res<RenderAssets<GpuImage>>,
    view_targets: Query<(Entity, &ExtractedView, &VolumetricFog, Option<&Frustum>)>,
    fog_volumes: Query<(Entity, &FogVolume, &GlobalTransform)>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    mut local_from_world_matrices: Local<Vec<Affine3A>>,
) {
    if view_targets.is_empty() {
        return;
    }
    if fog_volumes.is_empty() {
        for (view, _, _, _) in &view_targets {
            commands.entity(view).remove::<ViewVolumetricFog>();
        }
        return;
    }
    // Do this up front to avoid O(n^2) matrix inversion.
    local_from_world_matrices.clear();
    for (_, _, fog_transform) in fog_volumes.iter() {
        let affine = fog_transform.affine();
        local_from_world_matrices.push(if affine.matrix3.determinant() != 0.0 {
            affine.inverse()
        } else {
            Affine3A::NAN
        });
    }

    let uniform_count = view_targets.iter().len() * local_from_world_matrices.len();

    let Some(mut writer) =
        volumetric_lighting_uniform_buffer.get_writer(uniform_count, &render_device, &render_queue)
    else {
        return;
    };

    let bounds = Aabb::from_min_max(Vec3::splat(-0.5), Vec3::splat(0.5));
    for (view_entity, extracted_view, volumetric_fog, frustum) in view_targets.iter() {
        let view_from_world = extracted_view.world_from_view.affine().inverse();
        let near_z = extracted_view
            .clip_from_view
            .inverse()
            .project_point3(Vec3::Z)
            .z;

        let mut view_fog_volumes = vec![];

        for ((_, fog_volume, transform), local_from_world) in
            fog_volumes.iter().zip(local_from_world_matrices.iter())
        {
            if fog_volume.density_factor <= 0.0
                || fog_volume.absorption + fog_volume.scattering <= 0.0
            {
                continue;
            }
            let world_from_local = transform.affine();
            // A medium between the eye and its near plane can still scatter into view.
            if !local_from_world.is_finite()
                || frustum
                    .is_some_and(|f| !f.intersects_obb(&bounds, &world_from_local, false, false))
            {
                continue;
            }
            let view_from_local = view_from_world * world_from_local;

            // Clipping the cube's front faces can leave a hole even when the eye is just
            // outside the medium. A fullscreen quad lets the shader clip those rays itself.
            let axes = view_from_local.matrix3;
            let radius_z = 0.5 * (axes.x_axis.z.abs() + axes.y_axis.z.abs() + axes.z_axis.z.abs());
            let center_z = view_from_local.translation.z;
            if center_z - radius_z >= 0.0 {
                continue;
            }
            let use_hull = center_z + radius_z < near_z;
            let hull_clip_from_local = if use_hull {
                extracted_view.clip_from_view * Mat4::from(view_from_local)
            } else {
                Mat4::from_translation(Vec3::Z)
            };

            let world_from_uvw =
                Mat4::from(world_from_local) * Mat4::from_translation(Vec3::splat(-0.5));

            // Write out our uniform.
            let uniform_buffer_offset = writer.write(&VolumetricFogUniform {
                clip_from_local: hull_clip_from_local,
                uvw_from_world: UVW_FROM_LOCAL * *local_from_world,
                world_from_uvw,
                fog_color: fog_volume.fog_color.to_linear().to_vec3(),
                light_tint: fog_volume.light_tint.to_linear().to_vec3(),
                ambient_color: volumetric_fog.ambient_color.to_linear().to_vec3(),
                ambient_intensity: volumetric_fog.ambient_intensity,
                step_count: volumetric_fog.step_count,
                grid_side: GRID_SIDE,
                absorption: fog_volume.absorption,
                scattering: fog_volume.scattering,
                density: fog_volume.density_factor,
                filter_mode: fog_volume
                    .density_texture
                    .as_ref()
                    .and_then(|h| images.get(h.id()))
                    .map_or(0, GpuImage::volume_filter_mode),
                density_texture_offset: fog_volume.density_texture_offset,
                scattering_asymmetry: fog_volume.scattering_asymmetry,
                light_intensity: fog_volume.light_intensity,
                jitter_strength: volumetric_fog.jitter,
            });

            view_fog_volumes.push(ViewFogVolume {
                uniform_buffer_offset,
                use_hull,
                scattering: fog_volume.scattering > 0.0,
                density_texture: fog_volume.density_texture.as_ref().map(Handle::id),
            });
        }

        commands
            .entity(view_entity)
            .insert(ViewVolumetricFog(view_fog_volumes));
    }
}

/// A system that marks all view depth textures as readable in shaders.
///
/// The volumetric lighting pass needs to do this, and it doesn't happen by
/// default.
pub fn prepare_view_depth_textures_for_volumetric_fog(
    mut view_targets: Query<&mut Camera3d, With<VolumetricFog>>,
) {
    for mut camera in &mut view_targets {
        let sampled = TextureUsages::TEXTURE_BINDING.bits();
        if camera.depth_texture_usages.0 & sampled == 0 {
            camera.depth_texture_usages.0 |= sampled;
        }
    }
}

impl VolumetricFogBindGroupLayoutKey {
    /// Creates an appropriate debug description for the bind group layout with
    /// these flags.
    fn bind_group_layout_description(&self) -> String {
        if self.is_empty() {
            return "volumetric lighting view bind group layout".to_owned();
        }

        format!(
            "volumetric lighting view bind group layout ({})",
            self.iter()
                .filter_map(|flag| {
                    if flag == VolumetricFogBindGroupLayoutKey::DENSITY_TEXTURE {
                        Some("density texture")
                    } else if flag == VolumetricFogBindGroupLayoutKey::MULTISAMPLED {
                        Some("multisampled")
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>()
                .join(", ")
        )
    }
}
