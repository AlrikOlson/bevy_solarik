use super::Pathtracer;
use bevy_camera::{CameraMainTextureUsages, NormalizedRenderTarget};
use bevy_ecs::{
    change_detection::DetectChanges,
    component::Component,
    entity::Entity,
    system::{Commands, Query, Res},
};
use bevy_image::ToExtents;
use bevy_math::{Mat4, UVec2, Vec4Swizzles};
use bevy_render::{
    camera::ExtractedCamera,
    render_resource::{
        Buffer, BufferInitDescriptor, BufferUsages, TextureDescriptor, TextureDimension,
        TextureFormat, TextureUsages, TextureView,
    },
    renderer::RenderDevice,
    view::{ExtractedView, RetainedViewEntity},
};
use bevy_transform::components::GlobalTransform;

// These values identify the rays contributing to the estimate. Exposure and the
// viewport's position on the output target do not change those rays.
#[derive(PartialEq)]
struct CameraState {
    owner: RetainedViewEntity,
    target: Option<NormalizedRenderTarget>,
    world_from_view: GlobalTransform,
    clip_from_view: Mat4,
}

#[derive(Component)]
pub struct PathtracerHistory {
    pub(super) view: TextureView,
    size: UVec2,
    seed: Option<u32>,
    modes: [Buffer; 2],
    #[cfg(feature = "graphics_debug")]
    pub(super) samples: u32,
    pub(super) reset_pending: bool,
    camera: CameraState,
}

impl PathtracerHistory {
    pub(super) fn sampling_uniform(&self) -> &Buffer {
        &self.modes[usize::from(self.reset_pending)]
    }

    /// Consume a pending reset only when a sample is actually recorded.
    pub(super) fn dispatch(&mut self, pass: &mut bevy_render::render_resource::ComputePass) {
        pass.dispatch_workgroups(self.size.x.div_ceil(8), self.size.y.div_ceil(8), 1);
        #[cfg(feature = "graphics_debug")]
        {
            self.samples = if self.reset_pending {
                1
            } else {
                self.samples.saturating_add(1)
            };
        }
        self.reset_pending = false;
    }
}

pub fn prepare_pathtracer_history(
    mut cameras: Query<(
        Entity,
        &Pathtracer,
        &ExtractedCamera,
        &ExtractedView,
        &mut CameraMainTextureUsages,
        Option<&crate::SolarikSamplingSeed>,
        Option<&mut PathtracerHistory>,
    )>,
    device: Res<RenderDevice>,
    mut commands: Commands,
) {
    for (entity, settings, camera, view, mut target_usages, sampling_seed, history) in &mut cameras
    {
        // Bevy allocates the shared HDR target from the extracted usage flags.
        target_usages.0.insert(TextureUsages::STORAGE_BINDING);
        let size = view.viewport.zw();
        let seed = sampling_seed.map(|s| s.offset());
        if size.min_element() == 0 {
            commands.entity(entity).remove::<PathtracerHistory>();
            continue;
        }
        let state = CameraState {
            owner: view.retained_view_entity,
            target: camera.target.clone(),
            world_from_view: view.world_from_view,
            clip_from_view: view.clip_from_view,
        };
        if let Some(mut history) = history
            && !device.is_changed()
            && history.size == size
            && history.seed == seed
        {
            history.reset_pending |= settings.reset || history.camera != state;
            history.camera = state;
            continue;
        }

        let texture = device.create_texture(&TextureDescriptor {
            label: Some("pathtracer_accumulation_texture"),
            size: size.to_extents(),
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba32Float,
            usage: if cfg!(feature = "graphics_debug") {
                TextureUsages::STORAGE_BINDING | TextureUsages::COPY_SRC
            } else {
                TextureUsages::STORAGE_BINDING
            },
            view_formats: &[],
        });
        let modes = [0u32, 1].map(|restart| {
            device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("pathtracer sampling uniform"),
                contents: bytemuck::cast_slice(&[restart, seed.unwrap_or(0)]),
                usage: BufferUsages::UNIFORM,
            })
        });
        commands.entity(entity).insert(PathtracerHistory {
            seed,
            modes,
            #[cfg(feature = "graphics_debug")]
            samples: 0,
            view: texture.create_view(&Default::default()),
            size,
            camera: state,
            reset_pending: true,
        });
    }
}
