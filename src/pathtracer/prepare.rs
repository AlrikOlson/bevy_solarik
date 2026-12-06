use super::{Pathtracer, PathtracerSamplesPerFrame};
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
    batch: u32,
    #[cfg(feature = "graphics_debug")]
    pub(super) samples: u32,
    #[cfg(feature = "graphics_debug")]
    probes: Option<super::probes::ProbeList>,
    pub(super) reset_pending: bool,
    pub(super) fog_revision: u64,
    camera: CameraState,
}

impl PathtracerHistory {
    pub(super) fn sampling_uniform(&self) -> &Buffer {
        &self.modes[usize::from(self.reset_pending)]
    }

    /// The probe list that the film's paths start from, when the camera has one.
    pub(super) fn probe_buffer(&self) -> Option<&Buffer> {
        #[cfg(feature = "graphics_debug")]
        {
            self.probes.as_ref().map(|list| &list.buffer)
        }
        #[cfg(not(feature = "graphics_debug"))]
        {
            None
        }
    }

    #[cfg(feature = "graphics_debug")]
    pub(super) fn probe_source(&self) -> Option<alloc::sync::Arc<[super::Probe]>> {
        self.probes.as_ref().map(super::probes::ProbeList::source)
    }

    /// Adopts the camera's probe list. A new list, or the removal of the
    /// list, restarts the film.
    #[cfg(feature = "graphics_debug")]
    fn set_probes(&mut self, device: &RenderDevice, probes: Option<&super::PathtracerProbes>) {
        let probes = probes.filter(|probes| !probes.0.is_empty());
        let unchanged = match (&self.probes, probes) {
            (Some(list), Some(probes)) => list.holds(probes),
            (None, None) => true,
            _ => false,
        };
        if unchanged {
            return;
        }
        self.probes = probes.map(|probes| super::probes::ProbeList::new(device, probes));
        self.reset_pending = true;
        self.samples = 0;
    }

    /// Consume a pending reset only when a sample is actually recorded.
    pub(super) fn dispatch(&mut self, pass: &mut bevy_render::render_resource::ComputePass) {
        pass.dispatch_workgroups(self.size.x.div_ceil(8), self.size.y.div_ceil(8), 1);
        #[cfg(feature = "graphics_debug")]
        {
            self.samples = if self.reset_pending {
                self.batch
            } else {
                self.samples.saturating_add(self.batch)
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
        Option<&PathtracerSamplesPerFrame>,
        Option<&mut PathtracerHistory>,
    )>,
    #[cfg(feature = "graphics_debug")] probes: Query<&super::PathtracerProbes>,
    device: Res<RenderDevice>,
    mut commands: Commands,
) {
    for (entity, settings, camera, view, mut target_usages, sampling_seed, batch, history) in
        &mut cameras
    {
        // Bevy allocates the shared HDR target from the extracted usage flags.
        target_usages.0.insert(TextureUsages::STORAGE_BINDING);
        let size = view.viewport.zw();
        let seed = sampling_seed.map(|s| s.offset());
        let batch = batch.map_or(1, |value| value.0.get());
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
            if history.batch != batch {
                history.batch = batch;
                history.modes = sampling_buffers(&device, seed, batch);
            }
            #[cfg(feature = "graphics_debug")]
            history.set_probes(&device, probes.get(entity).ok());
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
        let history = PathtracerHistory {
            seed,
            modes: sampling_buffers(&device, seed, batch),
            batch,
            #[cfg(feature = "graphics_debug")]
            samples: 0,
            #[cfg(feature = "graphics_debug")]
            probes: None,
            view: texture.create_view(&Default::default()),
            size,
            camera: state,
            reset_pending: true,
            fog_revision: 0,
        };
        #[cfg(feature = "graphics_debug")]
        let history = {
            let mut history = history;
            history.set_probes(&device, probes.get(entity).ok());
            history
        };
        commands.entity(entity).insert(history);
    }
}

fn sampling_buffers(device: &RenderDevice, seed: Option<u32>, batch: u32) -> [Buffer; 2] {
    [0u32, 1].map(|restart| {
        device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("pathtracer sampling uniform"),
            contents: bytemuck::cast_slice(&[restart, seed.unwrap_or(0), batch, 0]),
            usage: BufferUsages::UNIFORM,
        })
    })
}
