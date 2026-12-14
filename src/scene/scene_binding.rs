//! The scene bind group. It is created again only when something it binds
//! changed: a buffer reallocated or resized, a mesh buffer list, the material
//! table, the TLAS allocation, or a view or sampler of the environment, fog,
//! coating or canopy.
use super::*;
use bevy_render::render_resource::encase::internal::WriteInto;

/// What a scene bind group binds, by identity and size.
#[derive(PartialEq)]
pub(super) struct BindingKey {
    buffers: Vec<(Option<BufferId>, Option<BufferSize>)>,
    views: Vec<TextureViewId>,
    samplers: Vec<SamplerId>,
    revisions: [u64; 4],
}

/// Everything a scene bind group binds besides the kept scene.
pub(super) struct Environment<'a> {
    pub coating: &'a super::super::coating::CoatingTable,
    pub sky: (&'a TextureView, &'a Sampler),
    pub weather: (&'a TextureView, &'a Sampler),
    pub fog: Vec<&'a GpuImage>,
    pub canopy: &'a crate::filtered_canopy::CanopyGpu,
    pub history_regions: &'a StorageBuffer<Vec<Vec4>>,
}

fn stored<T: ShaderType + WriteInto>(
    buffer: &StorageBuffer<T>,
) -> (Option<BufferId>, Option<BufferSize>) {
    let size = match buffer.binding() {
        Some(BindingResource::Buffer(binding)) => binding.size,
        _ => None,
    };
    (buffer.buffer().map(Buffer::id), size)
}

pub(super) fn key(cache: &SceneCache, environment: &Environment<'_>) -> BindingKey {
    let storage = &cache.storage;
    let canopy = environment.canopy;
    let buffers = vec![
        stored(&storage.materials),
        stored(&storage.transforms),
        stored(&storage.previous_frame_transforms),
        stored(&storage.geometry_ids),
        stored(&storage.material_ids),
        stored(&storage.light_sources),
        stored(&storage.directional_lights),
        stored(&storage.local_lights),
        stored(&storage.previous_frame_light_id_translations),
        stored(&storage.sky),
        stored(&storage.detail_parameters),
        stored(&storage.rings),
        stored(environment.history_regions),
        stored(&canopy.scene),
        (canopy.sources.as_ref().map(Buffer::id), None),
        (canopy.regions.as_ref().map(Buffer::id), None),
    ];
    let fog = environment.fog.iter();
    BindingKey {
        buffers,
        views: [
            environment.coating.view.id(),
            environment.sky.0.id(),
            environment.weather.0.id(),
        ]
        .into_iter()
        .chain(fog.clone().map(|image| image.texture_view.id()))
        .collect(),
        samplers: [
            environment.coating.sampler.id(),
            environment.sky.1.id(),
            environment.weather.1.id(),
        ]
        .into_iter()
        .chain(fog.map(|image| image.sampler.id()))
        .collect(),
        revisions: [
            cache.revisions[0],
            cache.revisions[1],
            cache.publication.vertex_buffers.revision(),
            cache.publication.index_buffers.revision(),
        ],
    }
}

/// Each binding-list position's buffer; a free position repeats a live one.
fn slab_bindings<'a>(
    ids: &[Option<BufferId>],
    buffers: &'a HashMap<BufferId, Buffer>,
) -> Vec<BufferBinding<'a>> {
    let Some(live) = ids.iter().flatten().find_map(|id| buffers.get(id)) else {
        return Vec::new();
    };
    ids.iter()
        .map(|id| {
            id.and_then(|id| buffers.get(&id))
                .unwrap_or(live)
                .as_entire_buffer_binding()
        })
        .collect()
}

/// Drop the kept buffers that no binding-list position names any more.
pub(super) fn release_unbound(cache: &mut SceneCache) {
    let publication = &cache.publication;
    let bound: HashSet<BufferId> = publication
        .vertex_buffers
        .ids()
        .iter()
        .chain(publication.index_buffers.ids())
        .flatten()
        .copied()
        .collect();
    cache.slab_buffers.retain(|id, _| bound.contains(id));
}

pub(super) fn bind_group(
    cache: &SceneCache,
    environment: &Environment<'_>,
    device: &RenderDevice,
    layout: &BindGroupLayout,
) -> Option<BindGroup> {
    let storage = &cache.storage;
    let materials = cache.materials.as_ref()?;
    let tlas = cache.tlas.get()?;
    let vertex_buffers = slab_bindings(cache.publication.vertex_buffers.ids(), &cache.slab_buffers);
    let index_buffers = slab_bindings(cache.publication.index_buffers.ids(), &cache.slab_buffers);
    let textures: Vec<&wgpu::TextureView> = materials.textures.iter().map(|view| &**view).collect();
    let scan_textures: Vec<&wgpu::TextureView> =
        materials.scan_textures.iter().map(|view| &**view).collect();
    let fog_views: Vec<&wgpu::TextureView> = environment
        .fog
        .iter()
        .map(|image| &*image.texture_view)
        .collect();
    let samplers: Vec<&wgpu::Sampler> = materials
        .samplers
        .iter()
        .chain(&materials.scan_samplers)
        .map(|sampler| &**sampler)
        .chain(environment.fog.iter().map(|image| &*image.sampler))
        .collect();
    let canopy = environment.canopy;
    Some(device.create_bind_group(
        "raytracing_scene_bind_group",
        layout,
        &BindGroupEntries::sequential((
            vertex_buffers.as_slice(),
            index_buffers.as_slice(),
            textures.as_slice(),
            samplers.as_slice(),
            storage.materials.binding()?,
            tlas.as_binding(),
            storage.transforms.binding()?,
            storage.previous_frame_transforms.binding()?,
            storage.geometry_ids.binding()?,
            storage.material_ids.binding()?,
            storage.light_sources.binding()?,
            storage.directional_lights.binding()?,
            storage.local_lights.binding()?,
            storage.previous_frame_light_id_translations.binding()?,
            &environment.coating.view,
            &environment.coating.sampler,
            environment.sky.0,
            environment.sky.1,
            storage.sky.binding()?,
            environment.weather.0,
            environment.weather.1,
            scan_textures.as_slice(),
            fog_views.as_slice(),
            storage.detail_parameters.binding()?,
            storage.rings.binding()?,
            environment.history_regions.binding()?,
            canopy.sources.as_ref()?.as_entire_binding(),
            canopy.regions.as_ref()?.as_entire_binding(),
            canopy.scene.binding()?,
        )),
    ))
}
