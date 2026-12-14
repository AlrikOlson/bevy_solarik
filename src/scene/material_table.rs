//! The scene's material table: a row per admitted material, and the texture
//! and sampler arrays those rows index. It is built again only when the used
//! materials or anything they read changed, and kept between frames otherwise.
use super::instance_publication::MaterialTable;
use super::*;

/// The texture and sampler arrays that material rows index.
pub(super) struct MaterialBindings {
    pub textures: Vec<TextureView>,
    pub samplers: Vec<Sampler>,
    pub scan_textures: Vec<TextureView>,
    pub scan_samplers: Vec<Sampler>,
    /// No admitted material reads a texture.
    pub untextured: bool,
    /// Each image's position in `textures` and `samplers`.
    texture_positions: HashMap<AssetId<Image>, u32>,
    /// Each atlas's position in `scan_textures` and `scan_samplers`.
    scan_positions: HashMap<AssetId<Image>, u32>,
}
impl MaterialBindings {
    /// Put the current view and sampler of each replaced image in its place.
    /// Returns whether any array changed.
    pub(super) fn rebind(
        &mut self,
        images: &RenderAssets<GpuImage>,
        rebound: &HashSet<AssetId<Image>>,
    ) -> bool {
        let mut changed = false;
        for id in rebound {
            let Some(image) = images.get(*id) else {
                continue;
            };
            if let Some(&position) = self.texture_positions.get(id) {
                self.textures[position as usize] = image.texture_view.clone();
                self.samplers[position as usize] = image.sampler.clone();
                changed = true;
            }
            if let Some(&position) = self.scan_positions.get(id) {
                self.scan_textures[position as usize] = image.texture_view.clone();
                self.scan_samplers[position as usize] = image.sampler.clone();
                changed = true;
            }
        }
        changed
    }
}

/// What a material row is made from.
pub(super) struct MaterialSources<'a> {
    pub assets: &'a StandardMaterialAssets,
    pub images: &'a RenderAssets<GpuImage>,
    pub detailed: &'a DetailedRayMaterials,
    pub gaussian: &'a GaussianRayMaterials,
    pub lommel: &'a crate::lommel::LommelRayMaterials,
    pub subsurface: &'a crate::subsurface::SubsurfaceRayMaterials,
    pub collimated: &'a CollimatedMaterials,
    pub alpha_testing: bool,
    pub fallback: &'a FallbackImage,
}

#[derive(Default)]
struct Arrays {
    textures: CachedBindingArray<TextureView, AssetId<Image>>,
    samplers: Vec<Sampler>,
    scan_textures: CachedBindingArray<TextureView, AssetId<Image>>,
    scan_samplers: Vec<Sampler>,
}
impl Arrays {
    /// A map's texture index, `TEXTURE_MAP_NONE` without a map, or `None`
    /// while the map's image is not resident.
    fn texture(
        &mut self,
        images: &RenderAssets<GpuImage>,
        map: Option<&Handle<Image>>,
    ) -> Option<u32> {
        let Some(map) = map else {
            return Some(TEXTURE_MAP_NONE);
        };
        let image = images.get(map.id())?;
        let (index, new) = self
            .textures
            .push_if_absent(image.texture_view.clone(), map.id());
        if new {
            self.samplers.push(image.sampler.clone());
        }
        Some(index)
    }
    fn scan(&mut self, image: &GpuImage, id: AssetId<Image>) -> u32 {
        let (index, new) = self
            .scan_textures
            .push_if_absent(image.texture_view.clone(), id);
        if new {
            self.scan_samplers.push(image.sampler.clone());
        }
        index
    }
}

/// Write a row for each admitted material whose maps are resident and whose
/// alpha mode the scene publishes, in admission order.
pub(super) fn build(
    admitted: &[AssetId<StandardMaterial>],
    sources: &MaterialSources<'_>,
    storage: &mut SceneStorage,
) -> (MaterialTable, MaterialBindings) {
    storage.materials.get_mut().clear();
    storage.detail_parameters.get_mut().clear();
    let mut table = MaterialTable::default();
    let mut arrays = Arrays::default();
    for id in admitted {
        let material = &sources.assets[id];
        let Some((row, detail)) = material_row(*id, material, sources, &mut arrays) else {
            continue;
        };
        let index = u32::try_from(storage.materials.get().len()).expect("material count");
        storage.materials.get_mut().push(row);
        storage.detail_parameters.get_mut().push(detail);
        table.ids.insert(*id, index);
        if material.alpha_mode == AlphaMode::Blend {
            table.blended.insert(*id);
        }
    }
    // Test the admitted materials before adding required fallback bindings.
    // This includes normal, emission, roughness, Gaussian mask and detail textures.
    let untextured = arrays.textures.is_empty() && arrays.scan_textures.is_empty();
    if arrays.textures.is_empty() {
        arrays
            .textures
            .vec
            .push(sources.fallback.d2.texture_view.clone());
        arrays.samplers.push(sources.fallback.d2.sampler.clone());
    }
    if arrays.scan_textures.is_empty() {
        arrays
            .scan_textures
            .vec
            .push(sources.fallback.d2_array.texture_view.clone());
    }
    let bindings = MaterialBindings {
        textures: arrays.textures.vec,
        samplers: arrays.samplers,
        scan_textures: arrays.scan_textures.vec,
        scan_samplers: arrays.scan_samplers,
        untextured,
        texture_positions: arrays.textures.map,
        scan_positions: arrays.scan_textures.map,
    };
    (table, bindings)
}

fn material_row(
    id: AssetId<StandardMaterial>,
    material: &StandardMaterial,
    sources: &MaterialSources<'_>,
    arrays: &mut Arrays,
) -> Option<(GpuMaterial, GpuSurfaceDetail)> {
    if material_alpha(material).flags
        & (MATERIAL_FLAG_OPAQUE | MATERIAL_FLAG_ALPHA_MASK | COMPOSITED_MATERIALS)
        == 0
    {
        return None;
    }
    let images = sources.images;
    let base_color_texture_id = arrays.texture(images, material.base_color_texture.as_ref())?;
    let normal_map_texture_id = arrays.texture(images, material.normal_map_texture.as_ref())?;
    let emissive_texture_id = arrays.texture(images, material.emissive_texture.as_ref())?;
    let metallic_roughness_texture_id =
        arrays.texture(images, material.metallic_roughness_texture.as_ref())?;
    let mut gaussian_parameters = Vec4::ZERO;
    if let Some(extension) = sources.gaussian.0.get(&id) {
        let mask = arrays.texture(images, Some(&extension.mask))?;
        gaussian_parameters = extension.parameters;
        gaussian_parameters.w = mask as f32;
    }
    let detail = surface_detail(id, sources, arrays)?;
    let mut alpha = material_alpha(material);
    if !sources.alpha_testing && alpha.flags & MATERIAL_FLAG_SOLID_DIELECTRIC != 0 {
        alpha.flags = (alpha.flags & !MATERIAL_FLAG_SOLID_DIELECTRIC) | MATERIAL_FLAG_OPAQUE;
    }
    let interior = InteriorMedium::new(material, alpha.flags, sources.subsurface.0.get(&id));
    let row = GpuMaterial {
        normal_map_texture_id,
        base_color_texture_id,
        emissive_texture_id,
        metallic_roughness_texture_id,
        base_color: LinearRgba::from(material.base_color).to_vec3(),
        perceptual_roughness: material.perceptual_roughness,
        emissive: material.emissive.to_vec3(),
        metallic: material.metallic,
        alpha_cutoff: alpha.cutoff,
        flags: alpha.flags
            | if sources.lommel.0.contains(&id) {
                32
            } else {
                0
            }
            | interior.flags,
        base_color_alpha: LinearRgba::from(material.base_color).alpha,
        reflectance: material.reflectance,
        gaussian: gaussian_parameters,
        medium: interior.medium,
        anisotropy: interior.anisotropy,
        emission_cone: sources
            .collimated
            .0
            .get(&id)
            .map_or(Vec4::ZERO, |cone| cone.gpu()),
    };
    Some((row, detail))
}

/// The material's surface detail row: no textures without the extension, or
/// `None` while one of its textures is not resident.
fn surface_detail(
    id: AssetId<StandardMaterial>,
    sources: &MaterialSources<'_>,
    arrays: &mut Arrays,
) -> Option<GpuSurfaceDetail> {
    let mut detail = GpuSurfaceDetail {
        textures: UVec4::splat(TEXTURE_MAP_NONE),
        ..Default::default()
    };
    let Some(extension) = sources.detailed.0.get(&id) else {
        return Some(detail);
    };
    let images = sources.images;
    // Both coverage maps take their places before either is tested.
    let cover0 = arrays.texture(images, Some(&extension.coverage0));
    let cover1 = arrays.texture(images, Some(&extension.coverage1));
    let (Some(cover0), Some(cover1)) = (cover0, cover1) else {
        return None;
    };
    let scans = [
        &extension.colour,
        &extension.detail,
        &extension.meso_colour,
        &extension.meso_detail,
    ];
    let resident: Vec<_> = scans
        .iter()
        .map(|handle| images.get(handle.id()).map(|image| (image, handle.id())))
        .collect::<Option<_>>()?;
    let mut scan_ids = [0; 4];
    for (slot, (image, id)) in resident.into_iter().enumerate() {
        scan_ids[slot] = arrays.scan(image, id);
    }
    detail.coordinates = extension.coordinates.clone();
    detail.textures = UVec4::new(cover0, cover1, scan_ids[0], scan_ids[1]);
    detail.meso = UVec4::new(scan_ids[2], scan_ids[3], 0, 0);
    Some(detail)
}
