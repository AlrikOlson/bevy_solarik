//! Admit complete material bindings in resident-first order.
use bevy_asset::AssetId;
use bevy_image::Image;
use bevy_pbr::StandardMaterial;
use bevy_platform::collections::HashSet;

/// The published ray scene's material descriptor use. Each game handle still names its original asset.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SceneMaterialResidency {
    pub materials: usize,
    pub textures: usize,
    pub scan_atlases: usize,
    pub deferred_materials: usize,
    /// Present while a referenced material cannot fit in this device's scene layout.
    pub capacity: Option<MaterialTextureCapacity>,
}

/// Counts distinct images requested by materials in the scene. Share images or remove unused
/// references from the scene to admit deferred surfaces on the next publication.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaterialTextureCapacity {
    Textures { requested: usize, limit: usize },
    ScanAtlases { requested: usize, limit: usize },
}

#[derive(Clone, Default, PartialEq)]
pub(super) struct MaterialImages {
    pub maps: Vec<AssetId<Image>>,
    pub atlases: Vec<AssetId<Image>>,
}

impl MaterialImages {
    pub(super) fn new(
        material: &StandardMaterial,
        detail: Option<&crate::surface_detail::SurfaceDetail>,
        gaussian_mask: Option<AssetId<Image>>,
    ) -> Self {
        use bevy_asset::Handle;
        let mut uses = Self::default();
        uses.maps.extend(
            [
                &material.base_color_texture,
                &material.normal_map_texture,
                &material.emissive_texture,
                &material.metallic_roughness_texture,
            ]
            .into_iter()
            .filter_map(|handle| handle.as_ref().map(Handle::id)),
        );
        if let Some(detail) = detail {
            uses.maps
                .extend([detail.coverage0.id(), detail.coverage1.id()]);
            uses.atlases.extend([
                detail.colour.id(),
                detail.detail.id(),
                detail.meso_colour.id(),
                detail.meso_detail.id(),
            ]);
        }
        uses.maps.extend(gaussian_mask);
        uses
    }
}

/// Select full-resolution inputs from the same material description used by ray publication.
pub(super) fn request_mips(
    materials: bevy_ecs::system::Res<super::extract::StandardMaterialAssets>,
    detail: bevy_ecs::system::Res<crate::surface_detail::DetailedRayMaterials>,
    gaussian: bevy_ecs::system::Res<crate::gaussian::GaussianRayMaterials>,
    managed: bevy_ecs::system::Res<bevy_render::texture::StreamedImageAssets>,
    mut demand: bevy_ecs::system::ResMut<bevy_render::texture::ImageMipDemand>,
) {
    use bevy_ecs::change_detection::DetectChanges;
    if !(materials.is_changed()
        || detail.is_changed()
        || gaussian.is_changed()
        || managed.is_changed())
    {
        return;
    }
    let mut next = HashSet::default();
    if !managed.0.is_empty() {
        for (id, material) in materials.iter() {
            // Raster may use additional maps, such as occlusion and transmission.
            bevy_asset::VisitAssetDependencies::visit_dependencies(material, &mut |dependency| {
                if let Ok(image) = dependency.try_typed::<Image>()
                    && managed.0.contains(&image)
                {
                    next.insert(image);
                }
            });
            let images = MaterialImages::new(
                material,
                detail.0.get(id),
                gaussian.0.get(id).map(|g| g.mask.id()),
            );
            next.extend(
                images
                    .maps
                    .into_iter()
                    .chain(images.atlases)
                    .filter(|id| managed.0.contains(id)),
            );
        }
    }
    if demand.0 != next {
        demand.0 = next;
    }
}

pub(super) fn admit<'a>(
    ordered: impl IntoIterator<Item = (AssetId<StandardMaterial>, &'a MaterialImages)>,
    limits: [usize; 2],
) -> (Vec<AssetId<StandardMaterial>>, SceneMaterialResidency) {
    let mut selected = Vec::new();
    let mut resident: [HashSet<AssetId<Image>>; 2] = [HashSet::default(), HashSet::default()];
    let mut requested: [HashSet<AssetId<Image>>; 2] = [HashSet::default(), HashSet::default()];
    let mut deferred = 0;
    for (material, images) in ordered {
        let tables = [&images.maps, &images.atlases];
        let mut fits = true;
        for (index, table) in tables.iter().enumerate() {
            requested[index].extend(table.iter().copied());
            if resident[index].len() + table.len() > limits[index] {
                let additional = table
                    .iter()
                    .enumerate()
                    .filter(|(n, id)| !resident[index].contains(*id) && !table[..*n].contains(id))
                    .count();
                fits &= resident[index].len() + additional <= limits[index];
            }
        }
        if fits {
            selected.push(material);
            for (pool, table) in resident.iter_mut().zip(tables) {
                pool.extend(table);
            }
        } else {
            deferred += 1;
        }
    }
    let counts = requested.each_ref().map(HashSet::len);
    let capacity = if counts[0] > limits[0] {
        Some(MaterialTextureCapacity::Textures {
            requested: counts[0],
            limit: limits[0],
        })
    } else if counts[1] > limits[1] {
        Some(MaterialTextureCapacity::ScanAtlases {
            requested: counts[1],
            limit: limits[1],
        })
    } else {
        None
    };
    let status = SceneMaterialResidency {
        materials: selected.len(),
        textures: resident[0].len(),
        scan_atlases: resident[1].len(),
        deferred_materials: deferred,
        capacity,
    };
    (selected, status)
}
