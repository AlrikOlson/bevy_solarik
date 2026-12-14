use super::*;
use crate::scene::scene_users::Transitions;
use crate::{
    gaussian::{GaussianDielectric, GaussianRayMaterials},
    lommel::LommelRayMaterials,
    subsurface::{SubsurfaceRayMaterials, SubsurfaceScattering},
    surface_detail::{DetailCoordinates, DetailedRayMaterials, SurfaceDetail},
};
use bevy_asset::{Assets, Handle};
use bevy_math::Vec4;
use bevy_render::extract_resource::ExtractResource;

struct Fixture {
    dependencies: Dependencies,
    materials: Assets<StandardMaterial>,
    used: AssetId<StandardMaterial>,
    unused: AssetId<StandardMaterial>,
    detailed: DetailedRayMaterials,
    gaussian: GaussianRayMaterials,
    lommel: LommelRayMaterials,
    subsurface: SubsurfaceRayMaterials,
    first: bool,
}
impl Fixture {
    fn new() -> Self {
        let mut materials = Assets::default();
        let used = materials.add(StandardMaterial::default()).id();
        let unused = materials.add(StandardMaterial::default()).id();
        let mut fixture = Self {
            dependencies: Dependencies::default(),
            materials,
            used,
            unused,
            detailed: DetailedRayMaterials::default(),
            gaussian: GaussianRayMaterials::default(),
            lommel: LommelRayMaterials::default(),
            subsurface: SubsurfaceRayMaterials::default(),
            first: true,
        };
        fixture.observe();
        fixture
    }
    /// The first observation starts using one mesh and the used material;
    /// later ones report every material, image and registry as changed.
    fn observe(&mut self) -> Changes {
        let mut transitions = Transitions::default();
        if core::mem::take(&mut self.first) {
            transitions
                .started_meshes
                .insert(Handle::<Mesh>::default().id());
            transitions.started_materials.insert(self.used);
        }
        self.dependencies.observe(
            &Usage {
                transitions: &transitions,
                changed_meshes: &HashSet::default(),
                assets_changed: true,
                images_changed: true,
                extensions_changed: true,
            },
            &BlasManager::default(),
            &StandardMaterialAssets::extract_resource(&self.materials),
            &RenderAssets::<GpuImage>::default(),
            (
                &self.detailed,
                &self.gaussian,
                &self.lommel,
                &self.subsurface,
            ),
            [None; 2],
        )
    }
    fn unchanged(&mut self) {
        let changes = self.observe();
        assert!(!changes.global);
        assert!(changes.materials.is_empty());
        assert!(changes.meshes.is_empty());
    }
    fn local_change(&mut self) {
        let changes = self.observe();
        assert!(
            !changes.global,
            "nonemissive material retains bounded invalidation"
        );
        assert_eq!(changes.materials, HashSet::from_iter([self.used]));
        self.unchanged();
    }
}
fn detail() -> SurfaceDetail {
    SurfaceDetail {
        coordinates: DetailCoordinates::default(),
        colour: Handle::default(),
        detail: Handle::default(),
        meso_colour: Handle::default(),
        meso_detail: Handle::default(),
        coverage0: Handle::default(),
        coverage1: Handle::default(),
        gaussian_parameters: Vec4::ZERO,
        gaussian_mask: None,
        lommel: Vec4::ZERO,
    }
}
fn skin(red: f32) -> SubsurfaceScattering {
    SubsurfaceScattering::new(bevy_math::Vec3::new(red, 0.95e-3, 0.67e-3), 0.0).unwrap()
}
fn water() -> GaussianDielectric {
    GaussianDielectric::new(1.333, 0.1, Handle::default()).unwrap()
}

#[test]
fn unused_material_registry_arrival_and_eviction_preserve_history() {
    let mut f = Fixture::new();
    f.detailed.0.insert(f.unused, detail());
    f.gaussian.0.insert(f.unused, water());
    f.lommel.0.insert(f.unused);
    f.subsurface.0.insert(f.unused, skin(1.3e-3));
    f.unchanged();
    f.subsurface.0.insert(f.unused, skin(2.0e-3));
    f.detailed.0.get_mut(&f.unused).unwrap().coordinates.phase[0].x = 0.5;
    f.gaussian.0.get_mut(&f.unused).unwrap().parameters.y = 0.7;
    f.unchanged();
    f.detailed.0.clear();
    f.gaussian.0.clear();
    f.lommel.0.clear();
    f.subsurface.0.clear();
    f.unchanged();
}

#[test]
fn used_detail_water_and_disk_parameters_invalidate_only_their_material() {
    let mut f = Fixture::new();
    f.detailed.0.insert(f.used, detail());
    f.local_change();
    assert!(
        !f.dependencies.materials[&f.used].ready,
        "unready extension textures are tracked"
    );
    for edit in [
        |d: &mut SurfaceDetail| d.coordinates.phase[0].x = 0.25,
        |d: &mut SurfaceDetail| d.coordinates.cell[0].x = 42,
        |d: &mut SurfaceDetail| d.coordinates.meso_phase[1].w = 0.125,
        |d: &mut SurfaceDetail| d.coordinates.meso_cell[2].z = -17,
        |d: &mut SurfaceDetail| d.gaussian_parameters = Vec4::ONE,
        |d: &mut SurfaceDetail| d.gaussian_mask = Some(Handle::default()),
        |d: &mut SurfaceDetail| d.lommel = Vec4::X,
    ] {
        edit(f.detailed.0.get_mut(&f.used).unwrap());
        f.local_change();
    }
    let mut images = Assets::<Image>::default();
    f.detailed.0.get_mut(&f.used).unwrap().gaussian_mask = Some(images.add(Image::default()));
    f.local_change();
    f.gaussian.0.insert(f.used, water());
    f.local_change();
    f.gaussian.0.get_mut(&f.used).unwrap().parameters.y = 0.6;
    f.local_change();
    f.gaussian.0.get_mut(&f.used).unwrap().mask = images.add(Image::default());
    f.local_change();
    f.lommel.0.insert(f.used);
    f.local_change();
    f.lommel.0.remove(&f.used);
    f.local_change();
    f.subsurface.0.insert(f.used, skin(1.3e-3));
    f.local_change();
    f.subsurface.0.insert(f.used, skin(2.0e-3));
    f.local_change();
    f.subsurface.0.remove(&f.used);
    f.local_change();
    f.detailed.0.remove(&f.used);
    f.local_change();
    f.gaussian.0.remove(&f.used);
    f.local_change();
    assert!(f.dependencies.materials[&f.used].ready);
}

#[test]
fn emitter_changes_and_unknown_materials_still_invalidate_globally() {
    let mut f = Fixture::new();
    f.materials.get_mut(f.used).unwrap().emissive.red = 1.0;
    assert!(f.observe().global);
    f.gaussian.0.insert(f.used, water());
    assert!(f.observe().global);
    f.materials.get_mut(f.used).unwrap().emissive.red = 0.0;
    assert!(
        f.observe().global,
        "the previous emitter remains a global dependency"
    );
    f.unchanged();
    f.materials.remove(f.used);
    assert!(
        f.observe().global,
        "an unknown used material must fail closed"
    );
}

#[test]
fn only_resident_opaque_color_maps_can_keep_irradiance_points() {
    let f = Fixture::new();
    let map = Handle::<Image>::default();
    let mut paint = StandardMaterial {
        base_color_texture: Some(map.clone()),
        emissive_texture: Some(map.clone()),
        ..Default::default()
    };
    let state = |material: &StandardMaterial| {
        extended_material_state(
            f.used,
            material,
            7,
            &RenderAssets::<GpuImage>::default(),
            (&f.detailed, &f.gaussian, &f.lommel, &f.subsurface),
        )
    };
    let mut first = state(&paint);
    let mut next = state(&paint);
    next.ready = true;
    assert!(!next.is_color_update_from(&first));
    first.ready = true;
    assert!(next.is_color_update_from(&first));
    next.hash += 1;
    assert!(!next.is_color_update_from(&first));
    paint.alpha_mode = bevy_material::AlphaMode::Mask(0.5);
    assert!(!state(&paint).color_maps_only);
    paint.alpha_mode = bevy_material::AlphaMode::Opaque;
    paint.normal_map_texture = Some(map);
    assert!(!state(&paint).color_maps_only);
}

#[test]
fn a_material_stays_unchecked_until_something_it_reads_changes() {
    let mut f = Fixture::new();
    f.materials.get_mut(f.used).unwrap().emissive.red = 1.0;
    let quiet = |f: &mut Fixture| {
        f.dependencies.observe(
            &Usage {
                transitions: &Transitions::default(),
                changed_meshes: &HashSet::default(),
                assets_changed: false,
                images_changed: true,
                extensions_changed: false,
            },
            &BlasManager::default(),
            &StandardMaterialAssets::extract_resource(&f.materials),
            &RenderAssets::<GpuImage>::default(),
            (&f.detailed, &f.gaussian, &f.lommel, &f.subsurface),
            [None; 2],
        )
    };
    assert!(
        quiet(&mut f).materials.is_empty(),
        "no image a used material reads changed"
    );
    assert_eq!(f.observe().materials, HashSet::from_iter([f.used]));
}

#[test]
fn a_material_no_longer_used_is_forgotten_and_a_new_one_is_a_change() {
    let mut f = Fixture::new();
    let mut transitions = Transitions::default();
    transitions.stopped_materials.insert(f.used);
    transitions.started_materials.insert(f.unused);
    let changes = f.dependencies.observe(
        &Usage {
            transitions: &transitions,
            changed_meshes: &HashSet::default(),
            assets_changed: false,
            images_changed: false,
            extensions_changed: false,
        },
        &BlasManager::default(),
        &StandardMaterialAssets::extract_resource(&f.materials),
        &RenderAssets::<GpuImage>::default(),
        (&f.detailed, &f.gaussian, &f.lommel, &f.subsurface),
        [None; 2],
    );
    assert_eq!(changes.materials, HashSet::from_iter([f.unused]));
    assert!(!f.dependencies.materials.contains_key(&f.used));
    assert!(changes.material_table_changed);
}

/// Image states by id, standing in for the resident images.
#[derive(Default)]
struct Images(HashMap<AssetId<Image>, ImageState>);
impl ImageLookup for Images {
    fn state(&self, id: AssetId<Image>) -> ImageState {
        self.0.get(&id).copied().flatten()
    }
    fn size_2d(&self, id: AssetId<Image>) -> Option<UVec2> {
        self.state(id).map(|_| UVec2::ONE)
    }
}
fn resident(revision: u64) -> ImageState {
    Some((
        TextureId::new(),
        TextureViewId::new(),
        SamplerId::new(),
        revision,
    ))
}

/// A material reading one map, observed with only image changes reported
/// after the first observation.
struct Streamed {
    dependencies: Dependencies,
    materials: Assets<StandardMaterial>,
    material: AssetId<StandardMaterial>,
    map: AssetId<Image>,
    images: Images,
}
impl Streamed {
    fn new() -> Self {
        let map = Handle::<Image>::default();
        let mut materials = Assets::default();
        let material = materials
            .add(StandardMaterial {
                base_color_texture: Some(map.clone()),
                ..Default::default()
            })
            .id();
        let mut images = Images::default();
        images.0.insert(map.id(), resident(1));
        let mut streamed = Self {
            dependencies: Dependencies::default(),
            materials,
            material,
            map: map.id(),
            images,
        };
        let mut transitions = Transitions::default();
        transitions.started_materials.insert(material);
        assert!(streamed.observe(&transitions).material_table_changed);
        streamed
    }
    fn observe(&mut self, transitions: &Transitions) -> Changes {
        let extensions = (
            DetailedRayMaterials::default(),
            GaussianRayMaterials::default(),
            LommelRayMaterials::default(),
            SubsurfaceRayMaterials::default(),
        );
        self.dependencies.observe(
            &Usage {
                transitions,
                changed_meshes: &HashSet::default(),
                assets_changed: false,
                images_changed: true,
                extensions_changed: false,
            },
            &BlasManager::default(),
            &StandardMaterialAssets::extract_resource(&self.materials),
            &self.images,
            (&extensions.0, &extensions.1, &extensions.2, &extensions.3),
            [None; 2],
        )
    }
    fn stream(&mut self, state: ImageState) -> Changes {
        self.images.0.insert(self.map, state);
        self.observe(&Transitions::default())
    }
}

#[test]
fn a_replaced_image_keeps_the_material_row_and_asks_for_its_new_view() {
    let mut streamed = Streamed::new();
    let changes = streamed.stream(resident(2));
    assert_eq!(changes.materials, HashSet::from_iter([streamed.material]));
    assert!(!changes.material_table_changed, "the row keeps its indices");
    assert_eq!(changes.rebound_images, HashSet::from_iter([streamed.map]));
    assert!(
        changes.only_color_images,
        "lighting history still sees a colour map change"
    );
}

#[test]
fn an_image_updated_in_place_changes_neither_row_nor_view() {
    let mut streamed = Streamed::new();
    let state = streamed.images.state(streamed.map);
    let (texture, view, sampler, revision) = state.unwrap();
    let changes = streamed.stream(Some((texture, view, sampler, revision + 1)));
    assert_eq!(changes.materials, HashSet::from_iter([streamed.material]));
    assert!(!changes.material_table_changed);
    assert!(changes.rebound_images.is_empty());
}

#[test]
fn an_image_leaving_or_arriving_changes_the_material_table() {
    let mut streamed = Streamed::new();
    let changes = streamed.stream(None);
    assert!(
        changes.material_table_changed,
        "the material leaves the table"
    );
    assert!(changes.rebound_images.is_empty());
    let changes = streamed.stream(resident(3));
    assert!(
        changes.material_table_changed,
        "the material enters the table"
    );
    assert!(changes.rebound_images.is_empty());
    assert!(
        streamed
            .stream(resident(4))
            .rebound_images
            .contains(&streamed.map),
        "a later replacement is a rebind again"
    );
}
