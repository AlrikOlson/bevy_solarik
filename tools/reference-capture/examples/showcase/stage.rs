//! Build the described scene in a Bevy world and pose it at a time in seconds.
use super::{
    Result,
    description::{Description, LightKind, LightingRate, MaterialSpec, Placement, Shape, Sky},
};
use bevy::{
    asset::{LoadState, RecursiveDependencyLoadState, RenderAssetUsages},
    camera::{Exposure, Hdr, RenderTarget, ShadowLodOrigin},
    core_pipeline::{Skybox, tonemapping::DebandDither},
    gltf::{GltfAssetLabel, GltfMaterialName},
    image::{ImageAddressMode, ImageSampler, ImageSamplerDescriptor},
    light::{FogVolume, SunDisk, VolumetricFog, VolumetricLight},
    pbr::FogScattering,
    post_process::dof::DepthOfField,
    prelude::*,
    render::{
        render_resource::{Extent3d, TextureDimension, TextureFormat},
        view::Tonemapping,
    },
    world_serialization::WorldInstanceReady,
};
use bevy_solarik::{
    material::{MaterialModel, MaterialRegistration},
    optics::CinematicLens,
    realtime::{SolarikLighting, SolarikLightingRate},
    scene::{
        RaytraceDescendants, RaytracingImportError, RaytracingMesh3d, SolarikSkyLight,
        prepare_raytracing_mesh,
    },
    subsurface::SubsurfaceScattering,
};
use solarik_reference::scene::{SceneObject, benchmark};
use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};

#[derive(Component)]
struct Loaded;

/// The entities that move, in description order.
pub struct Stage {
    pub camera: Entity,
    instances: Vec<Entity>,
    props: Vec<Entity>,
    lights: Vec<Entity>,
    fog: Option<Entity>,
    /// Kept alive for as long as the scene uses the subsurface materials.
    _registrations: Vec<MaterialRegistration>,
}

/// Load every instance's glTF scene, ray trace its meshes and apply the
/// material changes. Returns the instance roots in description order.
fn load_instances(app: &mut App, description: &Description) -> Result<Vec<Entity>> {
    let server = app.world().resource::<AssetServer>().clone();
    let mut roots = Vec::new();
    let mut scenes = Vec::new();
    for instance in &description.instances {
        let asset = description
            .assets
            .iter()
            .find(|a| a.id == instance.asset)
            .ok_or("instance names an unknown asset")?;
        let path = format!("{}/{}", asset.id, asset.entry);
        let scene = server.load(GltfAssetLabel::Scene(0).from_asset(path.clone()));
        let root = app
            .world_mut()
            .spawn((
                Name::new(asset.id.clone()),
                WorldAssetRoot(scene.clone()),
                RaytraceDescendants,
                placement_transform(&instance.placement, 0.0),
                Visibility::default(),
            ))
            .observe(|event: On<WorldInstanceReady>, mut commands: Commands| {
                commands.entity(event.entity).insert(Loaded);
            })
            .id();
        roots.push(root);
        scenes.push((path, scene));
    }
    let start = Instant::now();
    loop {
        let loaded = roots
            .iter()
            .all(|root| app.world().get::<Loaded>(*root).is_some())
            && scenes
                .iter()
                .all(|(_, scene)| server.is_loaded_with_dependencies(scene.id()));
        if loaded {
            break;
        }
        for (path, scene) in &scenes {
            if let Some(LoadState::Failed(cause)) = server.get_load_state(scene.id()) {
                return Err(format!("{path}: {cause}").into());
            }
            if let Some(RecursiveDependencyLoadState::Failed(cause)) =
                server.get_recursive_dependency_load_state(scene.id())
            {
                return Err(format!("{path} dependency: {cause}").into());
            }
        }
        if start.elapsed() > Duration::from_secs(180) {
            return Err("timed out loading the glTF scenes".into());
        }
        app.update();
        std::thread::sleep(Duration::from_millis(2));
    }
    // One more update lets RaytraceDescendants prepare the meshes spawned last.
    app.update();
    let world = app.world_mut();
    if let Some((entity, cause)) = world
        .query::<(Entity, &RaytracingImportError)>()
        .iter(world)
        .next()
    {
        let part = world
            .get::<Name>(entity)
            .map_or_else(|| entity.to_string(), |name| name.to_string());
        return Err(format!("{part} is not ray traced: {cause}").into());
    }
    Ok(roots)
}

/// Spawn the shapes and the environment of the benchmark scene `id`. Prints
/// the importer's notes, the scene's own camera and the scene's bounds, which
/// a description's camera path is written against. Returns the near plane
/// distance of the scene's own camera.
fn load_benchmark(world: &mut World, id: &str) -> Result<f32> {
    let index = benchmark::index(id)
        .ok_or_else(|| format!("benchmark scene {id} is not in the manifest"))?;
    for note in benchmark::setup(world, index)? {
        eprintln!("Importer note: {note}");
    }
    let view = benchmark::view(&benchmark::read(index)?);
    eprintln!(
        "The scene's own camera: eye {:?}, direction {:?}, vertical field of view {:.2} degrees, near plane {}",
        view.transform.translation.to_array(),
        view.transform.forward().to_array(),
        view.fov_degrees,
        view.near
    );
    let handles: Vec<Handle<Mesh>> = world
        .query_filtered::<&Mesh3d, With<SceneObject>>()
        .iter(world)
        .map(|mesh| mesh.0.clone())
        .collect();
    let meshes = world.resource::<Assets<Mesh>>();
    let bounds = handles
        .iter()
        .filter_map(|handle| {
            meshes
                .get(handle)?
                .attribute(Mesh::ATTRIBUTE_POSITION)?
                .as_float3()
        })
        .flatten()
        .map(|position| Vec3::from(*position))
        .fold(None, |bounds: Option<(Vec3, Vec3)>, point| {
            let (low, high) = bounds.unwrap_or((point, point));
            Some((low.min(point), high.max(point)))
        });
    if let Some((low, high)) = bounds {
        eprintln!(
            "The scene's bounds: {:?} to {:?}",
            low.to_array(),
            high.to_array()
        );
    }
    Ok(view.near)
}

/// Apply the description's values to a standard material.
fn apply_spec(material: &mut StandardMaterial, spec: &MaterialSpec) {
    if let Some([r, g, b]) = spec.base_color {
        material.base_color = Color::linear_rgb(r, g, b);
    }
    if let Some(roughness) = spec.roughness {
        material.perceptual_roughness = roughness;
    }
    if let Some(metallic) = spec.metallic {
        material.metallic = metallic;
    }
    if let Some([r, g, b]) = spec.emissive {
        material.emissive = LinearRgba::rgb(r, g, b);
    }
    if let Some(dielectric) = &spec.dielectric {
        // A closed solid: transmission 1, a positive thickness and an opaque
        // alpha mode make the ray tracer refract at each boundary and focus
        // sunlight through it.
        material.specular_transmission = 1.0;
        material.diffuse_transmission = 0.0;
        material.thickness = 0.01;
        material.ior = dielectric.ior;
        // Bevy's reflectance r gives a normal-incidence reflectance of 0.16 r².
        material.reflectance = ((dielectric.ior - 1.0) / (dielectric.ior + 1.0)) / 0.4;
        let [r, g, b] = dielectric.attenuation_color;
        material.attenuation_color = Color::linear_rgb(r, g, b);
        material.attenuation_distance = dielectric.attenuation_distance_m;
        material.alpha_mode = AlphaMode::Opaque;
        // Colour comes from absorption inside the solid; a surface texture
        // would tint the transmitted light.
        let [r, g, b] = spec.base_color.unwrap_or([1.0; 3]);
        material.base_color = Color::linear_rgb(r, g, b);
        material.base_color_texture = None;
        material.metallic_roughness_texture = None;
        material.perceptual_roughness = spec.roughness.unwrap_or(0.0);
        material.metallic = 0.0;
        material.cull_mode = None;
    }
    if spec.subsurface.is_some() {
        material.alpha_mode = AlphaMode::Opaque;
    }
}

fn register_subsurface(
    world: &mut World,
    handle: Handle<StandardMaterial>,
    spec: &MaterialSpec,
) -> Result<Option<MaterialRegistration>> {
    let Some(subsurface) = &spec.subsurface else {
        return Ok(None);
    };
    let [r, g, b] = subsurface.mean_free_path_mm;
    let scattering = SubsurfaceScattering::new(Vec3::new(r, g, b) / 1000.0, subsurface.anisotropy)
        .map_err(|e| e.to_string())?;
    let registration =
        MaterialRegistration::new(world, handle, MaterialModel::Subsurface(scattering))
            .map_err(|e| format!("{e:?}"))?;
    Ok(Some(registration))
}

/// Change the imported materials named in the description.
fn apply_materials(
    world: &mut World,
    description: &Description,
    registrations: &mut Vec<MaterialRegistration>,
) -> Result<()> {
    let mut by_name: BTreeMap<String, (Handle<StandardMaterial>, Vec<Entity>)> = BTreeMap::new();
    for (entity, name, material) in world
        .query::<(Entity, &GltfMaterialName, &MeshMaterial3d<StandardMaterial>)>()
        .iter(world)
    {
        by_name
            .entry(name.0.clone())
            .or_insert_with(|| (material.0.clone(), Vec::new()))
            .1
            .push(entity);
    }
    for (name, spec) in &description.materials {
        let (handle, entities) = by_name.get(name).ok_or_else(|| {
            let known = by_name.keys().cloned().collect::<Vec<_>>().join(", ");
            format!("no imported material is named {name}; the assets have {known}")
        })?;
        if spec.hidden {
            for entity in entities {
                world.entity_mut(*entity).despawn();
            }
            continue;
        }
        let mut materials = world.resource_mut::<Assets<StandardMaterial>>();
        let material = materials
            .get_mut(handle)
            .ok_or_else(|| format!("material {name} did not load"))?;
        apply_spec(material.into_inner(), spec);
        if let Some(registration) = register_subsurface(world, handle.clone(), spec)? {
            for entity in entities {
                registration.bind(world, *entity);
            }
            registrations.push(registration);
        }
    }
    Ok(())
}

fn shape_mesh(shape: Shape) -> Mesh {
    match shape {
        Shape::Cuboid { size } => Cuboid::new(size[0], size[1], size[2]).into(),
        Shape::Sphere { radius } => Sphere::new(radius)
            .mesh()
            .ico(5)
            .unwrap_or_else(|_| Sphere::new(radius).mesh().uv(64, 32)),
        Shape::Cylinder { radius, height } => {
            Cylinder::new(radius, height).mesh().resolution(96).into()
        }
        // Scaling a unit sphere also transforms its normals by the inverse transpose.
        Shape::Ellipsoid { radii } => Sphere::new(1.0)
            .mesh()
            .uv(48, 24)
            .transformed_by(Transform::from_scale(Vec3::from(radii))),
    }
}

fn spawn_props(
    world: &mut World,
    description: &Description,
    instances: &[Entity],
    registrations: &mut Vec<MaterialRegistration>,
) -> Result<Vec<Entity>> {
    let mut props = Vec::new();
    for prop in &description.props {
        let mut mesh = shape_mesh(prop.shape);
        prepare_raytracing_mesh(&mut mesh).map_err(|e| format!("{}: {e}", prop.name))?;
        let mesh = world.resource_mut::<Assets<Mesh>>().add(mesh);
        let mut material = StandardMaterial {
            perceptual_roughness: 0.6,
            ..default()
        };
        apply_spec(&mut material, &prop.material);
        let handle = world
            .resource_mut::<Assets<StandardMaterial>>()
            .add(material);
        let entity = world
            .spawn((
                Name::new(prop.name.clone()),
                Mesh3d(mesh.clone()),
                RaytracingMesh3d(mesh),
                MeshMaterial3d(handle.clone()),
                placement_transform(&prop.placement, 0.0),
            ))
            .id();
        if let Some(parent) = prop.parent {
            world.entity_mut(entity).insert(ChildOf(instances[parent]));
        }
        if let Some(registration) = register_subsurface(world, handle, &prop.material)? {
            registration.bind(world, entity);
            registrations.push(registration);
        }
        props.push(entity);
    }
    Ok(props)
}

fn sun_direction(elevation_azimuth_deg: [f32; 2]) -> Vec3 {
    let [elevation, azimuth] = elevation_azimuth_deg.map(f32::to_radians);
    Vec3::new(
        elevation.cos() * azimuth.sin(),
        elevation.sin(),
        elevation.cos() * azimuth.cos(),
    )
}

fn spawn_lights(world: &mut World, description: &Description) -> Vec<Entity> {
    description
        .lights
        .iter()
        .map(|light| {
            let [r, g, b] = light.color;
            let color = Color::linear_rgb(r, g, b);
            let intensity = light.intensity.sample(0.0)[0];
            let shadows = light.volumetric;
            let mut entity = match &light.kind {
                LightKind::Sun { angular_size, .. } => world.spawn((
                    DirectionalLight {
                        illuminance: intensity,
                        color,
                        shadow_maps_enabled: shadows,
                        ..default()
                    },
                    SunDisk {
                        angular_size: *angular_size,
                        ..default()
                    },
                )),
                LightKind::Point { radius_m, .. } => world.spawn(PointLight {
                    intensity,
                    color,
                    radius: *radius_m,
                    range: 60.0,
                    shadow_maps_enabled: shadows,
                    ..default()
                }),
                LightKind::Spot {
                    radius_m, cone_deg, ..
                } => {
                    let outer = (cone_deg * 0.5).to_radians();
                    world.spawn(SpotLight {
                        intensity,
                        color,
                        radius: *radius_m,
                        range: 60.0,
                        outer_angle: outer,
                        inner_angle: outer * 0.75,
                        shadow_maps_enabled: shadows,
                        ..default()
                    })
                }
            };
            if light.volumetric {
                entity.insert(VolumetricLight);
            }
            entity.insert(Transform::default());
            entity.id()
        })
        .collect()
}

/// A tileable 3D density field of billowing smoke: four octaves of value noise
/// whose lattice wraps at the texture edge, so the texture can scroll.
pub fn smoke_texture(side: u32) -> Image {
    fn hash(x: i32, y: i32, z: i32) -> f32 {
        let mut h = (x as u32).wrapping_mul(0x8da6_b343)
            ^ (y as u32).wrapping_mul(0xd816_3841)
            ^ (z as u32).wrapping_mul(0xcb1a_b31f);
        h ^= h >> 13;
        h = h.wrapping_mul(0x5bd1_e995);
        h ^= h >> 15;
        (h & 0xffff) as f32 / 65535.0
    }
    fn value_noise(p: Vec3, period: i32) -> f32 {
        let cell = p.floor();
        let f = p - cell;
        let s = f * f * (Vec3::splat(3.0) - 2.0 * f);
        let corner = |dx: i32, dy: i32, dz: i32| {
            let wrap = |v: f32, d: i32| (v as i32 + d).rem_euclid(period);
            hash(wrap(cell.x, dx), wrap(cell.y, dy), wrap(cell.z, dz))
        };
        let x00 = corner(0, 0, 0) + s.x * (corner(1, 0, 0) - corner(0, 0, 0));
        let x10 = corner(0, 1, 0) + s.x * (corner(1, 1, 0) - corner(0, 1, 0));
        let x01 = corner(0, 0, 1) + s.x * (corner(1, 0, 1) - corner(0, 0, 1));
        let x11 = corner(0, 1, 1) + s.x * (corner(1, 1, 1) - corner(0, 1, 1));
        let y0 = x00 + s.y * (x10 - x00);
        let y1 = x01 + s.y * (x11 - x01);
        y0 + s.z * (y1 - y0)
    }
    let mut voxels = Vec::with_capacity((side as usize).pow(3));
    for z in 0..side {
        for y in 0..side {
            for x in 0..side {
                let p = (Vec3::new(x as f32, y as f32, z as f32) + 0.5) / side as f32;
                let mut sum = 0.0;
                let mut amplitude = 0.5;
                for octave in 0..4 {
                    let period = 4 << octave;
                    sum += amplitude * value_noise(p * period as f32, period);
                    amplitude *= 0.5;
                }
                // Keep the denser half of the field and spread it over 0..1.
                let density = ((sum - 0.42) / 0.3).clamp(0.0, 1.0);
                voxels.push((255.0 * density * density) as u8);
            }
        }
    }
    let mut image = Image::new(
        Extent3d {
            width: side,
            height: side,
            depth_or_array_layers: side,
        },
        TextureDimension::D3,
        voxels,
        TextureFormat::R8Unorm,
        RenderAssetUsages::default(),
    );
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        address_mode_w: ImageAddressMode::Repeat,
        ..ImageSamplerDescriptor::linear()
    });
    image
}

fn sky_cubemap(world: &mut World, sky: &Sky) -> Handle<Image> {
    let mix3 = |a: [f32; 3], b: [f32; 3], t: f32| Vec3::from(a).lerp(Vec3::from(b), t);
    let cube = solarik_reference::scene::cubemap(256, |direction| {
        if direction.y >= 0.0 {
            mix3(sky.horizon, sky.zenith, direction.y.sqrt())
        } else {
            mix3(sky.horizon, sky.ground, (-direction.y * 4.0).min(1.0))
        }
    });
    let image = world.resource_mut::<Assets<Image>>().add(cube);
    world.insert_resource(SolarikSkyLight {
        image: Some(image.clone()),
        intensity: sky.intensity,
    });
    image
}

fn placement_transform(placement: &Placement, t: f32) -> Transform {
    let [yaw, pitch, roll] = placement.rotation_deg.sample(t).map(f32::to_radians);
    Transform {
        translation: Vec3::from(placement.position.sample(t)),
        rotation: Quat::from_euler(EulerRot::YXZ, yaw, pitch, roll),
        scale: Vec3::splat(placement.scale),
    }
}

impl Stage {
    /// Load, place and light the scene, and spawn its camera rendering into `target`.
    pub fn build(app: &mut App, description: &Description, target: Handle<Image>) -> Result<Self> {
        let instances = load_instances(app, description)?;
        let world = app.world_mut();
        let near = match &description.benchmark {
            Some(scene) => load_benchmark(world, &scene.id)?,
            None => 0.01,
        };
        let mut registrations = Vec::new();
        apply_materials(world, description, &mut registrations)?;
        let props = spawn_props(world, description, &instances, &mut registrations)?;
        let lights = spawn_lights(world, description);
        let sky = match &description.sky {
            Some(sky) => Some((sky_cubemap(world, sky), sky.intensity)),
            // A benchmark scene with an environment map has inserted its sky.
            None => world
                .get_resource::<SolarikSkyLight>()
                .and_then(|sky| Some((sky.image.clone()?, sky.intensity))),
        };
        let fog = description.fog.as_ref().map(|fog| {
            let texture = world.resource_mut::<Assets<Image>>().add(smoke_texture(64));
            world
                .spawn((
                    FogVolume {
                        density_texture: Some(texture),
                        density_factor: fog.density.sample(0.0)[0],
                        absorption: fog.absorption,
                        scattering: fog.scattering,
                        scattering_asymmetry: fog.asymmetry,
                        ..default()
                    },
                    Transform::default(),
                ))
                .id()
        });
        let camera_spec = &description.camera;
        let mut camera = world.spawn((
            Camera3d::default(),
            Camera {
                clear_color: ClearColorConfig::Custom(Color::BLACK),
                ..default()
            },
            RenderTarget::Image(target.into()),
            Hdr,
            Msaa::Off,
            Projection::Perspective(PerspectiveProjection {
                fov: camera_spec.fov_deg.to_radians(),
                near,
                ..default()
            }),
            Exposure {
                ev100: camera_spec.exposure_ev100,
            },
            match camera_spec.tone_curve.recorder_curve() {
                None => (Tonemapping::AgX, DebandDither::Enabled),
                // The target receives scene-linear values; the recorder
                // applies the curve and dithers when it writes a frame.
                Some(_) => (Tonemapping::None, DebandDither::Disabled),
            },
            ShadowLodOrigin,
            SolarikLighting::default(),
            bevy::anti_alias::taa::TemporalAntiAliasing::default(),
            Transform::default(),
        ));
        if let Some((image, brightness)) = sky {
            // Rays that leave the scene read SolarikSkyLight; the camera's
            // own background is Bevy's skybox of the same cubemap.
            camera.insert(Skybox {
                image: Some(image),
                brightness,
                ..default()
            });
        }
        camera.insert(match camera_spec.lighting_rate {
            LightingRate::Automatic => SolarikLightingRate::Automatic,
            LightingRate::EveryPixel => SolarikLightingRate::EveryPixel,
        });
        if let Some(lens) = &camera_spec.lens {
            camera.insert(
                CinematicLens {
                    focus_distance_m: 1.0,
                    f_number: lens.f_number,
                    max_blur_pixels: lens.max_blur_pixels,
                    bloom_fraction: lens.bloom_fraction,
                    ..default()
                }
                .components()?,
            );
        }
        if let Some(fog) = &description.fog {
            camera.insert((
                VolumetricFog {
                    step_count: 64,
                    ambient_intensity: 0.0,
                    ..default()
                },
                if fog.second_order {
                    FogScattering::SecondOrder
                } else {
                    FogScattering::Single
                },
            ));
        }
        let camera = camera.id();
        let stage = Self {
            camera,
            instances,
            props,
            lights,
            fog,
            _registrations: registrations,
        };
        stage.pose(world, description, 0.0)?;
        Ok(stage)
    }

    /// Move every keyframed entity to its state at `t` seconds.
    pub fn pose(&self, world: &mut World, description: &Description, t: f32) -> Result<()> {
        for (entity, instance) in self.instances.iter().zip(&description.instances) {
            world
                .entity_mut(*entity)
                .insert(placement_transform(&instance.placement, t));
        }
        for (entity, prop) in self.props.iter().zip(&description.props) {
            world
                .entity_mut(*entity)
                .insert(placement_transform(&prop.placement, t));
        }
        for (entity, light) in self.lights.iter().zip(&description.lights) {
            let intensity = light.intensity.sample(t)[0];
            let mut e = world.entity_mut(*entity);
            match &light.kind {
                LightKind::Sun {
                    elevation_azimuth_deg,
                    ..
                } => {
                    let to_sun = sun_direction(elevation_azimuth_deg.sample(t));
                    e.insert(Transform::from_translation(to_sun).looking_at(Vec3::ZERO, Vec3::Y));
                    e.get_mut::<DirectionalLight>()
                        .ok_or("sun lost its light")?
                        .illuminance = intensity;
                }
                LightKind::Point { position, .. } => {
                    e.insert(Transform::from_translation(Vec3::from(position.sample(t))));
                    e.get_mut::<PointLight>()
                        .ok_or("point light lost its light")?
                        .intensity = intensity;
                }
                LightKind::Spot {
                    position, target, ..
                } => {
                    let from = Vec3::from(position.sample(t));
                    let to = Vec3::from(target.sample(t));
                    e.insert(Transform::from_translation(from).looking_at(to, Vec3::Y));
                    e.get_mut::<SpotLight>()
                        .ok_or("spot light lost its light")?
                        .intensity = intensity;
                }
            }
        }
        if let (Some(entity), Some(fog)) = (self.fog, &description.fog) {
            let mut e = world.entity_mut(entity);
            let mut transform = placement_transform(&fog.placement, t);
            transform.scale *= Vec3::from(fog.size);
            e.insert(transform);
            let mut volume = e.get_mut::<FogVolume>().ok_or("fog lost its volume")?;
            volume.density_factor = fog.density.sample(t)[0];
            volume.density_texture_offset = Vec3::from(fog.drift_per_second) * t;
        }
        let camera = &description.camera;
        let eye = Vec3::from(camera.eye.sample(t));
        let target = Vec3::from(camera.target.sample(t));
        let view = Transform::from_translation(eye).looking_at(target, Vec3::Y);
        let mut e = world.entity_mut(self.camera);
        if let Some(lens) = &camera.lens {
            let focus = Vec3::from(lens.focus.sample(t));
            let depth = (focus - eye).dot(*view.forward()).max(0.1);
            e.get_mut::<DepthOfField>()
                .ok_or("camera lost its depth of field")?
                .focal_distance = depth;
        }
        e.insert(view);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_smoke_texture_tiles_and_has_clear_and_dense_regions() {
        let side = 32;
        let image = smoke_texture(side);
        let data = image.data.as_deref().expect("voxels");
        let at = |x: u32, y: u32, z: u32| f32::from(data[((z * side + y) * side + x) as usize]);
        let clear = data.iter().filter(|v| **v == 0).count();
        let dense = data.iter().filter(|v| **v > 128).count();
        let total = data.len();
        assert!(
            clear > total / 10 && dense > total / 50,
            "{clear} clear, {dense} dense of {total}"
        );
        // Opposite faces differ by about one voxel step, as in the interior.
        let mut seam = 0.0;
        let mut interior = 0.0;
        for z in 0..side {
            for y in 0..side {
                seam += (at(side - 1, y, z) - at(0, y, z)).abs();
                interior += (at(side / 2, y, z) - at(side / 2 - 1, y, z)).abs();
            }
        }
        assert!(
            seam < 2.0 * interior + 1.0,
            "seam {seam} against interior {interior}"
        );
    }

    #[test]
    fn the_sun_direction_follows_elevation_and_azimuth() {
        assert!(sun_direction([90.0, 0.0]).abs_diff_eq(Vec3::Y, 1e-6));
        assert!(sun_direction([0.0, 0.0]).abs_diff_eq(Vec3::Z, 1e-6));
        assert!(sun_direction([0.0, 90.0]).abs_diff_eq(Vec3::X, 1e-6));
    }

    #[test]
    fn a_dielectric_spec_makes_a_closed_refracting_solid() {
        let mut material = StandardMaterial {
            alpha_mode: AlphaMode::Blend,
            base_color: Color::srgba(1.0, 1.0, 1.0, 0.3),
            ..default()
        };
        let spec: MaterialSpec =
            serde_json::from_str(r#"{"dielectric": {"ior": 1.5}}"#).expect("spec");
        apply_spec(&mut material, &spec);
        assert_eq!(material.alpha_mode, AlphaMode::Opaque);
        assert_eq!(material.specular_transmission, 1.0);
        assert!(material.thickness > 0.0);
        assert_eq!(material.base_color.alpha(), 1.0);
        // (0.5 / 2.5)² = 0.04 = 0.16 r² gives r = 0.5.
        assert!((material.reflectance - 0.5).abs() < 1e-6);
    }
}
