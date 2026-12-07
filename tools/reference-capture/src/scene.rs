pub mod actor;
pub mod arcade;
pub mod benchmark;
pub mod caustic_bench;
pub mod emitter_sides;
pub mod kitchen;
pub mod mirrors;
pub mod shadow_edge;
pub mod sky_disc;
pub mod studio;
pub mod subsurface;
pub mod sun_fence;
mod vanity;

use super::Result;
use bevy::{
    asset::RenderAssetUsages,
    color::ColorToPacked,
    image::ImageSampler,
    light::SunDisk,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
    render::render_resource::{
        Extent3d, TextureDimension, TextureFormat, TextureViewDescriptor, TextureViewDimension,
    },
};
use bevy_solarik::scene::RaytracingMesh3d;
use std::f32::consts::{PI, TAU};

pub const PANEL: Vec2 = Vec2::new(1.7, 1.1);
pub const RADIANCE: [f32; 3] = [8.0, 2.0, 0.5];

#[derive(Clone, Copy, PartialEq)]
pub enum Subject {
    Calibration,
    Arcade,
    Desk,
    Vanity,
    Kitchen,
    KitchenPanes,
    KitchenCounter,
    Actor,
    ActorBaked,
    Mirrors,
    /// One case of `validation/subsurface_cases.json`, by index.
    Subsurface(usize),
    /// Bust, candle and marble block under a moving light.
    Studio,
    /// The studio with opaque materials in place of subsurface scattering.
    StudioOpaque,
    /// A fence under a sun that turns, jumps 90 degrees, switches off and on.
    SunFence,
    /// One case of `validation/caustic_cases.json`, by index.
    CausticBench(usize),
    /// One case of `shadow_edge::CASES`, by index.
    ShadowEdge(usize),
    /// One scene of `benchmark/scenes.json`, by index.
    Benchmark(usize),
    /// Two double-sided squares; the camera sees the front face of the left
    /// one and the back face of the right one.
    TwoSided,
    /// A rough metal floor that reflects one square emitter, seen with the
    /// vertical field of view `GLOSSY_FLOOR_FOVS[index]`.
    GlossyFloor(usize),
    /// Two squares side by side: the left one has a base colour texture, the
    /// right one has the mean colour of that texture. `PANEL_PAIR_CASES[index]`
    /// gives their roughness and the camera's vertical field of view.
    PanelPair(usize),
    /// A board `LOW_BOARD_GAP` above a floor under a uniform sky; the camera
    /// sees the floor under the board.
    LowBoard,
    /// One case of `emitter_sides::CASES`, by index.
    EmitterSides(usize),
    /// One case of `sky_disc::CASES`, by index.
    SkyDisc(usize),
    /// A closed room with a rough metal floor and an emitting strip low on
    /// one end wall; the camera looks at the other end wall.
    GlossyRoom,
}

/// A camera pose with its vertical field of view and near plane.
pub struct View {
    pub transform: Transform,
    pub fov_degrees: f32,
    pub near: f32,
}

impl Subject {
    pub fn name(self) -> &'static str {
        match self {
            Self::Calibration => "calibration",
            Self::TwoSided => "two-sided",
            Self::GlossyFloor(_) => "glossy-floor",
            Self::PanelPair(_) => "panel-pair",
            Self::LowBoard => "low-board",
            Self::EmitterSides(case) => emitter_sides::CASES[case].name,
            Self::SkyDisc(case) => sky_disc::CASES[case].name,
            Self::GlossyRoom => "glossy-room",
            Self::Arcade => "arcade",
            Self::Desk => "desk",
            Self::Vanity => "vanity",
            Self::Kitchen => "kitchen",
            Self::KitchenPanes => "kitchen-panes",
            Self::KitchenCounter => "kitchen-counter",
            Self::Mirrors => "mirrors",
            Self::Actor => "actor",
            Self::ActorBaked => "actor-baked",
            Self::Subsurface(case) => &subsurface::SPEC.cases[case].name,
            Self::Studio => "studio",
            Self::StudioOpaque => "studio-opaque",
            Self::SunFence => "sun-fence",
            Self::CausticBench(case) => &caustic_bench::SPEC.cases[case].name,
            Self::ShadowEdge(case) => shadow_edge::CASES[case].name,
            Self::Benchmark(index) => &benchmark::MANIFEST.scenes[index].id,
        }
    }

    /// The camera pose. A benchmark scene keeps its own camera matrix and
    /// near plane; other subjects look at their target with +y up.
    pub fn view(self) -> Result<View> {
        if let Self::Benchmark(index) = self {
            let view = benchmark::view(&benchmark::read(index)?);
            return Ok(View {
                transform: view.transform,
                fov_degrees: view.fov_degrees,
                near: view.near,
            });
        }
        let (eye, target, fov_degrees) = self.camera();
        let near = if matches!(
            self,
            Self::Kitchen | Self::KitchenPanes | Self::KitchenCounter
        ) {
            0.001
        } else {
            PerspectiveProjection::default().near
        };
        Ok(View {
            transform: Transform::from_translation(eye).looking_at(target, Vec3::Y),
            fov_degrees,
            near,
        })
    }

    pub fn camera(self) -> (Vec3, Vec3, f32) {
        match self {
            Self::Arcade => {
                let pose = arcade::camera(0);
                (pose.translation, pose.translation + *pose.forward(), 54.0)
            }
            Self::Mirrors => mirrors::camera(0, false),
            Self::Subsurface(case) => subsurface::SPEC.camera(case),
            Self::Studio | Self::StudioOpaque => studio::camera(),
            Self::SunFence => sun_fence::camera(),
            Self::CausticBench(_) => caustic_bench::SPEC.camera(),
            Self::ShadowEdge(case) => shadow_edge::camera(case),
            Self::Calibration | Self::TwoSided => (Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, 45.0),
            Self::GlossyFloor(index) => (
                Vec3::new(0.0, 4.0, 4.0),
                Vec3::ZERO,
                GLOSSY_FLOOR_FOVS[index],
            ),
            Self::PanelPair(index) => (
                Vec3::new(0.0, 0.0, PANEL_PAIR_CAMERA_DISTANCE),
                Vec3::ZERO,
                PANEL_PAIR_CASES[index].fov_degrees,
            ),
            Self::LowBoard => (Vec3::new(0.0, 0.9, 4.0), Vec3::new(0.0, 0.0, -0.1), 40.0),
            Self::EmitterSides(case) => emitter_sides::camera(case),
            Self::SkyDisc(case) => sky_disc::camera(case),
            Self::GlossyRoom => (Vec3::new(0.0, 1.5, 3.2), Vec3::new(0.0, 1.0, -4.0), 55.0),
            Self::Actor | Self::ActorBaked => actor::camera(),
            Self::Kitchen | Self::KitchenPanes | Self::KitchenCounter => kitchen::camera(0.0),
            Self::Desk => (Vec3::new(1.85, 1.55, 3.25), Vec3::new(0.0, 0.74, 0.0), 35.0),
            Self::Vanity => (Vec3::new(0.32, 1.27, 2.40), Vec3::new(0.0, 1.02, 0.0), 48.0),
            // The scene file holds the camera; an unreadable file is reported by `view`.
            Self::Benchmark(index) => benchmark::read(index)
                .map(|scene| {
                    let view = benchmark::view(&scene);
                    let eye = view.transform.translation;
                    (eye, eye + *view.transform.forward(), view.fov_degrees)
                })
                .unwrap_or((Vec3::Z, Vec3::ZERO, 45.0)),
        }
    }
}

/// A cubemap of `size` x `size` texels per face for `SolarikSkyLight`. Each
/// texel holds `radiance(direction)` for the world direction that the
/// renderer's sky lookup maps to it. Values above the largest 16-bit float,
/// 65,504, are stored as 65,504.
pub fn cubemap(size: u32, radiance: impl Fn(Vec3) -> Vec3) -> Image {
    let mut bytes = Vec::with_capacity((size * size * 6 * 8) as usize);
    for face in 0..6 {
        for y in 0..size {
            for x in 0..size {
                let u = (2.0 * x as f32 + 1.0) / size as f32 - 1.0;
                let v = (2.0 * y as f32 + 1.0) / size as f32 - 1.0;
                let direction = match face {
                    0 => Vec3::new(1.0, -v, -u),
                    1 => Vec3::new(-1.0, -v, u),
                    2 => Vec3::new(u, 1.0, v),
                    3 => Vec3::new(u, -1.0, -v),
                    4 => Vec3::new(u, -v, 1.0),
                    _ => Vec3::new(-u, -v, -1.0),
                }
                .normalize();
                // A cube texture is left-handed: the renderer looks up the
                // world direction (x, y, z) at the cube direction (x, y, -z).
                let world = direction * Vec3::new(1.0, 1.0, -1.0);
                for value in radiance(world).extend(1.0).to_array() {
                    let stored = half::f16::from_f32(value.min(half::f16::MAX.to_f32()));
                    bytes.extend_from_slice(&stored.to_le_bytes());
                }
            }
        }
    }
    let mut cube = Image::new(
        Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 6,
        },
        TextureDimension::D2,
        bytes,
        TextureFormat::Rgba16Float,
        RenderAssetUsages::default(),
    );
    cube.texture_view_descriptor = Some(TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        ..default()
    });
    cube
}

/// Entities are released together when the same renderer advances to the next subject.
#[derive(Component)]
pub struct SceneObject;

/// The sheet on the drafting pad, which a game can edit independently of the notebooks.
#[derive(Component)]
pub struct DeskSheet;

/// Give a scene mesh the index format and tangents used by its ray-traced instance.
pub fn ray_mesh(world: &mut World, mut mesh: Mesh) -> Result<Handle<Mesh>> {
    if let Some(Indices::U16(indices)) = mesh.indices() {
        mesh.insert_indices(Indices::U32(
            indices.iter().copied().map(u32::from).collect(),
        ));
    }
    if !mesh.contains_attribute(Mesh::ATTRIBUTE_TANGENT) {
        mesh.generate_tangents()?;
    }
    mesh.enable_raytracing = true;
    Ok(world.resource_mut::<Assets<Mesh>>().add(mesh))
}

fn place(
    world: &mut World,
    mesh: &Handle<Mesh>,
    material: &Handle<StandardMaterial>,
    transform: Transform,
) -> Entity {
    world
        .spawn((
            SceneObject,
            Mesh3d(mesh.clone()),
            RaytracingMesh3d(mesh.clone()),
            MeshMaterial3d(material.clone()),
            transform,
        ))
        .id()
}

fn material(
    world: &mut World,
    rgb: [f32; 3],
    roughness: f32,
    metallic: f32,
) -> Handle<StandardMaterial> {
    world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: Color::srgb(rgb[0], rgb[1], rgb[2]),
            perceptual_roughness: roughness,
            metallic,
            ..default()
        })
}

fn emissive(world: &mut World, rgb: [f32; 3]) -> Handle<StandardMaterial> {
    world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: Color::BLACK,
            emissive: LinearRgba::rgb(rgb[0], rgb[1], rgb[2]),
            reflectance: 0.0,
            perceptual_roughness: 0.0,
            ..default()
        })
}

pub fn setup(world: &mut World, subject: Subject) -> Result<usize> {
    match subject {
        Subject::Calibration => {
            let mesh = ray_mesh(world, Mesh::from(Rectangle::new(PANEL.x, PANEL.y)))?;
            let glow = emissive(world, RADIANCE);
            place(world, &mesh, &glow, Transform::IDENTITY);
        }
        Subject::Desk => desk(world)?,
        Subject::TwoSided => two_sided(world)?,
        Subject::GlossyFloor(_) => glossy_floor(world)?,
        Subject::PanelPair(index) => panel_pair(world, &PANEL_PAIR_CASES[index])?,
        Subject::LowBoard => low_board(world)?,
        Subject::EmitterSides(case) => emitter_sides::setup(world, case)?,
        Subject::SkyDisc(case) => sky_disc::setup(world, case)?,
        Subject::GlossyRoom => glossy_room(world)?,
        Subject::Arcade => arcade::setup(world)?,
        Subject::Actor | Subject::ActorBaked => {
            actor::setup(world, (subject == Subject::ActorBaked).then_some(120))?
        }
        Subject::Mirrors => mirrors::setup(world)?,
        Subject::Subsurface(case) => subsurface::setup(world, case)?,
        Subject::Studio => studio::setup(world, studio::Interior::Subsurface)?,
        Subject::StudioOpaque => studio::setup(world, studio::Interior::Opaque)?,
        Subject::SunFence => sun_fence::setup(world)?,
        Subject::CausticBench(case) => caustic_bench::setup(world, case)?,
        Subject::ShadowEdge(case) => shadow_edge::setup(world, case)?,
        Subject::Vanity => vanity::setup(world)?,
        Subject::Benchmark(index) => {
            let notes = benchmark::setup(world, index)?;
            world.insert_resource(benchmark::Notes(notes));
        }
        Subject::Kitchen | Subject::KitchenPanes | Subject::KitchenCounter => {
            kitchen::setup(world, subject)?;
            if subject == Subject::KitchenPanes {
                kitchen::use_thin_panes(world, true);
            }
        }
    }
    Ok(world
        .query_filtered::<Entity, (
            With<SceneObject>,
            Or<(
                With<RaytracingMesh3d>,
                With<bevy_solarik::scene::paging::PagedMesh3d>,
            )>,
        )>()
        .iter(world)
        .count())
}

/// Centre of the `TwoSided` square whose front face the camera sees; the
/// other square is mirrored across x = 0.
pub const TWO_SIDED_CENTRE: Vec3 = Vec3::new(-0.6, 0.0, 0.0);

/// Two 1 m white diffuse double-sided squares at x = -0.6 m and x = 0.6 m.
/// The right square is turned 180 degrees about y, so its geometric normal
/// points away from the camera. A 1 m square emitter 2 m above and 1.5 m in
/// front of them, facing the origin, lights both from the camera's side.
fn two_sided(world: &mut World) -> Result<()> {
    let mesh = ray_mesh(world, Mesh::from(Rectangle::new(1.0, 1.0)))?;
    let white = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: Color::linear_rgb(0.8, 0.8, 0.8),
            perceptual_roughness: 1.0,
            reflectance: 0.0,
            double_sided: true,
            cull_mode: None,
            ..default()
        });
    place(
        world,
        &mesh,
        &white,
        Transform::from_translation(TWO_SIDED_CENTRE),
    );
    place(
        world,
        &mesh,
        &white,
        Transform::from_translation(-TWO_SIDED_CENTRE).with_rotation(Quat::from_rotation_y(PI)),
    );
    let light = emissive(world, [20.0, 20.0, 20.0]);
    let position = Vec3::new(0.0, 2.0, 1.5);
    // `looking_at` turns local -z toward its target, so the emitting +z face
    // points at the origin.
    place(
        world,
        &mesh,
        &light,
        Transform::from_translation(position).looking_at(2.0 * position, Vec3::Y),
    );
    Ok(())
}

/// Vertical fields of view, in degrees, of the `GlossyFloor` camera. At 360
/// image rows the realtime renderer traces lighting rays at one pixel of each
/// 2 x 2, 3 x 3 and 4 x 4 pixel cell for these three values, in this order;
/// a unit test of `lighting_cell_width` in `bevy_solarik` checks these widths.
pub const GLOSSY_FLOOR_FOVS: [f32; 3] = [24.0, 19.0, 16.0];

/// An 8 m square metal floor at y = 0 with GGX alpha 0.04, and a 0.4 m
/// square emitter at (0, 4, -4) that faces the origin. The camera at
/// (0, 4, 4) looks at the origin, so the emitter's reflection is centred in
/// the image and the emitter itself is outside the image.
fn glossy_floor(world: &mut World) -> Result<()> {
    let floor = ray_mesh(world, Mesh::from(Rectangle::new(8.0, 8.0)))?;
    let metal = material(world, [0.8, 0.8, 0.8], 0.2, 1.0);
    place(
        world,
        &floor,
        &metal,
        Transform::from_rotation(Quat::from_rotation_x(-PI / 2.0)),
    );
    let panel = ray_mesh(world, Mesh::from(Rectangle::new(0.4, 0.4)))?;
    let light = emissive(world, [50.0, 50.0, 50.0]);
    let position = Vec3::new(0.0, 4.0, -4.0);
    // `looking_at` turns local -z toward its target, so the emitting +z face
    // points at the origin.
    place(
        world,
        &panel,
        &light,
        Transform::from_translation(position).looking_at(2.0 * position, Vec3::Y),
    );
    Ok(())
}

/// One case of the `PanelPair` subject.
pub struct PanelPairCase {
    /// Perceptual roughness of both squares.
    pub roughness: f32,
    /// Vertical field of view of the camera, in degrees.
    pub fov_degrees: f32,
}

/// At 360 image rows the realtime renderer traces lighting rays in every
/// pixel at 45 degrees and in one pixel of each 2 x 2 pixel cell at 24
/// degrees. A perceptual roughness of 0.12 is below 0.15, the value below
/// which the specular lobe of a surface is not filtered.
pub const PANEL_PAIR_CASES: [PanelPairCase; 3] = [
    PanelPairCase {
        roughness: 0.6,
        fov_degrees: 45.0,
    },
    PanelPairCase {
        roughness: 0.6,
        fov_degrees: 24.0,
    },
    PanelPairCase {
        roughness: 0.12,
        fov_degrees: 45.0,
    },
];

/// Distance in metres from the `PanelPair` camera to the plane of the squares.
pub const PANEL_PAIR_CAMERA_DISTANCE: f32 = 3.4;

/// Distance in metres from the centre of each `PanelPair` square to x = 0.
/// The textured square is at -x, the plain square at +x.
pub const PANEL_PAIR_OFFSET: f32 = 0.6;

/// Two 1 m squares in the plane z = 0 that face +z. The left square's base
/// colour texture holds (0.5, 0.35, 0.2) x (1 + 0.5 sin(16 pi u) sin(16 pi v)),
/// 8 periods per side; the right square has the mean colour of the texture's
/// texels. A 1 m square emitter 2 m above them and 1.2 m in front faces down
/// and lights both squares and a 6 m square floor 0.55 m below their centres.
/// The scene is mirror-symmetric about x = 0 except for the texture, so both
/// squares receive the same light.
fn panel_pair(world: &mut World, case: &PanelPairCase) -> Result<()> {
    const TEXELS: u32 = 128;
    const COLOUR: [f32; 3] = [0.5, 0.35, 0.2];
    let wave = |texel: u32| (8.0 * TAU * (texel as f32 + 0.5) / TEXELS as f32).sin();
    let mut data = Vec::with_capacity((TEXELS * TEXELS * 4) as usize);
    let mut sum = Vec3::ZERO;
    for y in 0..TEXELS {
        for x in 0..TEXELS {
            let scale = 1.0 + 0.5 * wave(x) * wave(y);
            let [r, g, b] = COLOUR.map(|channel| channel * scale);
            let bytes = Srgba::from(LinearRgba::rgb(r, g, b)).to_u8_array();
            sum += LinearRgba::from(Srgba::from_u8_array(bytes)).to_vec3();
            data.extend(bytes);
        }
    }
    let mean = sum / (TEXELS * TEXELS) as f32;
    let mut image = Image::new(
        Extent3d {
            width: TEXELS,
            height: TEXELS,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    );
    image.sampler = ImageSampler::linear();
    let image = world.resource_mut::<Assets<Image>>().add(image);
    let mut materials = world.resource_mut::<Assets<StandardMaterial>>();
    let textured = materials.add(StandardMaterial {
        base_color_texture: Some(image),
        perceptual_roughness: case.roughness,
        ..default()
    });
    let plain = materials.add(StandardMaterial {
        base_color: Color::linear_rgb(mean.x, mean.y, mean.z),
        perceptual_roughness: case.roughness,
        ..default()
    });
    let square = ray_mesh(world, Mesh::from(Rectangle::new(1.0, 1.0)))?;
    for (material, x) in [(&textured, -PANEL_PAIR_OFFSET), (&plain, PANEL_PAIR_OFFSET)] {
        place(world, &square, material, Transform::from_xyz(x, 0.0, 0.0));
    }
    let floor = ray_mesh(world, Mesh::from(Rectangle::new(6.0, 6.0)))?;
    let white = material(world, [0.8, 0.8, 0.8], 1.0, 0.0);
    place(
        world,
        &floor,
        &white,
        Transform::from_xyz(0.0, -0.55, 0.0).with_rotation(Quat::from_rotation_x(-PI / 2.0)),
    );
    let light = emissive(world, [20.0, 20.0, 20.0]);
    // A rotation of 90 degrees about x turns the emitting +z face toward -y.
    place(
        world,
        &square,
        &light,
        Transform::from_xyz(0.0, 2.0, 1.2).with_rotation(Quat::from_rotation_x(PI / 2.0)),
    );
    Ok(())
}

/// Height in metres of the underside of the `LowBoard` board above the floor.
pub const LOW_BOARD_GAP: f32 = 0.08;

/// Distance in metres from the front edge of the `LowBoard` board, at z = 0,
/// to its back edge.
pub const LOW_BOARD_DEPTH: f32 = 0.6;

/// A 6 m square floor at y = 0 and a board 2.4 m wide, `LOW_BOARD_DEPTH` deep
/// and 0.1 m thick whose underside is `LOW_BOARD_GAP` above the floor. The
/// board covers the floor from z = 0 back to z = -`LOW_BOARD_DEPTH`. A sky of
/// radiance 1 in every direction is the only light source, so no light takes
/// the renderer's direct lighting path. The floor in front of the board sees
/// the sky; the floor under the board sees the sky only through the gap, and
/// the light on it falls to a fraction within a distance equal to the gap.
/// The camera at (0, 0.9, 4) looks under the board and sees the floor up to
/// 0.39 m behind the front edge. At 360 image rows one pixel covers 8 mm
/// across the view direction and 36 mm of the floor along it.
fn low_board(world: &mut World) -> Result<()> {
    const THICKNESS: f32 = 0.1;
    let white = material(world, [0.8, 0.8, 0.8], 1.0, 0.0);
    let floor = ray_mesh(world, Mesh::from(Rectangle::new(6.0, 6.0)))?;
    place(
        world,
        &floor,
        &white,
        Transform::from_rotation(Quat::from_rotation_x(-PI / 2.0)),
    );
    let board = ray_mesh(
        world,
        Mesh::from(Cuboid::new(2.4, THICKNESS, LOW_BOARD_DEPTH)),
    )?;
    place(
        world,
        &board,
        &white,
        Transform::from_xyz(0.0, LOW_BOARD_GAP + 0.5 * THICKNESS, -0.5 * LOW_BOARD_DEPTH),
    );
    let sky = world
        .resource_mut::<Assets<Image>>()
        .add(cubemap(4, |_| Vec3::ONE));
    world.insert_resource(bevy_solarik::scene::SolarikSkyLight {
        image: Some(sky),
        intensity: 1.0,
    });
    Ok(())
}

/// Half of the length in metres of the `GlossyRoom` room along z. The far end
/// wall, which the camera looks at, is at z = -`GLOSSY_ROOM_HALF_LENGTH`.
pub const GLOSSY_ROOM_HALF_LENGTH: f32 = 4.0;

/// A closed room 3 m wide, 2.5 m high and 8 m long. The floor is a metal of
/// base colour 0.8 and perceptual roughness 0.3, which is a GGX roughness of
/// 0.09. The walls and the ceiling are rough non-metals of base colour 0.7.
/// The only light is a strip 2 m wide and 0.3 m high of radiance 20 on the
/// near end wall, 0.3 m to 0.6 m above the floor. The far end wall receives
/// the strip's light directly and again by reflection from the floor; the
/// reflected light leaves the floor at 2 to 21 degrees from the floor's
/// plane. The camera at (0, 1.5, 3.2) has the strip behind it.
fn glossy_room(world: &mut World) -> Result<()> {
    const WIDTH: f32 = 3.0;
    const HEIGHT: f32 = 2.5;
    const LENGTH: f32 = 2.0 * GLOSSY_ROOM_HALF_LENGTH;
    let metal = material(world, [0.8, 0.8, 0.8], 0.3, 1.0);
    let wall = material(world, [0.7, 0.7, 0.7], 1.0, 0.0);
    // A `Rectangle` faces +z. Each face of the room faces the room's inside.
    let level = ray_mesh(world, Mesh::from(Rectangle::new(WIDTH, LENGTH)))?;
    let end = ray_mesh(world, Mesh::from(Rectangle::new(WIDTH, HEIGHT)))?;
    let side = ray_mesh(world, Mesh::from(Rectangle::new(LENGTH, HEIGHT)))?;
    let faces = [
        (&level, &metal, Vec3::ZERO, Quat::from_rotation_x(-PI / 2.0)),
        (
            &level,
            &wall,
            Vec3::new(0.0, HEIGHT, 0.0),
            Quat::from_rotation_x(PI / 2.0),
        ),
        (
            &end,
            &wall,
            Vec3::new(0.0, 0.5 * HEIGHT, -GLOSSY_ROOM_HALF_LENGTH),
            Quat::IDENTITY,
        ),
        (
            &end,
            &wall,
            Vec3::new(0.0, 0.5 * HEIGHT, GLOSSY_ROOM_HALF_LENGTH),
            Quat::from_rotation_y(PI),
        ),
        (
            &side,
            &wall,
            Vec3::new(-0.5 * WIDTH, 0.5 * HEIGHT, 0.0),
            Quat::from_rotation_y(PI / 2.0),
        ),
        (
            &side,
            &wall,
            Vec3::new(0.5 * WIDTH, 0.5 * HEIGHT, 0.0),
            Quat::from_rotation_y(-PI / 2.0),
        ),
    ];
    for (mesh, material, position, rotation) in faces {
        place(
            world,
            mesh,
            material,
            Transform::from_translation(position).with_rotation(rotation),
        );
    }
    let strip = ray_mesh(world, Mesh::from(Rectangle::new(2.0, 0.3)))?;
    let light = emissive(world, [20.0, 20.0, 20.0]);
    place(
        world,
        &strip,
        &light,
        Transform::from_xyz(0.0, 0.45, GLOSSY_ROOM_HALF_LENGTH - 0.01)
            .with_rotation(Quat::from_rotation_y(PI)),
    );
    Ok(())
}

/// A surface of revolution with a rolled edge and a visible, hollow interior.
fn shade_surface(profile: &[(f32, f32)]) -> Mesh {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();
    let segments = 48u32;
    for (ring, band) in profile.windows(2).enumerate() {
        let [(r0, h0), (r1, h1)] = [band[0], band[1]];
        let slope = Vec2::new(h1 - h0, r0 - r1).normalize();
        for side in 0..=segments {
            let u = side as f32 / segments as f32;
            let (sin, cos) = (TAU * u).sin_cos();
            for (radius, height) in band {
                positions.push([radius * cos, *height, radius * sin]);
                normals.push([slope.x * cos, slope.y, slope.x * sin]);
                uvs.push([u, *height]);
            }
            if side < segments {
                let i = ring as u32 * 2 * (segments + 1) + side * 2;
                indices.extend([i, i + 1, i + 2, i + 2, i + 1, i + 3]);
            }
        }
    }
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
    .with_inserted_indices(Indices::U32(indices))
}

fn between(start: Vec3, end: Vec3, radius: f32) -> Transform {
    let axis = end - start;
    Transform::from_translation((start + end) * 0.5)
        .with_rotation(Quat::from_rotation_arc(Vec3::Y, axis.normalize()))
        .with_scale(Vec3::new(radius, axis.length(), radius))
}

fn desk(world: &mut World) -> Result<()> {
    let cube = ray_mesh(world, Cuboid::new(1.0, 1.0, 1.0).into())?;
    let cylinder = ray_mesh(world, Cylinder::new(1.0, 1.0).mesh().resolution(32).build())?;
    let sphere = ray_mesh(world, Sphere::new(1.0).mesh().uv(24, 16))?;
    let shade = ray_mesh(
        world,
        shade_surface(&[
            (0.326, 0.012),
            (0.333, 0.0),
            (0.343, 0.004),
            (0.344, 0.017),
            (0.331, 0.025),
            (0.25, 0.14),
            (0.15, 0.24),
            (0.075, 0.27),
            (0.046, 0.28),
        ]),
    )?;
    let lining = ray_mesh(
        world,
        shade_surface(&[
            (0.046, 0.267),
            (0.146, 0.227),
            (0.243, 0.128),
            (0.326, 0.012),
        ]),
    )?;
    let enamel = material(world, [0.12, 0.40, 0.34], 0.24, 0.32);
    let iron = material(world, [0.17, 0.18, 0.18], 0.33, 0.68);
    let brass = material(world, [0.76, 0.56, 0.29], 0.30, 0.72);
    let ivory = material(world, [0.88, 0.83, 0.68], 0.48, 0.08);
    let wood = material(world, [0.45, 0.31, 0.20], 0.55, 0.0);
    let wall = material(world, [0.31, 0.38, 0.41], 0.81, 0.0);
    let paper = material(world, [0.80, 0.79, 0.68], 0.85, 0.0);
    let red = material(world, [0.48, 0.17, 0.11], 0.64, 0.0);
    let ink = material(world, [0.22, 0.30, 0.34], 0.73, 0.0);
    let pencil = material(world, [0.94, 0.62, 0.13], 0.50, 0.0);
    let bulb = emissive(world, [16.0, 9.0, 3.0]);
    let block = |world: &mut World,
                 mat: &Handle<StandardMaterial>,
                 xyz: [f32; 3],
                 scale: [f32; 3],
                 angle: f32| {
        place(
            world,
            &cube,
            mat,
            Transform::from_translation(xyz.into())
                .with_rotation(Quat::from_rotation_y(angle))
                .with_scale(scale.into()),
        )
    };
    block(world, &wood, [0.0, -0.12, 0.0], [14.0, 0.24, 4.0], 0.0);
    block(world, &wall, [0.0, 2.4, -1.65], [24.0, 5.0, 0.1], 0.0);
    for (y, r, h, mat) in [
        (0.048, 0.36, 0.09, &iron),
        (0.104, 0.34, 0.044, &enamel),
        (0.141, 0.22, 0.035, &enamel),
        (0.21, 0.076, 0.115, &brass),
    ] {
        place(
            world,
            &cylinder,
            mat,
            Transform::from_xyz(-0.51, y, 0.02).with_scale(Vec3::new(r, h, r)),
        );
    }
    let foot = Vec3::new(-0.51, 0.26, 0.02);
    let elbow = Vec3::new(-0.90, 0.95, 0.02);
    let wrist = Vec3::new(-0.19, 1.56, 0.02);
    for dz in [-0.056, 0.056] {
        let off = Vec3::Z * dz;
        for (a, b) in [(foot, elbow), (elbow, wrist)] {
            place(world, &cylinder, &enamel, between(a + off, b + off, 0.032));
            let tie = Vec3::new(0.065, 0.015, 0.0);
            place(
                world,
                &cylinder,
                &iron,
                between(a + off + tie, b + off + tie, 0.012),
            );
        }
    }
    for p in [foot, elbow, wrist] {
        place(
            world,
            &cylinder,
            &iron,
            between(p - 0.095 * Vec3::Z, p + 0.095 * Vec3::Z, 0.076),
        );
        for sign in [-1.0, 1.0] {
            place(
                world,
                &cylinder,
                &brass,
                between(
                    p + sign * 0.095 * Vec3::Z,
                    p + sign * 0.109 * Vec3::Z,
                    0.039,
                ),
            );
        }
    }
    let mouth = Vec3::new(0.18, 1.27, 0.16);
    let axis = Vec3::new(-0.54, 0.76, -0.36).normalize();
    let mount =
        Transform::from_translation(mouth).with_rotation(Quat::from_rotation_arc(Vec3::Y, axis));
    place(world, &shade, &enamel, mount);
    place(world, &lining, &ivory, mount);
    place(
        world,
        &cylinder,
        &iron,
        between(wrist, mouth + 0.32 * axis, 0.048),
    );
    place(
        world,
        &cylinder,
        &brass,
        between(mouth + 0.22 * axis, mouth + 0.33 * axis, 0.065),
    );
    place(
        world,
        &sphere,
        &bulb,
        Transform::from_translation(mouth + axis * 0.077).with_scale(Vec3::splat(0.076)),
    );
    // A drafting pad with a ruled sheet, a pencil and two clothbound notebooks.
    block(world, &ink, [0.38, 0.022, 0.26], [0.89, 0.04, 0.64], 0.0);
    let sheet = block(world, &paper, [0.38, 0.048, 0.26], [0.85, 0.014, 0.61], 0.0);
    world.entity_mut(sheet).insert(DeskSheet);
    for i in 0..5 {
        block(
            world,
            &ink,
            [0.27, 0.0555, 0.10 + 0.053 * i as f32],
            [0.42, 0.001, 0.004],
            0.0,
        );
    }
    let a = Vec3::new(0.27, 0.071, 0.47);
    let b = Vec3::new(0.77, 0.071, 0.38);
    place(world, &cylinder, &pencil, between(a, b, 0.012));
    place(
        world,
        &cylinder,
        &iron,
        between(b, b + 0.027 * (b - a).normalize(), 0.008),
    );
    for (x, y, angle, mat) in [(0.84, 0.01, -0.15, &red), (0.79, 0.107, 0.13, &enamel)] {
        block(world, mat, [x, y, -0.47], [0.63, 0.018, 0.46], angle);
        block(
            world,
            &paper,
            [x, y + 0.046, -0.47],
            [0.60, 0.075, 0.43],
            angle,
        );
        block(
            world,
            mat,
            [x, y + 0.089, -0.47],
            [0.63, 0.018, 0.46],
            angle,
        );
    }
    for (position, color, illuminance, angle) in [
        (
            Vec3::new(-2.0, 3.7, 2.0),
            Color::srgb(1.0, 0.91, 0.79),
            5.2,
            0.24,
        ),
        (
            Vec3::new(2.0, 2.4, -0.9),
            Color::srgb(0.73, 0.86, 1.0),
            2.1,
            0.33,
        ),
    ] {
        world.spawn((
            SceneObject,
            DirectionalLight {
                color,
                illuminance,
                ..default()
            },
            SunDisk {
                angular_size: angle,
                ..default()
            },
            Transform::from_translation(position).looking_at(Vec3::ZERO, Vec3::Y),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The RGB value of the only texel of `face` in a cubemap of size 1.
    fn texel(image: &Image, face: usize) -> Vec3 {
        let data = image.data.as_ref().expect("a cubemap holds its texels");
        let value = |channel: usize| {
            let at = face * 8 + 2 * channel;
            half::f16::from_le_bytes([data[at], data[at + 1]]).to_f32()
        };
        Vec3::new(value(0), value(1), value(2))
    }

    #[test]
    fn a_cubemap_texel_holds_the_radiance_of_its_world_direction() {
        let cube = cubemap(1, |direction| direction * 0.5 + 0.5);
        // The cube faces are +x, -x, +y, -y, +z, -z. The sky lookup reads the
        // world direction (x, y, z) at the cube direction (x, y, -z).
        let world = [
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::NEG_Z,
            Vec3::Z,
        ];
        for (face, direction) in world.into_iter().enumerate() {
            assert_eq!(texel(&cube, face), direction * 0.5 + 0.5, "face {face}");
        }
    }

    #[test]
    fn a_cubemap_stores_radiance_above_the_half_float_range_as_65504() {
        let cube = cubemap(1, |_| Vec3::new(174_122.0, 1.0, 0.0));
        assert_eq!(texel(&cube, 0), Vec3::new(65_504.0, 1.0, 0.0));
    }
}
