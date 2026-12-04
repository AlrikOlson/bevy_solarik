//! A source-built stone arcade. Each column's carved profile and fluting vary by bay.
use super::{emissive, material, place, ray_mesh};
use crate::Result;
use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};
use std::f32::consts::{PI, TAU};

pub const ROWS: usize = 18;
pub const LANES: usize = 4;
pub const PITCH: f32 = 3.0;

/// Select the column geometry before scene setup. The playable scene streams by default.
#[derive(Resource, Default, Clone, Copy, PartialEq, Eq)]
pub enum Detail {
    Root,
    Exact,
    #[default]
    Streamed,
}

#[derive(Component)]
pub struct ArcadeColumn(pub usize);

#[derive(Component)]
pub struct Shutter;

pub fn camera(frame: u32) -> Transform {
    let t = frame.min(119) as f32;
    let z = 8.5 - t.min(72.0) * 0.30 - (t - 72.0).max(0.0) * 0.045;
    let eye = Vec3::new(0.45 * (t * 0.045).sin(), 1.62, z);
    let yaw = ((t - 46.0) / 9.0).clamp(0.0, 1.0) * 1.28 - ((t - 87.0) / 8.0).clamp(0.0, 1.0) * 2.85;
    Transform::from_translation(eye)
        .looking_at(eye + Vec3::new(yaw.sin(), 0.08, -yaw.cos()), Vec3::Y)
}

pub fn position(index: usize) -> Vec3 {
    Vec3::new(
        ((index % LANES) as f32 - 1.5) * PITCH,
        0.0,
        -((index / LANES) as f32) * PITCH,
    )
}

// Heights and radii in metres. The continuous profile keeps plinths, capitals
// and the top of each shaft at the same coordinates in both representations.
const PROFILE: &[(f32, f32)] = &[
    (0.00, 0.420),
    (0.10, 0.420),
    (0.13, 0.388),
    (0.17, 0.388),
    (0.20, 0.409),
    (0.24, 0.407),
    (0.28, 0.356),
    (0.32, 0.356),
    (0.35, 0.370),
    (0.39, 0.359),
    (0.43, 0.306),
    (0.52, 0.292),
    (0.70, 0.294),
    (1.20, 0.296),
    (1.74, 0.290),
    (2.34, 0.271),
    (2.61, 0.266),
    (2.66, 0.280),
    (2.70, 0.308),
    (2.73, 0.308),
    (2.76, 0.291),
    (2.80, 0.300),
    (2.85, 0.348),
    (2.92, 0.395),
    (2.96, 0.419),
    (3.00, 0.419),
];

// Group nearby carvings into reusable parents. Preserve the actual flute cross
// section because a thin opening between two columns is also visible in a mirror.
const PHASES: usize = 4;
pub const ROOTS: usize = 3 * PHASES;

// A whole angular step rotates the 96-vertex ring back onto its original grid.
// Reuse a parent at the orientation closest to the authored cuts.
fn parent(index: usize) -> (usize, f32) {
    let family = index % 3;
    let n = 16 + 2 * family;
    // The ring repeats after 96 / gcd(96, flute count) angular steps.
    let distinct = [6, 16, 24][family];
    let step = TAU / (distinct * PHASES) as f32;
    let authored = index as f32 * 0.23;
    let nearest = (authored / step).round();
    let bucket = nearest as usize % (distinct * PHASES);
    let group = family * PHASES + bucket % PHASES;
    let turns = bucket / PHASES;
    let rotation = (0..distinct)
        .find(|&i| (n * i * distinct / 96 + turns).is_multiple_of(distinct))
        .unwrap_or(0);
    // Align the remaining sub-sector phase after choosing the nearest ring orientation.
    (
        group,
        rotation as f32 * TAU / 96.0 - (authored - nearest * step) / n as f32,
    )
}

pub fn root_index(index: usize) -> usize {
    parent(index).0
}

pub fn root(group: usize) -> Mesh {
    let family = group / PHASES;
    let distinct = [6, 16, 24][family];
    let phase = (group % PHASES) as f32 * TAU / (PHASES * distinct) as f32;
    make_column(16.0 + family as f32 * 2.0, phase, false)
}

pub fn column(index: usize, fine: bool) -> Mesh {
    if !fine {
        return root(root_index(index));
    }
    // The inverse instance rotation preserves every original world-space triangle and UV.
    make_column(16.0 + (index % 3) as f32 * 2.0, index as f32 * 0.23, true)
        .rotated_by(Quat::from_rotation_y(parent(index).1))
}

fn make_column(flutes: f32, phase: f32, fine: bool) -> Mesh {
    // Keep the crease peaks on their native angular grid and decimate recessed
    // samples first. A bevel spans at most two original sectors.
    let mut sectors: Vec<u32> = (0..96).collect();
    if !fine {
        for start in (0..96).step_by(4) {
            let valley = (start..start + 4)
                .max_by(|a, b| {
                    let relief = |s: u32| (s as f32 * TAU / 96.0 * flutes + phase).cos();
                    relief(*a).total_cmp(&relief(*b))
                })
                .unwrap();
            if valley != 0 {
                sectors.retain(|s| *s != valley);
            }
        }
    }
    sectors.push(96);
    let sides = (sectors.len() - 1) as u32;
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut tangents = Vec::new();
    let mut indices = Vec::new();
    let profile: Vec<_> = PROFILE
        .iter()
        .copied()
        .enumerate()
        .filter(|(row, _)| fine || *row != 12)
        .map(|(_, pair)| pair)
        .collect();
    for (row, &(height, radius)) in profile.iter().enumerate() {
        let (yl, rl) = profile[row.saturating_sub(1)];
        let (yr, rr) = profile[(row + 1).min(profile.len() - 1)];
        let slope = (rr - rl) / (yr - yl);
        for (side, &sector) in sectors.iter().enumerate() {
            let side = side as u32;
            let u = sector as f32 / 96.0;
            let angle = u * TAU;
            let (s, c) = angle.sin_cos();
            let relief = if (0.52..=2.61).contains(&height) {
                0.006
            } else {
                0.0
            };
            let (flute_sin, flute_cos) = (angle * flutes + phase).sin_cos();
            let r = radius - relief * (1.0 + flute_cos);
            let derivative = relief * flutes * flute_sin / r;
            let tangent = Vec3::new(-s + derivative * c, 0.0, c + derivative * s).normalize();
            positions.push([r * c, height, r * s]);
            normals.push(
                Vec3::new(c + derivative * s, -slope, s - derivative * c)
                    .normalize()
                    .to_array(),
            );
            tangents.push(tangent.extend(-1.0).to_array());
            uvs.push([u, height / 3.0]);
            if row != 0 && side != sides {
                let a = (row as u32 - 1) * (sides + 1) + side;
                let b = a + sides + 1;
                indices.extend([a, b, a + 1, a + 1, b, b + 1]);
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
    .with_inserted_attribute(Mesh::ATTRIBUTE_TANGENT, tangents)
    .with_inserted_indices(Indices::U32(indices))
}

// A closed annular arch with front, back, intrados, extrados and springing faces.
fn arch() -> Mesh {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();
    let mut quad = |points: [Vec3; 4]| {
        let start = positions.len() as u32;
        let normal = (points[1] - points[0])
            .cross(points[2] - points[0])
            .normalize();
        positions.extend(points.map(|p| p.to_array()));
        normals.extend([normal.to_array(); 4]);
        uvs.extend([[0., 0.], [1., 0.], [1., 1.], [0., 1.]]);
        indices.extend([start, start + 1, start + 2, start, start + 2, start + 3]);
    };
    for segment in 0..36 {
        let cross = |step: u32| {
            let (s, c) = (step as f32 * PI / 36.0).sin_cos();
            [(1.22, -0.24), (1.50, -0.24), (1.50, 0.24), (1.22, 0.24)]
                .map(|(radius, z)| Vec3::new(radius * c, radius * s, z))
        };
        let a = cross(segment);
        let b = cross(segment + 1);
        for i in 0..4 {
            let j = (i + 1) % 4;
            quad([a[i], b[i], b[j], a[j]]);
        }
        if segment == 0 {
            quad([a[0], a[1], a[2], a[3]]);
        }
        if segment == 35 {
            quad([b[3], b[2], b[1], b[0]]);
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

pub(super) fn setup(world: &mut World) -> Result<()> {
    let limestone = material(world, [0.73, 0.64, 0.50], 0.75, 0.0);
    let mortar = material(world, [0.46, 0.41, 0.34], 0.87, 0.0);
    let slate = material(world, [0.29, 0.34, 0.35], 0.49, 0.0);
    let bronze = material(world, [0.35, 0.15, 0.06], 0.42, 0.45);
    let silver = material(world, [0.96, 0.94, 0.88], 0.015, 1.0);
    let lamps = emissive(world, [11.5, 9.3, 6.7]);
    let block = ray_mesh(world, Cuboid::from_size(Vec3::ONE).into())?;
    let arch = ray_mesh(world, arch())?;
    use bevy_solarik::scene::paging::{GeometryPage, PagedMesh3d};
    let detail = world.get_resource::<Detail>().copied().unwrap_or_default();
    let mut roots = Vec::new();
    let mut coarse = Vec::new();
    for group in 0..ROOTS {
        match detail {
            Detail::Root => coarse.push(ray_mesh(world, root(group))?),
            Detail::Streamed => roots.push(GeometryPage::new(root(group))?),
            Detail::Exact => break,
        }
    }
    let middle = -(ROWS as f32 - 1.0) * PITCH * 0.5;
    let extent = Vec3::new(13.0, 0.2, ROWS as f32 * PITCH + 15.0);
    place(
        world,
        &block,
        &slate,
        Transform::from_xyz(0., -0.1, middle + 3.).with_scale(extent),
    );
    for i in 0..ROWS * LANES {
        let p = position(i);
        let transform =
            Transform::from_translation(p).with_rotation(Quat::from_rotation_y(-parent(i).1));
        let group = root_index(i);
        let entity = match detail {
            Detail::Streamed => world
                .spawn((
                    super::SceneObject,
                    transform,
                    MeshMaterial3d(limestone.clone()),
                    PagedMesh3d::new(
                        roots[group].clone(),
                        GeometryPage::new(column(i, true))?,
                        0.021,
                    )?,
                ))
                .id(),
            Detail::Root => place(world, &coarse[group], &limestone, transform),
            Detail::Exact => {
                let mesh = ray_mesh(world, column(i, true))?;
                place(world, &mesh, &limestone, transform)
            }
        };
        world
            .entity_mut(entity)
            .insert((ArcadeColumn(i), Name::new(format!("Column {i}"))));
        if i % LANES != LANES - 1 {
            let spring = p + Vec3::new(PITCH * 0.5, 3.0, 0.0);
            place(world, &arch, &mortar, Transform::from_translation(spring));
        }
    }
    for x in [-6.0, 6.0] {
        place(
            world,
            &block,
            &mortar,
            Transform::from_xyz(x, 2.5, middle).with_scale(Vec3::new(
                0.2,
                5.0,
                ROWS as f32 * PITCH,
            )),
        );
    }
    let mirror = place(
        world,
        &block,
        &silver,
        Transform::from_xyz(5.86, 2.1, -12.0).with_scale(Vec3::new(0.06, 3.7, 11.0)),
    );
    world
        .entity_mut(mirror)
        .insert(Name::new("East wall mirror"));
    let door = place(
        world,
        &block,
        &bronze,
        Transform::from_xyz(0.4, 1.45, -8.0).with_scale(Vec3::new(1.05, 2.9, 0.18)),
    );
    world
        .entity_mut(door)
        .insert((Shutter, Name::new("Moving shutter")));
    for row in (0..ROWS).step_by(3) {
        place(
            world,
            &block,
            &lamps,
            Transform::from_xyz(0.0, 5.2, -(row as f32) * PITCH)
                .with_scale(Vec3::new(7.0, 0.09, 2.8)),
        );
    }
    let unnamed: Vec<_> = world
        .query_filtered::<Entity, (With<super::SceneObject>, Without<Name>)>()
        .iter(world)
        .collect();
    for entity in unnamed {
        world
            .entity_mut(entity)
            .insert(Name::new(format!("Hall surface {entity}")));
    }
    Ok(())
}

pub fn move_shutter(world: &mut World, frame: u32) {
    for mut transform in world
        .query_filtered::<&mut Transform, With<Shutter>>()
        .iter_mut(world)
    {
        transform.translation.x = 1.30 * (frame as f32 * 0.095).sin();
    }
}
