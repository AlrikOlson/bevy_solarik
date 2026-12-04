//! Prepare an ordinary Bevy mesh for the vertex and index buffers shared with the ray tracer.
use bevy_mesh::{Indices, Mesh, MeshVertexAttribute, PrimitiveTopology, VertexAttributeValues};
use thiserror::Error;

const ATTRIBUTES: [MeshVertexAttribute; 7] = [
    Mesh::ATTRIBUTE_POSITION,
    Mesh::ATTRIBUTE_NORMAL,
    Mesh::ATTRIBUTE_UV_0,
    Mesh::ATTRIBUTE_TANGENT,
    Mesh::ATTRIBUTE_COLOR,
    Mesh::ATTRIBUTE_JOINT_WEIGHT,
    Mesh::ATTRIBUTE_JOINT_INDEX,
];

/// What needs changing before this mesh can be drawn by the ray tracer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum MeshPreparationError {
    /// Export or generate a triangle list.
    #[error("the ray tracer needs triangle-list geometry")]
    Topology,
    /// Bevy has already moved the CPU geometry into the render world.
    #[error("prepare the mesh before its geometry moves into the render world")]
    Extracted,
    /// The provided deformation channels cannot describe a complete pose.
    #[error("provide matching joint indices and weights and one morph delta per target vertex")]
    Deformed,
    /// A required input is absent.
    #[error("add {channel} to the mesh export", channel = required_channel(.0))]
    MissingAttribute(&'static str),
    /// The vertex channel has no ray representation.
    #[error("the ray tracer does not support the mesh channel {0}")]
    UnsupportedAttribute(&'static str),
    /// Vertices disagree in count, format or numerical validity.
    #[error("{0} needs one finite value in Bevy's standard format for each vertex")]
    InvalidAttribute(&'static str),
    /// The index stream cannot address complete triangles.
    #[error("provide complete triangles with indices inside the mesh's vertex range")]
    InvalidIndices,
    /// The UVs and triangle geometry could not produce a tangent frame.
    #[error("could not generate tangents from the triangle positions, normals and first UV set")]
    Tangents,
}

fn required_channel(name: &str) -> &str {
    if name == Mesh::ATTRIBUTE_UV_0.name {
        "the first UV set (TEXCOORD_0)"
    } else if name == Mesh::ATTRIBUTE_NORMAL.name {
        "vertex normals (NORMAL)"
    } else if name == Mesh::ATTRIBUTE_POSITION.name {
        "vertex positions (POSITION)"
    } else {
        name
    }
}

/// Prepare a rigid or animated triangle mesh for [`super::RaytracingMesh3d`].
///
/// Keep the mesh's positions, normals, first UV set and optional linear RGBA vertex
/// colours. This supplies missing tangents and converts the indices to 32-bit.
/// An unindexed triangle list gets an index for each vertex in its original order.
/// Animated sources retain their CPU geometry so each entity can evaluate its own pose.
pub fn prepare_raytracing_mesh(mesh: &mut Mesh) -> Result<(), MeshPreparationError> {
    if mesh.primitive_topology() != PrimitiveTopology::TriangleList {
        return Err(MeshPreparationError::Topology);
    }
    let has_morphs = mesh
        .try_has_morph_targets()
        .map_err(|_| MeshPreparationError::Extracted)?;
    let positions = mesh
        .try_attribute_option(Mesh::ATTRIBUTE_POSITION)
        .map_err(|_| MeshPreparationError::Extracted)?;
    let count = positions
        .ok_or(MeshPreparationError::MissingAttribute(
            Mesh::ATTRIBUTE_POSITION.name,
        ))?
        .len();
    let skinned = mesh.contains_attribute(Mesh::ATTRIBUTE_JOINT_INDEX);
    if skinned != mesh.contains_attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT)
        || (has_morphs
            && mesh.get_morph_targets().is_none_or(|targets| {
                count == 0
                    || targets.is_empty()
                    || !targets.len().is_multiple_of(count)
                    || targets.iter().any(|d| {
                        !d.position.is_finite() || !d.normal.is_finite() || !d.tangent.is_finite()
                    })
            }))
    {
        return Err(MeshPreparationError::Deformed);
    }
    for required in &ATTRIBUTES[1..3] {
        if !mesh.contains_attribute(required.id) {
            return Err(MeshPreparationError::MissingAttribute(required.name));
        }
    }
    for (attr, values) in mesh.attributes() {
        let Some(standard) = ATTRIBUTES.iter().find(|a| a.id == attr.id) else {
            return Err(MeshPreparationError::UnsupportedAttribute(attr.name));
        };
        let finite = match values {
            VertexAttributeValues::Uint16x4(_) => attr.id == Mesh::ATTRIBUTE_JOINT_INDEX.id,
            VertexAttributeValues::Float32x4(v) if attr.id == Mesh::ATTRIBUTE_JOINT_WEIGHT.id => {
                v.iter().all(|w| {
                    w.iter().all(|n| n.is_finite() && *n >= 0.0)
                        && (w.iter().sum::<f32>() - 1.0).abs() <= 0.002
                })
            }
            VertexAttributeValues::Float32x2(v) => v.iter().flatten().all(|n| n.is_finite()),
            VertexAttributeValues::Float32x3(v) => v.iter().flatten().all(|n| n.is_finite()),
            VertexAttributeValues::Float32x4(v) => v.iter().flatten().all(|n| n.is_finite()),
            _ => false,
        };
        if attr.format != standard.format || values.len() != count || !finite {
            return Err(MeshPreparationError::InvalidAttribute(attr.name));
        }
    }
    let count32 = u32::try_from(count).map_err(|_| MeshPreparationError::InvalidIndices)?;
    let indices = mesh
        .try_indices_option()
        .map_err(|_| MeshPreparationError::Extracted)?;
    let index_count = indices.map_or(count, Indices::len);
    if index_count < 3
        || !index_count.is_multiple_of(3)
        || indices.is_some_and(|indices| indices.iter().any(|i| i >= count))
    {
        return Err(MeshPreparationError::InvalidIndices);
    }
    if !mesh.contains_attribute(Mesh::ATTRIBUTE_TANGENT) {
        mesh.generate_tangents()
            .map_err(|_| MeshPreparationError::Tangents)?;
    }
    match mesh.indices() {
        Some(Indices::U16(indices)) => mesh.insert_indices(Indices::U32(
            indices.iter().copied().map(u32::from).collect(),
        )),
        None => mesh.insert_indices(Indices::U32((0..count32).collect())),
        Some(Indices::U32(_)) => {}
    }
    if has_morphs || skinned {
        mesh.asset_usage |= bevy_asset::RenderAssetUsages::MAIN_WORLD;
    }
    mesh.enable_raytracing = true;
    Ok(())
}

/// The allocator packs attributes in ID order. Position, normal, UV and tangent
/// occupy three vec4s. Colour and the posed mesh's previous position add one each.
pub(super) fn vertex_words(mesh: &Mesh) -> Option<u32> {
    if mesh.try_has_morph_targets().ok()? {
        return None;
    }
    let mut stored = mesh.try_attributes().ok()?.map(|(a, _)| (a.id, a.format));
    if !ATTRIBUTES[..4]
        .iter()
        .all(|a| stored.next() == Some((a.id, a.format)))
    {
        return None;
    }
    match stored.next() {
        None => Some(3),
        Some(pair) if pair == (Mesh::ATTRIBUTE_COLOR.id, Mesh::ATTRIBUTE_COLOR.format) => {
            let previous = bevy_render::mesh::ATTRIBUTE_PREVIOUS_POSITION;
            match stored.next() {
                None => Some(4),
                Some(attr) if attr == (previous.id, previous.format) && stored.next().is_none() => {
                    Some(super::pose::Vertex::WORDS)
                }
                _ => None,
            }
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn triangle() -> Mesh {
        let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, Default::default())
            .with_inserted_attribute(
                Mesh::ATTRIBUTE_POSITION,
                vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
            )
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0., 0., 1.]; 3])
            .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, vec![[0., 0.], [1., 0.], [0., 1.]]);
        mesh.enable_raytracing = false;
        mesh
    }

    #[test]
    fn painted_and_plain_meshes_keep_their_vertex_order_and_tangent_frames() {
        let mut plain = triangle();
        prepare_raytracing_mesh(&mut plain).unwrap();
        assert!(plain.enable_raytracing);
        assert_eq!(vertex_words(&plain), Some(3));
        assert!(matches!(plain.indices(), Some(Indices::U32(v)) if v == &[0, 1, 2]));
        let tangents = plain.attribute(Mesh::ATTRIBUTE_TANGENT).unwrap().clone();
        assert!(
            matches!(&tangents, VertexAttributeValues::Float32x4(v) if v.iter().all(|t| t[0] == 1. && t[1] == 0. && t[2] == 0. && t[3].abs() == 1.))
        );

        let colors = VertexAttributeValues::Float32x4(vec![
            [1., 0., 0., 0.],
            [0., 1., 0., 0.5],
            [0., 0., 1., 1.],
        ]);
        let mut painted = triangle();
        painted.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors.clone());
        painted.insert_indices(Indices::U16(vec![1, 2, 0]));
        prepare_raytracing_mesh(&mut painted).unwrap();
        assert_eq!(vertex_words(&painted), Some(4));
        assert_eq!(painted.attribute(Mesh::ATTRIBUTE_COLOR), Some(&colors));
        assert_eq!(painted.attribute(Mesh::ATTRIBUTE_TANGENT), Some(&tangents));
        assert!(matches!(painted.indices(), Some(Indices::U32(v)) if v == &[1, 2, 0]));
    }

    #[test]
    fn incomplete_paint_and_bad_indices_leave_the_original_geometry_available() {
        let mut mesh = triangle();
        mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, vec![[1.; 4]; 2]);
        assert_eq!(
            prepare_raytracing_mesh(&mut mesh),
            Err(MeshPreparationError::InvalidAttribute(
                Mesh::ATTRIBUTE_COLOR.name
            ))
        );
        mesh.remove_attribute(Mesh::ATTRIBUTE_COLOR);
        mesh.insert_indices(Indices::U16(vec![0, 1, 3]));
        assert_eq!(
            prepare_raytracing_mesh(&mut mesh),
            Err(MeshPreparationError::InvalidIndices)
        );
        assert!(matches!(mesh.indices(), Some(Indices::U16(v)) if v == &[0, 1, 3]));
        assert!(!mesh.contains_attribute(Mesh::ATTRIBUTE_TANGENT));
        assert!(!mesh.enable_raytracing);
    }

    #[test]
    fn preparing_an_animated_source_preserves_its_morphs_and_joint_channels() {
        let mut mesh = triangle();
        mesh.insert_attribute(
            Mesh::ATTRIBUTE_JOINT_INDEX,
            VertexAttributeValues::Uint16x4(vec![[0, 1, 0, 0]; 3]),
        );
        mesh.insert_attribute(
            Mesh::ATTRIBUTE_JOINT_WEIGHT,
            vec![[0.25, 0.75, 0.0, 0.0]; 3],
        );
        mesh.set_morph_targets(vec![bevy_mesh::morph::MorphAttributes::default(); 3]);
        prepare_raytracing_mesh(&mut mesh).expect("authored morph and skin are supported");
        assert!(mesh.has_morph_targets());
        assert!(mesh.contains_attribute(Mesh::ATTRIBUTE_JOINT_INDEX));
        assert!(mesh.contains_attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT));
        assert_eq!(
            vertex_words(&mesh),
            None,
            "the bind pose must never enter the static BLAS"
        );
    }

    #[test]
    fn preparing_an_already_extracted_mesh_reports_how_to_recover() {
        let mut mesh = triangle();
        let _uploaded = mesh.take_gpu_data().unwrap();
        assert_eq!(
            prepare_raytracing_mesh(&mut mesh),
            Err(MeshPreparationError::Extracted)
        );
    }
}
