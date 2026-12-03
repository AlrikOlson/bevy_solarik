//! Prepare an ordinary Bevy mesh for the vertex and index buffers shared with the ray tracer.
use bevy_mesh::{Indices, Mesh, MeshVertexAttribute, PrimitiveTopology, VertexAttributeValues};
use thiserror::Error;

const ATTRIBUTES: [MeshVertexAttribute; 5] = [
    Mesh::ATTRIBUTE_POSITION,
    Mesh::ATTRIBUTE_NORMAL,
    Mesh::ATTRIBUTE_UV_0,
    Mesh::ATTRIBUTE_TANGENT,
    Mesh::ATTRIBUTE_COLOR,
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
    /// The ray surface needs the positions for a single pose.
    #[error("bake the current pose before publishing a mesh with skinning or morph targets")]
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

/// Prepare a rigid triangle mesh for [`super::RaytracingMesh3d`].
///
/// Keep the mesh's positions, normals, first UV set and optional linear RGBA vertex
/// colours. This supplies missing tangents and converts the indices to 32-bit.
/// An unindexed triangle list gets an index for each vertex in its original order.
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
    if has_morphs
        || mesh.contains_attribute(Mesh::ATTRIBUTE_JOINT_INDEX)
        || mesh.contains_attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT)
    {
        return Err(MeshPreparationError::Deformed);
    }
    let count = positions
        .ok_or(MeshPreparationError::MissingAttribute(
            Mesh::ATTRIBUTE_POSITION.name,
        ))?
        .len();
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
    mesh.enable_raytracing = true;
    Ok(())
}

/// The Bevy allocator packs these attributes in ID order. Both formats start with
/// three vec4s holding position, normal, UV and tangent. Colour adds one vec4.
pub(super) fn vertex_words(mesh: &Mesh) -> Option<u32> {
    let mut stored = mesh.try_attributes().ok()?.map(|(a, _)| (a.id, a.format));
    if !ATTRIBUTES[..4]
        .iter()
        .all(|a| stored.next() == Some((a.id, a.format)))
    {
        return None;
    }
    match stored.next() {
        None => Some(3),
        Some(pair)
            if pair == (Mesh::ATTRIBUTE_COLOR.id, Mesh::ATTRIBUTE_COLOR.format)
                && stored.next().is_none() =>
        {
            Some(4)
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
    fn preparing_an_already_extracted_mesh_reports_how_to_recover() {
        let mut mesh = triangle();
        let _uploaded = mesh.take_gpu_data().unwrap();
        assert_eq!(
            prepare_raytracing_mesh(&mut mesh),
            Err(MeshPreparationError::Extracted)
        );
    }
}
