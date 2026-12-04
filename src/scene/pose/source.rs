//! Validate an authored mesh once and evaluate morph deltas before joint transforms.
use super::Inputs;
use crate::scene::prepare_raytracing_mesh;
use alloc::sync::Arc;
use bevy_math::{Mat3, Mat4, Vec3, Vec4};
use bevy_mesh::{Indices, Mesh, PrimitiveTopology, VertexAttributeValues, morph::MorphAttributes};
use bevy_render::mesh::ATTRIBUTE_PREVIOUS_POSITION;
use bytemuck::{Pod, Zeroable};

/// Exactly the Bevy vertex layout: position, normal, UV, tangent, colour, previous local position.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(in crate::scene) struct Vertex {
    pub(super) position: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
    tangent: [f32; 4],
    color: [f32; 4],
    pub(super) previous: [f32; 4],
}

impl Vertex {
    pub(in crate::scene) const STRIDE: u64 = size_of::<Self>() as u64;
    pub(in crate::scene) const WORDS: u32 = (Self::STRIDE / 16) as u32;
}

pub(super) struct Source {
    vertices: Vec<Vertex>,
    pub(super) indices: Vec<u32>,
    morphs: Vec<MorphAttributes>,
    joints: Vec<[u16; 4]>,
    weights: Vec<[f32; 4]>,
}
impl Source {
    pub(super) fn from_mesh(mesh: &Mesh) -> Option<Self> {
        if !mesh.enable_raytracing {
            return None;
        }
        // Validate on arrival or change, never in the per-vertex frame loop.
        let mut mesh = mesh.clone();
        prepare_raytracing_mesh(&mut mesh).ok()?;
        let p = mesh.attribute(Mesh::ATTRIBUTE_POSITION)?.as_float3()?;
        let n = mesh.attribute(Mesh::ATTRIBUTE_NORMAL)?.as_float3()?;
        let VertexAttributeValues::Float32x2(uv) = mesh.attribute(Mesh::ATTRIBUTE_UV_0)? else {
            return None;
        };
        let VertexAttributeValues::Float32x4(t) = mesh.attribute(Mesh::ATTRIBUTE_TANGENT)? else {
            return None;
        };
        let color = match mesh.attribute(Mesh::ATTRIBUTE_COLOR) {
            Some(VertexAttributeValues::Float32x4(c)) => Some(c),
            _ => None,
        };
        let vertices = (0..p.len())
            .map(|i| Vertex {
                position: p[i],
                normal: n[i],
                uv: uv[i],
                tangent: t[i],
                color: color.map_or([1.0; 4], |c| c[i]),
                previous: Vec3::from(p[i]).extend(1.0).to_array(),
            })
            .collect();
        let Some(Indices::U32(indices)) = mesh.indices() else {
            return None;
        };
        let (joints, weights) = match (
            mesh.attribute(Mesh::ATTRIBUTE_JOINT_INDEX),
            mesh.attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT),
        ) {
            (
                Some(VertexAttributeValues::Uint16x4(j)),
                Some(VertexAttributeValues::Float32x4(w)),
            ) => (j.clone(), w.clone()),
            (None, None) => (Vec::new(), Vec::new()),
            _ => return None,
        };
        Some(Self {
            vertices,
            indices: indices.clone(),
            morphs: mesh.get_morph_targets().unwrap_or_default().to_vec(),
            joints,
            weights,
        })
    }

    pub(super) fn evaluate(
        &self,
        inputs: &Inputs,
        previous: Option<&[Vertex]>,
    ) -> Option<Arc<[Vertex]>> {
        let len = self.vertices.len();
        if self.morphs.len() / len != inputs.weights.len()
            || self.joints.is_empty() != inputs.joints.is_empty()
        {
            return None;
        }
        let mut vertices = Vec::with_capacity(len);
        for (i, rest) in self.vertices.iter().enumerate() {
            let mut p = Vec3::from_array(rest.position);
            let mut n = Vec3::from_array(rest.normal);
            let mut t = Vec4::from_array(rest.tangent).truncate();
            let mut sign = rest.tangent[3];
            for (target, &weight) in inputs
                .weights
                .iter()
                .enumerate()
                .filter(|(_, w)| **w != 0.0)
            {
                let delta = &self.morphs[target * len + i];
                p += weight * delta.position;
                n += weight * delta.normal;
                t += weight * delta.tangent;
            }
            if !self.joints.is_empty() {
                let mut skin = Mat4::ZERO;
                for (&j, &w) in self.joints[i]
                    .iter()
                    .zip(&self.weights[i])
                    .filter(|(_, w)| **w > 0.0)
                {
                    skin += *inputs.joints.get(usize::from(j))? * w;
                }
                let linear = Mat3::from_mat4(skin);
                let det = linear.determinant();
                if !det.is_finite() || det.abs() < 1e-12 {
                    return None;
                }
                p = skin.transform_point3(p);
                n = linear.inverse().transpose() * n;
                t = linear * t;
                sign *= det.signum();
            }
            if !p.is_finite() || !n.is_finite() || !t.is_finite() {
                return None;
            }
            let prior = previous.map_or(p, |v| Vec3::from_array(v[i].position));
            vertices.push(Vertex {
                position: p.to_array(),
                normal: n.normalize_or_zero().to_array(),
                tangent: t.normalize_or_zero().extend(sign).to_array(),
                previous: prior.extend(1.0).to_array(),
                ..*rest
            });
        }
        Some(vertices.into())
    }
    pub(super) fn output_mesh(&self, vertices: &[Vertex]) -> Mesh {
        let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, Default::default())
            .with_inserted_indices(Indices::U32(self.indices.clone()));
        for (attr, values) in [
            (
                Mesh::ATTRIBUTE_POSITION,
                VertexAttributeValues::Float32x3(vertices.iter().map(|v| v.position).collect()),
            ),
            (
                Mesh::ATTRIBUTE_NORMAL,
                VertexAttributeValues::Float32x3(vertices.iter().map(|v| v.normal).collect()),
            ),
            (
                Mesh::ATTRIBUTE_UV_0,
                VertexAttributeValues::Float32x2(vertices.iter().map(|v| v.uv).collect()),
            ),
            (
                Mesh::ATTRIBUTE_TANGENT,
                VertexAttributeValues::Float32x4(vertices.iter().map(|v| v.tangent).collect()),
            ),
            (
                Mesh::ATTRIBUTE_COLOR,
                VertexAttributeValues::Float32x4(vertices.iter().map(|v| v.color).collect()),
            ),
            (
                ATTRIBUTE_PREVIOUS_POSITION,
                VertexAttributeValues::Float32x4(vertices.iter().map(|v| v.previous).collect()),
            ),
        ] {
            mesh.insert_attribute(attr, values);
        }
        mesh.enable_raytracing = true;
        mesh
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Quat;
    #[test]
    fn shared_source_morphs_before_skinning_and_keeps_each_instances_previous_vertex() {
        let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, Default::default())
            .with_inserted_attribute(
                Mesh::ATTRIBUTE_POSITION,
                vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
            )
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0., 0., 1.]; 3])
            .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, vec![[0., 0.], [1., 0.], [0., 1.]])
            .with_inserted_attribute(
                Mesh::ATTRIBUTE_JOINT_INDEX,
                VertexAttributeValues::Uint16x4(vec![[0; 4]; 3]),
            )
            .with_inserted_attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT, vec![[1., 0., 0., 0.]; 3]);
        mesh.enable_raytracing = true;
        mesh.set_morph_targets(vec![
            MorphAttributes::from([Vec3::X, Vec3::ZERO, Vec3::ZERO]);
            3
        ]);
        let source = Source::from_mesh(&mesh).unwrap();
        let rest = source
            .evaluate(
                &Inputs {
                    weights: vec![0.],
                    joints: vec![Mat4::IDENTITY],
                },
                None,
            )
            .unwrap();
        let first = source
            .evaluate(
                &Inputs {
                    weights: vec![1.],
                    joints: vec![Mat4::from_quat(Quat::from_rotation_z(
                        core::f32::consts::FRAC_PI_2,
                    ))],
                },
                Some(&rest),
            )
            .unwrap();
        let other = source
            .evaluate(
                &Inputs {
                    weights: vec![0.5],
                    joints: vec![Mat4::IDENTITY],
                },
                None,
            )
            .unwrap();
        assert!(Vec3::from(first[1].position).distance(Vec3::Y * 2.) < 1e-6);
        assert_eq!(first[1].previous, [1., 0., 0., 1.]);
        assert_eq!(other[1].previous, [1.5, 0., 0., 1.]);
        assert_eq!(
            super::super::super::mesh::vertex_words(&source.output_mesh(&first)),
            Some(5)
        );
        assert!(
            source
                .evaluate(
                    &Inputs {
                        weights: vec![1.],
                        joints: vec![Mat4::ZERO]
                    },
                    Some(&first)
                )
                .is_none()
        );
        assert_eq!(rest[1].position, [1., 0., 0.]);
    }
}
