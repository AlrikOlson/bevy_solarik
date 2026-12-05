//! Reads Wavefront OBJ meshes as the Mitsuba renderer does: polygons become
//! triangle fans, negative indices count back from the last vertex, and the
//! texture coordinate v is replaced by 1 - v (Mitsuba's `flip_tex_coords`
//! default), so that v = 0 is the top row of an image, as in Bevy.
use std::collections::HashMap;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// One mesh with a single index stream: each distinct combination of
/// position, texture coordinate and normal indices is one vertex.
#[derive(Debug, Default, PartialEq)]
pub struct ObjMesh {
    pub positions: Vec<[f32; 3]>,
    /// Present only when every face corner names a normal.
    pub normals: Option<Vec<[f32; 3]>>,
    /// Present only when every face corner names a texture coordinate.
    pub uvs: Option<Vec<[f32; 2]>>,
    pub indices: Vec<u32>,
}

fn numbers<const N: usize>(
    fields: &mut std::str::SplitWhitespace,
    line: usize,
) -> Result<[f32; N]> {
    let mut out = [0.0; N];
    for value in &mut out {
        *value = fields
            .next()
            .ok_or_else(|| format!("line {line}: expected {N} numbers"))?
            .parse()
            .map_err(|e| format!("line {line}: {e}"))?;
    }
    Ok(out)
}

/// Converts a 1-based or negative OBJ index into a 0-based index.
fn resolve(field: &str, count: usize, line: usize) -> Result<usize> {
    let index: i64 = field
        .parse()
        .map_err(|e| format!("line {line}: index {field}: {e}"))?;
    let resolved = if index < 0 {
        count as i64 + index
    } else {
        index - 1
    };
    if resolved < 0 || resolved >= count as i64 {
        return Err(format!("line {line}: index {index} outside 1..={count}").into());
    }
    Ok(resolved as usize)
}

pub fn read_obj(text: &str) -> Result<ObjMesh> {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut corners: Vec<[Option<usize>; 3]> = Vec::new();
    let mut polygon = Vec::new();
    for (number, line) in text.lines().enumerate() {
        let line_number = number + 1;
        let mut fields = line.split_whitespace();
        match fields.next() {
            Some("v") => positions.push(numbers::<3>(&mut fields, line_number)?),
            Some("vn") => normals.push(numbers::<3>(&mut fields, line_number)?),
            Some("vt") => {
                let [u, v] = numbers::<2>(&mut fields, line_number)?;
                uvs.push([u, 1.0 - v]);
            }
            Some("f") => {
                polygon.clear();
                for corner in fields {
                    let mut parts = corner.split('/');
                    let position =
                        resolve(parts.next().unwrap_or(""), positions.len(), line_number)?;
                    let uv = match parts.next() {
                        Some("") | None => None,
                        Some(field) => Some(resolve(field, uvs.len(), line_number)?),
                    };
                    let normal = match parts.next() {
                        Some("") | None => None,
                        Some(field) => Some(resolve(field, normals.len(), line_number)?),
                    };
                    polygon.push([Some(position), uv, normal]);
                }
                if polygon.len() < 3 {
                    return Err(format!("line {line_number}: a face needs 3 corners").into());
                }
                for k in 1..polygon.len() - 1 {
                    corners.extend([polygon[0], polygon[k], polygon[k + 1]]);
                }
            }
            _ => {}
        }
    }
    let has_uvs = !corners.is_empty() && corners.iter().all(|c| c[1].is_some());
    let has_normals = !corners.is_empty() && corners.iter().all(|c| c[2].is_some());
    let mut mesh = ObjMesh {
        normals: has_normals.then(Vec::new),
        uvs: has_uvs.then(Vec::new),
        ..Default::default()
    };
    let mut vertices: HashMap<[Option<usize>; 3], u32> = HashMap::new();
    for corner in corners {
        let key = [
            corner[0],
            corner[1].filter(|_| has_uvs),
            corner[2].filter(|_| has_normals),
        ];
        let next = mesh.positions.len() as u32;
        let index = *vertices.entry(key).or_insert_with(|| {
            mesh.positions.push(positions[key[0].unwrap_or_default()]);
            if let (Some(out), Some(i)) = (mesh.uvs.as_mut(), key[1]) {
                out.push(uvs[i]);
            }
            if let (Some(out), Some(i)) = (mesh.normals.as_mut(), key[2]) {
                out.push(normals[i]);
            }
            next
        });
        mesh.indices.push(index);
    }
    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_quad_becomes_two_triangles_sharing_vertices() {
        let mesh = read_obj("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n").unwrap();
        assert_eq!(mesh.positions.len(), 4);
        assert_eq!(mesh.indices, vec![0, 1, 2, 0, 2, 3]);
        assert_eq!(mesh.normals, None);
        assert_eq!(mesh.uvs, None);
    }

    #[test]
    fn corners_with_different_normals_are_different_vertices() {
        let text = "v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 1\nvn 0 0 -1\nvt 0.25 0.75\nf 1/1/1 2/1/1 3/1/1\nf 1/1/2 3/1/2 2/1/2\n";
        let mesh = read_obj(text).unwrap();
        assert_eq!(mesh.positions.len(), 6);
        assert_eq!(mesh.normals.as_ref().unwrap()[3], [0.0, 0.0, -1.0]);
        // v is flipped so that v = 0 is the top row of an image.
        assert_eq!(mesh.uvs.as_ref().unwrap()[0], [0.25, 0.25]);
    }

    #[test]
    fn negative_indices_count_back_from_the_last_vertex() {
        let mesh = read_obj("v 0 0 0\nv 1 0 0\nv 0 1 0\nf -3//  -2 -1\n").unwrap();
        assert_eq!(mesh.indices, vec![0, 1, 2]);
    }

    #[test]
    fn an_index_past_the_end_names_its_line() {
        let error = read_obj("v 0 0 0\nf 1 2 3\n").unwrap_err().to_string();
        assert!(error.contains("line 2"), "{error}");
    }
}
