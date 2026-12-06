//! The CC0 scenes of Bitterli's rendering resources
//! (<https://benedikt-bitterli.me/resources/>), read from the Mitsuba files
//! that `tools/reference-capture/benchmark/fetch.py` unpacks into
//! `target/benchmark-scenes/`. Each scene ships with an image that the
//! Tungsten path tracer rendered from the same camera.
//!
//! Every shape's transform is applied to its vertices, so no instance carries
//! a shear or a mirror. The mapping from Mitsuba's BSDFs to `StandardMaterial`
//! is listed in `docs/benchmark-scenes.md`.
use super::{SceneObject, cubemap, ray_mesh};
use crate::{
    Result,
    mitsuba::{self, Bsdf, Environment, ShapeKind, Surface, Texture},
    obj::read_obj,
};
use bevy::{
    asset::RenderAssetUsages,
    image::{
        CompressedImageFormats, ImageAddressMode, ImageFilterMode, ImageSampler,
        ImageSamplerDescriptor, ImageType,
    },
    math::Affine2,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};
use bevy_solarik::scene::{RaytracingMesh3d, SolarikSkyLight};
use serde::Deserialize;
use std::{
    collections::HashMap,
    f32::consts::PI,
    path::{Path, PathBuf},
    sync::LazyLock,
};

/// What the importer read approximately or skipped in the current benchmark scene.
#[derive(Resource, Default)]
pub struct Notes(pub Vec<String>);

#[derive(Deserialize)]
pub struct Entry {
    pub id: String,
    pub title: String,
    pub author: String,
    pub licence: String,
    pub url: String,
    pub sha256: String,
    /// The Mitsuba file, relative to the scene's directory.
    pub scene: String,
    /// Tungsten's image of the scene, relative to the scene's directory.
    pub reference: String,
}

#[derive(Deserialize)]
pub struct Manifest {
    pub scenes: Vec<Entry>,
}

pub static MANIFEST: LazyLock<Manifest> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../benchmark/scenes.json"))
        .expect("benchmark/scenes.json matches the manifest format")
});

/// The manifest index of the scene `id`.
pub fn index(id: &str) -> Option<usize> {
    MANIFEST.scenes.iter().position(|scene| scene.id == id)
}

/// `SOLARIK_BENCHMARK_SCENES`, or `target/benchmark-scenes` in the workspace.
pub fn directory() -> PathBuf {
    std::env::var_os("SOLARIK_BENCHMARK_SCENES")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/benchmark-scenes")
        })
}

pub fn reference_path(index: usize) -> PathBuf {
    let entry = &MANIFEST.scenes[index];
    directory().join(&entry.id).join(&entry.reference)
}

/// Reads the scene's Mitsuba file.
pub fn read(index: usize) -> Result<mitsuba::Scene> {
    let entry = &MANIFEST.scenes[index];
    let path = directory().join(&entry.id).join(&entry.scene);
    let xml = std::fs::read_to_string(&path).map_err(|e| {
        format!(
            "{}: {e}. Run `python3 tools/reference-capture/benchmark/fetch.py {}` first.",
            path.display(),
            entry.id
        )
    })?;
    mitsuba::parse(&xml, path.parent().unwrap_or(Path::new(".")))
}

/// Camera pose: Mitsuba's camera looks along local +z with +x to the left of
/// the image; Bevy's looks along -z with +x to the right.
pub struct View {
    pub transform: Transform,
    /// Vertical field of view in degrees for the scene's film size.
    pub fov_degrees: f32,
    pub near: f32,
    /// Film size in pixels.
    pub size: UVec2,
}

pub fn view(scene: &mitsuba::Scene) -> View {
    let camera = &scene.camera;
    let matrix = camera.to_world;
    let origin = matrix.w_axis.truncate();
    let forward = matrix.z_axis.truncate().normalize();
    let up = matrix.y_axis.truncate().normalize();
    View {
        transform: Transform::from_translation(origin).looking_to(forward, up),
        fov_degrees: camera.vertical_fov(camera.width as f32, camera.height as f32),
        near: camera.near,
        size: UVec2::new(camera.width, camera.height),
    }
}

/// Whether the camera matrix mirrors the image (its left axis points to the
/// right of up x forward). `view` drops a mirror.
pub fn is_mirrored(scene: &mitsuba::Scene) -> bool {
    let m = scene.camera.to_world;
    let left = m.y_axis.truncate().cross(m.z_axis.truncate());
    left.dot(m.x_axis.truncate()) < 0.0
}

fn bake(mut mesh: Mesh, to_world: Mat4, flip: bool) -> Mesh {
    let normal_matrix = Mat3::from_mat4(to_world).inverse().transpose();
    let mirrored = Mat3::from_mat4(to_world).determinant() < 0.0;
    if let Some(bevy::mesh::VertexAttributeValues::Float32x3(positions)) =
        mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION)
    {
        for p in positions.iter_mut() {
            *p = to_world.transform_point3(Vec3::from(*p)).to_array();
        }
    }
    let sign = if flip { -1.0 } else { 1.0 };
    if let Some(bevy::mesh::VertexAttributeValues::Float32x3(normals)) =
        mesh.attribute_mut(Mesh::ATTRIBUTE_NORMAL)
    {
        for n in normals.iter_mut() {
            *n = (sign * (normal_matrix * Vec3::from(*n)).normalize_or_zero()).to_array();
        }
    }
    // A mirroring transform or a flip reverses which side the winding faces.
    if mirrored != flip
        && let Some(Indices::U32(indices)) = mesh.indices_mut()
    {
        for triangle in indices.as_chunks_mut::<3>().0 {
            triangle.swap(1, 2);
        }
    }
    mesh
}

fn obj_mesh(path: &Path, face_normals: bool) -> Result<Mesh> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let obj = read_obj(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let count = obj.positions.len();
    let has_normals = obj.normals.is_some();
    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, obj.positions)
    .with_inserted_attribute(
        Mesh::ATTRIBUTE_UV_0,
        obj.uvs.unwrap_or_else(|| vec![[0.0; 2]; count]),
    )
    .with_inserted_indices(Indices::U32(obj.indices));
    if let Some(normals) = obj.normals {
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    }
    if face_normals {
        mesh.duplicate_vertices();
        mesh.compute_flat_normals();
        let count = mesh.count_vertices() as u32;
        mesh.insert_indices(Indices::U32((0..count).collect()));
    } else if !has_normals {
        mesh.compute_smooth_normals();
    }
    Ok(mesh)
}

fn rectangle() -> Mesh {
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(
        Mesh::ATTRIBUTE_POSITION,
        vec![
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
        ],
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0, 0.0, 1.0]; 4])
    .with_inserted_attribute(
        Mesh::ATTRIBUTE_UV_0,
        vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
    )
    .with_inserted_indices(Indices::U32(vec![0, 1, 2, 0, 2, 3]))
}

fn u32_indices(mut mesh: Mesh) -> Mesh {
    if let Some(Indices::U16(indices)) = mesh.indices() {
        let wide = indices.iter().copied().map(u32::from).collect();
        mesh.insert_indices(Indices::U32(wide));
    }
    mesh
}

fn shape_mesh(kind: &ShapeKind) -> Result<Mesh> {
    Ok(u32_indices(match kind {
        ShapeKind::Obj { path, face_normals } => obj_mesh(path, *face_normals)?,
        ShapeKind::Rectangle => rectangle(),
        ShapeKind::Cube => Cuboid::new(2.0, 2.0, 2.0).mesh().build(),
        ShapeKind::Sphere { center, radius } => {
            let mut sphere = Sphere::new(*radius).mesh().uv(192, 96);
            sphere.translate_by(*center);
            sphere
        }
        // Bevy's circle faces +z, as Mitsuba's disk does.
        ShapeKind::Disk => Circle::new(1.0).mesh().resolution(128).build(),
    }))
}

/// Reads an image file as Bevy decodes it: 8-bit colour images are sRGB.
fn image_file(path: &Path, srgb: bool) -> Result<Image> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let extension = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        ..default()
    });
    Ok(Image::from_buffer(
        &bytes,
        ImageType::Extension(&extension),
        CompressedImageFormats::NONE,
        srgb,
        sampler,
        RenderAssetUsages::default(),
    )
    .map_err(|e| format!("{}: {e}", path.display()))?)
}

fn checkerboard(color0: Vec3, color1: Vec3) -> Image {
    let texel = |c: Vec3| {
        let srgb = Color::linear_rgb(c.x, c.y, c.z).to_srgba().to_u8_array();
        [srgb[0], srgb[1], srgb[2], 255]
    };
    // Mitsuba's checkerboard takes color1 where exactly one of u and v is above 0.5.
    let data = [texel(color0), texel(color1), texel(color1), texel(color0)].concat();
    let mut image = Image::new(
        Extent3d {
            width: 2,
            height: 2,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    );
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        ..ImageSamplerDescriptor::nearest()
    });
    image
}

/// A colour and an optional texture that multiplies it, with its UV transform.
struct Colour {
    value: Vec3,
    texture: Option<Handle<Image>>,
    to_uv: Affine2,
}

struct Loader<'a> {
    world: &'a mut World,
    images: HashMap<PathBuf, Handle<Image>>,
    notes: Vec<String>,
}

impl Loader<'_> {
    fn note(&mut self, text: String) {
        if !self.notes.contains(&text) {
            self.notes.push(text);
        }
    }

    fn add_image(&mut self, image: Image) -> Handle<Image> {
        self.world.resource_mut::<Assets<Image>>().add(image)
    }

    fn colour(&mut self, texture: &Texture) -> Result<Colour> {
        Ok(match texture {
            Texture::Rgb(value) => Colour {
                value: *value,
                texture: None,
                to_uv: Affine2::IDENTITY,
            },
            Texture::Bitmap { path, to_uv } => {
                let handle = match self.images.get(path) {
                    Some(handle) => handle.clone(),
                    None => {
                        let image = image_file(path, true)?;
                        let handle = self.add_image(image);
                        self.images.insert(path.clone(), handle.clone());
                        handle
                    }
                };
                Colour {
                    value: Vec3::ONE,
                    texture: Some(handle),
                    to_uv: *to_uv,
                }
            }
            Texture::Checkerboard {
                color0,
                color1,
                to_uv,
            } => {
                let handle = self.add_image(checkerboard(*color0, *color1));
                Colour {
                    value: Vec3::ONE,
                    texture: Some(handle),
                    to_uv: *to_uv,
                }
            }
        })
    }

    /// The base colour with the opacity map in its alpha channel.
    fn masked(&mut self, colour: &Colour, opacity: &Texture) -> Result<Option<Handle<Image>>> {
        let Texture::Bitmap { path, .. } = opacity else {
            self.note("a procedural opacity is skipped".into());
            return Ok(None);
        };
        let mask = image_file(path, false)?;
        let mut image = match &colour.texture {
            Some(handle) => self
                .world
                .resource::<Assets<Image>>()
                .get(handle)
                .cloned()
                .ok_or("a base colour image was removed")?,
            None => {
                let srgb = Color::linear_rgb(colour.value.x, colour.value.y, colour.value.z)
                    .to_srgba()
                    .to_u8_array();
                let size = mask.size();
                Image::new_fill(
                    Extent3d {
                        width: size.x,
                        height: size.y,
                        depth_or_array_layers: 1,
                    },
                    TextureDimension::D2,
                    &[srgb[0], srgb[1], srgb[2], 255],
                    TextureFormat::Rgba8UnormSrgb,
                    RenderAssetUsages::default(),
                )
            }
        };
        let (Some(rgba), Some(alpha)) = (image.data.as_mut(), mask.data.as_ref()) else {
            return Err(format!("{}: no pixel data", path.display()).into());
        };
        let (size, mask_size) = (image.texture_descriptor.size, mask.texture_descriptor.size);
        let mask_bytes = mask
            .texture_descriptor
            .format
            .block_copy_size(None)
            .unwrap_or(4) as usize;
        if image.texture_descriptor.format != TextureFormat::Rgba8UnormSrgb {
            self.note("an opacity map over a base colour that is not 8-bit RGBA is skipped".into());
            return Ok(None);
        }
        for y in 0..size.height as usize {
            for x in 0..size.width as usize {
                let mx = x * mask_size.width as usize / size.width as usize;
                let my = y * mask_size.height as usize / size.height as usize;
                rgba[(y * size.width as usize + x) * 4 + 3] =
                    alpha[(my * mask_size.width as usize + mx) * mask_bytes];
            }
        }
        Ok(Some(self.add_image(image)))
    }

    fn material(
        &mut self,
        surface: &Surface,
        emission: Option<Vec3>,
    ) -> Result<Option<StandardMaterial>> {
        // A Mitsuba or Tungsten area emitter emits from the face on its
        // normal's side only, also under a two-sided BSDF. A Solarik material
        // emits from both faces when it is double-sided, so an emitter is
        // imported single-sided: its front face emits and reflects, and its
        // back face does neither.
        let mut material = StandardMaterial {
            double_sided: surface.two_sided && emission.is_none(),
            ..default()
        };
        if surface.two_sided {
            material.cull_mode = None;
        }
        let roughness = |alpha: f32| alpha.max(0.0).sqrt();
        // Bevy's dielectric specular: F0 = 0.16 reflectance^2.
        let reflectance = |ior: f32| (((ior - 1.0) / (ior + 1.0)).powi(2) / 0.16).sqrt();
        let mut base = None;
        match &surface.bsdf {
            Bsdf::Diffuse {
                reflectance: texture,
            } => {
                base = Some(self.colour(texture)?);
                material.reflectance = 0.0;
                material.perceptual_roughness = 1.0;
            }
            Bsdf::Conductor {
                f0,
                specular_reflectance,
                alpha,
            } => {
                if *specular_reflectance != Vec3::ONE {
                    self.note(
                        "a conductor's specular_reflectance below 1 scales its normal-incidence \
                         reflectance only; Solarik's Fresnel term still rises to 1 at grazing \
                         incidence, where Mitsuba's stays at specular_reflectance"
                            .into(),
                    );
                }
                let f0 = f0 * specular_reflectance;
                material.base_color = Color::linear_rgb(f0.x, f0.y, f0.z);
                material.metallic = 1.0;
                material.perceptual_roughness = roughness(*alpha);
            }
            Bsdf::Plastic {
                diffuse,
                ior,
                alpha,
            } => {
                base = Some(self.colour(diffuse)?);
                material.reflectance = reflectance(*ior).min(1.0);
                material.perceptual_roughness = roughness(*alpha);
            }
            Bsdf::Dielectric { ior, alpha } => {
                // A positive thickness selects solid transport. Solarik takes
                // the absolute index inside the closed mesh; a relative index
                // below 1 is a cavity of air inside a denser medium.
                if *ior < 1.0 {
                    self.note(format!(
                        "a dielectric with relative index {ior} is read as an air cavity of index 1"
                    ));
                }
                material.specular_transmission = 1.0;
                material.thickness = 1.0;
                material.ior = ior.max(1.0);
                material.perceptual_roughness = roughness(*alpha);
                material.cull_mode = None;
            }
            Bsdf::ThinDielectric { ior } => {
                material.specular_transmission = 1.0;
                material.thickness = 0.0;
                material.ior = *ior;
                material.reflectance = reflectance(*ior).min(1.0);
                material.perceptual_roughness = 0.0;
                material.alpha_mode = AlphaMode::Blend;
                material.cull_mode = None;
                material.double_sided = true;
            }
            Bsdf::Null => {
                if emission.is_none() {
                    return Ok(None);
                }
                material.base_color = Color::BLACK;
            }
        }
        if let Some(colour) = base {
            material.base_color = Color::linear_rgb(colour.value.x, colour.value.y, colour.value.z);
            material.uv_transform = colour.to_uv;
            material.base_color_texture = colour.texture.clone();
            match &surface.opacity {
                // A constant opacity lets the share 1 - opacity of the light
                // pass straight through. Blended coverage does the same.
                Some(Texture::Rgb(opacity)) => {
                    let coverage = opacity.element_sum() / 3.0;
                    if coverage < 1.0 {
                        material.base_color = Color::linear_rgba(
                            colour.value.x,
                            colour.value.y,
                            colour.value.z,
                            coverage,
                        );
                        material.alpha_mode = AlphaMode::Blend;
                    }
                }
                Some(opacity) => {
                    if let Some(masked) = self.masked(&colour, opacity)? {
                        material.base_color_texture = Some(masked);
                        material.alpha_mode = AlphaMode::Mask(0.5);
                    }
                }
                None => {}
            }
        } else if surface.opacity.is_some() {
            self.note("an opacity map on a surface without a base colour is skipped".into());
        }
        if surface.bump.is_some() {
            self.note("bump maps are skipped".into());
        }
        if let Some(radiance) = emission {
            material.emissive = LinearRgba::rgb(radiance.x, radiance.y, radiance.z);
            let colour = LinearRgba::from(material.base_color);
            let reflects = material.base_color_texture.is_some()
                || colour.red > 0.0
                || colour.green > 0.0
                || colour.blue > 0.0;
            if surface.two_sided && reflects {
                self.note(
                    "an emitter with a two-sided BSDF that reflects light is imported single-sided: \
                     its back face reflects no light, where Mitsuba's reflects"
                        .into(),
                );
            }
        }
        Ok(Some(material))
    }
}

/// Reads a latitude-longitude environment image as linear RGB rows.
fn read_environment(path: &Path) -> Result<(usize, usize, Vec<Vec3>)> {
    let extension = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    match extension.as_str() {
        "exr" => read_exr(path),
        "pfm" => read_pfm(&bytes),
        "hdr" => read_rgbe(&bytes),
        other => Err(format!("{}: environment format {other:?}", path.display()).into()),
    }
}

/// Reads the first RGB layer of an OpenEXR file, rows from the top.
pub fn read_exr(path: &Path) -> Result<(usize, usize, Vec<Vec3>)> {
    let image = exr::prelude::read_first_rgba_layer_from_file(
        path,
        |resolution, _| {
            (
                resolution.width(),
                vec![Vec3::ZERO; resolution.width() * resolution.height()],
            )
        },
        |(width, pixels): &mut (usize, Vec<Vec3>), position, (r, g, b, _): (f32, f32, f32, f32)| {
            pixels[position.y() * *width + position.x()] = Vec3::new(r, g, b);
        },
    )
    .map_err(|e| format!("{}: {e}", path.display()))?;
    let (width, pixels) = image.layer_data.channel_data.pixels;
    Ok((width, pixels.len() / width.max(1), pixels))
}

/// Portable float map: "PF" header, width and height, a scale whose sign
/// gives the byte order, then rows from the bottom up.
fn read_pfm(bytes: &[u8]) -> Result<(usize, usize, Vec<Vec3>)> {
    let mut fields = Vec::new();
    let mut start = 0;
    let mut position = 0;
    while fields.len() < 4 && position < bytes.len() {
        if bytes[position].is_ascii_whitespace() {
            if position > start {
                fields.push(std::str::from_utf8(&bytes[start..position])?.to_owned());
            }
            start = position + 1;
        }
        position += 1;
    }
    let [kind, width, height, scale] =
        <[String; 4]>::try_from(fields).map_err(|_| "a PFM header needs 4 fields")?;
    if kind != "PF" {
        return Err(format!("PFM type {kind:?} is not RGB").into());
    }
    let (width, height, scale): (usize, usize, f32) =
        (width.parse()?, height.parse()?, scale.parse()?);
    let data = &bytes[start..];
    if data.len() < width * height * 12 {
        return Err("a PFM file is shorter than its header says".into());
    }
    let value = |i: usize| {
        let b = [
            data[4 * i],
            data[4 * i + 1],
            data[4 * i + 2],
            data[4 * i + 3],
        ];
        if scale < 0.0 {
            f32::from_le_bytes(b)
        } else {
            f32::from_be_bytes(b)
        }
    };
    let mut pixels = vec![Vec3::ZERO; width * height];
    for row in 0..height {
        for x in 0..width {
            let i = (row * width + x) * 3;
            pixels[(height - 1 - row) * width + x] =
                Vec3::new(value(i), value(i + 1), value(i + 2));
        }
    }
    Ok((width, height, pixels))
}

/// Radiance RGBE image with run-length encoded scanlines.
fn read_rgbe(bytes: &[u8]) -> Result<(usize, usize, Vec<Vec3>)> {
    let mut position = 0;
    let mut line = || -> Result<String> {
        let end = bytes[position..]
            .iter()
            .position(|&b| b == b'\n')
            .ok_or("an HDR header ends early")?;
        let text = std::str::from_utf8(&bytes[position..position + end])?.to_owned();
        position += end + 1;
        Ok(text)
    };
    while !line()?.is_empty() {}
    let size = line()?;
    let fields: Vec<&str> = size.split_whitespace().collect();
    let ["-Y", height, "+X", width] = fields.as_slice() else {
        return Err(format!("HDR orientation {size:?}").into());
    };
    let (width, height): (usize, usize) = (width.parse()?, height.parse()?);
    let mut data = &bytes[position..];
    let mut pixels = Vec::with_capacity(width * height);
    let mut scanline = vec![[0u8; 4]; width];
    for _ in 0..height {
        if data.len() < 4
            || data[0] != 2
            || data[1] != 2
            || (usize::from(data[2]) << 8 | usize::from(data[3])) != width
        {
            return Err("only run-length encoded HDR scanlines are read".into());
        }
        data = &data[4..];
        for channel in 0..4 {
            let mut x = 0;
            while x < width {
                let count = usize::from(*data.first().ok_or("an HDR scanline ends early")?);
                if count > 128 {
                    let run = count - 128;
                    let value = *data.get(1).ok_or("an HDR run ends early")?;
                    for texel in scanline.iter_mut().skip(x).take(run) {
                        texel[channel] = value;
                    }
                    x += run;
                    data = &data[2..];
                } else {
                    let values = data.get(1..1 + count).ok_or("an HDR literal ends early")?;
                    for (texel, value) in scanline.iter_mut().skip(x).zip(values) {
                        texel[channel] = *value;
                    }
                    x += count;
                    data = &data[1 + count..];
                }
            }
        }
        pixels.extend(scanline.iter().map(|[r, g, b, e]| {
            if *e == 0 {
                Vec3::ZERO
            } else {
                let scale = 2f32.powi(i32::from(*e) - 136);
                Vec3::new(f32::from(*r), f32::from(*g), f32::from(*b)) * scale
            }
        }));
    }
    Ok((width, height, pixels))
}

/// Bilinear lookup in a latitude-longitude image, wrapping horizontally.
fn latlong(width: usize, height: usize, pixels: &[Vec3], direction: Vec3) -> Vec3 {
    let u = direction.x.atan2(-direction.z) / (2.0 * PI);
    let v = direction.y.clamp(-1.0, 1.0).acos() / PI;
    let x = (u - u.floor()) * width as f32 - 0.5;
    let y = (v * height as f32 - 0.5).clamp(0.0, height as f32 - 1.0);
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let column = |i: f32| (i as isize).rem_euclid(width as isize) as usize;
    let row = |i: f32| (i as usize).min(height - 1);
    let at = |cx: f32, cy: f32| pixels[row(cy) * width + column(cx)];
    at(x0, y0)
        .lerp(at(x0 + 1.0, y0), fx)
        .lerp(at(x0, y0 + 1.0).lerp(at(x0 + 1.0, y0 + 1.0), fx), fy)
}

/// The factor by which an environment map is divided before it is stored in
/// a cube image of 16-bit floats, whose largest value is 65,504: the map's
/// largest finite channel divided by 65,504, and 1 when no channel is above
/// 65,504. The sky light's intensity is multiplied by the same factor, so the
/// renderer's sky lookup returns the map's own values.
fn storage_divisor(pixels: &[Vec3]) -> f32 {
    let largest = pixels
        .iter()
        .map(|pixel| pixel.max_element())
        .filter(|channel| channel.is_finite())
        .fold(0.0, f32::max);
    (largest / half::f16::MAX.to_f32()).max(1.0)
}

/// Inserts the sky light of `environment`. Returns the factor by which the
/// map was divided for storage (`storage_divisor`), which is 1 for a map
/// without a channel above 65,504 and for a constant environment.
fn environment(world: &mut World, environment: &Environment) -> Result<f32> {
    let mut divisor = 1.0;
    let (image, intensity) = match environment {
        Environment::Constant(radiance) => (cubemap(4, |_| *radiance), 1.0),
        Environment::Map {
            path,
            to_world,
            scale,
        } => {
            let (width, height, pixels) = read_environment(path)?;
            divisor = storage_divisor(&pixels);
            let to_local = Mat3::from_mat4(*to_world).inverse();
            let size = (width / 4).clamp(64, 1024) as u32;
            (
                cubemap(size, |direction| {
                    latlong(width, height, &pixels, (to_local * direction).normalize()) / divisor
                }),
                *scale * divisor,
            )
        }
    };
    let image = world.resource_mut::<Assets<Image>>().add(image);
    world.insert_resource(SolarikSkyLight {
        image: Some(image),
        intensity,
    });
    Ok(divisor)
}

/// Whether `SOLARIK_BENCHMARK_DIFFUSE` is set. Then every material without
/// specular transmission is imported as a diffuse reflector of its base
/// colour: reflectance 0, metallic 0, roughness 1. A conductor's base colour
/// is its reflectance at normal incidence. This variant of a scene has no
/// specular reflection on opaque surfaces, so a diagnostic can compare both
/// renderers on diffuse transport alone (`cache_audit.rs`).
pub fn diffuse_variant() -> bool {
    std::env::var_os("SOLARIK_BENCHMARK_DIFFUSE").is_some()
}

/// Spawns the scene's shapes and its environment. Returns the notes of the
/// reader and of the material mapping.
pub fn setup(world: &mut World, index: usize) -> Result<Vec<String>> {
    let scene = read(index)?;
    let mut loader = Loader {
        world,
        images: HashMap::new(),
        notes: scene.notes.clone(),
    };
    if is_mirrored(&scene) {
        loader.note("the camera matrix mirrors the image; the mirror is dropped".into());
    }
    if diffuse_variant() {
        loader.note(
            "SOLARIK_BENCHMARK_DIFFUSE: every material without specular transmission is a diffuse reflector of its base colour"
                .into(),
        );
    }
    if !scene.lights.is_empty() {
        loader.note("point and directional emitters are skipped".into());
    }
    let mut materials: HashMap<String, Handle<StandardMaterial>> = HashMap::new();
    for shape in &scene.shapes {
        if shape.interior.is_some() {
            loader.note("interior media are skipped".into());
        }
        let key = format!("{:?}|{:?}", shape.surface, shape.emission);
        let material = match materials.get(&key) {
            Some(handle) => handle.clone(),
            None => {
                let Some(mut material) = loader.material(&shape.surface, shape.emission)? else {
                    loader.note(format!("shape {:?} with a null BSDF is skipped", shape.id));
                    continue;
                };
                if diffuse_variant() && material.specular_transmission == 0.0 {
                    material.reflectance = 0.0;
                    material.metallic = 0.0;
                    material.perceptual_roughness = 1.0;
                }
                let handle = loader
                    .world
                    .resource_mut::<Assets<StandardMaterial>>()
                    .add(material);
                materials.insert(key, handle.clone());
                handle
            }
        };
        let mesh = bake(shape_mesh(&shape.kind)?, shape.to_world, shape.flip_normals);
        let mesh = ray_mesh(loader.world, mesh)?;
        loader.world.spawn((
            SceneObject,
            Name::new(shape.id.clone()),
            Mesh3d(mesh.clone()),
            RaytracingMesh3d(mesh),
            MeshMaterial3d(material),
            Transform::IDENTITY,
        ));
    }
    if let Some(sky) = &scene.environment {
        let divisor = environment(loader.world, sky)?;
        if divisor > 1.0 {
            loader.note(format!(
                "the environment map's largest value is {:.0}, above the 65,504 of a 16-bit float: the sky cube stores the map divided by {divisor:.3} and the sky light's intensity is multiplied by {divisor:.3}",
                divisor * half::f16::MAX.to_f32()
            ));
        }
    }
    Ok(loader.notes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_manifest_lists_cc0_scenes_with_checksums() {
        assert!(MANIFEST.scenes.len() >= 17);
        for scene in &MANIFEST.scenes {
            assert_eq!(scene.licence, "CC0-1.0", "{}", scene.id);
            assert_eq!(scene.sha256.len(), 64, "{}", scene.id);
            assert!(
                scene
                    .url
                    .starts_with("https://benedikt-bitterli.me/resources/"),
                "{}",
                scene.id
            );
        }
        assert_eq!(index("glass-of-water"), Some(0));
    }

    #[test]
    fn an_environment_map_above_the_half_float_range_is_divided_for_storage() {
        // The largest value of the `house` map.
        let pixels = [Vec3::new(174_122.0, 1.0, 0.0), Vec3::splat(0.25)];
        let divisor = storage_divisor(&pixels);
        assert!((divisor - 174_122.0 / 65_504.0).abs() < 1e-6, "{divisor}");
        // The stored value times the divisor is the map's value within the
        // precision of a 16-bit float, 1 part in 2,048.
        for pixel in pixels {
            let cube = cubemap(1, |_| pixel / divisor);
            let bytes = cube.data.as_ref().expect("the cube image holds data");
            for (channel, expected) in pixel.to_array().into_iter().enumerate() {
                let stored =
                    half::f16::from_le_bytes([bytes[2 * channel], bytes[2 * channel + 1]]).to_f32();
                assert!(
                    (stored * divisor - expected).abs() <= expected / 2048.0,
                    "channel {channel}: {stored} x {divisor} is not {expected}"
                );
            }
        }
        // A map inside the range is stored as it is; a channel that is not
        // finite does not set the divisor.
        assert_eq!(storage_divisor(&[Vec3::new(65_504.0, 2.0, 0.5)]), 1.0);
        assert_eq!(storage_divisor(&[Vec3::new(f32::INFINITY, 2.0, 0.5)]), 1.0);
    }

    #[test]
    fn a_latlong_lookup_follows_mitsubas_convention() {
        use std::f32::consts::FRAC_1_SQRT_2;
        let close = |a: Vec3, b: Vec3| (a - b).abs().max_element() < 1e-5;
        // A 4 x 2 map whose column 1, u from 0.25 to 0.5, is 1 in both rows.
        let mut columns = vec![Vec3::ZERO; 8];
        columns[1] = Vec3::ONE;
        columns[5] = Vec3::ONE;
        // u = atan2(x, -z) / 2 pi = 0.375, the centre of column 1, at x > 0, z > 0.
        let centre = Vec3::new(FRAC_1_SQRT_2, 0.0, FRAC_1_SQRT_2);
        assert!(close(latlong(4, 2, &columns, centre), Vec3::ONE));
        // Mirroring x gives u = 0.625, the centre of column 2.
        let mirrored = Vec3::new(-FRAC_1_SQRT_2, 0.0, FRAC_1_SQRT_2);
        assert!(close(latlong(4, 2, &columns, mirrored), Vec3::ZERO));
        // v = acos(y) / pi: the top row is the upper hemisphere.
        let mut rows = vec![Vec3::ZERO; 8];
        rows[..4].fill(Vec3::ONE);
        assert!(close(latlong(4, 2, &rows, Vec3::Y), Vec3::ONE));
        assert!(close(latlong(4, 2, &rows, Vec3::NEG_Y), Vec3::ZERO));
    }

    #[test]
    fn a_pfm_file_is_read_bottom_row_first() {
        let mut bytes = b"PF\n1 2\n-1.0\n".to_vec();
        for value in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let (width, height, pixels) = read_pfm(&bytes).unwrap();
        assert_eq!((width, height), (1, 2));
        assert_eq!(
            pixels,
            vec![Vec3::new(4.0, 5.0, 6.0), Vec3::new(1.0, 2.0, 3.0)]
        );
    }

    #[test]
    fn baking_a_mirror_keeps_the_winding_facing_the_normal() {
        let mesh = bake(
            rectangle(),
            Mat4::from_scale(Vec3::new(1.0, 1.0, -1.0)),
            false,
        );
        let Some(Indices::U32(indices)) = mesh.indices() else {
            panic!()
        };
        assert_eq!(&indices[..3], &[0, 2, 1]);
        let Some(bevy::mesh::VertexAttributeValues::Float32x3(normals)) =
            mesh.attribute(Mesh::ATTRIBUTE_NORMAL)
        else {
            panic!()
        };
        assert_eq!(normals[0], [0.0, 0.0, -1.0]);
    }

    /// Reads every fetched scene and prints what the importer skips.
    #[test]
    #[ignore = "needs `python3 tools/reference-capture/benchmark/fetch.py`"]
    fn every_fetched_scene_is_read() {
        for (index, entry) in MANIFEST.scenes.iter().enumerate() {
            let scene = read(index).unwrap();
            println!(
                "{}: {} shapes; {:?}",
                entry.id,
                scene.shapes.len(),
                scene.notes
            );
        }
    }
}
