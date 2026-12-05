//! Reads scene files of the Mitsuba renderer, format versions 0.6 and 3, as
//! shipped with the CC0 scenes of Bitterli's rendering resources
//! (<https://benedikt-bitterli.me/resources/>).
//!
//! The reader returns plain data: the camera, the shapes with their surfaces
//! and emitters, the environment and the media. Every element that it reads
//! only approximately, or skips, adds a line to [`Scene::notes`].
//! Parameter names are compared in Mitsuba 3 spelling; the camelCase names of
//! version 0.6 (`toWorld`, `intIOR`) are converted to it (`to_world`, `int_ior`).
use bevy::math::{Affine2, Mat4, Vec2, Vec3};
use roxmltree::{Document, Node};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Debug, Clone, PartialEq)]
pub struct Scene {
    pub camera: Camera,
    pub shapes: Vec<Shape>,
    pub environment: Option<Environment>,
    pub lights: Vec<Light>,
    /// Elements read approximately or skipped, one line each.
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FovAxis {
    X,
    Y,
    Diagonal,
    Smaller,
    Larger,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera {
    /// Camera to world. The camera looks along local +z with +y up and +x to
    /// the left of the image.
    pub to_world: Mat4,
    /// Field of view in degrees along `fov_axis`.
    pub fov: f32,
    pub fov_axis: FovAxis,
    pub near: f32,
    pub width: u32,
    pub height: u32,
}

impl Camera {
    /// Vertical field of view in degrees for an image of `width` x `height` pixels.
    pub fn vertical_fov(&self, width: f32, height: f32) -> f32 {
        let half = (self.fov.to_radians() * 0.5).tan();
        let vertical = match self.fov_axis {
            FovAxis::Y => half,
            FovAxis::X => half * height / width,
            FovAxis::Diagonal => half * height / width.hypot(height),
            FovAxis::Smaller if width < height => half * height / width,
            FovAxis::Smaller => half,
            FovAxis::Larger if width > height => half * height / width,
            FovAxis::Larger => half,
        };
        (2.0 * vertical.atan()).to_degrees()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ShapeKind {
    Obj {
        path: PathBuf,
        face_normals: bool,
    },
    /// The square [-1, 1]^2 in the plane z = 0, facing +z.
    Rectangle,
    /// The cube [-1, 1]^3.
    Cube,
    Sphere {
        center: Vec3,
        radius: f32,
    },
    /// The unit disk in the plane z = 0, facing +z.
    Disk,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Shape {
    pub id: String,
    pub kind: ShapeKind,
    pub to_world: Mat4,
    pub flip_normals: bool,
    pub surface: Surface,
    /// Radiance of an area emitter on the front side.
    pub emission: Option<Vec3>,
    /// The medium inside a closed shape.
    pub interior: Option<Medium>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Texture {
    Rgb(Vec3),
    Bitmap {
        path: PathBuf,
        to_uv: Affine2,
    },
    Checkerboard {
        color0: Vec3,
        color1: Vec3,
        to_uv: Affine2,
    },
}

impl Texture {
    pub fn grey(value: f32) -> Self {
        Self::Rgb(Vec3::splat(value))
    }
}

/// Microfacet roughness: alpha is the GGX or Beckmann width, 0 for a smooth surface.
#[derive(Debug, Clone, PartialEq)]
pub enum Bsdf {
    Diffuse {
        reflectance: Texture,
    },
    /// `f0` is the conductor's Fresnel reflectance at normal incidence.
    /// Mitsuba multiplies the whole Fresnel term, at every angle, by
    /// `specular_reflectance`.
    Conductor {
        f0: Vec3,
        specular_reflectance: Vec3,
        alpha: f32,
    },
    /// A diffuse base under a dielectric coating of relative index `ior`.
    Plastic {
        diffuse: Texture,
        ior: f32,
        alpha: f32,
    },
    /// `ior` is the interior index divided by the exterior index.
    Dielectric {
        ior: f32,
        alpha: f32,
    },
    ThinDielectric {
        ior: f32,
    },
    /// Invisible boundary of a medium.
    Null,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Surface {
    pub bsdf: Bsdf,
    pub two_sided: bool,
    pub opacity: Option<Texture>,
    /// Height texture of a bump map and its scale.
    pub bump: Option<(Texture, f32)>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Medium {
    /// Absorption and scattering coefficients per unit of scene length.
    pub sigma_a: Vec3,
    pub sigma_s: Vec3,
    /// Henyey-Greenstein mean cosine.
    pub g: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Environment {
    /// A latitude-longitude image: direction d in the map's frame has
    /// u = atan2(d.x, -d.z) / 2 pi and v = acos(d.y) / pi.
    Map {
        path: PathBuf,
        to_world: Mat4,
        scale: f32,
    },
    Constant(Vec3),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Light {
    /// Radiant intensity per steradian.
    Point { position: Vec3, intensity: Vec3 },
    /// Irradiance on a surface facing the light.
    Directional { direction: Vec3, irradiance: Vec3 },
}

/// Index of refraction of the named materials in Mitsuba's table.
fn named_ior(name: &str) -> Option<f32> {
    Some(match name {
        "vacuum" => 1.0,
        "helium" => 1.00004,
        "hydrogen" => 1.00013,
        "air" => 1.000277,
        "carbon dioxide" => 1.00045,
        "water" => 1.333,
        "acetone" => 1.36,
        "ethanol" => 1.361,
        "carbon tetrachloride" => 1.461,
        "glycerol" => 1.4729,
        "benzene" => 1.501,
        "silicone oil" => 1.52045,
        "bromine" => 1.661,
        "water ice" => 1.31,
        "fused quartz" => 1.458,
        "pyrex" => 1.47,
        "acrylic glass" => 1.49,
        "polypropylene" => 1.49,
        "bk7" => 1.5046,
        "sodium chloride" => 1.544,
        "amber" => 1.55,
        "pet" => 1.575,
        "diamond" => 2.419,
        _ => return None,
    })
}

/// Converts a version 0.6 parameter name to Mitsuba 3 spelling: `intIOR` to
/// `int_ior`, `toWorld` to `to_world`.
pub fn canonical_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len() + 4);
    let mut previous_lower = false;
    for c in name.chars() {
        if c.is_ascii_uppercase() && previous_lower {
            out.push('_');
        }
        previous_lower = c.is_ascii_lowercase() || c.is_ascii_digit();
        out.push(c.to_ascii_lowercase());
    }
    out
}

/// Normal-incidence reflectance of a conductor with complex index eta + ik,
/// seen from a medium of index `exterior`.
pub fn conductor_f0(eta: Vec3, k: Vec3, exterior: f32) -> Vec3 {
    let n = eta / exterior;
    let k = k / exterior;
    ((n - 1.0) * (n - 1.0) + k * k) / ((n + 1.0) * (n + 1.0) + k * k)
}

fn floats(text: &str) -> Result<Vec<f32>> {
    text.split(|c: char| c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<f32>().map_err(|e| format!("{s:?}: {e}").into()))
        .collect()
}

fn vec3_of(values: &[f32]) -> Result<Vec3> {
    match values {
        [v] => Ok(Vec3::splat(*v)),
        [x, y, z] => Ok(Vec3::new(*x, *y, *z)),
        _ => Err(format!("expected 1 or 3 numbers, found {}", values.len()).into()),
    }
}

struct Reader<'a, 'input> {
    defaults: HashMap<String, String>,
    named: HashMap<&'a str, Node<'a, 'input>>,
    directory: &'a Path,
    notes: Vec<String>,
}

impl<'a, 'input> Reader<'a, 'input> {
    fn note(&mut self, text: String) {
        if !self.notes.contains(&text) {
            self.notes.push(text);
        }
    }

    /// The `value` attribute (or `name`'s attribute) with `$name` defaults substituted.
    fn attribute(&self, node: Node, name: &str) -> Option<String> {
        let raw = node.attribute(name)?;
        Some(match raw.strip_prefix('$') {
            Some(key) => self
                .defaults
                .get(key)
                .cloned()
                .unwrap_or_else(|| raw.to_owned()),
            None => raw.to_owned(),
        })
    }

    fn value(&self, node: Node) -> Result<String> {
        self.attribute(node, "value")
            .ok_or_else(|| format!("<{}> without a value", node.tag_name().name()).into())
    }

    /// The child element whose `name` attribute is `key` in Mitsuba 3 spelling.
    fn parameter(&self, node: Node<'a, 'input>, key: &str) -> Option<Node<'a, 'input>> {
        node.children().filter(Node::is_element).find(|child| {
            child
                .attribute("name")
                .is_some_and(|n| canonical_name(n) == key)
        })
    }

    fn float(&self, node: Node<'a, 'input>, key: &str) -> Result<Option<f32>> {
        let Some(child) = self.parameter(node, key) else {
            return Ok(None);
        };
        let text = self.value(child)?;
        Ok(Some(
            text.trim()
                .parse()
                .map_err(|e| format!("{key} = {text:?}: {e}"))?,
        ))
    }

    fn boolean(&self, node: Node<'a, 'input>, key: &str) -> Result<Option<bool>> {
        let Some(child) = self.parameter(node, key) else {
            return Ok(None);
        };
        Ok(Some(self.value(child)?.trim() == "true"))
    }

    fn string(&self, node: Node<'a, 'input>, key: &str) -> Result<Option<String>> {
        self.parameter(node, key)
            .map(|child| self.value(child))
            .transpose()
    }

    fn path(&self, node: Node<'a, 'input>) -> Result<PathBuf> {
        let name = self
            .string(node, "filename")?
            .ok_or_else(|| format!("<{}> without a filename", node.tag_name().name()))?;
        Ok(self.directory.join(name))
    }

    /// An index of refraction given as a number or as a name from Mitsuba's table.
    fn ior(&self, node: Node<'a, 'input>, key: &str, default: f32) -> Result<f32> {
        let Some(child) = self.parameter(node, key) else {
            return Ok(default);
        };
        let text = self.value(child)?;
        let text = text.trim();
        text.parse::<f32>()
            .ok()
            .or_else(|| named_ior(&text.to_ascii_lowercase()))
            .ok_or_else(|| {
                format!("{key} = {text:?} is neither a number nor a known material").into()
            })
    }

    /// A colour given by rgb, spectrum, float or texture element.
    fn rgb_node(&mut self, child: Node<'a, 'input>) -> Result<Texture> {
        match child.tag_name().name() {
            "rgb" | "float" => Ok(Texture::Rgb(vec3_of(&floats(&self.value(child)?)?)?)),
            "spectrum" => {
                let text = self.value(child)?;
                if text.contains(':') {
                    // Wavelength:value pairs. The mean stands for all three channels.
                    let values: Vec<f32> = text
                        .split(',')
                        .filter_map(|pair| pair.split(':').nth(1)?.trim().parse().ok())
                        .collect();
                    self.note("a sampled spectrum is replaced by its mean value".into());
                    Ok(Texture::grey(
                        values.iter().sum::<f32>() / values.len().max(1) as f32,
                    ))
                } else {
                    Ok(Texture::Rgb(vec3_of(&floats(&text)?)?))
                }
            }
            "texture" => self.texture(child),
            "ref" => {
                let id = child.attribute("id").ok_or("<ref> without an id")?;
                let target = *self
                    .named
                    .get(id)
                    .ok_or_else(|| format!("unknown id {id:?}"))?;
                self.texture(target)
            }
            other => Err(format!("<{other}> is not a colour").into()),
        }
    }

    fn color(&mut self, node: Node<'a, 'input>, key: &str, default: f32) -> Result<Texture> {
        match self.parameter(node, key) {
            Some(child) => self.rgb_node(child),
            None => Ok(Texture::grey(default)),
        }
    }

    fn uniform(&mut self, node: Node<'a, 'input>, key: &str, default: f32) -> Result<Vec3> {
        match self.color(node, key, default)? {
            Texture::Rgb(value) => Ok(value),
            _ => {
                self.note(format!("a textured {key} is replaced by {default}"));
                Ok(Vec3::splat(default))
            }
        }
    }

    fn to_uv(&self, node: Node<'a, 'input>) -> Result<Affine2> {
        if let Some(child) = self.parameter(node, "to_uv") {
            let m = transform(self, child)?;
            return Ok(Affine2::from_cols(
                m.x_axis.truncate().truncate(),
                m.y_axis.truncate().truncate(),
                m.w_axis.truncate().truncate(),
            ));
        }
        // Version 0.6 spelling.
        let scale = Vec2::new(
            self.float(node, "uscale")?.unwrap_or(1.0),
            self.float(node, "vscale")?.unwrap_or(1.0),
        );
        let offset = Vec2::new(
            self.float(node, "uoffset")?.unwrap_or(0.0),
            self.float(node, "voffset")?.unwrap_or(0.0),
        );
        Ok(Affine2::from_scale_angle_translation(scale, 0.0, offset))
    }

    fn texture(&mut self, node: Node<'a, 'input>) -> Result<Texture> {
        match node.attribute("type") {
            Some("bitmap") => Ok(Texture::Bitmap {
                path: self.path(node)?,
                to_uv: self.to_uv(node)?,
            }),
            Some("checkerboard") => Ok(Texture::Checkerboard {
                color0: self.uniform(node, "color0", 0.4)?,
                color1: self.uniform(node, "color1", 0.2)?,
                to_uv: self.to_uv(node)?,
            }),
            Some("scale") => {
                let scale = self.float(node, "scale")?.unwrap_or(1.0);
                let inner = node
                    .children()
                    .find(|c| c.is_element() && c.attribute("name") != Some("scale"))
                    .ok_or("a scale texture without a texture")?;
                match self.rgb_node(inner)? {
                    Texture::Rgb(value) => Ok(Texture::Rgb(value * scale)),
                    texture => {
                        self.note("a scale texture over a bitmap keeps the bitmap unscaled".into());
                        Ok(texture)
                    }
                }
            }
            other => {
                self.note(format!("texture type {other:?} is replaced by grey 0.5"));
                Ok(Texture::grey(0.5))
            }
        }
    }

    /// The BSDF element of a wrapper or shape: a nested <bsdf> or a <ref> to one.
    fn inner_bsdf(&self, node: Node<'a, 'input>) -> Option<Node<'a, 'input>> {
        node.children()
            .filter(Node::is_element)
            .find_map(|child| match child.tag_name().name() {
                "bsdf" => Some(child),
                "ref" => child
                    .attribute("id")
                    .and_then(|id| self.named.get(id).copied())
                    .filter(|target| target.tag_name().name() == "bsdf"),
                _ => None,
            })
    }

    fn alpha(&mut self, node: Node<'a, 'input>, default: f32) -> Result<f32> {
        if let Some(alpha) = self.float(node, "alpha")? {
            return Ok(alpha);
        }
        match (self.float(node, "alpha_u")?, self.float(node, "alpha_v")?) {
            (Some(u), Some(v)) => {
                if u != v {
                    self.note("anisotropic roughness is replaced by sqrt(alpha_u alpha_v)".into());
                }
                Ok((u * v).sqrt())
            }
            _ => Ok(default),
        }
    }

    fn distribution(&mut self, node: Node<'a, 'input>) -> Result<()> {
        if self.string(node, "distribution")?.as_deref() != Some("ggx") {
            self.note("a Beckmann distribution is replaced by GGX with the same alpha".into());
        }
        Ok(())
    }

    fn surface(&mut self, node: Node<'a, 'input>) -> Result<Surface> {
        let kind = node.attribute("type").unwrap_or_default();
        let wrapped = |reader: &mut Self| -> Result<Surface> {
            let inner = reader
                .inner_bsdf(node)
                .ok_or_else(|| format!("a {kind} BSDF without an inner BSDF"))?;
            reader.surface(inner)
        };
        let bsdf = match kind {
            "twosided" => {
                if node.children().filter(|c| c.is_element()).count() > 1 {
                    self.note("a twosided BSDF with two BSDFs uses the first on both sides".into());
                }
                let mut surface = wrapped(self)?;
                surface.two_sided = true;
                return Ok(surface);
            }
            "mask" => {
                let opacity = self.color(node, "opacity", 0.5)?;
                let mut surface = wrapped(self)?;
                surface.opacity = Some(opacity);
                return Ok(surface);
            }
            "bumpmap" => {
                let height = node
                    .children()
                    .find(|c| c.is_element() && c.tag_name().name() == "texture")
                    .ok_or("a bump map without a texture")?;
                let scale = match height.attribute("type") {
                    Some("scale") => self.float(height, "scale")?.unwrap_or(1.0),
                    _ => 1.0,
                };
                let texture = self.texture(height)?;
                let mut surface = wrapped(self)?;
                surface.bump = Some((texture, scale));
                return Ok(surface);
            }
            "diffuse" => Bsdf::Diffuse {
                reflectance: self.color(node, "reflectance", 0.5)?,
            },
            "roughdiffuse" => {
                self.note("an Oren-Nayar diffuse BSDF is replaced by a Lambertian one".into());
                Bsdf::Diffuse {
                    reflectance: self.color(node, "reflectance", 0.5)?,
                }
            }
            "conductor" | "roughconductor" => {
                let alpha = if kind == "conductor" {
                    0.0
                } else {
                    self.distribution(node)?;
                    self.alpha(node, 0.1)?
                };
                let material = self.string(node, "material")?;
                let exterior = self.ior(node, "ext_eta", 1.0)?;
                let f0 = match (self.parameter(node, "eta"), material.as_deref()) {
                    (Some(_), _) => {
                        let eta = self.uniform(node, "eta", 0.0)?;
                        let k = self.uniform(node, "k", 1.0)?;
                        conductor_f0(eta, k, exterior)
                    }
                    (None, None | Some("none")) => Vec3::ONE,
                    (None, Some(name)) => {
                        self.note(format!(
                            "conductor material {name:?} is replaced by a perfect mirror"
                        ));
                        Vec3::ONE
                    }
                };
                Bsdf::Conductor {
                    f0,
                    specular_reflectance: self.uniform(node, "specular_reflectance", 1.0)?,
                    alpha,
                }
            }
            "plastic" | "roughplastic" => {
                let alpha = if kind == "plastic" {
                    0.0
                } else {
                    self.distribution(node)?;
                    self.alpha(node, 0.1)?
                };
                Bsdf::Plastic {
                    diffuse: self.color(node, "diffuse_reflectance", 0.5)?,
                    ior: self.ior(node, "int_ior", 1.49)? / self.ior(node, "ext_ior", 1.000277)?,
                    alpha,
                }
            }
            "dielectric" | "roughdielectric" => {
                let alpha = if kind == "dielectric" {
                    0.0
                } else {
                    self.distribution(node)?;
                    self.alpha(node, 0.1)?
                };
                Bsdf::Dielectric {
                    ior: self.ior(node, "int_ior", 1.5046)?
                        / self.ior(node, "ext_ior", 1.000277)?,
                    alpha,
                }
            }
            "thindielectric" => Bsdf::ThinDielectric {
                ior: self.ior(node, "int_ior", 1.5046)? / self.ior(node, "ext_ior", 1.000277)?,
            },
            "null" => Bsdf::Null,
            other => {
                self.note(format!(
                    "BSDF type {other:?} is replaced by a grey diffuse surface"
                ));
                Bsdf::Diffuse {
                    reflectance: Texture::grey(0.5),
                }
            }
        };
        Ok(Surface {
            bsdf,
            two_sided: false,
            opacity: None,
            bump: None,
        })
    }

    fn medium(&mut self, node: Node<'a, 'input>) -> Result<Medium> {
        if node.attribute("type") != Some("homogeneous") {
            self.note(format!(
                "medium type {:?} is skipped",
                node.attribute("type")
            ));
        }
        let scale = self.float(node, "scale")?.unwrap_or(1.0);
        let (sigma_a, sigma_s) = if self.parameter(node, "sigma_t").is_some() {
            let sigma_t = self.uniform(node, "sigma_t", 1.0)?;
            let albedo = self.uniform(node, "albedo", 0.75)?;
            (sigma_t * (Vec3::ONE - albedo), sigma_t * albedo)
        } else {
            (
                self.uniform(node, "sigma_a", 0.0)?,
                self.uniform(node, "sigma_s", 0.0)?,
            )
        };
        let g = match node
            .children()
            .find(|c| c.is_element() && c.tag_name().name() == "phase")
        {
            Some(phase) => self.float(phase, "g")?.unwrap_or(0.0),
            None => 0.0,
        };
        Ok(Medium {
            sigma_a: sigma_a * scale,
            sigma_s: sigma_s * scale,
            g,
        })
    }

    fn shape(&mut self, node: Node<'a, 'input>) -> Result<Option<Shape>> {
        let id = node.attribute("id").unwrap_or_default().to_owned();
        let face_normals = self.boolean(node, "face_normals")?.unwrap_or(false);
        let kind = match node.attribute("type") {
            Some("obj") => ShapeKind::Obj {
                path: self.path(node)?,
                face_normals,
            },
            Some("rectangle") => ShapeKind::Rectangle,
            Some("cube") => ShapeKind::Cube,
            Some("disk") => ShapeKind::Disk,
            Some("sphere") => {
                let center = match self.parameter(node, "center") {
                    Some(point) => point_of(self, point)?,
                    None => Vec3::ZERO,
                };
                ShapeKind::Sphere {
                    center,
                    radius: self.float(node, "radius")?.unwrap_or(1.0),
                }
            }
            other => {
                self.note(format!("shape type {other:?} is skipped"));
                return Ok(None);
            }
        };
        let to_world = match self.parameter(node, "to_world") {
            Some(child) => transform(self, child)?,
            None => Mat4::IDENTITY,
        };
        let surface = match self.inner_bsdf(node) {
            Some(bsdf) => self.surface(bsdf)?,
            None => {
                let unknown = node
                    .children()
                    .filter(|c| c.is_element() && c.tag_name().name() == "ref")
                    .filter(|c| c.attribute("name").is_none())
                    .filter_map(|c| c.attribute("id"))
                    .find(|id| !self.named.contains_key(id));
                if let Some(unknown) = unknown {
                    return Err(format!("shape {id:?} refers to the unknown id {unknown:?}").into());
                }
                Surface {
                    bsdf: Bsdf::Diffuse {
                        reflectance: Texture::grey(0.5),
                    },
                    two_sided: false,
                    opacity: None,
                    bump: None,
                }
            }
        };
        let mut emission = None;
        let mut interior = None;
        for child in node.children().filter(Node::is_element) {
            match child.tag_name().name() {
                "emitter" if child.attribute("type") == Some("area") => {
                    emission = Some(self.uniform(child, "radiance", 1.0)?);
                }
                "emitter" => self.note(format!(
                    "shape emitter {:?} is skipped",
                    child.attribute("type")
                )),
                "medium" if child.attribute("name") == Some("interior") => {
                    interior = Some(self.medium(child)?);
                }
                "ref" if child.attribute("name") == Some("interior") => {
                    let target = child
                        .attribute("id")
                        .and_then(|id| self.named.get(id).copied());
                    if let Some(target) = target {
                        interior = Some(self.medium(target)?);
                    }
                }
                "medium" | "ref" if child.attribute("name") == Some("exterior") => {
                    self.note("exterior media are skipped".into());
                }
                _ => {}
            }
        }
        Ok(Some(Shape {
            id,
            kind,
            to_world,
            flip_normals: self.boolean(node, "flip_normals")?.unwrap_or(false),
            surface,
            emission,
            interior,
        }))
    }

    fn camera(&mut self, node: Node<'a, 'input>) -> Result<Camera> {
        if node.attribute("type") != Some("perspective") {
            self.note(format!(
                "sensor type {:?} is read as a pinhole camera",
                node.attribute("type")
            ));
        }
        let fov_axis = match self.string(node, "fov_axis")?.as_deref() {
            None | Some("x") => FovAxis::X,
            Some("y") => FovAxis::Y,
            Some("diagonal") => FovAxis::Diagonal,
            Some("smaller") => FovAxis::Smaller,
            Some("larger") => FovAxis::Larger,
            Some(other) => return Err(format!("fov_axis {other:?}").into()),
        };
        let film = node
            .children()
            .find(|c| c.is_element() && c.tag_name().name() == "film");
        let size = |reader: &Self, key: &str, default: f32| -> Result<u32> {
            Ok(match film {
                Some(film) => reader.float(film, key)?.unwrap_or(default),
                None => default,
            } as u32)
        };
        Ok(Camera {
            to_world: match self.parameter(node, "to_world") {
                Some(child) => transform(self, child)?,
                None => Mat4::IDENTITY,
            },
            fov: self.float(node, "fov")?.ok_or("a camera without a fov")?,
            fov_axis,
            near: self.float(node, "near_clip")?.unwrap_or(0.01),
            width: size(self, "width", 768.0)?,
            height: size(self, "height", 576.0)?,
        })
    }

    fn emitter(&mut self, node: Node<'a, 'input>, scene: &mut Scene) -> Result<()> {
        let to_world = match self.parameter(node, "to_world") {
            Some(child) => transform(self, child)?,
            None => Mat4::IDENTITY,
        };
        match node.attribute("type") {
            Some("envmap") => {
                scene.environment = Some(Environment::Map {
                    path: self.path(node)?,
                    to_world,
                    scale: self.float(node, "scale")?.unwrap_or(1.0),
                });
            }
            Some("constant") => {
                scene.environment =
                    Some(Environment::Constant(self.uniform(node, "radiance", 1.0)?));
            }
            Some("point") => {
                let position = match self.parameter(node, "position") {
                    Some(point) => point_of(self, point)?,
                    None => to_world.w_axis.truncate(),
                };
                scene.lights.push(Light::Point {
                    position,
                    intensity: self.uniform(node, "intensity", 1.0)?,
                });
            }
            Some("directional") => {
                let direction = match self.parameter(node, "direction") {
                    Some(vector) => point_of(self, vector)?,
                    None => to_world.z_axis.truncate(),
                };
                scene.lights.push(Light::Directional {
                    direction: direction.normalize(),
                    irradiance: self.uniform(node, "irradiance", 1.0)?,
                });
            }
            other => self.note(format!("emitter type {other:?} is skipped")),
        }
        Ok(())
    }
}

/// A point or vector element: x, y, z attributes or a value of three numbers.
fn point_of(reader: &Reader, node: Node) -> Result<Vec3> {
    if let Some(value) = reader.attribute(node, "value") {
        return vec3_of(&floats(&value)?);
    }
    let get = |axis| -> Result<f32> {
        Ok(reader
            .attribute(node, axis)
            .map(|v| v.trim().parse::<f32>())
            .transpose()?
            .unwrap_or(0.0))
    };
    Ok(Vec3::new(get("x")?, get("y")?, get("z")?))
}

/// Mitsuba's look-at matrix: columns left, up, forward and origin.
pub fn look_at(origin: Vec3, target: Vec3, up: Vec3) -> Mat4 {
    let forward = (target - origin).normalize();
    let left = up.cross(forward).normalize();
    let up = forward.cross(left);
    Mat4::from_cols(
        left.extend(0.0),
        up.extend(0.0),
        forward.extend(0.0),
        origin.extend(1.0),
    )
}

/// A <transform> element: its operations apply in order, each after the previous ones.
fn transform(reader: &Reader, node: Node) -> Result<Mat4> {
    let mut matrix = Mat4::IDENTITY;
    for op in node.children().filter(Node::is_element) {
        let vector = |default: f32| -> Result<Vec3> {
            if let Some(value) = reader.attribute(op, "value") {
                return vec3_of(&floats(&value)?);
            }
            let get = |axis| -> Result<f32> {
                Ok(reader
                    .attribute(op, axis)
                    .map(|v| v.trim().parse::<f32>())
                    .transpose()?
                    .unwrap_or(default))
            };
            Ok(Vec3::new(get("x")?, get("y")?, get("z")?))
        };
        let step = match op.tag_name().name() {
            "matrix" => {
                let values = floats(&reader.value(op)?)?;
                let rows: [f32; 16] = match values.len() {
                    16 => values.try_into().map_err(|_| "matrix")?,
                    9 => {
                        let v = values;
                        [
                            v[0], v[1], v[2], 0.0, v[3], v[4], v[5], 0.0, v[6], v[7], v[8], 0.0,
                            0.0, 0.0, 0.0, 1.0,
                        ]
                    }
                    n => return Err(format!("a matrix of {n} numbers").into()),
                };
                Mat4::from_cols_array(&rows).transpose()
            }
            "translate" => Mat4::from_translation(vector(0.0)?),
            "scale" => Mat4::from_scale(vector(1.0)?),
            "rotate" => {
                let angle: f32 = reader
                    .attribute(op, "angle")
                    .ok_or("a rotation without an angle")?
                    .trim()
                    .parse()?;
                Mat4::from_axis_angle(vector(0.0)?.normalize(), angle.to_radians())
            }
            "lookat" => {
                let get = |name| -> Result<Vec3> {
                    vec3_of(&floats(
                        &reader
                            .attribute(op, name)
                            .ok_or_else(|| format!("lookat without {name}"))?,
                    )?)
                };
                let up = match reader.attribute(op, "up") {
                    Some(up) => vec3_of(&floats(&up)?)?,
                    None => Vec3::Y,
                };
                look_at(get("origin")?, get("target")?, up)
            }
            other => return Err(format!("transform operation <{other}>").into()),
        };
        matrix = step * matrix;
    }
    Ok(matrix)
}

/// Reads the scene file `xml`, whose relative file names start at `directory`.
pub fn parse(xml: &str, directory: &Path) -> Result<Scene> {
    let document = Document::parse(xml)?;
    let root = document.root_element();
    let mut reader = Reader {
        defaults: HashMap::new(),
        named: HashMap::new(),
        directory,
        notes: Vec::new(),
    };
    for child in root.children().filter(Node::is_element) {
        if child.tag_name().name() == "default" {
            let name = child.attribute("name").ok_or("<default> without a name")?;
            let value = child
                .attribute("value")
                .ok_or("<default> without a value")?;
            reader.defaults.insert(name.to_owned(), value.to_owned());
        }
    }
    // Shapes may reuse the id of their BSDF, so only the elements that a
    // <ref> can name are indexed. An id can sit on a nested element: the
    // exporter writes a bump map as an unnamed wrapper around the named BSDF.
    for element in root.descendants().filter(Node::is_element) {
        if let Some(id) = element.attribute("id")
            && matches!(element.tag_name().name(), "bsdf" | "texture" | "medium")
        {
            reader.named.insert(id, element);
        }
    }
    let sensor = root
        .children()
        .find(|c| c.is_element() && c.tag_name().name() == "sensor")
        .ok_or("the scene has no camera")?;
    let mut scene = Scene {
        camera: reader.camera(sensor)?,
        shapes: Vec::new(),
        environment: None,
        lights: Vec::new(),
        notes: Vec::new(),
    };
    for child in root.children().filter(Node::is_element) {
        match child.tag_name().name() {
            "shape" => {
                if let Some(shape) = reader.shape(child)? {
                    scene.shapes.push(shape);
                }
            }
            "emitter" => reader.emitter(child, &mut scene)?,
            "include" => reader.note("<include> elements are skipped".into()),
            _ => {}
        }
    }
    scene.notes = reader.notes;
    Ok(scene)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::math::Vec4;

    const SCENE_V3: &str = r#"<scene version="3.0.0">
        <default name="resx" value="1280" />
        <default name="resy" value="720" />
        <sensor type="perspective">
            <float name="fov" value="35" />
            <transform name="to_world">
                <matrix value="-1 0 0 0 0 1 0 2 0 0 -1 25 0 0 0 1" />
            </transform>
            <film type="hdrfilm">
                <integer name="width" value="$resx" />
                <integer name="height" value="$resy" />
            </film>
        </sensor>
        <bsdf type="twosided" id="Floor">
            <bsdf type="roughconductor">
                <float name="alpha" value="0.1" />
                <string name="distribution" value="ggx" />
                <rgb name="specular_reflectance" value="0.5, 0.5, 0.5" />
                <rgb name="eta" value="1.65746, 0.880369, 0.521229" />
                <rgb name="k" value="9.22387, 6.26952, 4.837" />
            </bsdf>
        </bsdf>
        <bsdf type="dielectric" id="Bubble">
            <float name="int_ior" value="0.763" />
            <float name="ext_ior" value="1" />
        </bsdf>
        <shape type="obj" id="Floor">
            <string name="filename" value="models/Mesh011.obj" />
            <boolean name="face_normals" value="true" />
            <ref id="Floor" />
        </shape>
        <shape type="obj" id="Bubble">
            <string name="filename" value="models/Mesh003.obj" />
            <ref id="Bubble" />
        </shape>
        <shape type="rectangle">
            <transform name="to_world">
                <translate x="1" y="2" z="3" />
            </transform>
            <bsdf type="twosided"><bsdf type="diffuse"><rgb name="reflectance" value="0, 0, 0" /></bsdf></bsdf>
            <emitter type="area"><rgb name="radiance" value="15.9155, 27.0563, 31.831" /></emitter>
        </shape>
    </scene>"#;

    #[test]
    fn reads_the_camera_with_defaults_substituted() {
        let scene = parse(SCENE_V3, Path::new("scene")).unwrap();
        assert_eq!((scene.camera.width, scene.camera.height), (1280, 720));
        assert_eq!(scene.camera.fov, 35.0);
        assert_eq!(scene.camera.to_world.w_axis, Vec4::new(0.0, 2.0, 25.0, 1.0));
        // 35 degrees across 1280 pixels is 20.11 degrees across 720.
        let vertical = scene.camera.vertical_fov(1280.0, 720.0);
        assert!((vertical - 20.11).abs() < 0.01, "{vertical}");
    }

    #[test]
    fn reads_conductors_dielectrics_and_area_emitters() {
        let scene = parse(SCENE_V3, Path::new("scene")).unwrap();
        assert_eq!(scene.shapes.len(), 3);
        let floor = &scene.shapes[0];
        assert_eq!(
            floor.kind,
            ShapeKind::Obj {
                path: PathBuf::from("scene/models/Mesh011.obj"),
                face_normals: true
            }
        );
        assert!(floor.surface.two_sided);
        let Bsdf::Conductor {
            f0,
            specular_reflectance,
            alpha,
        } = floor.surface.bsdf
        else {
            panic!("{:?}", floor.surface.bsdf)
        };
        assert_eq!(alpha, 0.1);
        // This eta and k reflect 0.928 of red light at normal incidence.
        let expected = conductor_f0(
            Vec3::new(1.65746, 0.880369, 0.521229),
            Vec3::new(9.22387, 6.26952, 4.837),
            1.0,
        );
        assert!((f0 - expected).abs().max_element() < 1e-6);
        assert_eq!(specular_reflectance, Vec3::splat(0.5));
        assert!((expected.x - 0.928).abs() < 1e-3, "{expected}");
        assert_eq!(
            scene.shapes[1].surface.bsdf,
            Bsdf::Dielectric {
                ior: 0.763,
                alpha: 0.0
            }
        );
        let light = &scene.shapes[2];
        assert_eq!(light.kind, ShapeKind::Rectangle);
        assert_eq!(light.emission, Some(Vec3::new(15.9155, 27.0563, 31.831)));
        assert_eq!(light.to_world.w_axis, Vec4::new(1.0, 2.0, 3.0, 1.0));
        assert!(scene.notes.is_empty(), "{:?}", scene.notes);
    }

    #[test]
    fn reads_version_0_6_names() {
        assert_eq!(canonical_name("intIOR"), "int_ior");
        assert_eq!(canonical_name("toWorld"), "to_world");
        assert_eq!(
            canonical_name("specularReflectance"),
            "specular_reflectance"
        );
        assert_eq!(canonical_name("sigmaA"), "sigma_a");
        let xml = r#"<scene version="0.5.0">
            <sensor type="perspective"><float name="fov" value="19.5"/>
                <transform name="toWorld"><lookat origin="0, 1, 6" target="0, 1, 0" up="0, 1, 0"/></transform>
                <film type="ldrfilm"><integer name="width" value="1024"/><integer name="height" value="1024"/></film>
            </sensor>
            <bsdf type="dielectric" id="Water"><float name="intIOR" value="1.8"/><float name="extIOR" value="1"/></bsdf>
            <shape type="sphere"><point name="center" x="0" y="1" z="0"/><float name="radius" value="0.5"/><ref id="Water"/></shape>
        </scene>"#;
        let scene = parse(xml, Path::new(".")).unwrap();
        assert_eq!(
            scene.shapes[0].surface.bsdf,
            Bsdf::Dielectric {
                ior: 1.8,
                alpha: 0.0
            }
        );
        assert_eq!(
            scene.shapes[0].kind,
            ShapeKind::Sphere {
                center: Vec3::Y,
                radius: 0.5
            }
        );
        // Mitsuba's camera looks along +z with +x to the left: from z = 6
        // towards the origin, left is world -x.
        let camera = scene.camera.to_world;
        assert!((camera.z_axis.truncate() - Vec3::NEG_Z).length() < 1e-6);
        assert!((camera.x_axis.truncate() - Vec3::NEG_X).length() < 1e-6);
    }

    #[test]
    fn a_shape_can_refer_to_a_bsdf_named_inside_an_unnamed_wrapper() {
        let xml = r#"<scene version="3.0.0">
            <sensor type="perspective"><float name="fov" value="40"/></sensor>
            <bsdf type="bumpmap">
                <texture name="map" type="checkerboard"/>
                <bsdf type="twosided" id="Floor"><bsdf type="diffuse"><rgb name="reflectance" value="0.1 0.2 0.3"/></bsdf></bsdf>
            </bsdf>
            <shape type="cube"><ref id="Floor"/></shape>
        </scene>"#;
        let scene = parse(xml, Path::new(".")).unwrap();
        let surface = &scene.shapes[0].surface;
        assert_eq!(
            surface.bsdf,
            Bsdf::Diffuse {
                reflectance: Texture::Rgb(Vec3::new(0.1, 0.2, 0.3))
            }
        );
        assert!(surface.two_sided);
        // The reference names the inner BSDF, so the wrapper's bump map does
        // not apply to the shape.
        assert!(surface.bump.is_none());
    }

    #[test]
    fn a_shape_that_refers_to_an_unknown_id_is_an_error() {
        let xml = r#"<scene version="3.0.0">
            <sensor type="perspective"><float name="fov" value="40"/></sensor>
            <shape type="cube" id="Box"><ref id="Missing"/></shape>
        </scene>"#;
        let error = parse(xml, Path::new(".")).unwrap_err().to_string();
        assert_eq!(error, r#"shape "Box" refers to the unknown id "Missing""#);
    }

    #[test]
    fn named_iors_and_beckmann_roughness_are_read_with_a_note() {
        let xml = r#"<scene version="3.0.0">
            <sensor type="perspective"><float name="fov" value="40"/></sensor>
            <shape type="cube"><bsdf type="roughdielectric"><string name="int_ior" value="water"/><float name="alpha" value="0.2"/></bsdf></shape>
            <shape type="cube"><bsdf type="plastic"><rgb name="diffuse_reflectance" value="0.1 0.2 0.3"/></bsdf></shape>
            <emitter type="constant"><rgb name="radiance" value="1"/></emitter>
        </scene>"#;
        let scene = parse(xml, Path::new(".")).unwrap();
        let Bsdf::Dielectric { ior, alpha } = scene.shapes[0].surface.bsdf else {
            panic!()
        };
        assert!((ior - 1.333 / 1.000277).abs() < 1e-6);
        assert_eq!(alpha, 0.2);
        assert_eq!(
            scene.shapes[1].surface.bsdf,
            Bsdf::Plastic {
                diffuse: Texture::Rgb(Vec3::new(0.1, 0.2, 0.3)),
                ior: 1.49 / 1.000277,
                alpha: 0.0
            }
        );
        assert_eq!(scene.environment, Some(Environment::Constant(Vec3::ONE)));
        assert_eq!(
            scene.notes,
            vec!["a Beckmann distribution is replaced by GGX with the same alpha".to_owned()]
        );
    }

    #[test]
    fn transforms_apply_in_order() {
        let xml = r#"<scene version="3.0.0"><sensor type="perspective"><float name="fov" value="40"/></sensor>
            <shape type="rectangle"><transform name="to_world">
                <scale value="2"/><rotate y="1" angle="90"/><translate x="1"/>
            </transform></shape></scene>"#;
        let scene = parse(xml, Path::new(".")).unwrap();
        // The point (1, 0, 0) is scaled to (2, 0, 0), turned to (0, 0, -2) and moved to (1, 0, -2).
        let p = scene.shapes[0].to_world.transform_point3(Vec3::X);
        assert!((p - Vec3::new(1.0, 0.0, -2.0)).length() < 1e-5, "{p}");
    }

    #[test]
    fn unknown_elements_are_listed() {
        let xml = r#"<scene version="3.0.0"><sensor type="perspective"><float name="fov" value="40"/></sensor>
            <shape type="ply"><string name="filename" value="a.ply"/></shape>
            <shape type="cube"><bsdf type="principled"/></shape>
            <emitter type="sunsky"/></scene>"#;
        let scene = parse(xml, Path::new(".")).unwrap();
        assert_eq!(scene.shapes.len(), 1);
        assert_eq!(
            scene.notes,
            vec![
                "shape type Some(\"ply\") is skipped".to_owned(),
                "BSDF type \"principled\" is replaced by a grey diffuse surface".to_owned(),
                "emitter type Some(\"sunsky\") is skipped".to_owned(),
            ]
        );
    }
}
