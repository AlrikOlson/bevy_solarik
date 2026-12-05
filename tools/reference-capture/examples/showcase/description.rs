//! The JSON scene description of one showcase video: openly licensed glTF assets,
//! material changes by glTF material name, simple props, lights, fog and a camera,
//! each with keyframed motion.
use serde::Deserialize;
use std::collections::BTreeMap;

/// One showcase video.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Description {
    /// Shown in the caption.
    pub title: String,
    /// The renderer features the video shows, shown in the caption.
    pub features: Vec<String>,
    /// Video length in seconds.
    pub seconds: f32,
    #[serde(default = "default_fps")]
    pub fps: u32,
    /// Frames rendered at the first pose before recording starts, so that
    /// lighting histories are filled when the video begins.
    #[serde(default = "default_warmup")]
    pub warmup_frames: u32,
    /// Time in seconds of the still image used in the guide.
    pub still_seconds: f32,
    pub assets: Vec<Asset>,
    #[serde(default)]
    pub instances: Vec<Instance>,
    /// Changes to imported materials, keyed by glTF material name.
    #[serde(default)]
    pub materials: BTreeMap<String, MaterialSpec>,
    #[serde(default)]
    pub props: Vec<Prop>,
    pub lights: Vec<Light>,
    pub camera: Camera,
    #[serde(default)]
    pub sky: Option<Sky>,
    #[serde(default)]
    pub fog: Option<Fog>,
}

fn default_fps() -> u32 {
    60
}
fn default_warmup() -> u32 {
    90
}

/// A downloadable asset with its licence.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Asset {
    /// Directory name below the asset root.
    pub id: String,
    pub name: String,
    pub author: String,
    /// SPDX licence identifier, for example `CC0-1.0` or `CC-BY-4.0`.
    pub licence: String,
    /// Web page of the asset.
    pub source: String,
    /// The glTF or GLB file to load, relative to the asset's directory.
    pub entry: String,
    pub files: Vec<AssetFile>,
}

/// One file of an asset, pinned by its SHA-256 checksum.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssetFile {
    pub path: String,
    pub url: String,
    pub sha256: String,
}

/// One placement of an asset's first glTF scene.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Instance {
    pub asset: String,
    pub placement: Placement,
}

/// Position, rotation and uniform scale, each optionally keyframed.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Placement {
    /// Metres.
    pub position: Track<3>,
    /// Rotation in degrees about Y, then X, then Z.
    #[serde(default = "zero_rotation")]
    pub rotation_deg: Track<3>,
    #[serde(default = "unit_scale")]
    pub scale: f32,
}

fn zero_rotation() -> Track<3> {
    Track::constant([0.0; 3])
}
fn unit_scale() -> f32 {
    1.0
}

/// Material values. Unset fields keep the imported value.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaterialSpec {
    /// Linear RGB.
    pub base_color: Option<[f32; 3]>,
    pub roughness: Option<f32>,
    pub metallic: Option<f32>,
    /// Linear RGB luminance in candela per square metre.
    pub emissive: Option<[f32; 3]>,
    /// Make the material a closed transparent solid (glass, water, wine) that
    /// refracts and focuses light.
    pub dielectric: Option<Dielectric>,
    /// Scatter light under the surface of a closed mesh (marble, wax, skin).
    pub subsurface: Option<Subsurface>,
    /// Hide every mesh that uses this material.
    #[serde(default)]
    pub hidden: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Dielectric {
    /// Index of refraction.
    pub ior: f32,
    /// Linear RGB fraction of light left after `attenuation_distance_m` inside the solid.
    #[serde(default = "white")]
    pub attenuation_color: [f32; 3],
    #[serde(default = "far")]
    pub attenuation_distance_m: f32,
}

fn white() -> [f32; 3] {
    [1.0; 3]
}
fn far() -> f32 {
    f32::INFINITY
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Subsurface {
    /// Mean free path per linear RGB channel, in millimetres.
    pub mean_free_path_mm: [f32; 3],
    /// Henyey–Greenstein mean cosine of the scattering angle.
    #[serde(default)]
    pub anisotropy: f32,
}

/// A generated shape, such as a floor, wall or table top.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Prop {
    pub name: String,
    /// Index of an instance that this prop moves with; its placement is then
    /// relative to that instance.
    #[serde(default)]
    pub parent: Option<usize>,
    pub shape: Shape,
    pub material: MaterialSpec,
    pub placement: Placement,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
pub enum Shape {
    /// A box with these edge lengths in metres.
    Cuboid { size: [f32; 3] },
    /// A sphere with this radius in metres.
    Sphere { radius: f32 },
    /// A vertical cylinder with this radius and height in metres.
    Cylinder { radius: f32, height: f32 },
    /// An ellipsoid with these semi-axes along X, Y and Z in metres.
    Ellipsoid { radii: [f32; 3] },
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Light {
    pub kind: LightKind,
    /// Linear RGB.
    #[serde(default = "white")]
    pub color: [f32; 3],
    /// Lux for the sun, lumens for point and spot lights.
    pub intensity: Track<1>,
    /// Scatter this light in the fog volume.
    #[serde(default)]
    pub volumetric: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
pub enum LightKind {
    /// A directional light with a visible disk.
    Sun {
        /// Elevation above the horizon and azimuth from +Z towards +X, in degrees.
        elevation_azimuth_deg: Track<2>,
        /// Angular diameter of the disk in radians.
        angular_size: f32,
    },
    /// A sphere light.
    Point { position: Track<3>, radius_m: f32 },
    /// A sphere light limited to a cone.
    Spot {
        position: Track<3>,
        target: Track<3>,
        radius_m: f32,
        /// Full cone angle in degrees.
        cone_deg: f32,
    },
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Camera {
    pub eye: Track<3>,
    pub target: Track<3>,
    pub fov_deg: f32,
    pub exposure_ev100: f32,
    #[serde(default)]
    pub lens: Option<Lens>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Lens {
    pub f_number: f32,
    /// The point kept in focus, in metres.
    pub focus: Track<3>,
    #[serde(default = "default_blur")]
    pub max_blur_pixels: f32,
    #[serde(default = "default_bloom")]
    pub bloom_fraction: f32,
}

fn default_blur() -> f32 {
    24.0
}
fn default_bloom() -> f32 {
    0.02
}

/// A sky cubemap that blends from `ground` below the horizon to `horizon`
/// and `zenith` above it. Linear RGB radiance.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sky {
    pub zenith: [f32; 3],
    pub horizon: [f32; 3],
    pub ground: [f32; 3],
    #[serde(default = "unit_scale")]
    pub intensity: f32,
}

/// A box of smoke with a generated density texture.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fog {
    pub placement: Placement,
    /// Edge lengths in metres.
    pub size: [f32; 3],
    pub density: Track<1>,
    pub absorption: f32,
    pub scattering: f32,
    #[serde(default)]
    pub asymmetry: f32,
    /// Texture coordinate offset per second; the texture repeats.
    #[serde(default)]
    pub drift_per_second: [f32; 3],
    /// Light the smoke with two scattering events instead of one.
    #[serde(default)]
    pub second_order: bool,
}

/// A value keyframed in seconds. Between keys the value follows a cubic
/// Hermite curve whose tangents come from the neighbouring keys
/// (Catmull–Rom), with zero tangent at the first and last key, so motion
/// starts and ends at rest. Before the first key and after the last the value
/// holds.
#[derive(Debug, Clone, Deserialize)]
#[serde(from = "TrackInput<N>")]
pub struct Track<const N: usize> {
    keys: Vec<(f32, [f32; N])>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum TrackInput<const N: usize> {
    Constant(#[serde(with = "serde_arrays")] [f32; N]),
    Keys(Vec<Key<N>>),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Key<const N: usize> {
    t: f32,
    #[serde(with = "serde_arrays")]
    v: [f32; N],
}

impl<const N: usize> From<TrackInput<N>> for Track<N> {
    fn from(input: TrackInput<N>) -> Self {
        match input {
            TrackInput::Constant(v) => Self::constant(v),
            TrackInput::Keys(keys) => Self {
                keys: keys.into_iter().map(|k| (k.t, k.v)).collect(),
            },
        }
    }
}

mod serde_arrays {
    use serde::{Deserialize, Deserializer, de::Error};

    pub fn deserialize<'de, D: Deserializer<'de>, const N: usize>(
        deserializer: D,
    ) -> Result<[f32; N], D::Error> {
        let values = Vec::<f32>::deserialize(deserializer)?;
        let count = values.len();
        values
            .try_into()
            .map_err(|_| D::Error::custom(format!("expected {N} numbers, found {count}")))
    }
}

impl<const N: usize> Track<N> {
    #[must_use]
    pub fn constant(value: [f32; N]) -> Self {
        Self {
            keys: vec![(0.0, value)],
        }
    }

    /// Check that the track has keys, finite values and strictly increasing times.
    pub fn validate(&self, what: &str) -> Result<(), String> {
        if self.keys.is_empty() {
            return Err(format!("{what} has no keys"));
        }
        if self
            .keys
            .iter()
            .any(|(t, v)| !t.is_finite() || v.iter().any(|x| !x.is_finite()))
        {
            return Err(format!("{what} has a value that is not a finite number"));
        }
        if self.keys.windows(2).any(|pair| pair[1].0 <= pair[0].0) {
            return Err(format!("{what} key times must increase"));
        }
        Ok(())
    }

    #[must_use]
    pub fn sample(&self, t: f32) -> [f32; N] {
        let keys = &self.keys;
        let last = keys.len() - 1;
        if t <= keys[0].0 {
            return keys[0].1;
        }
        if t >= keys[last].0 {
            return keys[last].1;
        }
        let i = keys.partition_point(|(time, _)| *time <= t) - 1;
        let (t0, p0) = keys[i];
        let (t1, p1) = keys[i + 1];
        let span = t1 - t0;
        let tangent = |k: usize| -> [f32; N] {
            if k == 0 || k == last {
                return [0.0; N];
            }
            let (ta, a) = keys[k - 1];
            let (tb, b) = keys[k + 1];
            std::array::from_fn(|c| (b[c] - a[c]) / (tb - ta))
        };
        let (m0, m1) = (tangent(i), tangent(i + 1));
        let s = (t - t0) / span;
        let (s2, s3) = (s * s, s * s * s);
        let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
        let h10 = s3 - 2.0 * s2 + s;
        let h01 = -2.0 * s3 + 3.0 * s2;
        let h11 = s3 - s2;
        std::array::from_fn(|c| h00 * p0[c] + h10 * span * m0[c] + h01 * p1[c] + h11 * span * m1[c])
    }
}

impl Description {
    pub fn parse(json: &str) -> Result<Self, String> {
        let description: Self = serde_json::from_str(json).map_err(|e| e.to_string())?;
        description.validate()?;
        Ok(description)
    }

    #[must_use]
    pub fn frames(&self) -> u32 {
        (self.seconds * self.fps as f32).round() as u32
    }

    fn validate(&self) -> Result<(), String> {
        if !(self.seconds > 0.0 && self.seconds <= 60.0) || !(1..=240).contains(&self.fps) {
            return Err("seconds must be in 0..=60 and fps in 1..=240".into());
        }
        if !(0.0..=self.seconds).contains(&self.still_seconds) {
            return Err("still_seconds must lie inside the video".into());
        }
        for instance in &self.instances {
            if !self.assets.iter().any(|a| a.id == instance.asset) {
                return Err(format!("instance names unknown asset {}", instance.asset));
            }
            validate_placement(&instance.placement, &instance.asset)?;
        }
        for asset in &self.assets {
            let ok = asset
                .files
                .iter()
                .all(|f| f.sha256.len() == 64 && f.sha256.bytes().all(|b| b.is_ascii_hexdigit()));
            if !ok || !asset.files.iter().any(|f| f.path == asset.entry) {
                return Err(format!(
                    "asset {} needs a 64-digit SHA-256 per file and its entry file in the list",
                    asset.id
                ));
            }
        }
        for prop in &self.props {
            validate_placement(&prop.placement, &prop.name)?;
            if prop.parent.is_some_and(|i| i >= self.instances.len()) {
                return Err(format!(
                    "{} names a parent instance that does not exist",
                    prop.name
                ));
            }
        }
        for (index, light) in self.lights.iter().enumerate() {
            let what = format!("light {index}");
            light.intensity.validate(&what)?;
            match &light.kind {
                LightKind::Sun {
                    elevation_azimuth_deg,
                    ..
                } => elevation_azimuth_deg.validate(&what)?,
                LightKind::Point { position, .. } => position.validate(&what)?,
                LightKind::Spot {
                    position, target, ..
                } => {
                    position.validate(&what)?;
                    target.validate(&what)?;
                }
            }
        }
        self.camera.eye.validate("camera eye")?;
        self.camera.target.validate("camera target")?;
        if let Some(lens) = &self.camera.lens {
            lens.focus.validate("lens focus")?;
        }
        if let Some(fog) = &self.fog {
            fog.density.validate("fog density")?;
            validate_placement(&fog.placement, "fog")?;
        }
        Ok(())
    }
}

fn validate_placement(placement: &Placement, what: &str) -> Result<(), String> {
    placement.position.validate(&format!("{what} position"))?;
    placement
        .rotation_deg
        .validate(&format!("{what} rotation"))?;
    if !(placement.scale.is_finite() && placement.scale > 0.0) {
        return Err(format!("{what} scale must be positive"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn track(keys: &[(f32, f32)]) -> Track<1> {
        Track {
            keys: keys.iter().map(|&(t, v)| (t, [v])).collect(),
        }
    }

    #[test]
    fn a_track_passes_through_its_keys_and_holds_outside_them() {
        let path = track(&[(0.0, 0.0), (1.0, 2.0), (3.0, 2.0), (4.0, 6.0)]);
        for (t, v) in [
            (-1.0, 0.0),
            (0.0, 0.0),
            (1.0, 2.0),
            (3.0, 2.0),
            (4.0, 6.0),
            (9.0, 6.0),
        ] {
            assert!((path.sample(t)[0] - v).abs() < 1e-6, "value at {t}");
        }
    }

    #[test]
    fn motion_starts_and_ends_at_rest_and_is_continuous() {
        let path = track(&[(0.0, 0.0), (1.0, 1.0), (2.0, 4.0)]);
        let slope = |t: f32| (path.sample(t + 1e-3)[0] - path.sample(t - 1e-3)[0]) / 2e-3;
        assert!(slope(1e-3).abs() < 0.02, "rest at the first key");
        assert!(slope(2.0 - 1e-3).abs() < 0.02, "rest at the last key");
        // At an interior key the tangent is (4 - 0) / (2 - 0) on both sides.
        assert!((slope(1.0) - 2.0).abs() < 0.01);
        let mut previous = path.sample(0.0)[0];
        for step in 1..=200 {
            let value = path.sample(step as f32 / 100.0)[0];
            assert!((value - previous).abs() < 0.1, "no jump at {step}");
            previous = value;
        }
    }

    #[test]
    fn invalid_tracks_are_rejected() {
        assert!(track(&[]).validate("t").is_err());
        assert!(track(&[(1.0, 0.0), (1.0, 1.0)]).validate("t").is_err());
        assert!(track(&[(0.0, f32::NAN)]).validate("t").is_err());
        assert!(track(&[(0.0, 0.0), (0.5, 1.0)]).validate("t").is_ok());
    }

    const MINIMAL: &str = r#"{
        "title": "Test", "features": ["subsurface scattering"], "seconds": 2,
        "still_seconds": 1,
        "assets": [{"id": "bust", "name": "Bust", "author": "A", "licence": "CC0-1.0",
            "source": "https://example.org", "entry": "bust.gltf",
            "files": [{"path": "bust.gltf", "url": "https://example.org/bust.gltf",
                       "sha256": "0000000000000000000000000000000000000000000000000000000000000000"}]}],
        "instances": [{"asset": "bust", "placement": {"position": [0, 0, 0]}}],
        "materials": {"marble": {"subsurface": {"mean_free_path_mm": [8, 5, 3]}}},
        "lights": [{"kind": {"point": {"position": [{"t": 0, "v": [1, 2, 3]}, {"t": 2, "v": [-1, 2, 3]}], "radius_m": 0.05}},
                    "intensity": [800]}],
        "camera": {"eye": [0, 1, 2], "target": [0, 0.5, 0], "fov_deg": 30, "exposure_ev100": 0}
    }"#;

    #[test]
    fn a_description_parses_with_defaults() {
        let d = Description::parse(MINIMAL).expect("valid description");
        assert_eq!((d.fps, d.frames(), d.warmup_frames), (60, 120, 90));
        assert_eq!(d.instances[0].placement.scale, 1.0);
        assert_eq!(d.instances[0].placement.rotation_deg.sample(1.0), [0.0; 3]);
        let LightKind::Point { position, .. } = &d.lights[0].kind else {
            panic!("point light");
        };
        assert_eq!(position.sample(1.0), [0.0, 2.0, 3.0]);
        assert_eq!(
            d.materials["marble"]
                .subsurface
                .as_ref()
                .map(|s| s.anisotropy),
            Some(0.0)
        );
    }

    #[test]
    fn descriptions_with_errors_are_rejected() {
        let unknown_asset = MINIMAL.replace(r#""asset": "bust""#, r#""asset": "statue""#);
        assert!(
            Description::parse(&unknown_asset)
                .unwrap_err()
                .contains("statue")
        );
        let short_hash = MINIMAL.replace(&"0".repeat(64), "abc");
        assert!(
            Description::parse(&short_hash)
                .unwrap_err()
                .contains("SHA-256")
        );
        let unknown_field = MINIMAL.replace(r#""fov_deg""#, r#""fov""#);
        assert!(Description::parse(&unknown_field).is_err());
        let late_still = MINIMAL.replace(r#""still_seconds": 1"#, r#""still_seconds": 5"#);
        assert!(Description::parse(&late_still).is_err());
    }
}
