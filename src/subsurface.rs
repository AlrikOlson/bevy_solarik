//! Light that enters a solid, scatters inside it and leaves it at another point.
//!
//! The base colour of the `StandardMaterial` is the multiple-scattering colour:
//! the fraction of each channel that a thick, flat piece of the material returns
//! under uniform light. The radius is the mean free path per channel, the mean
//! distance light travels inside the material between two interactions
//! (1/extinction). The same parameterization is used by `OpenPBR` 1.1 and by the
//! Blender Cycles "Random Walk" method, so their renders are direct references.
use bevy_app::{App, Plugin};
use bevy_asset::{Asset, AssetId, embedded_asset};
use bevy_ecs::resource::Resource;
use bevy_math::{Vec3, Vec4};
use bevy_pbr::{ExtendedMaterial, MaterialExtension, MaterialPlugin, StandardMaterial};
use bevy_platform::collections::HashMap;
use bevy_reflect::TypePath;
use bevy_render::{
    extract_resource::{ExtractResource, ExtractResourcePlugin},
    render_resource::AsBindGroup,
};
use bevy_shader::{ShaderRef, load_shader_library};

/// Smallest mean free path in metres. Shorter paths cost walk steps without a visible change.
pub const MIN_RADIUS: f32 = 1.0e-6;
/// Largest anisotropy magnitude. Cycles uses the same limit.
pub const MAX_ANISOTROPY: f32 = 0.99;

/// Scattering parameters of the medium inside a closed mesh.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SubsurfaceScattering {
    radius: Vec3,
    anisotropy: f32,
}

/// A subsurface parameter outside its physical range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InvalidSubsurface {
    /// Each radius must be finite and at least [`MIN_RADIUS`] metres.
    Radius,
    /// The anisotropy must be finite and within ±[`MAX_ANISOTROPY`].
    Anisotropy,
}
impl core::fmt::Display for InvalidSubsurface {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Radius => "each subsurface radius must be finite and at least 1 micrometre",
            Self::Anisotropy => "subsurface anisotropy must be finite and within -0.99..=0.99",
        })
    }
}
impl core::error::Error for InvalidSubsurface {}

impl SubsurfaceScattering {
    /// `radius`: mean free path per linear RGB channel in metres.
    /// `anisotropy`: Henyey–Greenstein g, the mean cosine of the scattering angle
    /// (0 scatters equally in all directions, positive values scatter forward).
    pub fn new(radius: Vec3, anisotropy: f32) -> Result<Self, InvalidSubsurface> {
        if !radius.is_finite() || radius.min_element() < MIN_RADIUS {
            return Err(InvalidSubsurface::Radius);
        }
        if !anisotropy.is_finite() || anisotropy.abs() > MAX_ANISOTROPY {
            return Err(InvalidSubsurface::Anisotropy);
        }
        Ok(Self { radius, anisotropy })
    }

    #[must_use]
    pub fn radius(&self) -> Vec3 {
        self.radius
    }

    #[must_use]
    pub fn anisotropy(&self) -> f32 {
        self.anisotropy
    }

    /// Extinction per metre for each channel, with the entry IOR in `w`.
    #[must_use]
    pub(crate) fn medium(&self, ior: f32) -> Vec4 {
        self.radius.recip().extend(ior)
    }
}

/// Single-scattering albedo (the probability that an interaction scatters
/// rather than absorbs) whose half-space multiple-scattering colour is
/// `colour`. The inverse of van de Hulst's relation from d'Eon, "A Hitchhiker's
/// Guide to Multiple Scattering", eq. 53.7, as used by `OpenPBR` 1.1 and Cycles.
/// Mirrored in `subsurface.wesl`.
#[must_use]
pub fn single_scattering_albedo(colour: f32, anisotropy: f32) -> f32 {
    let c = colour.clamp(0.0, 1.0);
    let s = 4.09712 + 4.20863 * c - (9.59217 + 41.6808 * c + 17.7126 * c * c).sqrt();
    let s2 = s * s;
    ((1.0 - s2) / (1.0 - anisotropy * s2)).clamp(0.0, 0.999_999)
}

/// Raster marker: the deferred G-buffer records that this surface's diffuse
/// light is carried beneath it. Forward rendering shades it as the base material.
#[derive(Asset, TypePath, AsBindGroup, Clone, Debug)]
pub struct SubsurfaceMarker {
    #[uniform(100)]
    pub enabled: Vec4,
}
impl Default for SubsurfaceMarker {
    fn default() -> Self {
        Self { enabled: Vec4::X }
    }
}
impl MaterialExtension for SubsurfaceMarker {
    fn fragment_shader() -> ShaderRef {
        "embedded://bevy_solarik/subsurface_material.wesl".into()
    }
    fn deferred_fragment_shader() -> ShaderRef {
        Self::fragment_shader()
    }
}
pub type SubsurfaceMaterial = ExtendedMaterial<StandardMaterial, SubsurfaceMarker>;

/// Ray parameters by base material. Owned by `MaterialRegistration`; change an
/// entry through `MaterialRegistration::set_subsurface`.
#[derive(Resource, Clone, Default, ExtractResource)]
#[extract_app(bevy_render::RenderApp)]
pub struct SubsurfaceRayMaterials(pub HashMap<AssetId<StandardMaterial>, SubsurfaceScattering>);

pub struct SubsurfacePlugin;
impl Plugin for SubsurfacePlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "subsurface_material.wesl");
        load_shader_library!(app, "subsurface_gbuffer.wesl");
        app.init_resource::<SubsurfaceRayMaterials>();
        app.add_plugins(ExtractResourcePlugin::<SubsurfaceRayMaterials>::default());
        app.add_plugins(MaterialPlugin::<SubsurfaceMaterial>::default());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// van de Hulst's forward relation: multiple-scattering colour of a
    /// half-space with an index-matched boundary.
    fn half_space_colour(albedo: f32, anisotropy: f32) -> f32 {
        let s = ((1.0 - albedo) / (1.0 - albedo * anisotropy)).sqrt();
        (1.0 - s) * (1.0 - 0.139 * s) / (1.0 + 1.17 * s)
    }

    #[test]
    fn albedo_reproduces_the_requested_colour_for_every_anisotropy() {
        for g in [-0.5, 0.0, 0.3, 0.8] {
            for step in 1..20 {
                let colour = step as f32 / 20.0;
                let albedo = single_scattering_albedo(colour, g);
                let error = (half_space_colour(albedo, g) - colour).abs();
                assert!(error < 2.0e-3, "colour {colour}, g {g}: error {error}");
            }
        }
    }

    #[test]
    fn albedo_spans_absorbing_to_lossless_and_rises_with_forward_scattering() {
        assert!(single_scattering_albedo(0.0, 0.0) < 1.0e-4);
        assert_eq!(single_scattering_albedo(1.0, 0.0), 0.999_999);
        assert_eq!(
            single_scattering_albedo(-1.0, 0.0),
            single_scattering_albedo(0.0, 0.0)
        );
        let mut previous = 0.0;
        for step in 1..=10 {
            let albedo = single_scattering_albedo(step as f32 / 10.0, 0.0);
            assert!(albedo > previous);
            previous = albedo;
        }
        assert!(single_scattering_albedo(0.5, 0.8) > single_scattering_albedo(0.5, 0.0));
    }

    #[test]
    fn parameters_outside_the_physical_range_are_rejected() {
        let ok = Vec3::new(1.3e-3, 0.95e-3, 0.67e-3);
        assert!(SubsurfaceScattering::new(ok, 0.0).is_ok());
        assert_eq!(
            SubsurfaceScattering::new(Vec3::new(1.0e-3, 0.0, 1.0e-3), 0.0),
            Err(InvalidSubsurface::Radius)
        );
        assert_eq!(
            SubsurfaceScattering::new(Vec3::splat(f32::INFINITY), 0.0),
            Err(InvalidSubsurface::Radius)
        );
        assert_eq!(
            SubsurfaceScattering::new(ok, 1.0),
            Err(InvalidSubsurface::Anisotropy)
        );
        assert_eq!(
            SubsurfaceScattering::new(ok, f32::NAN),
            Err(InvalidSubsurface::Anisotropy)
        );
    }

    #[test]
    fn medium_is_extinction_per_metre_with_the_entry_ior() {
        let scattering = SubsurfaceScattering::new(Vec3::new(0.002, 0.001, 0.0005), 0.2).unwrap();
        let medium = scattering.medium(1.4);
        let expected = Vec4::new(500.0, 1000.0, 2000.0, 1.4);
        assert!(
            ((medium - expected) / expected).abs().max_element() < 1.0e-6,
            "{medium}"
        );
    }
}
