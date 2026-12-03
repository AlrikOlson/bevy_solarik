use crate::Result;
use bevy::{anti_alias::taa::TemporalAntiAliasing, prelude::*, render::camera::TemporalJitter};

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum Coverage {
    #[default]
    Fixed,
    Spatial,
    Grid,
    Taa,
}

impl Coverage {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "fixed" => Ok(Self::Fixed),
            "spatial" => Ok(Self::Spatial),
            "grid" => Ok(Self::Grid),
            "taa" => Ok(Self::Taa),
            _ => Err("unknown realtime coverage mode".into()),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Fixed => "fixed",
            Self::Spatial => "spatial",
            Self::Grid => "grid",
            Self::Taa => "taa",
        }
    }

    pub fn install(self, camera: &mut EntityWorldMut) {
        match self {
            Self::Fixed => {}
            Self::Spatial => {
                camera.insert(bevy_solarik::realtime::SolarikReflectionAntialiasing);
            }
            Self::Grid => {
                camera.insert(TemporalJitter::default());
            }
            Self::Taa => {
                camera.insert(TemporalAntiAliasing::default());
            }
        }
    }

    pub fn prepare_frame(self, camera: &mut EntityWorldMut, frame: u32) {
        if self == Self::Grid {
            // The four centres of a 2 × 2 spatial reference, in native pixel units.
            let phase = frame % 4;
            let offset = Vec2::new((phase % 2) as f32, (phase / 2) as f32) * 0.5 - 0.25;
            camera.insert(TemporalJitter { offset });
        }
    }
}
