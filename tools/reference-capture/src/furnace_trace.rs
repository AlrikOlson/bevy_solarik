use super::*;
use crate::gpu_time::LightingGpuTimer;
use bevy_solarik::{SolarikLightingStageTrace as Stages, SolarikPassTimestamps};

pub(super) struct FrameTrace {
    surface: LightingGpuTimer,
    fog: LightingGpuTimer,
    intervals: Vec<(u32, u32)>,
    fog_pairs: u32,
}

impl FrameTrace {
    pub(super) fn attach(
        game: &mut Renderer,
        camera: Entity,
        scattering: FogScattering,
    ) -> Result<Self> {
        let timer = |pairs| {
            LightingGpuTimer::with_pairs(&game.device, &game.queue, pairs)
                .ok_or("GPU pass timestamps unavailable")
        };
        let surface = timer(Stages::QUERY_COUNT / 2)?;
        let fog = timer(3)?;
        let view = game
            .render_entity(camera)
            .ok_or("missing furnace render view")?;
        game.app
            .sub_app_mut(RenderApp)
            .world_mut()
            .entity_mut(view)
            .insert((
                SolarikPassTimestamps(surface.queries.clone()),
                Stages,
                FogPassTimestamps(fog.queries.clone()),
            ));
        let intervals = std::iter::once((0, 1))
            .chain(Stages::STAGES.map(|(_, indices)| indices))
            .collect();
        let fog_pairs = match scattering {
            FogScattering::Raymarched => 1,
            FogScattering::Single => 2,
            FogScattering::SecondOrder => 3,
        };
        Ok(Self {
            surface,
            fog,
            intervals,
            fog_pairs,
        })
    }

    pub(super) fn labels() -> Vec<&'static str> {
        std::iter::once("surface_total")
            .chain(Stages::STAGES.map(|(name, _)| name))
            .chain(["eye_march", "light_injection", "second_scattering"])
            .collect()
    }

    pub(super) fn read(&self, game: &Renderer, visible_fog: bool) -> Result<Vec<Option<f64>>> {
        let mut row = self
            .surface
            .intervals(&game.device, &game.queue, &self.intervals)?;
        if row.iter().any(Option::is_none) {
            return Err("missing realtime lighting stage timestamps".into());
        }
        if visible_fog {
            let fog = self
                .fog
                .durations(&game.device, &game.queue, self.fog_pairs)?;
            if fog.iter().any(Option::is_none) {
                return Err("missing active fog pass timestamps".into());
            }
            row.extend(fog);
        }
        row.resize(self.intervals.len() + 3, None);
        Ok(row)
    }
}
