/// Slots 0–1 time reference or opaque lighting. Optional slots 2–3 time the realtime primary compositor.
/// Insert on the render entity when the device supports pass-boundary timestamps.
#[derive(bevy_ecs::component::Component)]
pub struct SolarikPassTimestamps(pub wgpu::QuerySet);

impl SolarikPassTimestamps {
    pub(crate) fn writes(&self) -> wgpu::ComputePassTimestampWrites<'_> {
        self.interval((0, 1))
    }

    pub(crate) fn primary_writes(&self) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        (self.0.count() >= 4).then(|| self.interval((2, 3)))
    }

    pub(crate) fn interval(
        &self,
        (start, end): (u32, u32),
    ) -> wgpu::ComputePassTimestampWrites<'_> {
        wgpu::ComputePassTimestampWrites {
            query_set: &self.0,
            beginning_of_pass_write_index: Some(start),
            end_of_pass_write_index: Some(end),
        }
    }
}

/// Insert beside [`SolarikPassTimestamps`] on a render camera with at least
/// [`Self::QUERY_COUNT`] query slots. This splits opaque lighting at GPU pass
/// boundaries for profiling. Ordinary cameras keep their single compute pass.
#[derive(bevy_ecs::component::Component)]
pub struct SolarikLightingStageTrace;

impl SolarikLightingStageTrace {
    pub const QUERY_COUNT: u32 = 16;
    pub(crate) const EMITTERS: (&str, (u32, u32)) = ("emitter_tiles", (0, 4));
    pub(crate) const CACHE: (&str, (u32, u32)) = ("world_cache", (5, 6));
    pub(crate) const COVERAGE: (&str, (u32, u32)) = ("coverage", (7, 8));
    pub(crate) const DIRECT: (&str, (u32, u32)) = ("direct", (9, 10));
    pub(crate) const DIFFUSE: (&str, (u32, u32)) = ("diffuse_indirect", (11, 12));
    pub(crate) const SPECULAR: (&str, (u32, u32)) = ("specular", (13, 14));
    pub(crate) const RESOLVE: (&str, (u32, u32)) = ("reconstruction", (15, 1));

    /// Names and (begin, end) indices. Slots 0–1 still bracket the whole opaque pass.
    /// A new view skips the world-cache update and leaves its two query slots unwritten.
    pub const STAGES: [(&'static str, (u32, u32)); 7] = [
        Self::EMITTERS,
        Self::CACHE,
        Self::COVERAGE,
        Self::DIRECT,
        Self::DIFFUSE,
        Self::SPECULAR,
        Self::RESOLVE,
    ];
}
