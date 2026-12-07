//! View resources used by each phase of the lighting pass. Numbers match
//! `realtime_bindings.wesl`; binding 24 is the scene's sky table
//! (`scene/sky_table.wesl`). The scene group is shared.
#[cfg(test)]
#[path = "../../tests/support/lighting_binding_contract.rs"]
mod tests;

use bevy_render::{
    render_resource::{
        BindGroup, BindGroupEntry, BindGroupLayoutDescriptor, BindGroupLayoutEntry, PipelineCache,
    },
    renderer::RenderDevice,
};

pub(super) const PROPOSAL_BINDINGS: &[u32] = &[1, 24, 39];
pub(super) const DIRECT_BINDINGS: &[u32] =
    &[1, 2, 3, 4, 7, 8, 9, 10, 12, 13, 24, 25, 27, 37, 44, 48, 51];
pub(super) const INDIRECT_BINDINGS: &[u32] =
    &[2, 5, 6, 7, 8, 9, 10, 12, 13, 14, 24, 25, 27, 30, 37, 46, 51];
pub(super) const SPECULAR_BINDINGS: &[u32] = &[2, 7, 8, 12, 13, 14, 24, 25, 27, 30, 31, 37, 40, 51];
pub(super) const MIRROR_BINDINGS: &[u32] = &[7, 8, 12, 13, 14, 25, 32, 33, 34, 35];
pub(super) const CACHE_BINDINGS: &[u32] = &[2, 12, 14, 21, 23, 24, 44];
pub(super) const PRIMARY_BINDINGS: &[u32] = &[0, 2, 7, 8, 9, 10, 12, 13, 14, 24, 25, 30, 40, 47];
pub(super) const CAUSTIC_RECEIVER_BINDINGS: &[u32] = &[0, 7, 8, 12, 25, 40, 47];
pub(super) const SUBSURFACE_BINDINGS: &[u32] = &[0, 2, 7, 8, 9, 12, 13, 14, 24, 25, 41, 42, 43, 46];
pub(super) const DIRECT_LIGHT_BINDINGS: &[u32] = &[0, 7, 8, 9, 12, 13, 46, 48, 49, 50];
pub(super) const LIGHT_CHANGE_BINDINGS: &[u32] = &[9, 12, 13, 44, 45];
pub(super) const SHADING_MAP_BINDINGS: &[u32] = &[7, 8, 12, 25, 28, 31, 34, 36, 38];
pub(super) const SHADING_COPY_BINDINGS: &[u32] = &[10, 12, 27, 51];
/// `compose` in `compose.wesl`, the one base pass that writes the camera target
/// of opaque surfaces. Bindings 52 and 53 are the opaque denoiser's filtered
/// diffuse and specular light.
pub(super) const COMPOSE_BINDINGS: &[u32] = &[0, 7, 8, 12, 25, 27, 51, 52, 53];
pub(super) const VISIBILITY_BINDINGS: &[u32] = &[8, 12, 26, 29];

pub(super) fn pass_layout(
    label: &'static str,
    entries: &[BindGroupLayoutEntry],
    slots: &[u32],
) -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor {
        label: label.into(),
        entries: entries
            .iter()
            .filter(|e| slots.contains(&e.binding))
            .copied()
            .collect(),
    }
}

pub(super) fn pass_group<'a>(
    device: &RenderDevice,
    cache: &PipelineCache,
    layout: &BindGroupLayoutDescriptor,
    entries: impl IntoIterator<Item = &'a BindGroupEntry<'a>>,
) -> BindGroup {
    let selected: Vec<_> = entries
        .into_iter()
        .filter(|e| layout.entries.iter().any(|l| l.binding == e.binding))
        .cloned()
        .collect();
    device.create_bind_group(
        layout.label.as_ref(),
        &cache.get_bind_group_layout(layout),
        &selected,
    )
}
