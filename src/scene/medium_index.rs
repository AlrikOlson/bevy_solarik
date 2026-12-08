//! Per-instance bounds and hardware masks for small sets of closed dielectrics.
use bevy_math::{Vec3, Vec4};
use bevy_render::render_resource::ShaderType;

pub(super) const CAPACITY: usize = 6;

#[derive(ShaderType, Default, Clone, Copy)]
pub(super) struct MediumBounds {
    pub lower: Vec4,
    pub upper: Vec4,
}

#[derive(Default)]
pub(super) struct MediumIndex {
    pub bodies: [MediumBounds; CAPACITY],
    total: usize,
}

impl MediumIndex {
    pub fn add(&mut self, slot: u32, lower: Vec3, upper: Vec3) {
        if let Some(body) = self.bodies.get_mut(self.total) {
            let pad = lower.abs().max(upper.abs()).max(Vec3::ONE) * (4.0 * f32::EPSILON);
            *body = MediumBounds {
                lower: (lower - pad).extend(slot as f32),
                upper: (upper + pad).extend(0.0),
            };
        }
        self.total += 1;
    }

    pub fn indexed_count(&self) -> usize {
        if self.total <= CAPACITY {
            self.total
        } else {
            0
        }
    }
}

/// Bits 1–6 select closed bodies. Unindexed bodies share bit 1. Bit 0
/// selects ordinary geometry and bit 7 selects shadow-only geometry. A pane
/// or a surface with diffuse coverage arrives with bits 0 and 7 and keeps both.
pub(super) fn mask(
    slot: u32,
    shadow_only: bool,
    material_mask: u8,
    indexed: &[MediumBounds],
) -> u8 {
    if shadow_only {
        return 0x80;
    }
    if material_mask != 2 {
        return material_mask;
    }
    indexed
        .iter()
        .position(|body| body.lower.w == slot as f32)
        .map_or(material_mask, |i| 2 << i)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_shadow_and_six_body_masks_are_disjoint() {
        let mut index = MediumIndex::default();
        for slot in 7..13 {
            index.add(slot, Vec3::ZERO, Vec3::ONE);
        }
        let bodies = &index.bodies[..index.indexed_count()];
        for (i, slot) in (7..13).enumerate() {
            assert_eq!(mask(slot, false, 2, bodies), 2 << i);
            assert_eq!(mask(slot, true, 2, bodies), 0x80);
        }
        assert_eq!(mask(1, false, 1, bodies), 1);
        // A blended instance keeps the ordinary and the shadow-only bit.
        assert_eq!(mask(1, false, 0x81, bodies), 0x81);
        assert_eq!(mask(1, true, 0x81, bodies), 0x80);
        index.add(13, Vec3::ZERO, Vec3::ONE);
        assert_eq!(index.indexed_count(), 0);
        assert_eq!(mask(13, false, 2, &[]), 2);
    }
}
