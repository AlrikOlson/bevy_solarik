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

/// Bit one admits all closed media. The six upper mask bits select individual
/// bodies when every active body fits. Slot IDs fit exactly in f32 (24-bit TLAS).
pub(super) fn mask(slot: u32, material_mask: u8, indexed: &[MediumBounds]) -> u8 {
    if material_mask != 2 {
        return material_mask;
    }
    indexed
        .iter()
        .position(|body| body.lower.w == slot as f32)
        .map_or(material_mask, |i| material_mask | (4 << i))
}
