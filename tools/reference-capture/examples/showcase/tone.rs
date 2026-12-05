//! Convert scene-linear frames into 8-bit display frames with a tone map of
//! Tungsten, the renderer of the benchmark scenes' published images.
//!
//! The Tungsten scene file of each benchmark scene names a tone map in
//! `camera.tonemap`. Applied to the scene's EXR image, the named tone map
//! reproduces the scene's published PNG image with a largest error of 0.0039,
//! the rounding to 8 bits, in all eight showcase scenes.

/// A tone map: the display value in 0..1 for a scene-linear value. The result
/// is already encoded for display, so no sRGB transfer function follows it.
pub type Curve = fn(f32) -> f32;

/// The tone map that Tungsten names `filmic`: the curve of Hejl and
/// Burgess-Dawson. Seven of the eight showcase scenes use it.
#[must_use]
pub fn filmic(value: f32) -> f32 {
    if value.is_nan() {
        return 0.0;
    }
    // The largest half-float value keeps the two products finite.
    let x = (value.min(half::f16::MAX.to_f32()) - 0.004).max(0.0);
    (x * (6.2 * x + 0.5)) / (x * (6.2 * x + 1.7) + 0.06)
}

/// The tone map that Tungsten names `gamma`: the value, limited to 0..1, to
/// the power 1/2.2. Every value above 1 becomes 1. The house scene uses it.
#[must_use]
pub fn gamma(value: f32) -> f32 {
    if value.is_nan() {
        return 0.0;
    }
    value.clamp(0.0, 1.0).powf(1.0 / 2.2)
}

/// Offset in 0..1 that is added to a display value before it is rounded down
/// to 8 bits, so that a smooth gradient does not form bands (interleaved
/// gradient noise, Jimenez 2014). It depends only on the pixel position.
fn dither(x: u32, y: u32) -> f32 {
    (52.982_918 * (0.067_110_56 * x as f32 + 0.005_837_15 * y as f32).fract()).fract()
}

/// Convert tightly packed RGBA half-float rows of `width` pixels that hold
/// scene-linear values into 8-bit RGBA display values through `curve`.
/// Alpha becomes 255.
#[must_use]
pub fn rgba8(curve: Curve, half_rows: &[u8], width: u32) -> Vec<u8> {
    half_rows
        .as_chunks::<8>()
        .0
        .iter()
        .zip(0_u32..)
        .flat_map(|(pixel, index)| {
            let offset = dither(index % width, index / width);
            let channel = |c: usize| {
                let linear = half::f16::from_le_bytes([pixel[2 * c], pixel[2 * c + 1]]).to_f32();
                (curve(linear) * 255.0 + offset).min(255.0) as u8
            };
            [channel(0), channel(1), channel(2), 255]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{filmic, gamma, rgba8};

    fn half_pixel(rgba: [f32; 4]) -> [u8; 8] {
        let mut bytes = [0; 8];
        for (channel, value) in rgba.into_iter().enumerate() {
            bytes[2 * channel..2 * channel + 2]
                .copy_from_slice(&half::f16::from_f32(value).to_le_bytes());
        }
        bytes
    }

    #[test]
    fn the_filmic_curve_matches_values_measured_in_tungstens_images() {
        // Median PNG value of the channel values whose EXR value is within 2%
        // of the linear value, in Tungsten's images of the seven showcase
        // scenes whose scene file names the `filmic` tone map.
        for (linear, display) in [
            (0.05, 0.235),
            (0.18, 0.506),
            (0.5, 0.729),
            (1.0, 0.839),
            (2.0, 0.910),
        ] {
            assert!(
                (filmic(linear) - display).abs() < 0.005,
                "{linear}: {} against {display}",
                filmic(linear)
            );
        }
    }

    #[test]
    fn the_filmic_curve_is_zero_at_black_rises_and_stays_below_one() {
        assert_eq!(filmic(0.0), 0.0);
        assert_eq!(filmic(-3.0), 0.0);
        assert_eq!(filmic(f32::NAN), 0.0);
        let mut previous = 0.0;
        for step in 1..=4000 {
            let value = filmic(step as f32 * 0.005);
            assert!(value >= previous && value < 1.0, "{step}: {value}");
            previous = value;
        }
        assert!(filmic(f32::INFINITY) < 1.0);
        assert!(filmic(f32::INFINITY) > 0.999);
    }

    #[test]
    fn the_gamma_curve_matches_values_measured_in_tungstens_house_image() {
        // Median PNG value of the channel values whose EXR value is within 2%
        // of the linear value, in Tungsten's image of the house, whose scene
        // file names the `gamma` tone map.
        for (linear, display) in [(0.05, 0.255), (0.18, 0.459), (0.5, 0.729), (1.0, 1.0)] {
            assert!(
                (gamma(linear) - display).abs() < 0.005,
                "{linear}: {} against {display}",
                gamma(linear)
            );
        }
    }

    #[test]
    fn the_gamma_curve_is_zero_at_black_rises_and_clips_at_one() {
        assert_eq!(gamma(0.0), 0.0);
        assert_eq!(gamma(-3.0), 0.0);
        assert_eq!(gamma(f32::NAN), 0.0);
        let mut previous = 0.0;
        for step in 1..=200 {
            let value = gamma(step as f32 * 0.005);
            assert!(value > previous && value <= 1.0, "{step}: {value}");
            previous = value;
        }
        assert_eq!(gamma(1.0), 1.0);
        assert_eq!(gamma(7.5), 1.0);
        assert_eq!(gamma(f32::INFINITY), 1.0);
    }

    #[test]
    fn the_conversion_applies_the_curve_it_is_given() {
        let rows = half_pixel([0.5, 2.0, 0.0, 1.0]);
        let bytes = rgba8(gamma, &rows, 1);
        let exact = 0.5_f32.powf(1.0 / 2.2) * 255.0;
        assert!(
            (f32::from(bytes[0]) - exact).abs() < 1.0,
            "{} against {exact}",
            bytes[0]
        );
        assert_eq!(bytes[1..4], [255, 0, 255]);
    }

    #[test]
    fn half_float_rows_become_display_bytes() {
        let rows = [
            half_pixel([0.18, 1.0, 0.0, 1.0]),
            half_pixel([f32::INFINITY, -1.0, f32::NAN, 0.0]),
        ]
        .concat();
        let bytes = rgba8(filmic, &rows, 2);
        assert_eq!(bytes.len(), 8);
        // Rounding is dithered, so a byte is the display value rounded down or up.
        for (byte, linear) in [(bytes[0], 0.18), (bytes[1], 1.0)] {
            let exact = filmic(linear) * 255.0;
            assert!(
                (f32::from(byte) - exact).abs() < 1.0,
                "{byte} against {exact}"
            );
        }
        assert_eq!(bytes[2..4], [0, 255]);
        // Infinity maps to the top of the curve, 254.999 of 255.
        assert!(bytes[4] >= 254, "{}", bytes[4]);
        assert_eq!(bytes[5..8], [0, 0, 255]);
    }

    #[test]
    fn dithered_rounding_keeps_the_mean_of_a_flat_area() {
        // Find the linear value whose display value lies halfway between two bytes.
        let target = 100.5 / 255.0;
        let (mut low, mut high) = (0.0_f32, 1.0_f32);
        for _ in 0..40 {
            let middle = 0.5 * (low + high);
            if filmic(middle) < target {
                low = middle;
            } else {
                high = middle;
            }
        }
        let width = 64;
        let rows = half_pixel([low, low, low, 1.0]).repeat((width * width) as usize);
        let bytes = rgba8(filmic, &rows, width);
        let exact = filmic(half::f16::from_f32(low).to_f32()) * 255.0;
        let mean = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| f32::from(pixel[0]))
            .sum::<f32>()
            / (width * width) as f32;
        assert!((mean - exact).abs() < 0.05, "{mean} against {exact}");
        let (least, most) = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .fold((255, 0), |(least, most), pixel| {
                (least.min(pixel[0]), most.max(pixel[0]))
            });
        assert_eq!((least, most), (100, 101));
    }
}
