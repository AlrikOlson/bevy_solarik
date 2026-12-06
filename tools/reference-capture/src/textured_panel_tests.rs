//! The opaque denoiser lowers the frame-to-frame change of lighting by
//! averaging a pixel with nearby pixels and with the previous frames. It
//! averages the light without the surface's base colour, so the light on a
//! surface with a base colour texture must be averaged over the same pixels as
//! the light on a surface of one colour.
//!
//! This test renders a square with a base colour texture next to a square with
//! the mean colour of that texture, both under the same light. It measures two
//! quantities at every pixel of a square over 60 consecutive frames: the
//! luminance of the camera image, and the luminance of the denoiser's filtered
//! diffuse light, which excludes the base colour. The noise of a quantity is
//! the standard deviation of its 60 values divided by their mean, averaged
//! over the pixels of the square.
//!
//! Four cases are measured: a still camera, the sub-pixel camera offsets of
//! temporal antialiasing, lighting rays traced in one pixel of each 2 x 2
//! pixel cell, and a perceptual roughness of 0.12.
//!
//! - In every case the noise of the filtered diffuse light on the textured
//!   square is at most 1.15 times that on the plain square.
//! - In the three cases without camera offsets the same limit holds for the
//!   camera image. With camera offsets the base colour texture is sampled at
//!   a different position in every frame, so the image of the textured square
//!   changes from frame to frame under constant light; that case is judged on
//!   the filtered diffuse light alone.
//! - In the 2 x 2 case the textured square shares lighting cells: at most 1.5
//!   blocks of traced pixels per lit tile.
//! - At roughness 0.12 the diffuse light is filtered: its noise on the plain
//!   square is at most 0.01 and the noise of the plain square's image is at
//!   most 0.02. The specular light of a lobe this narrow is not filtered and
//!   causes most of the image noise.
//!
//! Image noise measured before the denoiser filtered lighting without the
//! surface colour (textured, plain): still camera 0.0664, 0.0026; temporal
//! antialiasing 0.0083, 0.0013; 2 x 2 cells 0.0808, 0.0030 with 2.0 blocks of
//! traced pixels per lit tile; roughness 0.12: 0.0927, 0.0902. Measured after
//! (image textured, image plain; filtered diffuse light textured, plain):
//! still camera 0.0027, 0.0026; 0.0027, 0.0026. Temporal antialiasing 0.0040,
//! 0.0012; 0.0027, 0.0025. 2 x 2 cells 0.0031, 0.0030; 0.0024, 0.0023 with 1.0
//! block per lit tile. Roughness 0.12: 0.0131, 0.0123; 0.0029, 0.0029.
use super::kitchen_sun::luminance;
use super::*;
use bevy_solarik::realtime::graphics_debug::{denoised_diffuse, last_shading_dispatch};
use std::ops::Range;

const SIZE: UVec2 = UVec2::new(640, 360);
/// Frames rendered between the renderer's ready report and the measurement.
const SETTLE: usize = 40;
/// Consecutive frames measured.
const FRAMES: usize = 60;
/// Width in pixels of the border of a square that the measurement leaves out.
const BORDER: f32 = 6.0;

/// Sum, sum of squares and number of the luminance values measured at each
/// pixel.
struct Series {
    sum: Vec<f64>,
    squares: Vec<f64>,
    count: Vec<u32>,
}

impl Series {
    fn new() -> Self {
        let pixels = (SIZE.x * SIZE.y) as usize;
        Self {
            sum: vec![0.0; pixels],
            squares: vec![0.0; pixels],
            count: vec![0; pixels],
        }
    }

    fn add(&mut self, pixel: usize, value: f64) {
        self.sum[pixel] += value;
        self.squares[pixel] += value * value;
        self.count[pixel] += 1;
    }

    /// Mean of all values measured in the square centred at `x` metres.
    fn mean(&self, case: &scene::PanelPairCase, x: f32) -> f64 {
        let (columns, rows) = interior(case, x);
        let (mut sum, mut count) = (0.0, 0u64);
        for row in rows {
            for column in columns.clone() {
                let i = row * SIZE.x as usize + column;
                sum += self.sum[i];
                count += u64::from(self.count[i]);
            }
        }
        sum / count as f64
    }

    /// Mean, over the pixels of the square centred at `x` metres that hold 15
    /// or more values, of the standard deviation of the values divided by
    /// their mean. At least half of the square's pixels must hold 15 values.
    fn noise(&self, case: &scene::PanelPairCase, x: f32) -> Result<f64> {
        let (columns, rows) = interior(case, x);
        let mut total = 0.0;
        let mut measured = 0;
        for row in rows.clone() {
            for column in columns.clone() {
                let i = row * SIZE.x as usize + column;
                if self.count[i] < 15 {
                    continue;
                }
                let mean = self.sum[i] / f64::from(self.count[i]);
                if mean <= 0.0 {
                    return Err(format!("pixel ({column}, {row}) of a square is unlit").into());
                }
                let variance = (self.squares[i] / f64::from(self.count[i]) - mean * mean).max(0.0);
                total += variance.sqrt() / mean;
                measured += 1;
            }
        }
        if 2 * measured < rows.len() * columns.len() {
            return Err(format!(
                "{measured} of {} pixels of a square hold 15 values",
                rows.len() * columns.len()
            )
            .into());
        }
        Ok(total / measured as f64)
    }
}

struct Noise {
    /// Noise of the camera image of the textured and of the plain square.
    textured: f64,
    plain: f64,
    /// Noise of the denoiser's filtered diffuse light on the two squares. This
    /// light excludes the base colour.
    diffuse_textured: f64,
    diffuse_plain: f64,
    /// Mean image luminance of the textured square divided by that of the
    /// plain square. The plain square has the mean colour of the texture, so
    /// both squares reflect the same amount of light.
    brightness_ratio: f64,
    /// Number of 8 x 8 pixel blocks of pixels that traced lighting rays in the
    /// last frame, divided by the number of 16 x 16 pixel tiles that hold a
    /// lit pixel. It is 1 when every tile traces 64 of its 256 pixels and 4
    /// when every pixel traces. It is absent when the lighting cell is one
    /// pixel wide, because the renderer then keeps no list of traced pixels.
    blocks_per_lit_tile: Option<f64>,
}

/// Image columns and rows of the square centred at `x` metres, without its border.
fn interior(case: &scene::PanelPairCase, x: f32) -> (Range<usize>, Range<usize>) {
    let pixels_per_metre = 0.5 * SIZE.y as f32
        / (scene::PANEL_PAIR_CAMERA_DISTANCE * (0.5 * case.fov_degrees.to_radians()).tan());
    let half = 0.5 * pixels_per_metre - BORDER;
    let centre = 0.5 * SIZE.as_vec2() + Vec2::new(x * pixels_per_metre, 0.0);
    let span = |centre: f32| (centre - half).ceil() as usize..(centre + half).floor() as usize;
    (span(centre.x), span(centre.y))
}

fn noise(game: &mut Renderer, index: usize, coverage: Coverage) -> Result<Noise> {
    let case = &scene::PANEL_PAIR_CASES[index];
    let run = game.start(
        Subject::PanelPair(index),
        Mode::Realtime,
        SIZE,
        17,
        coverage,
    )?;
    for _ in 0..SETTLE {
        game.frame()?;
    }
    let width = SIZE.x as usize;
    let view = game.render_entity(run.camera).ok_or("missing camera")?;
    let mut image = Series::new();
    let mut diffuse = Series::new();
    for _ in 0..FRAMES {
        game.frame()?;
        let count = game.sample_count(&run).ok_or("camera not ready")?;
        for (i, pixel) in game.linear_frame(&run, count)?.iter().enumerate() {
            image.add(i, luminance(pixel));
        }
        let filtered = denoised_diffuse(game.app.sub_app(RenderApp).world(), view)
            .ok_or("missing denoised diffuse light")?;
        let texels = read_texture(&game.device, &game.queue, filtered.texture())?;
        for (i, texel) in texels.iter().enumerate() {
            // An alpha of -1 names the pixel whose filtered light this pixel
            // shows; red and green hold the offset to it.
            let source = if texel[3] < 0.0 {
                (i as i64 + texel[0] as i64 + texel[1] as i64 * width as i64) as usize
            } else {
                i
            };
            // An alpha of 0 marks a pixel that filtered no diffuse light in
            // this frame: it copied the lighting rays of another pixel.
            if texels[source][3] >= 1.0 {
                diffuse.add(i, luminance(&texels[source]));
            }
        }
    }
    let textured = image.noise(case, -scene::PANEL_PAIR_OFFSET)?;
    let plain = image.noise(case, scene::PANEL_PAIR_OFFSET)?;
    let diffuse_textured = diffuse.noise(case, -scene::PANEL_PAIR_OFFSET)?;
    let diffuse_plain = diffuse.noise(case, scene::PANEL_PAIR_OFFSET)?;

    let dispatch = last_shading_dispatch(game.app.sub_app(RenderApp).world(), view).cloned();
    let blocks = match dispatch {
        Some(buffer) => Some(u32::from_le_bytes(
            game.buffer_bytes(&buffer, 12, 4)?
                .try_into()
                .map_err(|_| "short lighting dispatch buffer")?,
        )),
        None => None,
    };
    let lit_tiles = (0..SIZE.y.div_ceil(16) as usize)
        .flat_map(|tile_y| (0..SIZE.x.div_ceil(16) as usize).map(move |tile_x| (tile_x, tile_y)))
        .filter(|&(tile_x, tile_y)| {
            (16 * tile_y..(16 * tile_y + 16).min(SIZE.y as usize)).any(|row| {
                (16 * tile_x..(16 * tile_x + 16).min(width))
                    .any(|column| image.sum[row * width + column] > 0.0)
            })
        })
        .count();
    game.finish(run)?;
    Ok(Noise {
        textured,
        plain,
        diffuse_textured,
        diffuse_plain,
        brightness_ratio: image.mean(case, -scene::PANEL_PAIR_OFFSET)
            / image.mean(case, scene::PANEL_PAIR_OFFSET),
        blocks_per_lit_tile: blocks.map(|blocks| f64::from(blocks) / lit_tiles as f64),
    })
}

#[test]
#[ignore = "renders on an offscreen GPU"]
fn a_textured_surface_is_denoised_as_well_as_a_plain_one() -> Result<()> {
    let mut game = Renderer::new(&[Mode::Realtime])?;
    let mut failures = Vec::new();
    for (label, index, coverage) in [
        ("still camera", 0, Coverage::Fixed),
        ("temporal antialiasing", 0, Coverage::Taa),
        ("2 x 2 lighting cells", 1, Coverage::Fixed),
        ("roughness 0.12", 2, Coverage::Fixed),
    ] {
        let still = coverage == Coverage::Fixed;
        let measured = noise(&mut game, index, coverage)?;
        let ratio = measured.textured / measured.plain;
        let diffuse_ratio = measured.diffuse_textured / measured.diffuse_plain;
        eprintln!(
            "{label}: image textured {:.4}, plain {:.4}, ratio {ratio:.2}; filtered diffuse light textured {:.4}, plain {:.4}, ratio {diffuse_ratio:.2}; mean luminance textured / plain {:.4}; blocks per lit tile {:?}",
            measured.textured,
            measured.plain,
            measured.diffuse_textured,
            measured.diffuse_plain,
            measured.brightness_ratio,
            measured.blocks_per_lit_tile
        );
        if (measured.brightness_ratio - 1.0).abs() > 0.02 {
            failures.push(format!(
                "{label}: the mean luminance of the textured square is {:.4} of the plain square's",
                measured.brightness_ratio
            ));
        }
        if still && ratio > 1.15 {
            failures.push(format!(
                "{label}: the image noise of the textured square is {ratio:.2} times the plain square's"
            ));
        }
        if diffuse_ratio > 1.15 {
            failures.push(format!(
                "{label}: the noise of the filtered diffuse light on the textured square is {diffuse_ratio:.2} times that on the plain square"
            ));
        }
        match label {
            "2 x 2 lighting cells" => {
                let blocks = measured
                    .blocks_per_lit_tile
                    .ok_or("the 2 x 2 case keeps no list of traced pixels")?;
                if blocks > 1.5 {
                    failures.push(format!(
                        "{label}: {blocks:.2} blocks of traced pixels per lit tile; shared cells give at most 1.5"
                    ));
                }
            }
            "roughness 0.12" => {
                if measured.diffuse_plain > 0.01 {
                    failures.push(format!(
                        "{label}: the noise of the filtered diffuse light on the plain square is {:.4}; the limit is 0.01",
                        measured.diffuse_plain
                    ));
                }
                if measured.plain > 0.02 {
                    failures.push(format!(
                        "{label}: the image noise of the plain square is {:.4}; the limit is 0.02",
                        measured.plain
                    ));
                }
            }
            _ => {}
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}
