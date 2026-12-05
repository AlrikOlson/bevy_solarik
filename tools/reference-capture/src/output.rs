use super::{
    Result,
    capture::{Film, Mode},
    scene::{PANEL, RADIANCE, Subject},
};
use bevy::prelude::UVec2;
use exr::prelude::{Image, SpecificChannels, WritableImage};
use serde_json::{Value, json};
use std::{fs::File, io::BufWriter, path::Path};

pub fn save(path: &Path, stem: &str, size: UVec2, film: &Film) -> Result<()> {
    let pixels = &film.pixels;
    write_linear(&path.join(format!("{stem}.exr")), size, pixels)?;
    if let Some(last) = &film.last_realtime {
        write_linear(&path.join(format!("{stem}-last.exr")), size, last)?;
    }
    let mut bytes = Vec::with_capacity(pixels.len() * 3);
    for pixel in pixels {
        for value in &pixel[..3] {
            let x = value.max(0.0);
            let mapped = x / (1.0 + x);
            let srgb = if mapped <= 0.0031308 {
                12.92 * mapped
            } else {
                1.055 * mapped.powf(1.0 / 2.4) - 0.055
            };
            bytes.push((255.0 * srgb).round() as u8);
        }
    }
    write_png(
        &path.join(format!("{stem}.png")),
        size,
        png::ColorType::Rgb,
        &bytes,
    )?;
    write_png(
        &path.join(format!("{stem}-display.png")),
        size,
        png::ColorType::Rgba,
        &film.display_rgba,
    )
}

pub(super) fn write_linear(path: &Path, size: UVec2, pixels: &[[f32; 4]]) -> Result<()> {
    let channels = SpecificChannels::build()
        .with_channel("R")
        .with_channel("G")
        .with_channel("B")
        .with_channel("samples")
        .with_pixel_fn(|p| {
            let [r, g, b, n] = pixels[p.1 * size.x as usize + p.0];
            (r, g, b, n as u32)
        });
    Image::from_channels((size.x as usize, size.y as usize), channels)
        .write()
        .to_file(path)?;
    Ok(())
}

/// Encode `frame-000.png`, `frame-001.png`, ... in `frames` at `fps` frames per
/// second into `stem.mp4` (H.264, CRF 16) and `stem.webm` (VP9, CRF 24), both
/// 4:2:0. Requires `ffmpeg` on the PATH; it runs without a window.
pub fn encode_video(frames: &Path, fps: u32, stem: &Path) -> Result<()> {
    let pattern = frames.join("frame-%03d.png");
    let codecs: [(&str, &[&str]); 2] = [
        (
            "mp4",
            &[
                "-c:v",
                "libx264",
                "-preset",
                "slow",
                "-crf",
                "16",
                "-movflags",
                "+faststart",
            ],
        ),
        (
            "webm",
            &[
                "-c:v",
                "libvpx-vp9",
                "-crf",
                "24",
                "-b:v",
                "0",
                "-row-mt",
                "1",
            ],
        ),
    ];
    for (extension, codec) in codecs {
        let status = std::process::Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-nostdin", "-y"])
            .args(["-framerate", &fps.to_string(), "-i"])
            .arg(&pattern)
            .args(codec)
            .args(["-pix_fmt", "yuv420p"])
            .arg(stem.with_extension(extension))
            .status()
            .map_err(|e| format!("could not run ffmpeg: {e}"))?;
        if !status.success() {
            return Err(format!("ffmpeg failed to encode {extension}: {status}").into());
        }
    }
    Ok(())
}

pub(super) fn write_png(
    path: &Path,
    size: UVec2,
    kind: png::ColorType,
    bytes: &[u8],
) -> Result<()> {
    let file = BufWriter::new(File::create(path)?);
    let mut encoder = png::Encoder::new(file, size.x, size.y);
    encoder.set_color(kind);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    encoder.write_header()?.write_image_data(bytes)?;
    Ok(())
}

pub fn statistics(film: &Film) -> Value {
    let mut times = film.frame_ms.clone();
    times.sort_by(f64::total_cmp);
    let median = (times[(times.len() - 1) / 2] + times[times.len() / 2]) * 0.5;
    let peak = film
        .pixels
        .iter()
        .flat_map(|p| p[..3].iter().copied())
        .fold(0.0_f32, f32::max);
    let mean: [f64; 3] = std::array::from_fn(|c| {
        film.pixels.iter().map(|p| f64::from(p[c])).sum::<f64>() / film.pixels.len() as f64
    });
    json!({
        "mean_rgb": mean,
        "peak_channel": peak,
        "frame_ms_median": median,
        "frame_ms": film.frame_ms,
        "lighting_gpu_ms": film.lighting_gpu_ms
    })
}

/// Project the known emissive rectangle analytically and integrate its coverage
/// over each pixel. This calculation is independent of the renderer and its RNG.
pub fn calibration(film: &Film, size: UVec2, samples: u32, mode: Mode) -> Result<Value> {
    let (eye, _, fov) = Subject::Calibration.camera();
    let pixels_per_unit =
        f64::from(size.y) / (2.0 * f64::from(eye.z) * (f64::from(fov).to_radians() / 2.0).tan());
    let extent = [
        f64::from(PANEL.x) * pixels_per_unit,
        f64::from(PANEL.y) * pixels_per_unit,
    ];
    let dimensions = [size.x, size.y];
    let overlap = |position: u32, axis: usize| {
        let center = f64::from(dimensions[axis]) / 2.0;
        ((f64::from(position + 1)).min(center + extent[axis] / 2.0)
            - f64::from(position).max(center - extent[axis] / 2.0))
        .clamp(0.0, 1.0)
    };
    let mut squared = 0.0;
    let mut variance = 0.0;
    let mut flat_error = 0.0_f64;
    let mut edges = 0;
    for y in 0..size.y {
        for x in 0..size.x {
            let coverage = overlap(x, 0) * overlap(y, 1);
            let mixed = coverage > 1e-9 && coverage < 1.0 - 1e-9;
            edges += u32::from(mixed);
            let pixel = film.pixels[(y * size.x + x) as usize];
            for c in 0..3 {
                let le = f64::from(RADIANCE[c]);
                let error = f64::from(pixel[c]) - le * coverage;
                squared += error * error;
                variance += le * le * coverage * (1.0 - coverage) / f64::from(samples);
                if !mixed {
                    flat_error = flat_error.max(error.abs());
                }
            }
        }
    }
    let n = (film.pixels.len() * 3) as f64;
    let rmse = (squared / n).sqrt();
    let expected = (variance / n).sqrt();
    if mode == Mode::Reference && (flat_error > 1e-3 || rmse > 3.0 * expected + 1e-3) {
        return Err(format!("analytic emitter mismatch: RGB RMSE {rmse}, predicted {expected}, fully covered/background maximum {flat_error}").into());
    }
    if mode == Mode::Realtime && flat_error > 0.016 {
        return Err(format!(
            "realtime emitter or background exceeds half-float tolerance: {flat_error}"
        )
        .into());
    }
    Ok(json!({
        "emitted_scene_linear_rgb": RADIANCE,
        "fractional_edge_pixels": edges,
        "rgb_rmse": rmse,
        "predicted_reference_mc_rmse": expected,
        "max_full_or_empty_pixel_abs_error": flat_error
    }))
}

/// Across independent seeds, compute the per-channel sample variance at each
/// pixel. The reported RMS standard error describes the mean of the seed images.
#[derive(Default)]
pub struct Replicates {
    n: u32,
    mean: Vec<[f64; 3]>,
    m2: f64,
}
impl Replicates {
    pub fn add(&mut self, pixels: &[[f32; 4]]) {
        self.n += 1;
        self.mean.resize(pixels.len(), [0.0; 3]);
        for (mean, px) in self.mean.iter_mut().zip(pixels) {
            for c in 0..3 {
                let sample = f64::from(px[c]);
                let delta = sample - mean[c];
                mean[c] += delta / f64::from(self.n);
                self.m2 += delta * (sample - mean[c]);
            }
        }
    }
    pub fn standard_error(&self) -> f64 {
        (self.m2 / (3.0 * self.mean.len() as f64 * f64::from(self.n - 1) * f64::from(self.n)))
            .sqrt()
    }
}
