//! Frame readback and video encoding shared by the capture tool and the showcase recorder.
use super::Result;
use bevy::render::renderer::{RenderDevice, RenderQueue};
use std::{path::Path, sync::mpsc};

/// Read mip level 0, layer 0 of `texture` into tightly packed rows of
/// `pixel_size` bytes per pixel.
pub fn read_rows(
    device: &RenderDevice,
    queue: &RenderQueue,
    texture: &wgpu::Texture,
    pixel_size: u32,
) -> Result<Vec<u8>> {
    read_mip_rows(device, queue, texture, pixel_size, 0, 0)
}

/// Read one mip level and array layer of `texture` into tightly packed rows.
/// Waits for the GPU to finish the copy.
pub fn read_mip_rows(
    device: &RenderDevice,
    queue: &RenderQueue,
    texture: &wgpu::Texture,
    pixel_size: u32,
    mip: u32,
    layer: u32,
) -> Result<Vec<u8>> {
    let mut extent = texture.size().mip_level_size(mip, texture.dimension());
    extent.depth_or_array_layers = 1;
    let row = extent.width * pixel_size;
    let stride =
        row.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("reference capture readback"),
        size: u64::from(stride) * u64::from(extent.height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            mip_level: mip,
            origin: wgpu::Origin3d {
                x: 0,
                y: 0,
                z: layer,
            },
            ..texture.as_image_copy()
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: None,
            },
        },
        extent,
    );
    queue.submit([encoder.finish()]);
    let (tx, rx) = mpsc::channel();
    buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device.poll(wgpu::PollType::wait_indefinitely())?;
    rx.recv()??;
    let bytes = buffer.slice(..).get_mapped_range()?;
    let mut packed = Vec::with_capacity((row * extent.height) as usize);
    for line in bytes.chunks_exact(stride as usize) {
        packed.extend_from_slice(&line[..row as usize]);
    }
    Ok(packed)
}

/// The file name of video frame `index` inside a frame directory, as
/// [`encode_video`] expects it.
#[must_use]
pub fn frame_file(index: u32) -> String {
    format!("frame-{index:04}.png")
}

/// Write 8-bit sRGB RGBA `pixels` of `width` by `height` as a PNG file.
pub fn write_rgba_png(path: &Path, width: u32, height: u32, pixels: &[u8]) -> Result<()> {
    let file = std::io::BufWriter::new(std::fs::File::create(path)?);
    let mut encoder = png::Encoder::new(file, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    encoder.write_header()?.write_image_data(pixels)?;
    Ok(())
}

/// Encode the frames named by [`frame_file`] in `frames` at `fps` frames per
/// second into `stem.mp4` (H.264, CRF 16) and `stem.webm` (VP9, CRF 24), both
/// 4:2:0. Requires `ffmpeg` on the PATH; it runs without a window.
pub fn encode_video(frames: &Path, fps: u32, stem: &Path) -> Result<()> {
    let pattern = frames.join("frame-%04d.png");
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_names_match_the_encoder_pattern() {
        assert_eq!(frame_file(0), "frame-0000.png");
        assert_eq!(frame_file(1234), "frame-1234.png");
    }
}
