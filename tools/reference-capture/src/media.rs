//! Frame readback and video encoding shared by the capture tool and the showcase recorder.
use super::Result;
use bevy::render::renderer::{RenderDevice, RenderQueue};
use std::{ffi::OsString, path::Path, sync::mpsc};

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

/// The `ffmpeg` arguments that encode the frames named by [`frame_file`] in
/// `frames` at `fps` frames per second into `stem.mp4`.
fn encoder_arguments(frames: &Path, fps: u32, stem: &Path) -> Vec<OsString> {
    let before_input = ["-hide_banner", "-loglevel", "error", "-nostdin", "-y"];
    let codec = [
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
    ];
    before_input
        .into_iter()
        .map(OsString::from)
        .chain(["-framerate".into(), fps.to_string().into(), "-i".into()])
        .chain([frames.join("frame-%04d.png").into_os_string()])
        .chain(codec.into_iter().map(OsString::from))
        .chain([stem.with_extension("mp4").into_os_string()])
        .collect()
}

/// Encode the frames named by [`frame_file`] in `frames` at `fps` frames per
/// second into `stem.mp4` (H.264, CRF 16, 4:2:0). No other video file is
/// written. Requires `ffmpeg` on the PATH; it runs without a window.
pub fn encode_video(frames: &Path, fps: u32, stem: &Path) -> Result<()> {
    let status = std::process::Command::new("ffmpeg")
        .args(encoder_arguments(frames, fps, stem))
        .status()
        .map_err(|e| format!("could not run ffmpeg: {e}"))?;
    if !status.success() {
        return Err(format!("ffmpeg failed to encode the MP4: {status}").into());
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

    #[test]
    fn the_encoder_writes_one_h264_mp4() {
        let arguments = encoder_arguments(Path::new("frames"), 60, Path::new("out/video"));
        let text = arguments
            .iter()
            .map(|argument| argument.to_string_lossy())
            .collect::<Vec<_>>();
        let position = |flag: &str| {
            text.iter()
                .position(|argument| argument == flag)
                .unwrap_or_else(|| panic!("{flag} is missing from {text:?}"))
        };
        assert_eq!(text[position("-framerate") + 1], "60");
        assert_eq!(
            Path::new(&*text[position("-i") + 1]),
            Path::new("frames").join(frame_file(0).replace("0000", "%04d"))
        );
        assert_eq!(text[position("-c:v") + 1], "libx264");
        assert_eq!(text[position("-pix_fmt") + 1], "yuv420p");
        assert_eq!(text[position("-movflags") + 1], "+faststart");
        // The output is the last argument and the only video file.
        assert_eq!(
            Path::new(&*text[text.len() - 1]),
            Path::new("out/video.mp4")
        );
        let outputs = text
            .iter()
            .filter(|argument| {
                [".mp4", ".webm", ".mkv", ".mov"]
                    .iter()
                    .any(|extension| argument.ends_with(extension))
            })
            .count();
        assert_eq!(outputs, 1, "{text:?}");
    }
}
