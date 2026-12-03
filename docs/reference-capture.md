# Capture a scene and measure its lighting

For a picture of what the camera displayed, open the display PNG. To see how much light reached a pixel, open the EXR. The lamp demonstrates why you might want both.

## Make a first capture

Run this in the checkout on a GPU that supports ray queries. It renders the same desk with realtime lighting and the progressive path tracer.

```sh
cargo run --locked -p solarik-reference -- --scene desk --mode both --out target/desk-pair
```

Open `target/desk-pair/desk-realtime-17-display.png`. The default is 256 × 160, 16 samples per seed, with seeds 17 and 811. Use a new output directory for each run. The exporter publishes it after writing the manifest.

**1. Open the displayed frame.** The drafting lamp and paper show what the player’s camera actually wrote to its 8-bit target.

![The green drafting lamp above a pencil and a sheet of paper](images/first-desk-display.png)

**2. Inspect the film behind that frame.** In the recorded comparison below, look at the bright bulb after re-exposure. The floating-point reference film retains light values above the display ceiling.

![Camera display beside a re-exposure of the unclamped HDR film of the lamp](images/reference-desk-hdr.png)

## Choose a budget

| Flag | What to choose |
| --- | --- |
| `--scene` | `desk` for a lamp and paper, `calibration` for a known emitter, `vanity` for facing mirrors. `all` renders all three. Without `--scene`, the tool renders the desk and calibration panel. |
| `--mode` | `realtime`, `reference` or `both`. |
| `--size` | For example `720x450`. |
| `--samples` or `--gpu-ms` | A fixed count, or a lighting-pass time budget per seed on an adapter with timestamps. |
| `--seeds` | At least two distinct integers, for example `17,811`. |
| `--coverage` | `fixed`, `grid`, `taa` or `spatial` for realtime [reflection coverage](reflection-antialiasing.md). |

## Reading a capture

| File | Contents |
| --- | --- |
| `SCENE-MODE-SEED.exr` | Unclamped scene-linear R, G and B as 32-bit floats and a 32-bit unsigned `samples` channel. |
| `SCENE-MODE-SEED.png` | The exported estimate displayed with per-channel Reinhard mapping and the sRGB transfer function. |
| `SCENE-realtime-SEED-last.exr` | Scene-linear RGB for the final realtime frame, including active temporal reconstruction. Its `samples` channel is one. |
| `SCENE-MODE-SEED-display.png` | The actual final 8-bit sRGB camera target from the last measured frame. Highlights can clip here. |
| `manifest.json` | Camera pose and lens, EV100, seed, sample interpretation, adapter, driver, backend, checkout revision and dirty status, per-frame timings, radiance statistics and error estimates. |

Each reference pixel carries its completed path count. Realtime samples are frames with correlated history. The main realtime EXR averages them. The `-last.exr` preserves the final frame as displayed before exposure and display encoding.

The tool waits for the ray scene and a completed lighting dispatch before measuring. `frame_ms` includes the app update through GPU completion. `lighting_gpu_ms` isolates the measured compute pass. Neither time includes file export. [Equal-time example](glossy-cache.md#equal-gpu-time).

## Drafting lamp

The bulb on this 43-instance desk measured scene-linear RGB **(16, 9, 3)**. Its display PNG recorded **(255, 255, 255)**. Reduce exposure by four stops and the EXR still has an amber bulb. The clipped PNG has lost the channel ratios.

To reproduce the published comparison, keep the desk, lens and pose fixed.

```sh
cargo run --locked -p solarik-reference -- --scene desk --mode reference --size 720x450 --samples 1024 --out target/desk-reference
cargo run --locked -p solarik-reference -- --scene desk --mode realtime --size 720x450 --samples 64 --out target/desk-realtime
```

![Mean reference and realtime images of the drafting desk on the physical Apple GPU](images/reference-desk-realtime.png)

On Apple M5 Max Metal the two-seed mean luminance was 0.14606 in the path trace and 0.14191 in realtime, a −2.84% difference. Scene-linear RGB RMSE was 0.05284. The reference jitters samples within each pixel, which matters on pencil edges and fine markings.

## Calibration and uncertainty

The panel emits linear `(8, 2, 0.5)` against an unlit background. Its projected fractional coverage gives the expected RGB in each pixel. Full interior and background pixels matched exactly in the 96 × 64 Metal control.

```sh
cargo run --locked -p solarik-reference -- --scene calibration --mode reference --size 96x64 --samples 4 --seeds 17,811 --out target/panel-check
```

The two seeds produced RGB RMSE of 0.1355 and 0.1326 against a predicted 0.1273. The manifest estimates error from independent seeds. Two seeds give a coarse estimate. [Area-light radiance](https://pbr-book.org/4ed/Light_Sources/Area_Lights) · [OpenEXR channels](https://openexr.com/en/latest/TechnicalIntroduction.html).

## Adapters

The published desk pair ran on native Metal on Apple M5 Max. Select Vulkan with `WGPU_BACKEND=vulkan`. On macOS add `--features wgpu/vulkan-portability` before Cargo’s `--` separator. The tested MoltenVK adapter lacked ray queries. The recorded Lavapipe full-app run crashed during driver execution. Physical Vulkan parity for the published pair remains open.
