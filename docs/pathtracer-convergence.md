# Check whether a reference image has settled

Freeze the camera, light and exposure, then increase the sample count. Keep an independent capture for comparison. A saved frame can have the requested samples and still show noise, especially on dark pavement beside a bright lamp.

## What a saved sample count means

The capture tool writes a `samples` channel into the reference EXR and checks every pixel. In the older Bistro screenshot rig, the debug view packs a 24-bit sample count into the RGB bytes. Use a lossless sRGB PNG with tone mapping and postprocessing disabled.

```sh
python3 -c 'from PIL import Image; r,g,b = Image.open("count.png").convert("RGB").getpixel((0,0)); print(r + 256*g + 65536*b)'
```

This decodes one pixel. The original all-pixel audit found 2,049 everywhere after 2,048 warm-ups, and 8,193 after 8,192. In that rig the saved frame adds one sample.

## Reproduction

This checkout can render the desk twice with independent seeds. Increase the budget and choose a fresh directory to see how the estimate changes.

```sh
cargo run --locked -p solarik-reference -- --scene desk --mode reference \
  --samples 128 --seeds 17,811 --out target/desk-128
cargo run --locked -p solarik-reference -- --scene desk --mode reference \
  --samples 512 --seeds 37,109 --out target/desk-512
```

For the historical Bistro comparison, the separate rig used `SCENE_PATHTRACE=1`, `SCENE_LINEAR=1`, `NR_RES=320x180`, frame 140 or 400, and warm-ups of 128, 512, 2,048 and 8,192. Keep the pose and exposure from the capture log.

**1. Save the first sample.** On the drafting desk the pool of light on the paper is broken up by individual bright paths.

![One-sample desk reference with speckled reflections and paper](images/guides/desk-one.png)

**2. Accumulate 1,024 samples.** The paper and the shade are easier to read at the same exposure. The pose and seed match the first frame. Use a second seed to estimate how much uncertainty remains.

![The same drafting desk with smoother paper and a better-defined lamp after 1,024 samples](images/guides/desk-settled.png)

## Interpretation limits

On the September 6, 2026 RTX 4090/Vulkan test, the 8,192-warm-up capture supplied the comparison. Smaller RMSE means the image was closer. Clipping affects a much larger area in the night scene.

| Timeline | Warm-up | RMSE | Unclipped RMSE | Clipped fraction of comparison pair |
|---|---:|---:|---:|---:|
| 140 | 128 | 0.096784 | 0.070360 | 1.193% |
| 140 | 512 | 0.057328 | 0.055540 | 0.547% |
| 140 | 2048 | 0.026802 | 0.025900 | 0.517% |
| 400 | 128 | 0.223767 | 0.122829 | 14.076% |
| 400 | 512 | 0.134593 | 0.086937 | 13.601% |
| 400 | 2048 | 0.075139 | 0.058454 | 13.033% |

![Frame 140 at 8192 warm-up frames](images/convergence-day-8192.png)

![Frame 400 at 8192 warm-up frames](images/convergence-night-8192.png)

The PNG comparison inverts sRGB. Values clipped in the display image cannot be recovered. Use the [scene-linear capture](reference-capture.md) when comparing bright sources.

## Realtime night presentation

At the same frame-400 camera and EV100 5, the historical 4K realtime runs used 240 and 2,048 warm-up frames. Whole-image display-linear RMSE between them was 0.0135503. Dark-region blotches and soft foliage were still visible. [Capture records](readme-captures.md).

## Path survival under a unit sky

Under a unit sky, a path with weight `(4, 4, 4)` should return `(4, 4, 4)` on average. The old roulette calculation reduced it to `(1, 1, 1)`. These are floating-point controls from the reference and realtime glossy kernels on Apple M5 Max Metal.

| Input RGB | Previous mean RGB | Corrected mean RGB |
| --- | --- | --- |
| (4, 4, 4) | (1, 1, 1) | (4, 4, 4) |
| (8, 0.25, 0.0625) | (4.24603, 0.13269, 0.03317) | (8, 0.25, 0.0625) |
| (0.125, 0.25, 0.5) | (0.12512, 0.25023, 0.50046) | (0.125, 0.25, 0.5) |
| (0, 0, 1) | (0, 0, 1.00091) | (0, 0, 1) |
| (0, 0, 0) | One nonfinite sample | All zero |

```sh
cargo test --locked --test path_roulette -- --ignored
```

## Camera history and exposure

This regression checks which film owns previous samples. In the workshop fixture one camera changed exposure after seven samples while another kept the same exposure. The corrected reference displays the new exposure on the next dispatch. Reordering views preserves each camera’s film.

![GPU screenshots of both workshop cameras before and after the history fix](images/reference-workshop-views.png)

The orange camera’s linear film retained `(0.5, 0.125, 0)`. At fourfold exposure its HDR output became `(2.0, 0.5, 0)`. Moving a same-sized viewport retained its samples. A cut, lens change, resize or explicit reset started fresh.

```sh
cargo test --locked -p bevy_solarik --lib independent_camera_films -- --ignored
cargo test --locked -p bevy_solarik --lib sample_count_uses_each_viewport_origin -- --ignored
```

The workshop panorama is CC0, photographed by Dimitrios Savva and processed by Jarod Guest. [Workshop source](https://polyhaven.com/a/workshop).

[Original Bistro and photographed-workshop commands, poses and comparison method](https://github.com/AlrikOlson/bevy_solarik/blob/1b271e68f5f6f83eec0a3a3cf09c7eb00529c90b/docs/pathtracer-convergence.md).
