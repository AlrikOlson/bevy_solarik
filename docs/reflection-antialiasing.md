# Keep small lights visible in a mirror

A dressing-room bulb can fall between pixel centres in a sharp reflection. As the player moves, it can blink out. Spatial reflection sampling traces four positions inside each mirror pixel during the same frame.

## Enable it on a camera

Add the component to a realtime camera that already has `SolarikLighting`. The change is per camera.

```rust
use bevy::prelude::*;
use bevy_solarik::prelude::SolarikReflectionAntialiasing;

fn sample_mirror(world: &mut World, camera: Entity) {
    world.entity_mut(camera).insert(SolarikReflectionAntialiasing);
}
```

The sampler takes one position in each quarter of the pixel. When Bevy TAA or DLSS already supplies `TemporalJitter`, the camera keeps its temporal sampling pattern and submits one reflection sample per frame.

**1. Look at the bulb row with fixed raster sampling.** A bulb can fall between sample centres. This enlargement keeps the original square pixels visible.

![Pixel enlargement of unevenly sampled bright bulbs in the mirror](images/guides/coverage-fixed.png)

**2. Sample four positions per mirror pixel.** Compare the spacing and brightness in the same row. Both crops show a seed-17 realtime mean at 900 ms of base lighting time.

![The same row of reflected bulbs sampled at four positions per pixel](images/guides/coverage-spatial.png)

## Static camera

Each realtime seed received 900 ms of base lighting GPU time on Apple M5 Max Metal. The table compares a crop of the reflected lights with a separate progressive reference. RGB RMSE is a scene-linear error, so smaller is closer.

| Estimate | Seeds | Passes per seed | GPU ms/pass | Native RGB RMSE | Area RGB RMSE | Mean luminance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed raster | 4 | 132–139 | 6.67 | 0.22886 | 0.06343 | 0.10113 |
| Known 2 × 2 camera jitter, cycled over frames | 2 | 151 | 5.97 | 0.11690 | 0.03684 | 0.10155 |
| Bevy temporal antialiasing | 2 | 147–148 | 6.11 | 0.27097 | 0.15895 | 0.03346 |
| Four spatial samples per mirror pixel | 4 | 87–94 | 9.98 | 0.01288 | 0.00715 | 0.10085 |
| Progressive path trace at the same time budget | 4 | 196–378 | 3.31 | 0.01393 | 0.00361 | 0.10237 |
| Independent native path trace | 4 | 2,048 | — | — | — | 0.10243 |

<details>
<summary>Open the full room and the reference comparison</summary>

![Fixed raster, four spatial samples and a path-traced reference of a dressing-room mirror, including enlarged bulbs at equal time and a single moving-camera frame](images/vanity-subpixel-coverage.png)

</details>

The four spatial samples increased cost from 6.67 to 9.98 ms per pass. At equal lighting time, average native-pixel error in the mirror fell from 0.22886 to 0.01288. These timings exclude rasterization, postprocessing and CPU work.

## Motion and history

After a six-frame obstruction moved away, the first revealed mirror frame had RMSE 0.33605 with fixed raster sampling and 0.15897 with spatial sampling. The static final-frame errors were 0.327–0.347 and 0.144–0.153 respectively.

The Metal camera test also checked that attaching this component to a TAA camera preserved its sample positions. The DLSS shader variants compile. Physical NVIDIA image quality on this mirror remains unmeasured.

## Reproduce the bulb comparison

Start with two captures at the same size, seed list and lighting time. Each output directory must be new.

```sh
cargo run --locked -p solarik-reference -- --scene vanity --mode realtime \
  --coverage fixed --size 600x384 --gpu-ms 900 --seeds 17,811,37,109 --out target/mirror-fixed
cargo run --locked -p solarik-reference -- --scene vanity --mode realtime \
  --coverage spatial --size 600x384 --gpu-ms 900 --seeds 17,811,37,109 --out target/mirror-spatial
```

Inspect `-last.exr` for one frame and the main EXR for the seed mean. An independent 2,048-sample reference used seeds `1019,2027,3121,4079`. [Capture file guide](reference-capture.md#reading-a-capture).

```sh
cargo test --locked -p solarik-reference spatial_coverage_survives_motion_disocclusion_and_history_resets -- --ignored
cargo test --locked --test subpixel_motion -- --ignored
```

[Independent reference images, high-resolution controls and timed commands](https://github.com/AlrikOlson/bevy_solarik/blob/1b271e68f5f6f83eec0a3a3cf09c7eb00529c90b/docs/reflection-antialiasing.md).

## Two moving mirrors

The fitting-room scene moves two flat mirrors, an actor with a red badge, and two cameras independently. The mirrors start parallel, then turn to different angles. To change a reflection, edit the mirror or the actor’s ordinary Bevy transform. The scene recipe supplies the panel sizes, motion and camera paths. [Editable fitting-room scene](../tools/reference-capture/src/scene/mirrors.rs).

Each camera composes the current and previous positions of the mirror planes along the ray. That gives the native denoiser a reflected surface position, depth and identity. It checks these before reusing light. A newly visible object gets a fresh sample. Each camera uses its existing history textures. Four-sample spatial antialiasing still takes all four samples. The optional NVIDIA ray-reconstruction shader uses the same plane calculations.

![The red badge and face seen through two angled mirrors at the same instant. Raw lighting, native denoising and Blender Cycles appear left to right.](images/guides/moving-mirror-comparison.png)

The crop comes from the front camera at frame 60 of the 1080p replay. Reflected-region log-RGB RMSE against a 128-sample Cycles image fell from 0.199 in raw lighting to 0.097 with native denoising. All three panels use the same exposure and crop. Grain remains visible on the reflected face. Across the fixed and jittered 320 × 180 replays, all 356 independently identifiable badge pixels matched the predicted one- or two-reflection motion within 0.001 pixels. Of 60,927 newly visible or incompatible reflected pixels, zero reused the old signal.

### Completed frame time

Both 1920 × 1080 cameras rendered all 121 poses to separate image targets on an Apple M5 Max. The timer includes scene edits, the game update, rendering and GPU completion. The p99 values use the nearest rank. The three native repeat measurements used seeds 17 and 811. The figures exclude image readback and encoding.

| Rendering mode | Two-view 1080p p99 | Peak device allocation |
| --- | ---: | ---: |
| Previous native denoising | 22.1 ms | 1,261 MiB |
| Native denoising with reflected motion | 14.38–15.16 ms | 1,256 MiB |
| Raw native lighting | 25.52 ms | 1,031 MiB |
| Blender Cycles 5.3 Beta, one path per pixel | 159.19 ms | 5,574 MiB |

The same two cameras at 1280 × 720 went from 17.74 ms p99 to 10.43–11.44 ms. With the current opaque lighting passes, the 1080p moving-mirror replay reached 9.92 and 10.00 ms p99. A separate scene streams a library of textured materials while both 1080p cameras move. Across 12 pairs the median two-view p99 fell from 20.84 to 16.62 ms. Seven runs met 16.67 ms. The slowest repeat took 31.23 ms, and opening the second camera took 29.25–48.29 ms in the streaming scene. Physical NVIDIA measurements remain open. [Streamed material images and frame times](camera-status.md#frame-time-with-two-streamed-views).

At the resting pose, each seed received 400 ms of completed frame time. The final displayed frame had reflected-region log-RGB RMSE of 0.197 with raw lighting and 0.117 with native reconstruction against a separate 256-sample Cycles image. Averaging every frame in the same budget gave 0.115 and 0.112, respectively.

### Run the fitting-room replay

```sh
SOLARIK_MIRROR_CAPTURE="$PWD/target/moving-mirrors" SOLARIK_MIRROR_WIDTH=1920 \
  cargo test --release -p solarik-reference --features meshlet-capture --bin solarik-reference \
  two_moving_mirrors -- --ignored --test-threads=1

cargo run --release -p solarik-reference -- --scene mirrors --mode realtime \
  --size 320x180 --seeds 17,811 --denoising spatiotemporal --frame-ms 400 --out target/mirror-native-time
```

Set `SOLARIK_MIRROR_DENOISING=raw` for the moving raw control. At width 320 the test also writes HDR images, camera matrices and native guide readbacks. Set `SOLARIK_MIRROR_COVERAGE=grid` to add a known camera jitter. The independent check uses the exported planes and Cycles image silhouettes. [Motion and image comparison](../tools/reference-capture/validation/mirror_motion.py).
