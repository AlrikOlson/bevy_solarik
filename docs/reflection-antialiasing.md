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

## Reproduce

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
