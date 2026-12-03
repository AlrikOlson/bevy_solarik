# Antialiasing sharp reflections

Add `SolarikReflectionAntialiasing` to a realtime camera to sample a sharp opaque reflection four times within each frame. Small reflected lights can lie between raster samples for an entire camera shot. On this pair of dressing-room mirrors, the option reduced single-frame error during a camera pan by 58%. Mean base lighting time increased from 6.67 to 9.98 ms per pass in the four-seed static comparison.

![Fixed raster, four spatial samples and a path-traced reference of a dressing-room mirror, including enlarged bulbs at equal time and a single moving-camera frame](images/vanity-subpixel-coverage.png)

## Enable it on a camera

```rust
use bevy::prelude::*;
use bevy_solarik::prelude::SolarikReflectionAntialiasing;

fn enable_mirror_sampling(mut commands: Commands, camera: Single<Entity, With<Camera3d>>) {
    commands.entity(*camera).insert(SolarikReflectionAntialiasing);
}
```

The camera must already have `SolarikLighting` and its usual storage-capable HDR target. The spatial sampler takes one randomized position in each quarter of a mirror pixel. It traces the actual primary geometry and reuses the raster material when launching the reflected ray. At a depth, normal or material discontinuity, it falls back to the raster primary. The G-buffer continues to supply primary visibility and the other lighting terms. This option targets the renderer’s ideal-reflection limit, including polished dielectrics. Rough reflections and silhouette antialiasing follow the camera’s ordinary settings.

If Bevy TAA, DLSS or an application has installed `TemporalJitter`, that camera owns the sampling positions. The specular pass submits one sample. A `SolarikLighting::reset` request on a camera cut or lighting discontinuity clears its reservoir and world-cache histories and forwards the reset to its active Bevy reconstruction provider. Changing or removing `SolarikSamplingSeed` also starts a fresh history.

## Static camera

All errors use scene-linear RGB in the reflected aperture at `x = 289..398, y = 126..177` (end exclusive). The independent native reference combined four distinct seeds at 2,048 paths per pixel each. The area metric averages non-overlapping 4 × 4 blocks in linear light and drops incomplete blocks. Each plotted realtime estimate equally weights the per-seed mean images. The display transform is identical for every panel.

| Estimate | Seeds | Passes per seed | GPU ms/pass | Native RGB RMSE | Area RGB RMSE | Mean luminance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed raster | 4 | 132–139 | 6.67 | 0.22886 | 0.06343 | 0.10113 |
| Known 2 × 2 camera jitter, cycled over frames | 2 | 151 | 5.97 | 0.11690 | 0.03684 | 0.10155 |
| Bevy temporal antialiasing | 2 | 147–148 | 6.11 | 0.27097 | 0.15895 | 0.03346 |
| Four spatial samples per mirror pixel | 4 | 87–94 | 9.98 | 0.01288 | 0.00715 | 0.10085 |
| Progressive path trace at the same time budget | 4 | 196–378 | 3.31 | 0.01393 | 0.00361 | 0.10237 |
| Independent native path trace | 4 | 2,048 | — | — | — | 0.10243 |

Each timed seed ran until its base lighting pass timestamps reached 900 ms. These GPU times exclude rasterization, temporal postprocessing, CPU work and readback. The two-seed controls used 17 and 811. The fixed, spatial and equal-time path tracer runs also used 37 and 109. TAA reduced luminous energy in these fine reflected bulbs. Its result here measures this scene, exposure and reconstruction configuration.

Two separate checks test the choice of reference. Against the equal-time progressive image, fixed and spatial aperture RMSE were **0.22883 and 0.01717**. An independent 1,200 × 768 path trace used two new seeds at 512 paths per high-resolution pixel. Averaging each 2 × 2 patch to native resolution gave errors of **0.22845 and 0.01333**. The two independent reference estimates differed by 0.00768. A separate fixed-raster realtime run at 1,200 × 768, reduced in the same way, scored 0.11503.

Across the entire frame, four-seed RMSE moved from **0.15103 to 0.14399**. The 99th percentile of absolute channel error fell from 0.11907 to 0.04491. A rare path reaching the finite directional-light disk produced a bright pixel outside the measured aperture. The maximum channel error increased from 14.32 to 37.23, and the first two-seed trial had higher whole-image RMSE with spatial sampling. The HDR measurements preserve that event. These captures establish the mirror improvement more precisely than the expected energy of the rare sun path.

## Motion and history

The final frame from each static seed had aperture RMSE of **0.327–0.347** for fixed raster and **0.144–0.153** for spatial coverage. These HDR readbacks show the improvement within an individual displayed frame.

In the moving-camera test an opaque makeup palette covers the mirror for six frames. The pan endpoint and the first revealed frame share the reference camera pose. Against a separately rendered 512-path reference, the pan frame scored **0.34799 → 0.14673** and the first revealed frame scored **0.33605 → 0.15897**. Switching off both emissive materials and the sun while requesting a history reset produced a black image on the reset frame and the next frame.

The production-camera test on Metal also compared Bevy TAA, a second TAA run and TAA with the spatial component attached. The submitted reflection count was one for every TAA frame, the projection offsets matched frame for frame, and the provider received the cut on the same frame. A separate compute test on Metal and software Vulkan checks that guide motion excludes both projection jitters and preserves known camera and surface motion. The DLSS guide shader variants compile in the full shader suite. DLSS image quality on this subject still needs measurement on physical NVIDIA hardware.

## Reproduce

Run from the repository root on a ray-query-capable GPU. Use a new output directory for each capture.

```sh
cargo run --locked -p solarik-reference -- --scene vanity --mode both --coverage fixed --size 600x384 --gpu-ms 900 --seeds 17,811,37,109 --out target/mirror-fixed
cargo run --locked -p solarik-reference -- --scene vanity --mode realtime --coverage spatial --size 600x384 --gpu-ms 900 --seeds 17,811,37,109 --out target/mirror-spatial
for profile in grid taa; do
  cargo run --locked -p solarik-reference -- --scene vanity --mode realtime --coverage "$profile" --size 600x384 --gpu-ms 900 --seeds 17,811 --out "target/mirror-$profile"
done
cargo run --locked -p solarik-reference -- --scene vanity --mode reference --size 600x384 --samples 2048 --seeds 1019,2027,3121,4079 --out target/mirror-held-out
cargo run --locked -p solarik-reference -- --scene vanity --mode reference --size 1200x768 --samples 512 --seeds 641,1543 --out target/mirror-high-resolution
SOLARIK_COVERAGE_MOTION="$PWD/target/mirror-motion" cargo test --locked -p solarik-reference spatial_coverage_survives_motion_disocclusion_and_history_resets -- --ignored --nocapture
cargo test --locked --test subpixel_motion -- --ignored
```

The main EXR contains the mean estimate. Each realtime seed also writes a `-last.exr` with the last measured frame. The manifest records the coverage profile, sample count and per-pass GPU times. [Capture format and timing](reference-capture.md).
