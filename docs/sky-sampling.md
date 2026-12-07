# Sample the light of a sky image

A sky image often holds most of its light in a small region: the sun, a window, a lamp. A direction that is drawn from a surface's own distribution points at such a region with a probability equal to the region's share of that distribution. For the sun of the `house` [benchmark scene](benchmark-scenes.md), that probability is 1 in 48,900 for a cosine-distributed direction from a surface that faces the sun. Solarik therefore also draws directions from the sky image, with a probability density that follows the image's brightness.

| Where | What is drawn by the sky's brightness |
|---|---|
| The scene | [One sampling table](#the-sky-table) per sky image, which every renderer reads |
| Realtime renderer, sky with concentrated light | [Light samples of the sky](#a-sky-with-concentrated-light-is-a-light) in direct light and in world cache updates |
| Realtime renderer, every other sky | [Half of the first indirect rays](#other-skies-aim-the-first-indirect-ray) |
| Reference path tracer | [One sky direction](#sample-the-sky-in-the-reference-path-tracer) at every point where a path scatters |

## The sky table

The scene holds one sampling table for its sky image. The table has one cell per texel of the cube image, and at most 1,024 cells per face edge. A cell's mass is the mean luminance of the sky inside the cell times the cell's solid angle. The cube lookup interpolates between texels, so the build sums 2 × 2 taps at the quarter points of each texel, which gives the exact mean of that interpolation over the texel. A sample is a cell drawn with a probability proportional to its mass and a direction that is uniform inside the cell. [Table shader](../src/scene/sky_table.wesl) · [Build shader](../src/scene/sky_table_build.wesl) · [Table owner](../src/scene/sky_table.rs).

- **Storage.** The table is a texture of one 32-bit float per texel, as wide as a cube face has cells and 6 × that width + 13 texels high: 6,318,080 bytes (6.0 MiB) for a cube of 512 texels per face edge and 25,219,072 bytes (24.1 MiB) for 1,024. It is a texture and not a buffer because Metal offers a pipeline 31 buffer slots, and the realtime renderer's world cache passes use all of them.
- **Updates.** Once per frame the scene compares a signature of every texel of the sky image with the signature of the frame before. The two build passes run only in a frame in which a signature differs, or the scene has bound another image, sampler or intensity. Each build adds 1 to the table's revision. A realtime camera discards its indirect light and its denoised history in the frame in which the revision differs from the one of its last frame.
- **Cost of the pass**, GPU time on an Apple M5 Max: 0.020 ms per frame for a cube of 8 texels per face edge, 0.097 ms for 512 and 0.160 ms for 1,024 while the image does not change. A frame that builds the table takes 0.04 to 0.16 ms for 8 texels, 1.4 to 2.2 ms for 512 (5.8 ms in one of seven builds) and 3.2 to 8.5 ms for 1,024. A sky image that changes in every frame pays the build in every frame.
- **Variance of the luminance.** The build also stores the variance of the sky's luminance over all directions, divided by the square of its mean. It is 0 for a sky of one luminance and 4π / w − 1 for a sky whose light comes evenly from a solid angle of w steradians. The realtime renderer reads it to choose between the next two sections.

| Sky image | Variance of the luminance |
|---|---:|
| `house`: photograph with the sun 12.9° above the horizon; the brightest 0.0001 sr holds 61.5% of the light | 62,529 |
| `teapot`, `teapot-full`: photograph of a room | 8.8 |
| `car`: photograph | 7.1 |
| `car2`: photograph | 0.6 |
| A disc of 1.5° half-angle on black (test scene) | 5,114 |

Run the table's shaders on your GPU with skies whose irradiance is known in closed form. The test prints the measured and the expected values:

```sh
cargo test --locked --test sky_table -- --ignored --nocapture
```

A uniform sky of radiance 1 gives 3.14159 and a variance of 0.000. A disc of 1.5° half-angle and radiance 4,000 gives 6.161 where 6.161 is expected, with a largest single sample of 9.2 and a variance of 5,114.

## A sky with concentrated light is a light

Where the variance of the sky's luminance is above 100, the realtime renderer treats the sky image as one more light of the scene's light list. A sky whose light comes evenly from a cone of 11.4° half-angle has the variance 100. The light of such a sky comes from so small a part of the sphere that a ray from a surface's own distribution finds it too seldom, and its shadows have edges. [Sky light shader](../src/scene/sky_light.wesl).

**Light samples.** The realtime renderer draws 1,024 light proposals per tile and frame ([direct lighting](lighting.md)). In a scene whose sky is a light, every proposal is a sky direction when the scene has no other light, and every second one otherwise. Each proposal carries the sky's radiance in that direction and the density of the direction.

**Camera pixels.** Two samples bring the sky's light to a pixel, each through one shadow ray:

1. The pixel's light reservoir resamples 8 or more proposals and reuses the samples of the frame before and of nearby pixels, as it does for emitting meshes. It carries the sun-like share of each sky sample: the power heuristic of the sample's density against the density of a cosine-distributed direction. That share is near 1 for a direction that light samples find far more often than a cosine-distributed direction would, and near 0 for the rest of the sky.
2. A second sample resamples 8 proposals by the complement of that share: the broad part of the sky.

One sample for the whole sky would select the sun at most pixels, because the sun's light without shadows is the largest. In the sun's shadow that sample is blocked, and the remaining sky light would arrive only in the few frames in which another direction is selected, each time with a large weight.

**World cache.** A cell update resamples 32 proposals and traces one shadow ray, and its cosine-distributed ray adds the sky's radiance when it leaves the scene. In a scene whose sky is a light, the two share the sky's light by the power heuristic: a proposal's weight is near 1 for a direction of the sun and near 0 for the rest of the sky, and the cosine ray's weight is the complement.

**Rays that leave the scene.** A ray that leaves the scene takes the sky's radiance times a weight, so that no light is counted twice:

| Ray | Weight of the sky's radiance |
|---|---|
| First indirect ray of a camera pixel | 0: the two light samples own the sky's light |
| Cosine ray of a world cache update | power heuristic against the light proposals |
| Glossy ray of a camera pixel and its later bounces | the weight that a hit on an emitting mesh takes at that place |
| Ray of the path that shades a surface behind glass or at a cache miss | power heuristic against the light sample of the ray's origin; 1 after a mirror reflection |
| Ray from the exit point of a subsurface material | 0: the exit point's light sample owns the sky's light |
| Mirror reflection, camera ray through glass | 1 |

In a scene whose sky is not a light, no sky proposal is drawn, every weight in this table is 1, and the renderer draws the same random numbers as before.

**Analytic lights.** A scene with at most 3 directional, point and spot lights and no emitting mesh gives each of these lights its own shadow ray per pixel and filters each shadow only across its penumbra ([shadow edges](shadow-edges.md)). Such a scene keeps that path under a sky that is a light. Its reservoir and its second sample then carry the sky's light only.

### Measured on the house benchmark

`house` is lit by a photographed sky with the sun; it has no other light. Measured on 2026-12-06 on an Apple M5 Max against the [reference path tracer](#sample-the-sky-in-the-reference-path-tracer), before and after the sky became a light. Tiles are an 8 × 8 grid of the 640 × 360 image.

| Measure | Before | After |
|---|---:|---:|
| Realtime image / reference, 15 surveys with 0 to 240 settle frames | 0.942 to 1.020 | 0.991 to 0.993 |
| Tiles within 10% of the reference, six surveys with 30 settle frames | 37 in each of three | 63 in each of six |
| Tiles within 10%, the 15 surveys | 33 to 41 | 60 to 63 |
| Pixels above 10 where the reference is below 1, summed over the 15 surveys | 1,589 | 0 |
| Largest pixel of the realtime image | 120.1 | 3.2 |
| [World cache](world-cache-audit.md#the-house) cells / path-traced light, three audits | 0.557, 1.087, 1.072 | 0.926, 0.927, 0.931 |
| Cache lookups within 10% of the path-traced irradiance | 16.8% to 17.0% | 49.0% to 49.3% |
| Image brightness 30 frames after a reset, as a share of the settled brightness | 120.4% to 124.5% | 99.9% |
| Median change of a tile between frames | 9.1% to 9.3% | 5.1% to 5.2% |
| Frame time at 640 × 360, lighting rays shared by 3 × 3 pixels, three alternating runs | 7.2 to 7.3 ms | 8.8 to 8.9 ms |
| Frame time at 1920 × 1080, lighting rays shared by 4 × 4 pixels (the default), three alternating runs | 30.6 to 31.3 ms | 32.9 to 34.6 ms |
| Frame time at 1920 × 1080, lighting rays at every pixel, three alternating runs | 35.4 to 36.5 ms | 43.4 to 46.5 ms |

The frame time of `house` rises by 8% to 11% at 1920 × 1080 with the default lighting rate and by 22% to 27% with lighting rays at every pixel: each pixel that traces lighting rays traces two more shadow rays, and each cache update traces the shadow ray of its light sample, which found no light before.

### Limits

- **Shadow edges.** The sky's light of both samples passes through the opaque denoiser, which averages it over nearby pixels. The test below measures the distance over which a shadow edge rises from 10% to 90% of the lit level. For a disc of 1.5° half-angle it is 56.3 pixels where the reference has 54.6 (76.1 before the sky became a light). For a disc of the sun's size, 0.26° half-angle, it is 67.9 pixels where the reference has 23.1 (81.2 before). The light of 1 to 3 analytic lights has a separate pass that filters only across the penumbra; the light of the sky and of emitting meshes has none yet.
- **Detail on lit walls.** The denoiser also averages the light across the boards of the house's walls, which the reference shows as separate lines.
- **Scenes whose sky is not a light.** A scene without a sky image draws the same random numbers and applies the same weights as before. A scene whose sky image has a variance of at most 100 aims half of its first indirect rays with the scene's table of one cell per texel, where the realtime renderer had its own table of 128 cells per face edge before. In `car`, `car2`, `spaceship`, `teapot`, `teapot-full` and `material-testball` the survey measures the same ratio of realtime to reference brightness to three decimals as before, and a count of tiles within 10% that differs by at most 1. The lighting shaders of every scene now contain the code for a sky that is a light: `bathroom`, which has no sky image, takes 59.3 to 59.8 ms per frame at 1920 × 1080 where it took 58.2 to 58.5 ms (three alternating runs), and `lamp` takes 27.9 to 28.0 ms where it took 27.6 to 27.9 ms. With that code removed at compile time `bathroom` takes 58.3 to 58.6 ms.
- **Isolated dark pixels** on the house's walls are present before and after this change.

### Test it

A floor under a plate is lit by a sky image with one disc on a black background. The test renders the floor at the end of the plate's shadow with the reference path tracer and with the realtime renderer. It checks the lit level, the level under the plate and the width of the shadow edge, for a disc of 1.5° and for a disc of the sun's size. A second test adds a point light, which keeps its own shadow ray next to the sky's two samples. The command below runs both, the reference's two probe tests and the two-camera test of a later section:

```sh
cargo test --release --locked -p solarik-reference --bin solarik-reference \
  sky_ -- --ignored --nocapture --test-threads=1
```

| Case | Lit level: exact, reference, realtime | Under the plate | Edge width: reference, realtime |
|---|---|---|---|
| Disc of 1.5° half-angle, radiance 4,000 | 1.5847, 1.5940, 1.5828 | 0 in both | 54.6 px, 56.3 px |
| Disc of 0.26° half-angle, radiance 60,000 | 0.6936, 0.6981, 0.6928 | 0 in both | 23.1 px, 67.9 px |
| Disc of 1.5° and a point light of 9 lumens | reference 2.2351, realtime 2.2270 | lamp alone: reference 0.6429, realtime 0.6388 | not measured |

## Other skies: aim the first indirect ray

Where the variance of the sky's luminance is at most 100, a camera pixel's first indirect ray brings the sky's light, and the renderer aims that ray by the sky's brightness half of the time:

1. Choose a direction from the sky table with a probability of 50% and from the surface's cosine-weighted hemisphere otherwise.
2. Trace that ray once. A ray that leaves the scene takes the sky's radiance. A ray that hits geometry samples the surface.
3. Weight the result by the reciprocal of the direction's density under the mixture of both distributions. A sky direction below the surface counts as zero.

A scene without sky light draws every direction from the cosine-weighted hemisphere. World cache updates, glossy rays and the other paths of the realtime renderer reach such a sky with rays that are drawn from the surface. [Mixture shader](../src/realtime/sky_sampling.wesl) · [Infinite area light sampling](https://pbr-book.org/4ed/Light_Sources/Infinite_Area_Lights).

**1. Start with an evenly bright sky.** Each dot is a direction chosen by the GPU. The horizontal line is the receiver’s horizon. Even a uniform sky has more draws above it because half the proposals use the surface hemisphere.

![Longitude and latitude plot of 2,500 sampled directions for a uniform sky](images/guides/sky-draws-uniform.png)

**2. Put the light in one cap.** The orange dots bunch around longitude zero when only that cap emits. The other proposals still follow the surface. Both plots show the first 2,500 draws of a seeded GPU run with a table of 128 cells per face edge, the table that the renderer had when the plots were made.

![The identical plot with sampled directions concentrated in the orange bright cap](images/guides/sky-draws-cap.png)

## Sample the sky in the reference path tracer

The reference path tracer draws one sky direction at every surface point where a path scatters, at every point where light leaves a subsurface material, and at every [irradiance probe](world-cache-audit.md#measure-the-light-at-a-point). It traces a shadow ray in that direction. The shadow ray passes panes, partial coverage and fog as the shadow ray of a light sample does. A ray whose direction comes from the surface's BSDF can leave the scene in the same direction, so the two are weighted against each other with the power heuristic (multiple importance sampling). A camera ray, a ray after a mirror reflection and a ray that has passed solid glass have no sky sample to compete with, and they take the sky's radiance whole.

The directions come from [the sky table](#the-sky-table). A scene without sky light draws no sky direction, and its sequence of random numbers is the one it had before. The path tracer draws a sky direction of its own for every sky, whatever the variance of its luminance. [Estimator](../src/scene/sky_light.wesl).

Before 2026-12-06 the reference path tracer reached the sky only when a BSDF-sampled ray left the scene. Measured on the [benchmark scenes](benchmark-scenes.md) at 1,024 samples per pixel on an Apple M5 Max:

| Scene | Sky | Pixel noise before | After | Pixels above 10 before | After | Mean luminance after / before |
|---|---|---:|---:|---:|---:|---:|
| `house` | photograph with the sun 12.9° above the horizon | 0.069 | 0.052 | 272 | 0 | 1.021 |
| `car` | photograph | 0.205 | 0.044 | 0 | 0 | 1.000 |
| `car2` | photograph | 0.093 | 0.047 | 0 | 0 | 1.000 |
| `teapot` | photograph | 0.093 | 0.028 | 0 | 0 | 1.000 |
| `teapot-full` | photograph | 0.104 | 0.036 | 8 | 8 | 1.000 |
| `material-testball` | photograph | 0.112 | 0.028 | 0 | 0 | 1.000 |
| `spaceship` | constant | 0.067 | 0.059 | 0 | 0 | 1.000 |
| `bedroom` | none | 0.108 | 0.108 | 645 | 645 | 1.000 |

- **Pixel noise** is the median, over blocks of 4 × 4 pixels, of the standard deviation of luminance inside the block divided by the block's mean. It includes the image's own detail, which is the same before and after.
- **Mean luminance** of the reference image changed by at most 0.04% in each of the 16 scenes other than `house`. In `house` the importer now keeps the sun's radiance (next paragraph), which adds 2.1%.
- The 7 sun pixels of the `house` map carry 49.7% of the irradiance on a horizontal surface. Their solid angle is 6.42 × 10⁻⁵ sr, so a cosine-distributed ray from a surface that faces the sun points at them with a probability of 1 in 48,900. Before, the image held 272 isolated pixels above 10 where the walls are below 1. Two measurements of an irradiance probe with 4,096 paths differed by more than 25% at 10.1% of the points of `house`; now they do at 0.5%.
- Cost: with 4,096 samples per pixel the survey's row takes 26 to 29 s in place of 20 to 23 s for `house` and 25 to 28 s in place of 18 to 19 s for `car`, in two alternating runs of both builds. A row also loads the scene and renders the realtime image. `bedroom`, which has no sky, takes 91 s and 91 s in one pair of runs and 85 s and 91 s in the other.

**Radiance above 65,504.** A sky cube of 16-bit floats holds values up to 65,504. The `house` map's largest value is 174,123, and the importer stored its 7 brightest pixels as 65,504, which removed 19.8% of the irradiance on a horizontal surface. The benchmark importer now divides such a map by its largest value / 65,504 (2.658 for `house`) and multiplies `SolarikSkyLight::intensity` by the same factor. The sky lookup multiplies the cube by the intensity, so both renderers read the map's own values. [Importer](../tools/reference-capture/src/scene/benchmark.rs).

Run the path tracer against a sky image with one disc:

```sh
cargo test --release --locked -p solarik-reference --bin solarik-reference \
  irradiance_probes_measure_a_disc_in_a_sky_image -- --ignored --nocapture --test-threads=1
```

For a disc of 1.5° half-angle, single probes of 4,096 paths measure 6.17 to 6.31 where the image's texels sum to 6.22. Before 2026-12-06 they measured 0 to 19.2. For a disc of the sun's size they measure 2.67 to 2.78 where the texels sum to 2.72.

## Edit the light while two cameras are running

A game can move a bright patch in its cubemap by editing the same Bevy image or writing its resident GPU texture before rendering. The scene builds [the sky table](#the-sky-table) again before either camera draws. Each camera discards its own old indirect light and denoised color on its first frame with the changed sky. A second camera can join during the edit. Setting `SolarikSkyLight::intensity` to zero or removing the image empties the distribution.

In the images below, the blue light moves from overhead to directly in front of a 50% diffuse card. The middle panels show the same game frame with the same random seed. The updated camera sees the new light immediately. Its first frame contains visible grain. With the lighting held steady, its effective center-pixel history grows to about 16 samples.

![Four matching card crops showing the overhead light, stale light in the previous renderer, the updated blue light on the edit frame, and the Cycles reference](images/guides/sky-edit.png)

The 320 × 180 Cycles reference at 512 samples measured 0.22777 in the blue channel against an analytic value of 0.22780. On the single-camera edit frame Solarik measured 0.21987 and 0.22133 with two seeds. The previous renderer measured about 0.064. Across 80 stable camera comparisons, every display code in the 30 × 30 center patch matched the previous renderer.

The scene checks the RGB texels of the resident mip once per frame. A change runs the two build passes of the table. The 242-frame edit sequence built the table seven times, including the edits made while both cameras were active. The earlier version built it 363 times. A disabled or unbound sky skips the GPU pass. [The sky table](#the-sky-table) states the time of the pass with and without a build; the times use pass-boundary timestamps.

The following frame times were measured with the earlier table of 128 cells per face edge. In full-size offscreen game frames, the first 720p comparison with two cameras measured 8.86 ms at the 99th percentile before the change and 4.77 ms after. At 1080p the two-camera result varied by run. The first comparison measured 7.43 ms before and 9.73 ms after. Alternating the two builds for each seed measured 7.36 ms before and 6.72 ms after. Each number includes 484 completed frames, including the frame that adds the second camera. The two-camera budget was 33.33 ms. Peak Metal allocation for both 1080p cameras was 1.22 GiB. Blender Cycles on the same GPU took 79.34 ms at the median to render both 1080p cameras in sequence at one path per pixel, including the two Blender render invocations. The Blender process peaked at 5.52 GiB of Metal resources.

Run the scene and check the rendered card, its camera histories and its six face probabilities on a ray-query device.

```sh
cargo test --release --locked -p solarik-reference --bin solarik-reference \
  two_cameras_observe_live_environment_edits -- --ignored --test-threads=1
```

Set `SOLARIK_SKY_CAPTURE` to an output directory to save the displayed images and linear radiance. `SOLARIK_SKY_SEED=811` reverses the camera order. The independent comparison renders in Blender’s background mode. [Cycles scene](../tools/reference-capture/validation/sky_edits_cycles.py) · [Image comparison](../tools/reference-capture/validation/compare_sky_edits.py).

## Bistro brightness

This section and the next state measurements of the first version of the mixture, made with the table of 128 cells per face edge on another machine.

Bistro frame 140, 1920 × 1080, EV100 11.74. The measured patches used 60 warm-up frames on Windows, RTX 4090, driver 591.86 and Vulkan. RR means Ray Reconstruction.

| Patch | Rectangle | Reference nits | Baseline RR EV | Sky MIS RR EV | Baseline raw EV | Sky MIS raw EV |
|---|---|---:|---:|---:|---:|---:|
| Near cobbles | 780,975,180,80 | 125.6454 | -0.014 | +0.015 | -0.101 | -0.156 |
| Right cobbles | 1700,950,180,80 | 90.3219 | +0.024 | +0.044 | -0.284 | -0.325 |

Both versions were within half a stop on these unclipped patches. Those readings compare brightness at the saved frame. Measuring convergence takes a series of frames.

## Cost

Median of the last three pass readings before capture on the same historical GPU.

| GPU pass | Baseline RR ms | Sky MIS RR ms | Baseline raw ms | Sky MIS raw ms |
|---|---:|---:|---:|---:|
| Sky CDF build | — | 0.122 | — | 0.118 |
| Diffuse indirect lighting | 14.102 | 11.947 | 2.506 | 7.348 |

Building the cumulative distribution added about 0.12 ms. The indirect pass varied enough between runs to obscure a whole-frame speed difference.

## Validation and reproduction

Run the table and the mixture on your GPU. The test prints the device name and compares 65,536 sampled directions per sky with the light expected at the surface.

```sh
cargo test --locked --test sky_table -- --ignored --nocapture
```

The dark sky reads zero. An evenly bright sky gives 3.142 from the table and 3.141 from the mixture, and a disc of 1.5° half-angle and radiance 4,000 gives 6.161 and 6.160. The test repeats the dark sky at the end to catch any light left over from the sky before.

The original comparison used the separate Bistro rig and baseline `d6c22c7`. Its commands are retained for reproducing the two measurements.

```sh
# Before building the change:
PHOTO_MODES="solari solari_raw" PHOTO_TAG=sky_baseline_140 SCENE_DIAG=1 bevy-sponza/tools/photometry.sh bistro 140
cargo build --manifest-path bevy-sponza/Cargo.toml --release --locked
PHOTO_MODES="solari solari_raw" PHOTO_TAG=sky_final_140 SCENE_DIAG=1 bevy-sponza/tools/photometry.sh bistro 140
```

Read the same two pavement rectangles from each capture. The brightness table reports the difference from the reference in exposure stops. The GPU test above runs the table and the mixture of this checkout.
