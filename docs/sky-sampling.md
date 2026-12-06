# Sample a small bright patch of sky

If only a small piece of the sky is bright, a random direction above a surface rarely finds it. For the first realtime indirect bounce, Solarik chooses equally often between two ways of aiming the ray.

## Follow one sky ray

1. Choose a direction from the cubemap’s brightness distribution or from the surface’s cosine-weighted hemisphere.
2. Trace that ray once. An escaping ray sees the cubemap. A ray that hits geometry samples the surface.
3. Weight the result by the probability under the mixture. A sky draw below the surface counts as zero.

When the cubemap contains no light, Solarik samples directions by the cosine of the angle to the surface normal. All realtime cameras share the scene’s 396,288-byte distribution over 6 × 128 × 128 cells. This affects the first realtime GI bounce. The reference path tracer samples the sky with its own table ([below](#sample-the-sky-in-the-reference-path-tracer)). Other realtime paths reach the sky only with rays that are sampled from the surface. [Infinite area light sampling](https://pbr-book.org/4ed/Light_Sources/Infinite_Area_Lights).

**1. Start with an evenly bright sky.** Each dot is a direction chosen by the GPU. The horizontal line is the receiver’s horizon. Even a uniform sky has more draws above it because half the proposals use the surface hemisphere.

![Longitude and latitude plot of 2,500 sampled directions for a uniform sky](images/guides/sky-draws-uniform.png)

**2. Put the light in one cap.** The orange dots bunch around longitude zero when only that cap emits. The other proposals still follow the surface. Both plots show the first 2,500 draws from the same seeded fixture.

![The identical plot with sampled directions concentrated in the orange bright cap](images/guides/sky-draws-cap.png)

## Sample the sky in the reference path tracer

The reference path tracer draws one sky direction at every surface point where a path scatters, at every point where light leaves a subsurface material, and at every [irradiance probe](world-cache-audit.md#measure-the-light-at-a-point). It traces a shadow ray in that direction. The shadow ray passes panes, partial coverage and fog as the shadow ray of a light sample does. A ray whose direction comes from the surface's BSDF can leave the scene in the same direction, so the two are weighted against each other with the power heuristic (multiple importance sampling). A camera ray, a ray after a mirror reflection and a ray that has passed solid glass have no sky sample to compete with, and they take the sky's radiance whole.

The directions come from a table with one cell per texel of the sky's cube image, and at most 1,024 cells per face edge. A cell's mass is the mean luminance of the sky inside the cell times the cell's solid angle. The cube lookup interpolates between texels, so the build sums 2 × 2 taps at the quarter points of each texel, which gives the exact mean of that interpolation over the texel. The table takes 6.0 MiB for a cube of 512 texels per face edge and 24.0 MiB for 1,024. The scene builds it on the GPU when the sky's image, sampler or intensity changes, and when a reference camera starts a new estimate. A scene without sky light draws no sky direction, and its sequence of random numbers is the one it had before. [Table shader](../src/scene/sky_table.wesl) · [Table owner](../src/scene/sky_table.rs).

The realtime table for the first indirect bounce, described above, has 128 cells per face edge, and a cell's mass is one sample at the cell's centre. The realtime renderer does not use the new table.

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

Run the table's shader on your GPU with skies whose irradiance is known in closed form. The test prints the measured and the expected values:

```sh
cargo test --locked --test sky_table -- --ignored --nocapture
```

A uniform sky of radiance 1 gives 3.14159, and a disc of 1.5° half-angle and radiance 4,000 gives 6.161 with a largest single sample of 9.2. Run the path tracer against a sky image with the same disc:

```sh
cargo test --release --locked -p solarik-reference --bin solarik-reference \
  irradiance_probes_measure_a_disc_in_a_sky_image -- --ignored --nocapture --test-threads=1
```

Single probes of 4,096 paths measure 6.17 to 6.31 where the image's texels sum to 6.22. Before 2026-12-06 they measured 0 to 19.2.

## Edit the light while two cameras are running

A game can move a bright patch in its cubemap by editing the same Bevy image or writing its resident GPU texture before rendering. The scene publishes the new direction probabilities before either camera draws. Each camera discards its own old indirect light and denoised color on its first frame with the changed sky. A second camera can join during the edit. Setting `SolarikSkyLight::intensity` to zero or removing the image empties the distribution.

In the images below, the blue light moves from overhead to directly in front of a 50% diffuse card. The middle panels show the same game frame with the same random seed. The updated camera sees the new light immediately. Its first frame contains visible grain. With the lighting held steady, its effective center-pixel history grows to about 16 samples.

![Four matching card crops showing the overhead light, stale light in the previous renderer, the updated blue light on the edit frame, and the Cycles reference](images/guides/sky-edit.png)

The 320 × 180 Cycles reference at 512 samples measured 0.22777 in the blue channel against an analytic value of 0.22780. On the single-camera edit frame Solarik measured 0.21987 and 0.22133 with two seeds. The previous renderer measured about 0.064. Across 80 stable camera comparisons, every display code in the 30 × 30 center patch matched the previous renderer.

The scene checks the RGB texels of the resident mip once per active frame. A change triggers the two sampling-table kernels. The 242-frame edit sequence built the table seven times, including the edits made while both cameras were active. The earlier version built it 363 times. A disabled or unbound sky skips the GPU pass. On an Apple M5 Max, the unchanged 8 × 8 source took 0.014–0.031 ms at the median. Source size matters. For 256, 1024 and 2048 texels per face edge, the measured stage medians were 0.044, 0.151 and 0.347 ms. These stage measurements use pass-boundary timestamps.

In full-size offscreen game frames, the first 720p comparison with two cameras measured 8.86 ms at the 99th percentile before the change and 4.77 ms after. At 1080p the two-camera result varied by run. The first comparison measured 7.43 ms before and 9.73 ms after. Alternating the two builds for each seed measured 7.36 ms before and 6.72 ms after. Each number includes 484 completed frames, including the frame that adds the second camera. The two-camera budget was 33.33 ms. Peak Metal allocation for both 1080p cameras was 1.22 GiB. Blender Cycles on the same GPU took 79.34 ms at the median to render both 1080p cameras in sequence at one path per pixel, including the two Blender render invocations. The Blender process peaked at 5.52 GiB of Metal resources.

Run the scene and check the rendered card, its camera histories and its six face probabilities on a ray-query device.

```sh
cargo test --release --locked -p solarik-reference --bin solarik-reference \
  two_cameras_observe_live_environment_edits -- --ignored --test-threads=1
```

Set `SOLARIK_SKY_CAPTURE` to an output directory to save the displayed images and linear radiance. `SOLARIK_SKY_SEED=811` reverses the camera order. The independent comparison renders in Blender’s background mode. [Cycles scene](../tools/reference-capture/validation/sky_edits_cycles.py) · [Image comparison](../tools/reference-capture/validation/compare_sky_edits.py).

## Bistro brightness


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

Run the sampler on your GPU. It prints the device name and compares 65,536 sampled directions per sky with the light expected at the surface.

```sh
cargo test --locked --test sky_sampling -- --ignored --nocapture
```

The dark sky should read zero. An evenly bright sky gives about 3.14, and a bright cap on an otherwise dark sky gives about 12.28. The test repeats the dark sky at the end to catch any light left over from the previous frame.

The original comparison used the separate Bistro rig and baseline `d6c22c7`. Its commands are retained for reproducing the two measurements.

```sh
# Before building the change:
PHOTO_MODES="solari solari_raw" PHOTO_TAG=sky_baseline_140 SCENE_DIAG=1 bevy-sponza/tools/photometry.sh bistro 140
cargo build --manifest-path bevy-sponza/Cargo.toml --release --locked
PHOTO_MODES="solari solari_raw" PHOTO_TAG=sky_final_140 SCENE_DIAG=1 bevy-sponza/tools/photometry.sh bistro 140
```

Read the same two pavement rectangles from each capture. The brightness table reports the difference from the reference in exposure stops. The GPU fixture above exercises the sampler from this checkout.
