# How Solarik chooses a light to sample

A small, bright emitter can matter more than many dim ones. Solarik gives brighter and larger sources a higher chance of being sampled, then divides each contribution by its selection probability. The expected brightness stays the same.

## Read a two-light example

Imagine two emitters whose power estimates are 1 and 9. Out of ten draws, expect roughly one from the first and nine from the second. The actual contribution also depends on visibility, angle and distance.

The CPU builds a Walker alias table each frame. Triangle area follows instance scale, and the area of a double-sided material counts twice because both of its faces emit. Points use emitted power, spots include their cone, and directional lights use a nominal 1 m² collection area. For a textured emitter, this estimate uses the material’s emission colour and area. The brightness pattern in the texture can differ from that estimate. [Power sampler](https://www.pbr-book.org/4ed/Light_Sources/Light_Sampling) · [Alias construction](https://pbr-book.org/4ed/Sampling_Algorithms/The_Alias_Method).

**1. Give two panels different power.** These equal-area panels share one view. The right panel emits nine times the radiance of the left.

![Two equal rectangular emitters, with the right one brighter](images/guides/emitters-pair.png)

**2. Count the selections.** With weights 1 and 9, a seeded run of the production alias table chose the dim source 1,019 times in 10,000 draws. These are selection counts before visibility and shading.

![Bar chart showing 1,019 selections for the dim panel and 8,981 for the bright one](images/guides/emitter-draws.png)

## Mean brightness

Bistro frame 140, 1920 × 1080, EV100 11.74. The September 6, 2026 run used an RTX 4090 with Vulkan and Bevy 0.19.1. The comparison reference is the **uniform 8,192-frame** capture. Regions are in pixels from the upper left.

| Patch | Rectangle | Uniform 8192, nits | Uniform 512, EV difference | Power 512, EV difference | Power 8192, EV difference |
|---|---|---:|---:|---:|---:|
| Near cobbles | 780,975,180,80 | 124.697 | -0.038 | +0.023 | +0.011 |
| Right cobbles | 1700,950,180,80 | 90.950 | -0.046 | +0.012 | -0.010 |
| Facade | 1220,150,120,80 | 325.507 | -0.020 | -0.009 | +0.001 |

Both samplers reached the 0.2-stop target on the cobbles at 512 warm-up frames. In this rig the saved frame adds one sample. At 512 warm-ups, the diagnostic reported 513 samples per pixel.

## Noise and runtime

Here the reference changes to **power-weighted, 8,192 frames**. Relative RMSE is the root-mean-square luminance error divided by the patch’s reference mean.

| Patch | Uniform 512 RMSE | Power 512 RMSE | Raw realtime uniform | Raw realtime power |
|---|---:|---:|---:|---:|
| Near cobbles | 2.112 | 1.350 | 0.381 | 0.383 |
| Right cobbles | 2.404 | 1.535 | 0.481 | 0.481 |
| Facade | 1.176 | 0.726 | 1.227 | 1.228 |

The progressive estimate reduced cobblestone noise by about 36–38%. Raw realtime changed little. Each configuration was captured once, so this result gives no general convergence rate.

## Reproducing

These are commands for the separate Bistro measurement rig. Start from the uniform baseline `a80cc2a`, then rebuild with weighted sampling for the second set.

```bash
PHOTO_MODES=pathtracer PT_SPP=8192 PHOTO_TAG=uniform_8192_140 bevy-sponza/tools/photometry.sh bistro 140
PHOTO_MODES="pathtracer solari_raw" PT_SPP=512 PHOTO_TAG=uniform_512_140 SCENE_DIAG=1 bevy-sponza/tools/photometry.sh bistro 140
# Rebuild the rig after applying the change, then:
PHOTO_MODES="pathtracer solari_raw" PT_SPP=512 PHOTO_TAG=power_512_140 SCENE_DIAG=1 bevy-sponza/tools/photometry.sh bistro 140
PHOTO_MODES=pathtracer PT_SPP=8192 PHOTO_TAG=power_8192_140 bevy-sponza/tools/photometry.sh bistro 140
PHOTO_MODES=pathtracer PT_SPP=512 PHOTO_TAG=sample_count_140 SOLARIK_PATHTRACER_DEBUG_SAMPLE_COUNT=1 bevy-sponza/tools/photometry.sh bistro 140
```

For a capture available in this checkout, compare the two renderers on the [drafting desk](reference-capture.md#drafting-lamp).
