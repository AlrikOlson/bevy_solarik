# Sample a small bright patch of sky

If only a small piece of the sky is bright, a random direction above a surface rarely finds it. For the first realtime indirect bounce, Solarik chooses equally often between two ways of aiming the ray.

## Follow one sky ray

1. Choose a direction from the cubemap’s brightness distribution or from the surface’s cosine-weighted hemisphere.
2. Trace that ray once. An escaping ray sees the cubemap. A ray that hits geometry samples the surface.
3. Weight the result by the probability under the mixture. A sky draw below the surface counts as zero.

When the cubemap contains no light, Solarik samples directions by the cosine of the angle to the surface normal. The per-view distribution uses 396,288 bytes and 6 × 128 × 128 cells. This affects the first realtime GI bounce. Other paths retain their existing sky sampling. [Infinite area light sampling](https://pbr-book.org/4ed/Light_Sources/Infinite_Area_Lights).

**1. Start with an evenly bright sky.** Each dot is a direction chosen by the GPU. The horizontal line is the receiver’s horizon. Even a uniform sky has more draws above it because half the proposals use the surface hemisphere.

![Longitude and latitude plot of 2,500 sampled directions for a uniform sky](images/guides/sky-draws-uniform.png)

**2. Put the light in one cap.** The orange dots bunch around longitude zero when only that cap emits. The other proposals still follow the surface. Both plots show the first 2,500 draws from the same seeded fixture.

![The identical plot with sampled directions concentrated in the orange bright cap](images/guides/sky-draws-cap.png)

## Brightness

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
