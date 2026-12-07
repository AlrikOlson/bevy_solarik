# Shadow edges of the sun and lamps

A shadow edge is as wide as the light source seen from the shadowed point: the distance from the blocker to the receiver multiplied by the light's angular diameter. The sun's disk is 0.53° (0.0093 rad) wide, so the shadow of a plate 0.6 m above a floor rises from 10% to 90% of the lit level over 3.8 mm. A light with no size casts an edge that changes from shadow to light within one pixel.

Solarik's opaque denoiser averages light over a disc of 14 pixels (settled history) or 28 pixels (new history), multiplied by the lighting cell width of up to 4 pixels. Before this change the light of the sun passed through that denoiser with the indirect light, and in the test below its shadow edges were 35 to 70 pixels wide. Now, in scenes lit by one to three point, spot or directional lights and no emissive meshes, the light of those lights skips the opaque denoiser. It is filtered only across the width of its own penumbra, the part of the shadow where the light source is partly hidden.

![Floor luminance across a plate's shadow edge: the earlier build in grey, the exact edge in thick blue and the current build in black, which follows the exact edge](images/guides/shadow-edge-profile.png)

## Where it applies

The method applies to a realtime camera with `SolarikDenoising::Spatiotemporal`, the default, in a scene whose direct light takes the analytic path: one to three `PointLight`, `SpotLight` or `DirectionalLight` entities and no emissive meshes. In other scenes the direct light still passes through the opaque denoiser, and their shadow edges keep the width of the denoiser's disc. With `SolarikDenoising::Raw` every pixel already shows its own shadow ray.

Of the [showcase videos](showcase.md), the chess focus pull and the sunlit glass use this method. The marble bust and the smoke lantern have emissive candles and do not.

## Measurements

The test scene is a rough grey floor half covered by a black plate 0.6 m above it, under a sun that shines straight down. The sky is black, so the shadowed half receives no light. The camera looks straight down from 0.45 m. The exact profile is the visible fraction of a uniform sun disk at each point of the floor, averaged over the width of each pixel. Each rendered profile is the mean of the middle half of the rows over 16 frames, after 32 frames to settle.

| Case | Before | Now | Exact |
| --- | ---: | ---: | ---: |
| Point sun, 8° view at 384 × 192 (0.33 mm per pixel) | 68.95 px | 0.80 px | 0.80 px |
| Real sun disk, 8° view at 384 × 192 | 69.96 px | 11.91 px | 11.75 px |
| Point sun, 60° view at 1920 × 1080 (0.48 mm per pixel) | 35.57 px | 0.80 px | 0.80 px |
| Real sun disk, 60° view at 1920 × 1080 | 36.38 px | 8.23 px | 8.05 px |

The table gives the 10–90% width: the distance across the edge between 10% and 90% of the lit level. A hard step averaged over one pixel has a 10–90% width of 0.8 px. The largest difference between the rendered and the exact profile is 0.015 of the lit level with the real sun at 0.33 mm per pixel and 0.018 at 1920 × 1080. The standard deviation of single frames on the lit floor is 0.00%.

In the [subsurface comparison with Blender Cycles](subsurface.md#accuracy-against-blender-cycles), the slab with a specular layer, lit from above, now passes with the denoiser on. Before this change the light carried into the shadow exceeded Cycles by 49.7% in red, 98.2% in green and 301% in blue, because the opaque denoiser averaged the specular layer's light across the shadow edge. Now the differences are +2.9%, +3.3% and +1.2%, within the 5% limit.

Noise in the chess focus pull at 1920 × 1080: two stills rendered with different random seeds at the same time differ only by sampling noise. The table gives the root-mean-square of their difference divided by √2, as a fraction of the mean luminance. Pixel-scale noise is the part left after subtracting the 5 × 5 pixel mean of the difference.

| Time in the video | Noise before | Noise now | Pixel-scale before | Pixel-scale now |
| --- | ---: | ---: | ---: | ---: |
| 2 s | 2.31% | 2.29% | 1.74% | 1.73% |
| 5 s | 2.62% | 1.83% | 0.62% | 0.55% |
| 8 s | 1.93% | 1.46% | 1.12% | 0.84% |

In the sun-fence replay the sun turns over a picket fence by 1 degree per frame, jumps by 90 degrees, switches off and switches on ([commands and definitions](reference-capture.md#noise-and-lag-of-a-moving-light)). At 640 × 360, against per-frame references of 512 samples per pixel, frames 10 to 59, as a fraction of each region's mean reference luminance:

| Region | Error before | Error now | Noise before | Noise now | Flicker before | Flicker now | Bias before | Bias now |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Floor | 8.8% | 5.8% | 7.3% | 4.7% | 3.4% | 3.5% | 2.6% | 2.0% |
| Fence | 15.8% | 12.1% | 11.8% | 8.9% | 3.6% | 4.1% | 5.3% | 4.3% |
| Matte sphere | 6.1% | 4.1% | 4.4% | 3.6% | 2.4% | 2.6% | 2.7% | 1.2% |
| Polished sphere | 103.9% | 103.8% | 71.2% | 71.2% | 40.6% | 40.8% | 27.0% | 26.5% |

The moving shadow edges no longer lag as wide blurred bands, so the error, the noise and the bias fell. The flicker, the part of the noise that changes from one frame to the next, rose by 0.1 to 0.5 points: while the sun moves, the history keeps at most 4 frames, and inside a penumbra each pixel's shadow ray is either blocked or not. In the 8 frames after the sun jumps or switches on, every region's error is lower than before; for example the floor's error in the first frame after the jump is 8.9% instead of 20.8%. After the sun switches off no light remains. The polished sphere's error comes from its mirror reflection, which this method does not change.

## Cost

Measured on an Apple M5 Max at 1920 × 1080:

| Scene | Before | Now |
| --- | ---: | ---: |
| Sun-fence, lighting GPU time, median | 2.05 ms | 2.60 to 2.66 ms |
| Sun-fence, whole frame, median | 4.58 to 4.68 ms | 5.18 to 5.26 ms |
| Chess focus pull, whole frame, median | 23.41 ms | 23.85 to 23.88 ms |

Of the added 0.55 to 0.61 ms of lighting time in the sun-fence scene, the shadow ray of every pixel takes about 0.26 ms, the shading and storage of every pixel about 0.17 ms, and the resolve pass about 0.15 ms. These parts were measured by timing builds in which one part returns without work. Before this change the direct light traced one shadow ray per lighting cell of 2 × 2 to 4 × 4 pixels.

A view creates the textures the first time it runs the opaque denoiser: 48 bytes per pixel, 100 MB at 1920 × 1080. They hold one sample per pixel and two alternating histories.

## How it works

1. **Sample.** For every camera pixel, a compute pass evaluates each light at its centre without shadows. This is the unshadowed light U. It then traces one shadow ray per light towards a random point of the light's disk. Per colour channel it stores the ratio r of the shaded light to U, and the penumbra width that the blocker would cast: the distance from the surface to the blocker multiplied by the light's angular diameter.
2. **Shade at the centre where the light is small.** The ratio contains only the shadow when the BRDF, the function that gives how much light the surface reflects towards the camera, changes little across the light. Evaluating a GGX lobe of width α at the light centre instead of averaging it over a light of angular radius ρ is wrong by at most ρ² / (8α²). That is 0.53% for the sun at the smallest α the pass shades, 0.0225; a diffuse surface counts as α = 1. For lights where this bound is at most 1%, U is the shaded value and r is the transmission of the shadow ray: 0 or 1 for an opaque blocker, the colour of the glass for a transmissive one. A larger sphere light near a glossy surface keeps the sampled shading in r, and the pixel is marked as noisy for reasons other than shadows.
3. **Filter across the penumbra only.** After the opaque denoiser, a resolve pass takes the widest penumbra near the pixel in pixels, from the 3 × 3 neighbours and from the history. It averages r over a disc of radius 0.2 times that width, at most 12 pixels, with 12 samples. Only samples on the pixel's plane and with a normal within 25.8° count. A disc of 0.2 times the penumbra width widens the 10–90% rise of a uniform disk light by 3.7%. A light with no size casts no penumbra, so its edge keeps the resolution of one pixel.
4. **Keep a history.** The resolve blends the filtered r with up to 16 earlier frames, reprojected with the motion vectors. A frame in which a light or an object changes keeps at most 4 frames, scaled by the measured [confidence of the light change](temporal-response.md#history-through-light-and-object-changes). Where no penumbra of 1 pixel or more and no noisy pixel is near, every sample is exact, and the history is first clamped to the range of r over the 3 × 3 pixels: a moving hard shadow edge leaves no trail. In a penumbra a clamp would pull the average towards full light or full shadow, because the range of a few 0-or-1 samples often excludes their mean. That clamp made the earlier version's sun penumbras too narrow: its profile differed from the exact one by 0.073 of the lit level.
5. **Add.** The resolve adds U times r to the image.

[Sample pass](../src/realtime/restir_di.wesl) · [Resolve pass](../src/realtime/direct_light.wesl) · [Light centres and penumbra widths](../src/realtime/analytic_direct.wesl)

## Limits

- **Scenes with emissive meshes.** Their direct light, including the light of their point and directional lights, still passes through the opaque denoiser.
- **A sky image that is sampled as a light.** The light of a sky image with a sun passes through the opaque denoiser ([a sky with concentrated light is a light](sky-sampling.md#a-sky-with-concentrated-light-is-a-light)). One to three analytic lights in the same scene keep the method of this page. For a disc of the sun's size in a sky image, 0.6 m above a floor, the realtime edge rises from 10% to 90% over 67.9 pixels where the reference path tracer's rises over 23.1 pixels; for a disc of 1.5° half-angle the widths are 56.3 and 54.6 pixels. The `shadow_edge` test command below also runs these two cases.
- **Cost.** The method adds 0.55 to 0.61 ms of lighting time at 1920 × 1080 in the sun-fence scene, more than the 0.3 ms that was its target. One shadow ray per pixel per light is the largest part. Tracing one ray per 2 × 2 pixels where the previous frame saw no shadow edge would lower it.
- **Wide penumbrae.** The filter radius stops at 12 pixels. A penumbra wider than 60 pixels is averaged over 12 pixels and its noise falls only through the history.
- **Large lights on glossy surfaces.** A sphere light larger than the bound in step 2 keeps its shading noise in r, and outside a penumbra r is not filtered across pixels, so its highlight is averaged only over the history.
- **Memory.** 48 bytes per pixel, 100 MB at 1920 × 1080.

## Reproduce

```sh
cargo test --release -p solarik-reference --bins shadow_edge -- --ignored --nocapture
```

`SOLARIK_SHADOW_CAPTURE=DIRECTORY` also writes the averaged image of each case as a scene-linear EXR. `SOLARIK_SHADOW_CASE=shadow-edge-sun-wide` runs one case.

The chess stills take a `--seed` option:

```sh
cargo run --release --locked -p solarik-reference --features showcase --example showcase -- \
  tools/reference-capture/showcase/chess-focus.json target/showcase/assets target/chess-seed-1 --at 5 --seed 1
```
