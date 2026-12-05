# Why a room can stay bright after sunset

In the Bistro sunset, the pavement stayed bright after the sun had stopped moving. Two histories still held daylight. The same test also shows how much a real lighting change can differ from a camera cut.

## Move continuously or cut

Let exposure and lighting evolve normally during a sunset. When the player teleports or cuts to another room, clear the realtime camera’s history once. Solarik clears the flag after extraction.

```rust
use bevy::prelude::*;
use bevy_solarik::prelude::SolarikLighting;

fn reset_after_cut(world: &mut World, camera: Entity) {
    if let Some(mut lighting) = world.get_mut::<SolarikLighting>(camera) {
        lighting.reset = true;
    }
}
```

Indirect samples now expire after 16 temporal transfers. The world cache adjusts its blending to how often it refreshes a cell, targeting a 16-frame time constant. A rarely visited cell and the denoiser can take longer to settle.

**1. Follow a hard cut frame by frame.** Read the dressing-room strip from left to right. The mirrors are lit, then all emitters switch off with a history reset. Look for the moment the lamp reflections disappear. The mirrors stay dark in the following frame.

![Three successive frames of dressing-room mirrors losing their lamp reflections when the lights switch off](images/guides/room-light-cut.png)

**2. For a sunset, capture a settled night control.** Hold the sun at −14° and compare the pavement and facade against the end of the moving sunset described below. This image shows the fixed night control.

![The fixed Bistro night view with illuminated pavement and a darker cafe facade](images/guides/night-control.png)

## History through light and object changes

Earlier versions cleared the lighting history of the whole image in every frame in which any light changed or any object moved or changed shape. In the studio replay the bust's jaw moves in every frame, so no pixel kept any history there.

Solarik now measures how much the direct light changed at each 3 × 3 pixel block and shortens each history according to that measurement. A light change, or an object change whose region has a known radius, starts the measurement for that frame and the 7 frames after it. Other changes, such as the sky, fog or a camera cut with `SolarikLighting::reset`, still clear the history.

1. **Measure.** The direct light pass stores the luminance of each pixel's direct light. In the next frame, for each block, the gradient pass takes the pixel with the largest stored luminance, follows its motion vector to the current surface, and shades the same light sample again with the current lights, geometry and shadow ray. The difference of the two values and the larger value are the block's gradient. For a subsurface material, whose diffuse light leaves at other points, the pass measures the light that arrives at the surface, weighted by its base colour.
2. **Filter.** Four passes average each block's gradient with its 8 neighbours at spacings of 1, 2, 4 and 8 blocks.
3. **Convert.** The confidence of a block is (1 − change / (luminance + 2⁻¹²))⁸: 1 when nothing changed, 0.43 for a 10% change. A lower confidence applies at once. A higher confidence rises with weight 0.571 per frame, so it returns from 0 to 0.985 in 5 frames. The method follows A-SVGF (Schied et al., HPG 2018) and the RTXDI sample application.

Each history uses the confidence of its pixel:

| History | Before | Now |
| --- | --- | --- |
| Direct light samples | Cleared | Kept; each kept sample is shaded again with the current scene |
| Indirect light samples | Cleared | Weight multiplied by the confidence |
| Opaque denoiser | Cleared | Weight multiplied by the confidence; the filter radius returns to 28 pixels below confidence 0.5 |
| Subsurface light | At most 8 frames in a frame with a change | At most 1 + 7 × confidence frames in a frame with a change; the filter widens to 6 pixels as the kept history falls below 4 frames |
| World cache | Cleared | New samples replace at least the fraction of the view's direct light that changed. At 50% or more, for example when the only light switches off, every cell loses its light and keeps its position |

### Measurements

Both replays ran at 640 × 360 on an Apple M5 Max and were compared with per-frame references of 512 (sun-fence) and 1024 (studio) samples per pixel, frames 10 to 59 and 10 to 79. Values are divided by each region's mean reference luminance. Noise is the temporal standard deviation of the difference from the reference. Flicker is the part of it that changes from one frame to the next. [Commands and definitions](reference-capture.md#noise-and-lag-of-a-moving-light).

| Region | Noise before | Noise now | Flicker before | Flicker now |
| --- | ---: | ---: | ---: | ---: |
| Sun-fence floor | 14.6% | 7.3% | 12.4% | 3.4% |
| Sun-fence fence | 15.4% | 11.8% | 10.6% | 3.6% |
| Sun-fence matte sphere | 11.8% | 4.5% | 11.6% | 2.5% |
| Studio face | 58.4% | 46.7% | 15.1% | 13.9% |
| Studio candle | 53.9% | 48.0% | 14.9% | 12.9% |
| Studio marble | 78.6% | 41.2% | 14.3% | 15.5% |
| Studio floor | 34.8% | 30.3% | 19.4% | 10.8% |

After the sun jumps 90 degrees, switches off or switches on, every sun-fence region returns to its steady error within 2 frames. After it switches off, no light remains: 0.0% of the last lit luminance in every region from the first dark frame.

At 1920 × 1080 the studio replay's median lighting GPU time over frames 8 to 120 rose by 0.28 ms, from 6.45 ms to 6.73 ms, in one session that ran the new build, the earlier build and the new build again. An earlier session, with each build run twice, measured 6.95 ms and 7.28 ms, an increase of 0.33 ms; the absolute times differ between sessions by up to 0.5 ms. The measurement uses 14.8 MB per 1080p view: 4 bytes per pixel and 28 bytes per block.

### Limits

- **Moving shadow edges.** In these measurements most of the fence's noise was the lag of its blurred shadow edges, which move 1 degree per frame. Sun shadows in scenes without emissive meshes now skip the opaque denoiser, and the fence's noise fell from 11.8% to 8.9% ([shadow edges](shadow-edges.md#measurements)). Scenes with emissive meshes keep the blurred edges.
- **Subsurface noise.** On the face and candle, the noise at the scale of single pixels barely changed (face 32.7% before, 34.2% now; candle 45.3% before, 44.3% now): it is the variance of one subsurface walk per pixel averaged over at most 8 frames. A 32-frame history lowered it but lagged the moving light; the face's error averaged over the replay rose from 23% to 75% of its mean luminance.
- **Indirect-only changes.** The measurement sees direct light only. A change that alters only bounced light is not measured: for example, an object outside the view that moves between a lamp and a wall, when the view sees only the light that the wall reflects.
- **One value for the world cache.** The world cache uses one changed fraction for the whole view, so a local change refreshes all cells at that rate.

## Earlier Bistro capture protocol

The sun moved from 5° to −14° over 240 frames, then stayed there for 240 frames. The camera stayed at `(4, 1.6, 12)` looking at `(−3, 3, −3)` with a 50° vertical field of view. A separate night run supplied the control.

These are mean errors during the first 32 frames after the sun stopped.

| Region | Before | After |
| --- | ---: | ---: |
| Pavement | +19.8% | -1.0% |
| Shaded facade | +14.0% | -1.3% |
| Cafe wall | +3.8% | +3.7% |

The pavement and facade tracked the night control more closely. The cafe wall showed little change. The 640 × 360 raw PNGs include clipped bright samples. They measure displayed energy.

## Refreshed README night control

The later README illustration holds the sun at −14° for the whole run. The September 7 image used 4,096 warm-up frames at 1280 × 720 with Ray Reconstruction. Use the moving protocol above to measure response time. [Night capture history](readme-captures.md).

## Regression tests

```sh
cargo test --locked --test cache_history --test gi_history --test gi_shadow -- --ignored --test-threads=1
```

The GPU fixtures preserve sample age through spatial reuse and check that a daylight impulse decays. At update probabilities from one to one-eighth, the cache control allows less than 2% expected residual at 64 frames.
