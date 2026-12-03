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
