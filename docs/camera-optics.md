# Let a camera adapt to a bright window

When a camera turns from a dim room toward a window, its exposure can take time to catch up. Install `CameraOpticsPlugin` after Bevy’s render plugins. Attach the meter to the HDR perspective camera you want to adapt.

## Set the response

```rust
use bevy::prelude::*;
use bevy_solarik::optics::CameraOptics;

fn set_window_exposure(world: &mut World, camera: Entity) {
    world.entity_mut(camera).insert(CameraOptics {
        brighten_speed: 1.0,
        darken_speed: 4.0,
        compensation: 0.0,
        ..default()
    });
}
```

The example permits up to one stop per second when the room needs to brighten and four when the window needs to darken. Positive compensation brightens the image. Manual mode takes effect immediately.

**1. Start at manual EV100 0.** The bright window washes out much of the area between the vertical bars. The dark panel on the left is still readable.

![A bright window behind dark bars and a brown panel](images/guides/optics-manual.png)

**2. Let the meter settle.** With automatic exposure enabled, the window turns brown-grey and the panel on the left falls into shadow. Scattering is off in both captures.

![The same barred window after adaptation, with a much darker foreground panel](images/guides/optics-adapted.png)

## Understand the meter

The meter removes Bevy’s pre-exposure and reads scene-linear luminance. At ISO 100 it uses `EV100 = log₂(8 × luminance in cd/m²)`. A 64 × 64 grid covers the central half of the sensor. A small centre spot keeps a bright source under the aim from falling between samples. [Meter calibration](https://sekonic.com/faqs/).

Automatic exposure defaults to EV −6 through 20. A sudden cut can start fresh via the component’s `reset` token.

## Set the scatter footprint

By default the lens redistributes 1% of the light with a 0.1° Gaussian spread before tone mapping. Energy below the sensor ceiling is conserved, including at the image boundary. Full-target perspective views support footprints up to 32 pixels. The half-float input clamps at 65,000. [Optical model](https://wulixb.iphy.ac.cn/en/article/cstr/32037.14.aps.66.044201).

## Inspect what the GPU saw

Add `OpticsReadback` to the camera whose exposure you want to inspect. The twelve floats contain adapted EV, target EV, metered luminance, valid count, auto/manual state, manual EV, centre input luminance, pre-exposure and centre output RGBA. Use a fresh destination after a camera transition.

For external display effects, order systems in `CameraOpticsSystems::ExternalDisplayEffects`. Solarik restores the physical background where depth and its neighbourhood show open sky.

```sh
cargo test --locked --test camera_optics --test background_radiometry -- --include-ignored --test-threads=1
```
