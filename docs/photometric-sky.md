# Draw a sky from measured brightness

A sky image gives each viewing direction a radiance. A catalogue gives individual sources a position or direction and a flux. Both appear behind opaque geometry. To light the surfaces in the scene, also supply an environment to the lighting renderer. [Lighting a scene](lighting.md#let-the-sky-light-the-scene).

## Add an image to a camera

Install `RadianceSkyPlugin`. Pass an equirectangular RGBA32Float image with linear RGB in cd/m² and no baked exposure. Here the first image supplies the background. The second adds a scalar measurement with a supplied RGB conversion.

```rust
use bevy::prelude::*;
use bevy_solarik::radiance_sky::{RadianceLayer, RadianceSky, RadianceSkyLayers};

fn set_background(world: &mut World, camera: Entity, sky: Handle<Image>, field: Handle<Image>) {
    world.entity_mut(camera).insert((
        RadianceSky(sky),
        RadianceSkyLayers(vec![RadianceLayer::scalar(field, Vec3::new(1.0, 0.2, 0.1))]),
    ));
}
```

The conversion vector is an example. Supply the physical calibration for your field. Longitude starts at +X and increases toward −Z. The image top is +Y. Layers add in HDR before atmospheric attenuation.

## Supply catalogue points

| Field | Meaning |
| --- | --- |
| `PointSky.points` | Shared immutable `Arc<Vec<PhotometricPoint>>`. Install `PointSkyPlugin`. |
| `position.xyz` and `observer` | Positions in the same length unit. For a direction-only measurement, translation of the observer is ignored. |
| `position.w` | Lux at one distance unit. A positioned source falls off with inverse distance squared. |
| `colour.xyz` and `.w` | Linear RGB normalized to unit photopic luminance. Set `w` to 0 for a position or 1 for a direction. |

An unresolved point spreads over a normalized 9 × 9 footprint. Offscreen and depth-occluded samples contribute no flux. The accumulation buffer costs 12 bytes per output pixel. Half-float output clips above 65,000.

**1. Draw the diffuse field.** A smooth diagonal band comes from a known input texture in cd/m². This calibration sky uses a generated field.

![A smooth violet band crossing a dark calibration sky](images/guides/photometry-field.png)

**2. Add nine catalogue directions.** The small spots now sit on top of the same band. No change to the field texture was needed.

![Nine compact white point sources over the same violet band](images/guides/photometry-catalogue.png)

## Check seams, overlap and occlusion

```sh
cargo test --locked --test radiance_sky --test point_sky -- --include-ignored --test-threads=1
```

The GPU tests compare a sampled sky with a CPU reference at the seam and poles. Point-source tests check overlapping flux, inverse-square falloff and foreground occlusion.
