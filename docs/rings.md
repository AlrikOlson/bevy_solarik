# Give a planet a ring and a matching shadow

Build one radial profile for the ring. Use it both for the ring in the camera and for the shadow that falls on nearby surfaces. Solarik installs `RingPlugin` with its ray-tracing scene plugin.

## Place the same ring in both coordinate frames

Pass a `RingData` whose centre is relative to the scene’s render origin. This example converts its centre to camera-relative coordinates for display. For large world positions, perform the original world-to-origin and world-to-camera subtractions in f64 before packing.

```rust
use bevy::prelude::*;
use bevy_solarik::rings::{RingData, RingShadow, RingView};

fn show_ring(world: &mut World, camera: Entity, shadow: RingData, camera_relative_centre: Vec3) {
    let mut view = shadow.clone();
    view.p.centre = camera_relative_centre.extend(shadow.p.centre.w);
    world.insert_resource(RingShadow(shadow));
    world.entity_mut(camera).insert(RingView(view));
}
```

The centre’s `w` is half-thickness in metres. Zero disables the ring. Supply orthogonal unit vectors for the plane normal and in-plane axis.

## Fill the radial profile

| Input | What it means |
| --- | --- |
| `normal.w`, `axis.w` | Inner and outer radius in metres. |
| `planet.w`, `profile.x` | Radius of the first sample and uniform radial spacing in metres. The shader uses a minimum spacing of 1 m. |
| Each `samples` element | Normal optical depth, particle albedo (0–1), phase asymmetry (−1 to 1, exclusive), padding. |
| `irradiance.w`, `profile.z` | Enable the planet’s shadow on the ring and the ring’s shadow on surfaces, respectively. |

The finite annulus clips the ray at the rim, the central hole and the top or bottom of the layer. Single scattering with Beer–Lambert transmission describes the light along each crossed cell. Dense wakes and multiple scattering need a different model. [Ring photometry](https://www.sciencedirect.com/science/article/pii/S0019103513001681).

**1. Open up the view.** At a 50° tilt, follow the dark radial gap around the blue foreground sphere. The rear part of the ring disappears behind it.

![A banded annulus seen obliquely around a blue sphere](images/guides/ring-open.png)

**2. Tilt the ring to 78°.** The same gap narrows into an ellipse. The foreground arc crosses the sphere. The radial samples and camera stayed fixed.

![The ring appears much thinner and crosses in front of the lower part of the sphere](images/guides/ring-grazing.png)

## See the shadow on a surface

These close-ups leave the visible ring out of the camera. That makes the light reaching the sphere easier to compare. The sphere, directional source and camera are identical in both frames.

**1. Start with the lit sphere.** At this sun angle the lower edge remains blue-grey. The ring shadow flag is zero.

![A pale blue sphere with a continuous lit lower edge](images/guides/ring-lit.png)

**2. Enable the ring shadow.** Set `profile.z` to 1 in the world-space `RingShadow`. The dense bands cut a stripe across the lower limb. Light gets through the gap between them.

![A dark stripe and a thin lit gap appear across the lower limb of the same sphere](images/guides/ring-shadow.png)

## Check a grazing view

```sh
cargo test --locked --test rings -- --include-ignored --test-threads=1
```

The GPU fixture checks a 10 m layer viewed from 100 Mm, an inclined crossing, a radial exit and a ray that grazes outside the ring. These cases catch precision errors that disappear in a face-on view.
