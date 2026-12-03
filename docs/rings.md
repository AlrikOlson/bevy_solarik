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
| `planet.w`, `profile.x` | Radius of the first sample and uniform radial spacing in metres. |
| Each `samples` element | Normal optical depth, particle albedo (0–1), phase asymmetry (−1 to 1, exclusive), padding. |
| `irradiance.w`, `profile.z` | Enable the planet’s shadow on the ring and the ring’s shadow on surfaces, respectively. |

The finite annulus clips the ray at the rim, the central hole and the top or bottom of the layer. Single scattering with Beer–Lambert transmission describes the light along each crossed cell. Dense wakes and multiple scattering need a different model. [Ring photometry](https://www.sciencedirect.com/science/article/pii/S0019103513001681).

## Check a grazing view

```sh
cargo test --locked --test rings -- --include-ignored --test-threads=1
```

The GPU fixture checks a 10 m layer viewed from 100 Mm, an inclined crossing, a radial exit and a ray that grazes outside the ring. These cases catch precision errors that disappear in a face-on view.
