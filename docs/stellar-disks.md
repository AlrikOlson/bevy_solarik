# Match a visible star to the light on the ground

The example below uses an HDR camera in an airless scene. Install `RadianceSkyPlugin`, `AtmospherePlugin` and `StellarDisksPlugin`. On this checkout the atmosphere plugin registers the shared disk shader, and the radiance sky orders the background after opaque geometry. Add `AtmosphereCamera` only when the view has air. Set the direction toward the star, its apparent angular radius in radians and the incoming RGB illuminance in lux.

## Place one star

```rust
use bevy::prelude::*;
use bevy_solarik::stellar_disks::StellarDisks;

fn show_star(world: &mut World, camera: Entity) {
    let direction = Vec3::new(1.0, 1.0, 0.0).normalize();
    world.entity_mut(camera).insert(StellarDisks {
        direction: [direction.extend(0.00465), Vec4::ZERO],
        irradiance: [Vec3::splat(100_000.0).extend(0.0), Vec4::ZERO],
    });
}
```

The zero irradiance in the second slot disables it. Feed the same direction and irradiance to the directional light that illuminates surfaces. Point the Bevy light toward the scene. With this disk pass active, set `AtmosphereState.render_disks = false` to keep the visible source counted once.

## Read the disk at different distances

Geometry can occlude the star. As its edge becomes smaller than a pixel, angular coverage distributes its flux across the footprint. Radii must be positive and at most 0.1 radians. Within that range the small-angle approximation differs from the projected integral by less than 0.5%.

The atmosphere can attenuate two coloured sources independently. Source values are linear, without camera exposure. The uniform disk model omits limb darkening.

**1. Look at the nearer star.** The warm disk has an angular radius of 0.055 rad. The faint band is a fixed background field that makes its position easy to track.

![A resolved warm stellar disk against a faint violet background](images/guides/star-near.png)

**2. View it from four times as far away.** Use a quarter of the angular radius and about one sixteenth of the illuminance. The centre stays bright while the disk covers fewer pixels.

![A smaller, equally bright-centred disk at the same point on the sky](images/guides/star-far.png)

## Verify total flux

```sh
cargo test --locked --test atmosphere_luts -- --include-ignored --test-threads=1
```

The GPU fixture integrates six apparent disk sizes and checks that the contributions from two differently coloured sources add linearly.
