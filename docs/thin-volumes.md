# Put a faint glow in a scene

A Gaussian volume works for a diffuse glow that adds light along the line of sight. A foreground wall cuts that integral off. Use a denser medium model when extinction or self-shadowing matters.

## Place the glow

Install `ThinVolumePlugin` and use an HDR perspective camera. This kernel sits 30 m down the world −Z axis from the camera. It has a 2 m transverse spread and an 8 m spread along its vertical axis.

```rust
use bevy::{math::DVec3, prelude::*};
use bevy_solarik::thin_volume::{GaussianKernel, ThinVolumes};

fn add_glow(world: &mut World, camera: Entity) {
    let glow = GaussianKernel::axial(
        DVec3::new(0.0, 0.0, -30.0),
        DVec3::Y,
        2.0,
        8.0,
        DVec3::new(40.0, 20.0, 5.0),
    ).expect("positive widths and finite integrated emission");
    world.entity_mut(camera).insert(ThinVolumes(vec![glow]));
}
```

The last vector gives the volume integral of RGB radiance density. To keep the glow fixed in the world, recompute the camera-relative centre in double precision when the camera moves.

## Read the result

Density is in cd/m³. Integrating along a camera ray gives cd/m² up to the first opaque surface. A normalized half-pixel filter keeps an unresolved core from disappearing between pixels. The renderer adds this light after the stellar and diffuse sky and before atmosphere and camera optics.

**1. Look through the whole volume.** The long vertical axis makes a soft amber column. Its edges fade as each ray crosses less of the glow.

![A vertical amber glow brightest at the centre and fading toward both sides](images/guides/volume-open.png)

**2. Move an opaque slab in front.** The slab cuts off the glow on its right half at a straight edge. The uncovered side keeps its original profile.

![A blue-grey slab occludes the right side of the glowing column](images/guides/volume-occluded.png)

## Check the approximation

```sh
cargo test --locked --test thin_volume -- --include-ignored --test-threads=1
```

The production shader is compared with 32,768-step numerical integration along 64 finite rays. The fixture also checks total emission, rotated axes and invalid inputs.
