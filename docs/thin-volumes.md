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

## Frame cost of editable workshop fog

For smoke that obscures a surface, the workshop uses Bevy’s `FogVolume` with a 32³ density texture, a `VolumetricFog` camera and ordinary volumetric lights. The game scrolls the texture across a furnace grate. On image upload, the renderer probes 64 voxels. If at least 16 have zero red-channel density, the fog shader can skip lighting and shadow lookups at samples whose **filtered** density is exactly zero. A low positive density still contributes. Replacing the pixels on the same image handle updates the choice.

![The furnace grate in clear air and at the beginning and end of the same moving smoke plume](images/guides/workshop-fog.png)

Two runs in opposite order rendered 121 completed frames each on Apple M5 Max Metal. The comparison uses Bevy 0.20’s original volumetric-fog shader with the same assets, camera, three directional lights, one point light and 64 steps per ray. The timer covers the density edit, game update and GPU completion. Image readback and encoding happen outside it.

| Output | Previous p95 | Current p95 | Previous p99 | Current p99 | Peak device allocation on both |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1920 × 1080 | 9.57–9.78 ms | 8.25–8.38 ms | 9.68–10.10 ms | 8.45–8.53 ms | 93.36 MiB |
| 1280 × 720 | 5.31–5.34 ms | 4.71–4.72 ms | 5.52–5.66 ms | 5.01–5.14 ms | 67.17 MiB |

Every pixel matched in the 30 paired scene-linear HDR images, including clear air and both plume positions. With a fully dense texture, 1080p p99 went from 9.91 to 10.15 ms. With one directional light and a point light, p95 fell on both runs, while p99 reached 4.88 and 7.19 ms against 6.13 and 6.08 ms. Uniform fog measured 8.09–8.14 ms p99 against 7.73–7.86 ms. [Editable scene and timing fixture](../tools/reference-capture/src/volume_tests.rs) · [HDR and timing comparison](../tools/reference-capture/validation/compare_workshop_fog.py).

```sh
SOLARIK_FOG_WIDTH=1920 SOLARIK_FOG_FRAMES=121 SOLARIK_FOG_CAPTURE="$PWD/target/workshop-fog" \
  cargo test --locked --release -p solarik-reference --bin solarik-reference \
  workshop_fog_frame_cost -- --ignored --test-threads=1
```

A separate Blender Cycles control checks transmission from outside the medium, from inside, through a mirror and along the light path to a receiver. Two media with the same total optical depth transmit about 0.368 from outside. Halfway through, the uniform slab transmits 0.607 and a slab whose density increases with the cube of height transmits 0.939. These are reference values for extending Solarik’s ray-traced shadows and reflections to the same world-space field. [Reproduce the four reference paths](../tools/reference-capture/validation/furnace_transmission.py).
