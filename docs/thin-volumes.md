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

## Cast a smoke shadow and see it in a mirror

Place a Bevy `FogVolume` between a lamp and a matte surface, or between a mirror and the object it reflects. Set `absorption`, `scattering` and `density_factor` on the volume. A 3D `density_texture` supplies the local concentration from its red channel. Its transform sets the size of the medium in world metres. Move the entity, change `density_texture_offset`, or replace the pixels on the existing image handle. A realtime camera with `VolumetricFog` also sees the foreground column. The progressive camera traces that column directly. Volumes can share the same GPU image. A ray scene supports up to 64 distinct density images and homogeneous volumes use no texture slots.

![The orange panel in a mirror and the shadow on a white receiver, in clear air and before and after moving the smoke 0.8 metres to the right](images/guides/workshop-transmission.png)

The upper row looks at a luminous panel through an angled mirror. In the lower row a directional light crosses an offset plume before reaching the receiver. Each row uses one exposure for all three images. The brightness-weighted centre of the shadow moves 475 pixels at 1080p when the game moves the volume 0.8 m. Both the shadow and the reflection responded to a density edit on the first completed frame.

A uniform one-metre slab and a field whose density rises with the cube of height both transmit about 0.368 through the whole column. From halfway inside, the uniform slab transmits 0.607 and the cubic field transmits 0.939. Both Solarik renderers reproduced these differences, an oblique shadow and a reflected column across 112 comparisons with Blender Cycles. The largest absolute difference was 0.000741 on a scale from zero to one. These measurements cover extinction along a finite path. [Editable scene](../tools/reference-capture/src/fog_transport_tests.rs) · [Cycles controls](../tools/reference-capture/validation/furnace_transmission.py) · [Compare the two outputs](../tools/reference-capture/validation/compare_fog_paths.py).

```sh
SOLARIK_TRANSMISSION_CAPTURE="$PWD/target/fog-transmission" \
  cargo test --locked --release -p solarik-reference --bin solarik-reference \
  live_fog_transmission_paths -- --ignored --test-threads=1

SOLARIK_TRANSMISSION_WIDTH=1920 SOLARIK_TRANSMISSION_PATH=shadow \
  SOLARIK_TRANSMISSION_CAPTURE="$PWD/target/fog-shadow-1080" \
  cargo test --locked --release -p solarik-reference --bin solarik-reference \
  workshop_fog_surface_frame_cost -- --ignored --test-threads=1
```

On Apple M5 Max Metal, the two 1080p release trials took **11.15 and 24.07 ms p99** for a moving receiver shadow and **9.40 and 5.24 ms p99** for the moving reflection. The matched receiver in clear air took 10.51 and 22.19 ms p99. Peak device allocation was 656.42 MiB for each one-camera scene. At 720p, the moving shadow took 17.03 and 25.05 ms p99, and the moving reflection took 20.05 and 7.69 ms p99. The slower 720p static shadow took 37.41 ms. These are completed game frames on a shared workstation.

Use `SOLARIK_TRANSMISSION_PATH=mirror` for the reflected column. Each replay has 121 clear, 121 static, and 121 moving GPU-completed frames. The image captures and allocation reads fall outside the frame timer.

## Light a plume from within

Put `VolumetricLight` on a shadow-map point, spot or directional light and `VolumetricFog` on the game camera. As a lamp crosses a dense plume, smoke between the lamp and the visible part of the plume dims the direct beam. The camera reuses light sampled on a 32³ grid for each visible volume. The grid is refreshed when the game draws the frame, so moving the lamp or scrolling the density texture changes the light immediately.

Enable a second scattering event to let nearby illuminated smoke fill the dark side of the plume. This example uses the existing fog component and camera.

```rust
use bevy::{light::VolumetricFog, pbr::FogScattering, prelude::*};

fn light_the_smoke(mut commands: Commands, cameras: Query<Entity, With<VolumetricFog>>) {
    for camera in &cameras {
        commands.entity(camera).insert(FogScattering::SecondOrder);
    }
}
```

`FogScattering::Single` is the default and uses 256 KiB of grid textures per active view. `SecondOrder` uses 768 KiB and approximates the extra scattering event as isotropic. `Raymarched` evaluates direct lighting at each camera sample and can resolve a sharp light change between grid points. A narrow light, a hard shadow edge or a strongly forward-scattering plume can reveal these differences. A second event covers one volume at a time.

![Clear air, direct scattering, two scattering events and Blender Cycles at the same furnace door and camera positions](images/guides/furnace-scattering.png)

With the door half open and the camera outside, the difference from the eight-bounce Cycles reference fell from 7.44% with direct light alone to 2.17% with two scattering events. Over all six poses, the direct grid differed from freshly traced light by at most 0.061% in the projected plume. Moving the lamp, opening the door, moving the figure or changing density updated the next completed frame. [Editable scene](../tools/reference-capture/src/furnace_playback.rs) · [Recreate the Cycles frames](../tools/reference-capture/validation/furnace_scattering.py) · [Compare the scene-linear images](../tools/reference-capture/validation/compare_furnace_scattering.py).

On Apple M5 Max Metal, 16 matched native 1080p trials used one or three lights, with cameras inside and outside. Frame time at the 99th percentile fell from a median of **21.25 ms to 15.62 ms** when eligible orthographic surfaces shared ray lighting between adjacent pixels. Frames over 16.67 ms fell from 1,936 to 58 out of 1,936 edited frames. Both builds used the same smoke, moving geometry and light grid. All 12 full-resolution image comparisons stayed within 1.80% relative RGB L1. The denoised camera evaluates the surface and its coverage at every output pixel.

Two 1080p trials still exceeded budget at 17.76 and 28.68 ms. All 16 corresponding 720p trials landed between 8.75 and 11.31 ms p99. Peak 1080p device allocation was 629.47 MiB. That build took 59.63–99.27 ms to enable fog for the first time in the synchronous capture. [Run the same game and timings](../tools/reference-capture/validation/time_furnace.py) · [Check edges and the thin heated strip](../tools/reference-capture/validation/compare_furnace_receivers.py).

Four extra 1080p trials per build repeated the slow camera poses on a busy workstation. Including those trials, median p99 fell from 21.32 to 15.92 ms and frames over 16.67 ms fell from 2,420 to 501 of 2,420. Fourteen of the 20 new trials met the p99 target. The worst repeat reached 72.97 ms, against 96.37 ms with fully shaded receivers.

### First visible smoke during play

Add `VolumetricFog` and the desired `FogScattering` mode to the camera when loading the scene. The renderer prepares the shader variants used by its fog volumes, including a loaded plume whose density is zero or whose bounds lie outside the view. The camera allocates the scattering grids when it draws a visible scattering volume. A density image that arrives later replaces the uniform fallback automatically.

In a 1080p furnace replay on Apple M5 Max Metal, the median first frame when density rose from zero fell from **69.15 to 13.86 ms**. Moving the loaded volume into view fell from **73.08 to 15.12 ms**. In eight paired release runs, both transitions made zero new pipeline requests and took 13.32–16.46 ms. An earlier run on a busy workstation took 43.41 ms to bring a loaded plume into view. Adding the fog component to the camera at the moment of first use took 27.96–30.60 ms. The median time for the initial 16 game frames increased by 13.84 ms for zero-density loading and 34.59 ms for out-of-view loading. Both ray-lit first frames matched the previous build pixel for pixel.

![The clear and smoky frames at the same pose, with all first-visibility timings on M5 Max Metal](images/guides/furnace-activation.png)

Run the furnace timing script with `--ray-lighting` and `--activation density`, `--activation frustum` or `--activation camera`. It records startup, first-use pipeline requests, completed frame times and the wait after submission. The local macOS renderer creates pipelines synchronously. [Replay the measurement](../tools/reference-capture/validation/time_furnace.py) · [Camera, density image and fallback checks](../tools/reference-capture/src/furnace_admission.rs).

### Direct lighting in the moving furnace

At 1920 × 1080 on Apple M5 Max Metal, the median of twelve moving-scene p99s fell from **16.27 to 13.18 ms**. The worst p99 fell from **23.02 to 16.08 ms**. The runs cover one and three lights, both scattering orders, and cameras inside and outside the smoke. All 1,452 edited frames finished within 16.67 ms. The previous build exceeded it on 193. At 1280 × 720, the median of ten edited p99s fell from 9.61 to 8.26 ms. Peak device allocation was 629.47 MiB at 1080p.

On the same 1080p replay with GPU timestamps enabled, median direct surface lighting fell from 3.68 to 0.50 ms with one lamp and from 3.75 to 0.81 ms with three. Against full native receiver shading, twelve HDR images stayed within 1.70% relative RGB L1 over the whole frame and 0.35% on the hot grate strip. The loaded plume first appeared in 9.67–12.97 ms. Adding fog to the camera during play took 25.26–27.15 ms in the two additional trials.

Add `--stage-trace` to the ray-lit timing command for per-frame GPU intervals. The trace splits the opaque compute pass so Metal can timestamp it. The completed-frame figures above come from separate runs with tracing off. [How the surface samples a light](lighting.md#what-the-renderer-samples) · [Offscreen replay](../tools/reference-capture/validation/time_furnace.py).
