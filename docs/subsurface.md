# Carry light under skin, wax and marble

A subsurface material lets light enter a closed mesh, scatter inside it and leave at another point. This lights the shadowed side of a skin edge, makes a 7 mm ear glow red when the light is behind it, and lets a candle show light under its surface. An ordinary opaque material reflects all of its light at the point where the light arrives.

Use a subsurface material on a closed, watertight mesh whose inside is all one material. Glass, water, mirrors and ordinary opaque materials do not change.

## Make a material scatter under its surface

Register the base `StandardMaterial` with `MaterialModel::Subsurface` and bind the registration to each mesh entity. The scene plugin installs the subsurface material plugin.

```rust
use bevy::prelude::*;
use bevy_solarik::{
    material::{MaterialModel, MaterialRegistration},
    subsurface::SubsurfaceScattering,
};

fn add_skin(world: &mut World, head: Entity) -> MaterialRegistration {
    let base = world.resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial {
        base_color: Color::linear_rgb(0.75, 0.48, 0.36),
        perceptual_roughness: 0.45,
        ior: 1.4,
        reflectance: 0.417,
        ..default()
    });
    // Mean free path per linear RGB channel in metres, and Henyey–Greenstein g.
    let skin = SubsurfaceScattering::new(Vec3::new(3.6e-3, 1.4e-3, 0.7e-3), 0.0)
        .expect("each distance is at least 1 µm and |g| is at most 0.99");
    let registration = MaterialRegistration::new(world, base, MaterialModel::Subsurface(skin))
        .expect("a fresh base material");
    registration.bind(world, head);
    registration
}
```

The three inputs:

- **Base colour** is the colour of a thick block of the material, as the camera sees it. Solarik converts it to the single-scattering albedo, the fraction of light that survives each scattering event, for each channel.
- **Mean free path** is the average distance light travels between scattering events, in metres. A longer distance spreads light further from where it entered and lets more light pass through thin parts. A red distance longer than blue gives skin its red shadow edges.
- **Anisotropy** is g, the mean cosine of the scattering angle. 0 scatters equally in all directions. Positive values scatter forward.

`ior` sets the refraction at the surface. `reflectance` sets the specular layer above it: 0.417 gives the dielectric reflectance of IOR 1.4, and 0 removes the specular layer.

## Change colour and distance while the game runs

Keep the registration. Call `set_subsurface` to change the distances or anisotropy. Edit the base material through `Assets<StandardMaterial>` to change its colour. Both changes take effect in the same frame for camera pixels, reflections, shadows and the reference path tracer. Only the edited material's cached lighting is invalidated.

```rust
fn grow_marble(world: &mut World, marble: &MaterialRegistration, scale: f32) {
    let path = Vec3::new(4.6e-4, 3.8e-4, 3.3e-4) * scale;
    let scattering = SubsurfaceScattering::new(path, 0.0).expect("valid distances");
    marble.set_subsurface(world, scattering);
}
```

`set_subsurface` returns `false` when the registration is not a subsurface material.

## The studio scene

The capture tool's `studio` scene replays 121 frames at 60 frames per second with a fixed exposure (EV100 0):

- A bust with 7 mm thick ears uses the skin above. A candle has an emissive flame. A marble block uses the reduced mean free path of Jensen et al. (2001) marble: 0.46, 0.38 and 0.33 mm.
- The key light is a 4 lux directional light 25° above the table. It turns from 30° beside the camera at frame 0 to directly behind the bust at frame 80.
- The jaw morph weight is 0.25 (1 − cos(2π · frame / 60)).
- From frame 80 to 120 the game changes the wax base colour from cream to crimson, and multiplies the marble's mean free path by up to 8.

![Four frames of the studio scene at 1920 × 1080: lit from the front at frame 0, from the side at frame 40, from behind at frame 80, and at frame 120 with crimson wax and translucent marble](images/guides/subsurface-studio.png)

From behind, the light passes through the right ear, which glows orange-red. The face, lit only by light that crosses under its surface and by the table, stays dark.

![The bust lit from behind: the right ear transmits orange-red light and the face is dark with visible speckle](images/guides/subsurface-backlit-ears.png)

Render the replay and its video offscreen. `--video` needs `ffmpeg`.

```sh
cargo run --release --locked -p solarik-reference -- --scene studio --replay --video \
  --mode realtime --size 1920x1080 --seeds 17,811 --out target/studio
```

`target/studio/studio-realtime.mp4` (H.264) and `studio-realtime.webm` (VP9) hold the first trajectory. `motion-realtime.json` holds the timing and memory of each frame. `--scene studio-opaque` renders the same scene with ordinary opaque materials of the same colours.

## Accuracy against Blender Cycles

`tools/reference-capture/validation/subsurface_cases.json` defines a 5 mm slab and a wedge from 0.5 to 10 mm thick in the skin material above. In the slab cases, a plate 0.6 m above the slab shadows half of it, so light seen in that half crossed the shadow edge under the surface. Blender Cycles Random Walk renders the same cases with 4,096 samples per pixel.

![Radiance across the slab's shadow edge: Cycles in thick coloured lines and Solarik realtime in thin black lines, which overlap](images/guides/subsurface-slab-profile.png)

With the realtime renderer and its denoiser, 256 frames averaged, the three matte cases measured:

| Measurement | Largest difference from Cycles | Limit |
|---|---|---|
| Lit radiance | 1.37% | 3% |
| Light carried into the shadow | 1.11% | 5% |
| Mean distance of that light from the edge | 1.56% | 5% |
| Wedge band radiance (bands above 1% of the brightest) | 1.38% | 3% |

![The wedge viewed from above, Solarik on the left and Cycles on the right: red light reaches further into the thick end than green and blue](images/guides/subsurface-wedge.png)

The reference path tracer passes all six cases, including the three with a specular layer. Reproduce the comparison:

```sh
cargo run --release --locked -p solarik-reference -- --scene subsurface --mode realtime \
  --size 384x192 --samples 256 --seeds 17,811 --out target/sss-realtime
Blender --background --factory-startup --python tools/reference-capture/validation/subsurface_cycles.py -- \
  tools/reference-capture/validation/subsurface_cases.json target/sss-cycles --samples 4096 --seeds 17,811
uv run --no-project --with numpy --with openexr --with pillow python \
  tools/reference-capture/validation/compare_subsurface.py tools/reference-capture/validation/subsurface_cases.json \
  target/sss-realtime target/sss-cycles target/sss-compare --renderer realtime
```

`--cases slab-above,wedge-above` compares a subset.

## How the realtime renderer computes it

Each camera pixel on a subsurface material traces one random walk per frame. A random walk is a chain of straight segments inside the mesh with a scattering event at each joint, until the path crosses the surface. The walk is the same code as the reference path tracer. At the exit point it samples one light with one shadow ray and one indirect ray. The direct and indirect lighting passes add only the specular layer of these pixels.

The estimates are divided by the base colour, averaged over neighbouring pixels within a quarter of the shortest mean free path (at most 6 pixels), blended with up to 32 frames of reprojected history, and multiplied by the base colour again. A frame with a light, object, material or environment change keeps at most 8 frames of history. A pixel with no history starts with a 6 pixel average that returns to the profile-limited width over 4 frames. This runs after the opaque denoiser, so that denoiser never widens the scattering profile.

## Cost

Measured on an Apple M5 Max at 1920 × 1080 in the studio replay, against the same scene with opaque materials:

| | Subsurface | Opaque |
|---|---|---|
| Whole frame, median | 11.79 ms | 4.02 ms |
| Whole frame, 99th percentile | 16.27 ms | 4.71 ms |
| GPU lighting time, median | 8.61 ms | 1.68 ms |
| Peak device memory | 602.5 MB | 518.3 MB |

The subsurface textures use 40 bytes per pixel, 83 MB at 1920 × 1080. A view creates them the first time it renders a subsurface material.

Rays per walk, counted in the production walk in thick slabs at normal incidence:

| Material | Mean | Median | 99th percentile | Walks stopped at 256 rays |
|---|---|---|---|---|
| Skin, 40 mm | 15.8 | 7 | 121 | 0.01% |
| Skin, 7 mm ear | 9.7 | 5 | 72 | 0.00% |
| Wax, 40 mm | 21.3 | 9 | 134 | 0.03% |
| Marble, 40 mm | 25.1 | 8 | 256 | 1.36% |

Add 2 rays per pixel for the exit light and indirect ray. A walk stops after 256 segments, as in Cycles, and its remaining light is lost.

```sh
cargo test --locked --test subsurface_walk -- --ignored --nocapture
```

## Known limits

- **Speckle while lights move.** While a light or object changes, the subsurface history holds at most 1 + 7 × confidence frames, where the confidence measures the change of the light arriving at each 3 × 3 pixel block ([history through light and object changes](temporal-response.md#history-through-light-and-object-changes)). One walk per pixel over at most 8 frames still leaves bright single-pixel samples on the candle and the face: in the studio replay their pixel-scale noise is unchanged. A longer history lowers it but lags the moving light.
- **Specular layer.** The light of the specular layer skips the opaque denoiser in scenes without emissive meshes ([shadow edges](shadow-edges.md)), and the slab lit from above passes with the denoiser on. In the slab viewed from below, the worst column differs from Cycles by 5.13% in blue, 40 mm from the edge, with the denoiser on, which exceeds the 5% limit; without the denoiser it is 5.10%, within that case's sampling noise. In the wedge with a specular layer, two green bands are 3.06% and 3.25% above Cycles with the denoiser and 3.03% and 3.23% without it.
- **Overlapping meshes.** A walk ends at any surface of its own mesh. Overlapping closed meshes of the same material lose light at the overlap.
