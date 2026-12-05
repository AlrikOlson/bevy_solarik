# Glass and water

## Bend a spoon at the waterline

Give the tumbler and the water separate, closed, outward-wound meshes. Model the inside wall and bottom of the glass. The water can touch the inside wall. In the pictures, follow the left edge of the copper spoon across the waterline. The lower handle moves sideways and the bowl widens.

![The same spoon through straight panes, through solid glass and water, and in Blender Cycles](images/guides/kitchen-glass.png)

Both Solarik panels average seeds 17 and 811 at 256 samples per seed. Cycles averages the same two seeds at 512 samples per seed. All three show the same front camera at 320 × 180 with the same HDR display mapping. The thin control switches only the two dielectric materials. [Source-built kitchen](../tools/reference-capture/src/scene/kitchen.rs).

```rust
use bevy::prelude::*;

fn water() -> StandardMaterial {
    StandardMaterial {
        specular_transmission: 1.0,
        thickness: 0.004,
        ior: 1.333,
        attenuation_color: Color::linear_rgb(0.77, 0.93, 0.98),
        attenuation_distance: 0.18,
        perceptual_roughness: 0.0,
        cull_mode: None,
        ..default()
    }
}
```

A positive `thickness` selects solid transport. The renderer measures the length of each segment between the actual mesh faces, in world metres. In this water, a ray that travels 18 cm retains 77% of its red light, 93% of its green and 98% of its blue. The example uses an IOR of 1.52 for the glass wall. Each path uses the materials on the two sides of the surface for its reflection and refraction, including when the camera starts underwater. For this kitchen all emitters are in air. To compare the underwater image in radiance units, multiply the raw Cycles result by the water IOR squared. A normal-incidence test with unit emission gave 1.74048 on the water side in Mitsuba, 0.97962 in Cycles, and 1.74069 from the analytic radiance law. [Radiance transport through a dielectric](https://pbr-book.org/4ed/Reflection_Models/Dielectric_BSDF).

Build the interactive example with the command below. In the game, **Space** plays the camera dive, the **arrow keys** scrub it and **G** switches between solid glass and the thin control. The second command runs the same motion offscreen and saves the moving frames and the settled HDR estimates.

```sh
cargo build --locked -p solarik-reference --features playback --example kitchen_glass
cargo run --release --locked -p solarik-reference -- --scene kitchen --replay --mode both --size 320x180 --samples 256 --seeds 17,811 --out target/kitchen
```

The kitchen uses smooth glass and water. The camera reconstructs noisy lighting on rough opaque surfaces and traces the changing direction through each smooth optical interface. On an M5 Max, the 1080p kitchen dives measured 12.04–13.71 ms p99 across both seeds and both run orders, with 1,276 MiB of peak Metal allocation. An earlier run on the shared GPU exceeded the 16.67 ms target. The native image comparison shows the grain remaining on the spoon. Rough refraction and focused sunlight have separate visual targets. [Independent reference and motion checks](reference-capture.md#kitchen-waterline) · [Per-camera reconstruction measurements](reference-capture.md#per-camera-reconstruction).

## Focus sunlight through the glass

Add a `DirectionalLight` with a `SunDisk` to a scene that has a solid glass or water mesh. Each frame, Solarik traces 65,536 paths from the sun disk through the solid boundaries. It adds the power that each path carries to the first opaque, non-metallic surface it reaches after a refraction. This light does not depend on the camera. In the counter view below, the glass is outside the frame and the counter still receives the focused light.

![The kitchen frame without and with focused sunlight, and the counter beside the glass compared with an independent mesh trace](images/guides/kitchen-caustics.png)

The top row shows the 1080p kitchen frame. The left panel has the focused light disabled and the right panel has it enabled. The bottom row shows the counter next to the glass, with the glass outside the camera frame. Solarik is on the left. Mitsuba 3.9.1 traced 4,194,304 rays through the same exported triangles for the right panel.

```rust
use bevy::{light::SunDisk, prelude::*};

fn add_sun(mut commands: Commands) {
    commands.spawn((
        DirectionalLight {
            illuminance: 7.0,
            ..default()
        },
        // Full angle of the sun disk in radians. Power stays the same at any size.
        SunDisk {
            angular_size: 0.025,
            ..default()
        },
        Transform::from_xyz(-0.82, 0.55, -0.12).looking_at(Vec3::ZERO, Vec3::Y),
    ));
}
```

The total power of the light does not change with the disk size. In the kitchen example, **B** moves an opaque shutter into the sunlight, **S** switches the disk between 0.025 and 0.18 radians and **C** switches to the fixed counter camera.

| Measurement, seeds 17 and 811 | Largest difference from Mitsuba |
| --- | ---: |
| Power on the counter, per RGB channel, eight lit shots | 1.3% |
| Centre of the patch | 0.86 mm |
| RMS width of the patch along either counter axis | 1.8 mm |
| Mean luminance of a white counter in the 1080p camera image | −1.3% |
| Per-pixel luminance L1 of that image | 9.8% |

The game applies these edits in order and each edit stays in place for the later shots. The eight lit shots are: the first pose; the glass moved 1.8 cm along the counter with a 12.7% taller water column; the shutter closed and opened again; the 0.18 rad disk; a green counter; a white counter with roughness 1 and zero specular reflectance; glass and water with an IOR of 1 and no absorption; and a sun disk of zero width. With the shutter closed, this path adds zero light to every pixel. On an Apple M5 Max at 1080p the complete kitchen frame measured 12.18 ms median and 14.83 ms p99 with focused light and 9.11 ms median without it. The light field uses 2,228,240 bytes of GPU memory. Blender Cycles 5.3.0 Beta took 161 ms for one sample per pixel of the same 1080p frame on the same GPU. [Capture and comparison commands](reference-capture.md#focused-sunlight).

### Limits

- Only directional lights send paths through the glass. Point and spot lights do not produce a focused patch.
- The 65,536 paths start on a plane that covers the bounding box of all solid glass and water in the scene. Two glasses far apart share the same paths, so each receives fewer.
- The reconstruction radius is 1/64 of the diagonal of that bounding box near the glass and up to three times larger farther away. A feature smaller than that radius is spread out.
- A fully metallic surface does not receive this light, and a path ends there, so a mirror does not reflect the focused light onward. Light that passes only through thin panes is not focused.

## Put a tinted window in a scene

Use one face for a thin pane. Give it full specular transmission and choose its tint in linear RGB. A wall seen through this pane will lose more red light than blue.

## Make the pane

```rust
use bevy::prelude::*;

fn window_material() -> StandardMaterial {
    StandardMaterial {
        base_color: Color::linear_rgb(0.25, 0.50, 0.75),
        alpha_mode: AlphaMode::Blend,
        specular_transmission: 1.0,
        cull_mode: None,
        ..default()
    }
}
```

Attach the material to a ray-enabled mesh as in the [game setup](../README.md#give-the-light-something-to-hit). In glTF, use `alphaMode: "BLEND"` and `KHR_materials_transmission.transmissionFactor: 1`. Two modeled pane faces count as two panes.

**1. Look through a clear pane.** Follow one of the vertical bars through the frame. It stays visible through the single glass face.

![A clear, dark-framed pane in front of a backlit panel with vertical bars](images/guides/glass-clear.png)

**2. Give the glass a tint.** Set linear RGB to (0.25, 0.50, 0.75). Follow one bar across the frame. It picks up the blue tint where you see it through glass.

![The pane looks blue while the surrounding barred panel stays neutral](images/guides/glass-tint.png)

## Diffuse alpha coverage

| Authored material | What happens at a hit |
| --- | --- |
| Opaque, or Blend with full uniform coverage, full specular transmission and positive thickness | Smooth closed boundary with IOR and distance-dependent absorption. |
| Blend, full specular transmission and zero thickness, a base-colour texture, or partial material or vertex alpha | Smooth thin glass. Coverage and tint affect the transmitted light. |
| Blend, zero specular transmission | Alpha selects ordinary surface coverage. Covered samples keep the material’s roughness, metalness, normals and emission. |
| Mask | The alpha cutoff selects a solid surface or a hole. |
| Premultiplied, Add, Multiply or fractional specular transmission on Blend | Bevy composites these in raster transparency. They are excluded from ray tracing. |

## Model and implementation

Let `a` be the product of material, texture and vertex alpha. For a thin pane Solarik uses Schlick Fresnel with `F0 = 0.16 × reflectance²`. Summing internal reflections gives the whole pane reflectance `R = 2F / (1 + F)`.

- Reflected energy is `a × R`.
- Transmitted energy per channel is `(1 − a) + a × (1 − R) × tint`.
- With full coverage and default reflectance, a straight-on ray transmits `12/13 × tint`. [Thin dielectric derivation](https://pbr-book.org/4ed/Reflection_Models/Dielectric_BSDF).

## Realtime glossy paths

Reflections can follow up to 32 consecutive pane interactions within the 99-query glossy budget. Passing straight through keeps the previous surface’s light-sampling weight. Reflecting from the pane starts a mirror path. [Facing-mirror measurements](glossy-cache.md).

## Reference and glossy shadow transport

Place a point light behind the pane and measure a matte receiver at fixed exposure. With tint `(0.25, 0.50, 0.75)`, these are transmitted RGB fractions from the published fixture.

| Expected at normal incidence | Progressive reference | Raw realtime |
| --- | --- | --- |
| 0.23077, 0.46154, 0.69231 | 0.23112, 0.46267, 0.69387 | 0.23083, 0.46366, 0.69607 |

The opaque control blocked the light. Direct and indirect connections evaluate the tint along the current shadow ray. When Solarik reuses a light sample at another surface, it carries the light from the endpoint and evaluates the pane along the new path.

## Analytic-light reflections

A smooth mirror or pane can reflect a point or spot light as a finite sphere, or a directional light as a disk with the authored angular size. For a camera-visible bulb add emissive geometry. A zero-width directional source has no finite disk to reflect.

## Primary camera panes

The compositor combines the reflected and transmitted light after opaque lighting and before the remaining raster transparencies. It replaces a raster pane once the ray scene and view are ready. Depth and motion still describe the opaque background.

## Opaque interiors behind glass

A single-sided wall can block a transmitted ray even when backface culling hid it from the raster camera. In a closed room, check that all walls are in the ray scene. The renderer can shade a hidden wall, but an absent mesh leaves an actual opening.

## Validation, 2026-09-06

These comparisons used Bevy 0.19.1 and an RTX 4090 on Vulkan. The tolerance in the integrated 8-bit fixture was 0.04 per channel.

| Pane | Expected RGB radiance | Measured RGB radiance | Maximum absolute error |
|---|---|---|---|
| Tinted | 0.3084, 0.4611, 0.6916 | 0.3128, 0.4626, 0.6931 | 0.00441 |
| Clear | 1.0000, 0.9231, 0.9231 | 1.0118, 0.9242, 0.9240 | 0.01178 |
| Zero alpha | 1, 1, 1 | 1.0117, 0.9972, 0.9969 | 0.01167 |
| Mask hole | 1, 1, 1 | 1.0113, 0.9994, 0.9969 | 0.01133 |
| Mask solid | 0, 1, 0 | 0.0159, 0.9969, 0.0003 | 0.01585 |

```sh
cargo test --locked --test thin_glass --test glossy_glass --test primary_glass --test glass_shadow -- --ignored --test-threads=1
```

The [scene generator and image checker](../tests/glass_scene.py) include a closed-room case. The [shadow fixture](../tests/glass_shadow_scene.py) adds a receiver behind the pane. The integrated capture scripts use the separate Bistro rig.

## Limits

A moving thin pane can still ghost because a single background guide describes two optical paths. Raster-only transparent objects draw after traced panes.

[Full pane, shadow and closed-room measurements and rig commands](https://github.com/AlrikOlson/bevy_solarik/blob/1b271e68f5f6f83eec0a3a3cf09c7eb00529c90b/docs/glass.md).
