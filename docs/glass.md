# Put a tinted window in a scene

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
| Blend, full specular transmission | Smooth thin glass. Coverage and tint affect the transmitted light. |
| Blend, zero specular transmission | Alpha selects ordinary surface coverage. Covered samples keep the material’s roughness, metalness, normals and emission. |
| Mask | The alpha cutoff selects a solid surface or a hole. |
| Premultiplied, Add, Multiply or fractional specular transmission on Blend | Bevy composites these in raster transparency. They are excluded from ray tracing. |

## Model and implementation

Let `a` be texture alpha times the material alpha. At either interface Solarik uses Schlick Fresnel with `F0 = 0.16 × reflectance²`. Summing internal reflections gives the whole pane reflectance `R = 2F / (1 + F)`.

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

Use this model for smooth, thin surfaces. Thick refraction, rough transmission and diffuse caustics need other transport. A moving pane can still ghost because a single background guide describes two optical paths. Raster-only transparent objects draw after traced panes.

[Full pane, shadow and closed-room measurements and rig commands](https://github.com/AlrikOlson/bevy_solarik/blob/1b271e68f5f6f83eec0a3a3cf09c7eb00529c90b/docs/glass.md).
