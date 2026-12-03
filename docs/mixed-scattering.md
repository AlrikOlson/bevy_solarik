# Keep the colour and the highlight on polished paint

A polished painted object has a sharp reflection and a diffuse base colour. Give both a chance to contribute. The renderer’s smooth-material controls check what happens to each as the light or the metalness changes.

## Try a smooth dielectric

```rust
use bevy::prelude::*;

fn polished_paint() -> StandardMaterial {
    StandardMaterial {
        base_color: Color::linear_rgb(0.8, 0.35, 0.12),
        metallic: 0.0,
        reflectance: 0.5,
        perceptual_roughness: 0.0,
        ..default()
    }
}
```

Put the material on a ray-enabled object. An evenly lit, colour-neutral sky makes the tinted base easy to see beneath the sharp reflection. Raising `metallic` to `1.0` removes the diffuse lobe. Moving a small light out of the mirror direction removes its ideal reflected highlight.

**1. Look at the painted base.** At metalness 0 the copper-coloured diffuse surface sits underneath a small rectangular studio reflection.

![A warm painted sphere with a rectangular studio light reflected near the top](images/guides/studio-paint.png)

**2. Set metalness to 0.5.** The diffuse body darkens and the reflected panel picks up colour. The light rig, view and display transform stay fixed.

![The same sphere at half metalness with a darker body and a brighter coloured panel reflection](images/guides/studio-alloy.png)

**3. Set metalness to 1.** The body now shows the studio through reflection. All three crops come from the same 4,096-path-per-pixel shader preview.

![A fully metallic sphere reflecting the warm panel and a narrow fill strip](images/guides/studio-metal.png)

## What a sample represents

A perfect mirror has one possible ray direction. Its weight is Fresnel reflectance divided by the probability of choosing reflection. Diffuse and rough events cover a range of directions and use a density over solid angle.

A selected mirror ray owns the light it reaches, including through a clear pane. Direct-light sampling evaluates the continuous lobes. This keeps a sharp light from being counted twice. [BSDF representation](https://pbr-book.org/4ed/Reflection_Models/BSDF_Representation).

## GPU controls

Each cell below is the mean linear red channel over 32,768 paths. The full check compares all RGB channels with an absolute tolerance of 0.012.

| Material and light | Expected | Reference | Surface | Glossy secondary |
| --- | ---: | ---: | ---: | ---: |
| Smooth dielectric, uniform sky | 0.7422 | 0.7400 | 0.7416 | 0.7401 |
| Half-metal, analytic disk behind a clear pane | 0.4684 | 0.4711 | 0.4690 | 0.4674 |
| Smooth metal, ring outside the mirror direction | 0 | 0 | 0 | 0 |
| Rough metal, uniform sky | 0.7327 | 0.7338 | 0.7329 | 0.7325 |

The earlier dielectric under a uniform sky gave 0.970 in the reference and 0.276 at a glossy secondary hit. Both now come close to the expected 0.7422. The controls passed on native Metal and software Vulkan.

```sh
cargo test --locked --test mixed_scattering -- --ignored --test-threads=1
```

Set `SOLARIK_MIXED_PREVIEW` to a directory for floating-point material-sphere images. [Facing mirrors in a complete scene](glossy-cache.md).
