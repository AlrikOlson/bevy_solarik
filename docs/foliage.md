# Light a leaf from behind

A leaf card needs a texture to cut out its silhouette and a material that lets light cross the remaining surface. Put a light behind it, then look at both sides of the card.

## Set up the leaf

```rust
use bevy::{material::OpaqueRendererMethod, prelude::*};

fn leaf_material(texture: Handle<Image>) -> StandardMaterial {
    StandardMaterial {
        base_color_texture: Some(texture),
        alpha_mode: AlphaMode::Mask(0.5),
        double_sided: true,
        cull_mode: None,
        diffuse_transmission: 0.5,
        opaque_render_method: OpaqueRendererMethod::Deferred,
        ..default()
    }
}
```

Apply it to a [ray-enabled mesh](../README.md#give-the-light-something-to-hit). A realtime Solarik camera already supplies the deferred prepass. On a standalone reference camera, add Bevy’s `DeferredPrepass` for the masked, deferred card. Keeping the material deferred matters here. Bevy’s automatic choice can route a transmitting material through forward shading.

## Check the silhouette and the back of the leaf

1. Look through a transparent texel. You should see the background through the hole.
2. Set `diffuse_transmission` to zero. Light from behind no longer contributes through the leaf’s diffuse lobe.
3. Set it to `0.5`. Half of that diffuse energy goes to each side. The material’s base colour tints both sides. A value of `1.0` sends all of the diffuse lobe through.

A camera-visible leaf is matched to the raster depth and normal, then shaded with four paths of up to four scattering events each. The leaf keeps its own depth, normal, colour and movement for reconstruction.

**1. Check the cutout with transmission at zero.** The backlight shows through the gaps around the leaf. Follow the teeth along the edge of its silhouette.

![A serrated leaf seen in silhouette against the light panel](images/guides/leaf-opaque.png)

**2. Set diffuse transmission to 0.5.** The same edge stays in place. Light crossing the covered surface reveals the green blade and its veins.

![Backlighting reveals green veins inside the same serrated silhouette](images/guides/leaf-transmitting.png)

## Reflected foliage validation

A mirror can see the lit rear face of the same leaf. When a glossy ray hits authored transmitting foliage, it continues with the two-sided surface shader. In the earlier mirror capture, these leaves lost their backlighting. In the 60-frame moving reflection check, both patches stayed lit. [Reflected foliage fixture](../tests/glossy_foliage.rs).

## World-cache propagation

At a leaf hit the cache combines light from each side. For transmission `t`, the diffuse estimate uses `(1 − t) × front + t × back`, then applies the leaf colour. This approximates diffuse irradiance. It loses directional detail.

## ReSTIR GI endpoints

An indirect-light sample at a leaf remembers which side it saw. Reuse keeps that endpoint radiance and the original triangle side together. Primary ReSTIR receivers still lack the matching two-sided material data. The dedicated primary foliage pass covers visible, depth-matched cards.

## Validation

The 512-sample RTX 4090 reference and the raw realtime fixture used the same backlit cards. A transmission of 0.5 should produce RGB `(0.0878, 0.2194, 0.3511)`. The reference recorded `(0.0896, 0.2237, 0.3571)` and realtime `(0.0799, 0.1993, 0.3188)`.

```sh
cargo test --locked --test foliage --test glossy_foliage --test cache_foliage --test gi_foliage -- --ignored --test-threads=1
```

[Generate and check the leaf scene](../tests/foliage_scene.py).

## Cache-propagation capture checks

The historical fixed and moving Bistro captures toggled cache propagation while holding the foliage materials and camera fixed. Diagnostic pass times exclude screenshot readback. [Capture settings and revisions](readme-captures.md#earlier-foliage-cache-propagation-images).

## Endpoint capture checks

On the recorded RTX 4090 run, the diffuse-indirect span measured 0.966 ms before and 0.954 ms after. The two readings are too close and sparse to establish a speed change. [Endpoint captures](readme-captures.md#earlier-gi-foliage-endpoint-images).

## Bistro frame 0

The Bistro authoring sets transmission to `0.5` for two double-sided linden-leaf materials. Hold the camera at `(52, 3, 27)`, aim at `(15, 3, 5)` and use a 45° field of view to compare the canopy. Raw reflections remain noisy. [Bistro capture record](readme-captures.md).

[Per-pass timings, camera poses, motion results and historical foliage commands](https://github.com/AlrikOlson/bevy_solarik/blob/1b271e68f5f6f83eec0a3a3cf09c7eb00529c90b/docs/foliage.md).
