# Shade dark, dusty terrain

The Lommel–Seeliger model describes single scattering from a dark particulate surface. Use it for low-albedo regolith when a full-phase disk should keep a different brightness profile from a matte sphere.

## Assign the material

Call this on a ray-enabled mesh after installing `SolarikPlugins`. The base colour is the normal full-phase radiance factor. The example uses a linear grey of 0.12.

```rust
use bevy::prelude::*;
use bevy_solarik::material::{MaterialModel, MaterialRegistration};

fn shade_regolith(world: &mut World, mesh: Entity) {
    let base = world.resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial::from(Color::linear_rgb(0.12, 0.12, 0.12)));
    let surface = MaterialRegistration::new(world, base, MaterialModel::Lommel)
        .expect("fresh base material");
    assert!(surface.bind(world, mesh));
}
```

The registration installs the deferred material and its matching ray proxy. A scanned terrain material can select the same response with `SurfaceDetail.lommel = Vec4::X`.

## Read the phase response

At full phase the outgoing radiance is `ρE / π`. Each channel of `ρ` is clamped to 0–0.25. For positive incoming and outgoing cosines `μ₀` and `μ`, the BRDF is `2ρ / [π(μ₀ + μ)]`. This bound keeps hemispherical reflectance at or below one.

Use Solarik’s deferred opaque path for this response. The model omits an opposition surge, spectral phase behaviour and smooth-interface highlights. [Hicks et al., 2011](https://doi.org/10.1029/2010JE003733).

**1. Light the regolith from the camera direction.** At full phase the linear-grey sphere reads as an almost evenly bright disk. Look at its centre and limb.

![An almost uniformly grey full-phase regolith disk](images/guides/regolith-full.png)

**2. Move the source to one side.** The left side disappears into shadow. Compare the lit limb with the gradual falloff toward the day–night boundary.

![A side-lit grey regolith sphere with a curved day–night boundary](images/guides/regolith-side.png)

## Verify energy and reciprocity

```sh
cargo test --locked --test lommel --test lommel_gpu -- --include-ignored --test-threads=1
```

The CPU integrates reflected energy. The GPU fixture evaluates the production shading function across a grid of illumination and viewing angles.
