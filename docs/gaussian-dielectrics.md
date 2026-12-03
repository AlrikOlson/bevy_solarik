# Shade a rough dielectric

Use a Gaussian dielectric for a nonmetal surface whose roughness is specified as an RMS slope. A mask lets a single surface carry patches of that finish.

## Bind the finish to a mesh

Pass the mesh entity, its existing `StandardMaterial` and the mask texture to this function. One registration keeps the raster material and the matching ray material together.

```rust
use bevy::prelude::*;
use bevy_solarik::{
    gaussian::GaussianDielectric,
    material::{MaterialModel, MaterialRegistration},
};

fn coat(world: &mut World, mesh: Entity, base: Handle<StandardMaterial>, mask: Handle<Image>) {
    let finish = GaussianDielectric::new(1.5, 0.12, mask).expect("valid IOR and RMS slope");
    let material = MaterialRegistration::new(world, base, MaterialModel::Gaussian(finish))
        .expect("the base exists and has not already been registered");
    assert!(material.bind(world, mesh));
}
```

Use a ray-enabled mesh. The mask alpha selects the finish. RGB may still hold its normal map. Share the registration when several entities use the same base.

## Choose the inputs

| Input | Accepted range | Visible effect |
| --- | --- | --- |
| Index of refraction | 1 to 7/3 | Controls Fresnel reflection. At 1.5 a smooth air interface reflects about 4% at normal incidence. |
| Total RMS slope | 0.025 to 1 | Larger slopes spread the highlight. |
| Mask alpha | 0 to 1 | Blends the response at the finish boundary. |

The deferred buffer stores reflectance, roughness and coverage at 8-bit precision. Bevy’s forward path retains its standard GGX response. Clearcoat and multiple-scattering compensation are outside this model.

**1. Start with an RMS slope of 0.06.** A small, bright reflection of the source sits near the top left of the blue sphere.

![A blue dielectric sphere with one compact bright highlight](images/guides/gaussian-smooth.png)

**2. Raise the slope to 0.35.** The reflection spreads into a wider, softer patch. The sphere, light and index of refraction (1.5) stay fixed.

![The highlight spreads across the upper-left face of the same sphere](images/guides/gaussian-rough.png)

## Check a grazing highlight

The shader evaluates a Gaussian slope distribution, correlated Smith masking and exact unpolarized dielectric Fresnel. A GGX visible-normal proposal samples directions. The GPU checks normalization, slope variance, reciprocity and Fresnel. [Masking model](https://jcgt.org/published/0003/02/03/paper.pdf) · [Fresnel equations](https://www.pbr-book.org/4ed/Reflection_Models/Specular_Reflection_and_Transmission).

```sh
cargo test --locked --test gaussian --test ray_offset -- --include-ignored --test-threads=1
```

## Native depth evidence

A dark line at a grazing angle can be a shadow on existing geometry. For a diagnostic capture install `DepthProbePlugin`, enable `COPY_SRC` on the depth texture and turn off MSAA. Request a ticket and wait for its matching `DepthRow`. A positive reversed-Z value on the centre scanline establishes that geometry covered the pixel.

The direct-light offset uses the larger of 1 mm and eight floating-point epsilons times the largest position coordinate. Its tests reach 10 Mm on rigid geometry. Full-resolution debug readbacks have a bandwidth cost.
