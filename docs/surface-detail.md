# Keep scanned terrain detail at its physical size

A scan taken across one metre should still cover one metre on a hillside. Give the renderer the scan width and the mesh origin in the surface’s own coordinate frame. Both the raster material and a ray hit then sample the same place.

## Place a scan on a terrain patch

```rust
use bevy::math::DVec3;
use bevy_solarik::surface_detail::DetailCoordinates;

fn terrain_coordinates(origin_metres: DVec3) -> DetailCoordinates {
    DetailCoordinates::with_mesoscale(origin_metres, [1.0; 8], [20.0; 8])
        .expect("positive scan sizes and material-frame cells within i32")
}
```

This gives each of eight layers a 1 m fine scan and a 20 m coarse scan. Use `DetailCoordinates::new` for fine detail alone. Subtract large world coordinates in double precision before handing vertices to the mesh. Use rigid mesh transforms.

## Prepare the inputs

| Input | What to supply |
| --- | --- |
| Two RGBA coverage textures | Eight area fractions defining the surface mixture. |
| Colour array | sRGB storage with a linear mean of 0.5. |
| Normal and roughness array | Linear tangent normal XY and roughness around a mean of 0.5. |
| Filtering | Complete mip chains and a repeating trilinear sampler. |

Build a `SurfaceDetail` with those handles. Bind it through `MaterialRegistration::new(world, base, MaterialModel::Detailed(Box::new(detail)))`, then call `bind` on the mesh. The registration retains the inputs for the deferred and ray material.

**1. Give the test swatch a 0.25 m width.** A procedural striped texture makes its scale easy to count across the 3.4 m slab. Both faces use the same material coordinates.

![Closely spaced irregular bands across the front of a brown test slab](images/guides/detail-fine.png)

**2. Change only the width to 1 m.** Each texture feature now spans four times the distance. The slab and its outline occupy the same pixels.

![Fewer, wider bands cross the same slab without changing its outline](images/guides/detail-broad.png)

## Sampling model

Three projections weight samples by the fourth power of the absolute surface normal. Within each projection, three translated patches blend across a triangular cell. This preserves the mean but can reduce variance. [Burley, 2019](https://jcgt.org/published/0008/04/02/).

Normals follow a surface-gradient calculation, so detail can cross a steep wall without stretching a single radial UV projection. This changes shading. The mesh still determines the silhouette and occlusion. [Mikkelsen, 2020](https://jcgt.org/published/0009/03/04/).

## Mesoscale octave

A raster footprint fades a scan toward its mean between 0.1 and 0.5 scan widths. At a one-metre footprint the fine layer in the example has faded, while the 20 m layer remains visible. Ray hits use point samples and can show more variance at a distance.

## Verification and native driver issue

```sh
cargo test --locked --test surface_detail -- --include-ignored --test-threads=1
```

Checks cover neighbouring origins at Earth radius, millimetre offsets, constant scan means and GPU surface normals. On NVIDIA driver 616.56, passing a selected texture-array descriptor into a shader function crashed. The ray sampler now passes its index and reads the global array at the sample site. The atlas supports 64 descriptors alongside 5,000 ordinary texture slots.

[Original surface-filter equations and native-driver comparison](https://github.com/AlrikOlson/bevy_solarik/blob/1b271e68f5f6f83eec0a3a3cf09c7eb00529c90b/docs/surface-detail.md).
