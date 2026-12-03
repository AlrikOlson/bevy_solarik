# What Solarik changes in Bevy PBR

Patch `bevy_pbr` in the game’s workspace root alongside `bevy_render`. This fork carries the material and meshlet behaviour needed for a ray-traced scene to agree with what Bevy draws. [Consumer setup](../../README.md#light-a-scene-in-your-game).

## Follow a meshlet through the prepass

| Stage | Contract |
| --- | --- |
| Bind material data | The meshlet prepass and deferred G-buffer prepass use group 3 for materials. Group 2 holds visibility and instance data. |
| Write depth | Meshlet depth runs before the ordinary early prepass. Meshlet material prepasses follow the ordinary late deferred prepass. |
| Resolve material | Group 2 binding 8 supplies merged reverse-Z depth. A meshlet fragment behind nearer ordinary geometry is discarded. |
| Cull back faces | Hardware and software raster paths reject back faces before alpha testing and visibility depth writes. The rule also applies in shadow views. |

The red-box regression measures the occluder itself. It requires at least 98% of its pixels to stay red and the box to cover at least 1% of the image. These checks cover Solarik’s `SkipDeferredLighting` path. Ordinary Bevy deferred stencil ordering needs its own evidence.

## Keep geometry and textures consistent

- Signed mesh positions round to the nearest fixed-point cell. Tests decode the packed bitstream and bound the error to half a cell, including negative coordinates.
- Version 4 holds authored MikkTSpace tangents across LODs. The CPU and GPU share a palette of exact `Vec4` values plus `u32` indices. Saving expands them. Version 3 loads with its legacy zero-tangent fallback.
- The optional `MeshletCutoutAtlas` rejects cutout texels before visibility writes in both rasterizers. Its single-mip RGBA atlas is bounded to 64 layers, 4,096 pixels per side and 256 MiB. Bake UV transforms and supply the matching ray material.
- The original-alpha grass probe reached 97.5023% reverse appearance agreement against a 98% requirement. That foliage path remains experimental.

## Choose the simplification path

Perspective LOD converts error into world units. The regression checks equal projected trees at scales 0.1, 1 and 10. UV error contributes alongside normal error, so a planar texture kink is visible to the simplifier.

`from_mesh_preserve_area` is opt-in for leaf surfaces. It keeps seams locked, moves only eligible open-boundary vertices and includes interior triangles in the area calculation. Separate LOD vertices keep the source mesh intact.

Disconnected foliage uses balanced spatial splits to keep redistribution local. Meshlets retain the 126-triangle limit and groups the eight-meshlet limit. Native near/far crown coverage measured 98.95% and 98.24%. Total triangle area alone cannot establish projected alpha coverage. [meshopt backport](../meshopt/SOLARIK_PATCH.md).

**1. Simplify the geometry alone.** On this flat square the centre vertex shifts the texture coordinates. With UV weights at zero, the simplified result has two triangles and the stripes run straight.

![Two triangles sharing a diagonal with straight vertical texture bands](../../docs/images/guides/uv-unweighted.png)

**2. Give UV error a weight.** Run the same simplifier with the chart-density weights from this fork. It keeps the centre vertex and the bend in the bands. The images plot the actual output indices from the planar-texture regression input.

![Four triangles meet at a centre vertex where the texture stripes bend](../../docs/images/guides/uv-weighted.png)

## Inspect work and storage

`meshlet_count`, `storage_bytes` and `bvh_node_count()` report stored data across all LODs, including the BVH root. `workset_profile` bounds queue writes for perspective projections without assuming occlusion or frustum savings. Use all-LOD admission for unsupported views. Payload bytes and queue bounds answer different questions from driver residency and frame time.

## Check a consumer

From the application root, confirm the selected crate is this local path. Then exercise the affected prepass in a native scene with GPU validation. The forest and grassland restored-view probes recorded RGB differences of 0.002703 and 0.002606 against their 0.01 bound.

```sh
cargo tree -i bevy_pbr@0.20.0
```

## Source and licenses

Current base is published `bevy_pbr` 0.20.0, SHA-256 `fb760932d1e683e7c00011f5c99e4e1cc893646a3a7b7224da6daf9bfa94853d`. The original 0.19.1 patch archive had SHA-256 `244ae7d618b51a59c913c36b0564a295cd85ea91a5e777b542bb7bdb846a23d6`. Both upstream licenses apply. Workspace formatting accounts for additional differences in Rust source.

[Original meshlet fixture limits, version history and detailed patch provenance](https://github.com/AlrikOlson/bevy_solarik/blob/1b271e68f5f6f83eec0a3a3cf09c7eb00529c90b/vendor/bevy_pbr/SOLARIK_PATCH.md).
