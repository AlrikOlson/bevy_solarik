# The foliage simplifier backport

Solarik’s leaf converter can ask meshoptimizer to clamp attribute error before adding positional error. This matters when strong UV variation on a small leaf can dominate the estimated cost of simplifying it.

## Find the implementation

The Rust option is `SimplifyOptions::ErrorClamped` (bit 8). Its C++ entry is `meshopt_SimplifyErrorClamped`. Bevy PBR enables it on the opt-in foliage conversion path. The standard simplifier keeps its existing behaviour. [Pinned upstream simplifier](https://github.com/zeux/meshoptimizer/blob/c313abae7de39cc928966e53b7cb405f04bde45e/src/simplifier.cpp).

## Reproduce the regression

A unit-area surface with highly variable UVs used to report 141350.64 units of error. The regression in `meshlet/lod_attributes.rs` exercises that case. From the Solarik root, run the processor tests.

```sh
cargo test --locked -p bevy_pbr --features meshlet_processor --lib lod_attributes
```

The build script tracks the compiled C++ files and public header so a local edit rebuilds the native archive.

**1. Start with the regression mesh.** The four corners are locked. The movable centre vertex of this one-unit square has a U coordinate of 1,000.

![A square split into four triangles around the highlighted movable centre vertex](../../docs/images/guides/mesh-input.png)

**2. Read the reduced result.** The library returns two triangles either way. On this input the reported error fell from 141,350.6 to 1 when the clamp was enabled. The diagonal shown here comes from the returned indices.

![The same locked square reduced to two triangles; the centre vertex is gone](../../docs/images/guides/mesh-reduced.png)

## Source and licenses

The base is crates.io `meshopt` 0.6.2, checksum `e01e77ead21976b3a9f01ec1724f766923da74f0726364e2b0f425658935d71a`. The Rust binding revision is `585fe7f5120df13f494bcde7134d8b115fc28213`. Its MIT/Apache-2.0 licenses and Arseny Kapoulkine’s MIT attribution for the embedded meshoptimizer apply. [Owning Bevy patch](../bevy_pbr/SOLARIK_PATCH.md).
