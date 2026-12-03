# bevy_solarik

Solarik adds ray-traced lighting to Bevy 0.20.0. Give a scene a sky, hang a lamp, or put a tree in front of a window. A separate pathtracer lets you check how the same scene looks after the light has had time to converge.

## Render a drafting desk

From this checkout, run the following command on a GPU that supports ray queries. It renders a drafting lamp shining on a sheet of paper. The scene ships with the project.

```sh
cargo run --locked -p solarik-reference -- --scene desk --mode realtime --out target/first-desk
```

Open `target/first-desk/desk-realtime-17-display.png` for the camera image. The folder also contains a second sampling seed, scene-linear EXRs and a manifest with the GPU and frame timings. Use a fresh output directory when you repeat the capture.

![The drafting desk in the first-frame example, captured on Apple M5 Max with Metal](docs/images/first-desk-display.png)

The desk uses Solarik’s realtime lighting, which builds on Bevy Solari’s ReSTIR direct and indirect lighting and world-space radiance cache. DLSS Ray Reconstruction is available as an optional feature. The Bistro images were captured on an RTX 4090 with Vulkan.

[Releases](https://github.com/AlrikOlson/bevy_solarik/releases) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)

## Bistro in Solarik

![Bistro street in daylight, rendered with Solarik](docs/images/bistro-day.png)

![Bistro terrace at dusk, rendered with Solarik](docs/images/bistro-night.png)

Native 4K captures from the September 7, 2026 integrated development build with the
[GPU atmosphere](docs/atmosphere.md), DLSS Ray Reconstruction and the
Bistro interior reimported at its correct scale. They show development code
beyond the `v0.1.0` tag.
Day uses 512 fixed-pose warmup frames and dusk uses 1,024. The
[capture record](docs/readme-captures.md) includes measured settling, settings
and source provenance. Dark regions, softness and spatial variation remain.
The scene supplies exposure and lights; extra grading and local artistic fog
are disabled. No DLSS 5 Neural Rendering is applied.

Scene: [Amazon Lumberyard Bistro, via NVIDIA ORCA](https://developer.nvidia.com/orca/amazon-lumberyard-bistro),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), using the
[qian-o glTF conversion](https://github.com/qian-o/GLTF-Assets).
The local import converts materials/textures, rescales geometry, adds lamp
lights and foliage transmission, and uses a procedural sky.

## Day-to-night response

![Bistro after sunset with bounded GI history](docs/images/bistro-temporal-response.png)

September 7 development night control at 1280×720 with Ray Reconstruction, the
GPU atmosphere, correctly scaled Bistro interior and 4,096 fixed-pose warmup frames.
GI limits old endpoint lifetime and accounts for world-cache update cadence. The
[response test](docs/temporal-response.md) preserves the earlier transition
measurements; this image shows the current renderer at a fixed night state.
The [capture record](docs/readme-captures.md) documents the remaining settling.

## What changed

- Development builds add optional [planetary atmosphere geometry and procedural clouds](docs/atmosphere.md#optional-spherical-world-mode-development), with finite shell clipping, opaque-depth composition and numerical orbital checks. Existing local-ground mode stays available.

- The optional [GPU atmosphere](docs/atmosphere.md) supplies Rayleigh/Mie scattering, ozone, multiple scattering, physical sun/moon attenuation, stars and aerial perspective. Its disk-free cubemap lights rays that leave the scene.
- Point and spot lights use Bevy's light units and falloff.
- Alpha masks let rays pass through gaps in leaves. Authored double-sided masked leaf transmission is supported by the reference pathtracer, primary-foliage realtime pass and bounded glossy/glass reflections. World-cache propagation and ReSTIR GI secondary endpoints also combine both leaf hemispheres; [foliage notes](docs/foliage.md#restir-gi-endpoints) describe side-safe reuse and the remaining primary receiver integration.
- Development builds resolve [tinted thin glass](docs/glass.md) in reference, realtime camera and glossy paths. Camera panes replace their raster draws when ready. Opaque walls behind glass block the distant background even when raster culling omits them. Direct-light shadows and GI connections include straight pane tint and Fresnel loss.
- On a realtime camera, add `SolarikReflectionAntialiasing` for four within-frame samples of sharp opaque reflections. Cameras with Bevy temporal jitter use their existing reconstruction. [Dressing-room comparison, measured cost and setup](docs/reflection-antialiasing.md).
- The reference pathtracer keeps accumulating while the camera is still. Capture the reference film and realtime HDR buffer with the [headless scene capture guide](docs/reference-capture.md).
- Development builds expose the reference pathtracer's CPU/GPU dispatch timing through Bevy's optional `RenderDiagnosticsPlugin`, under `render/pathtracer`. Enable render diagnostics in the application and read its `DiagnosticsStore`; timing is unavailable when diagnostics or the backend's timestamp support are absent. The span measures the pathtrace dispatch, not total frame time or accumulation-texture clearing.
- Light selection favors brighter lights and larger emitters. This reduced reference-render noise in the Bistro tests; it did not measurably improve the raw realtime output.

The [aperture-light audit](docs/aperture-lights.md) rechecks lantern and Bistro pavement brightness against the current reference.

The [lighting notes](docs/lighting.md) cover the implementation and tradeoffs. The [light-sampling measurements](docs/light-sampling.md) include the results and their limits.

## Usage

Development builds expose `SolarikRaySettings` through the prelude. Insert
`SolarikRaySettings::new(max_distance, relative_min_distance)?` as a resource
to choose the scene's traversal range in render units. The defaults retain
the existing 100,000-unit maximum and zero coordinate-relative floor.
The optional floor multiplies the largest absolute ray-origin coordinate;
it can suppress large-coordinate self-intersections but skips nearby occluders.
Increasing the maximum does not improve floating-point geometry precision.
Reset view histories after changing these settings. Invalid or nonfinite
settings are rejected before GPU upload. These settings apply to reference,
realtime, shadow and glass traversal, without prescribing world units.

The historical `v0.1.0` tag targets Bevy 0.19.1 as shown below. Current development uses Bevy 0.20.0, wgpu/Naga 30.0.1 and WESL 0.6.0; use the local checkout and all root patches in the following development example. Both examples enable DLSS Ray Reconstruction.

```toml
[dependencies]
bevy = { version = "0.19.1", features = ["dlss"] }
bevy_solarik = { git = "https://github.com/AlrikOlson/bevy_solarik", tag = "v0.1.0", features = ["dlss"] }
```

Development checkouts include Solarik's fork of `bevy_render`, which fixes visible
meshes being lost while their materials load. Applications using this checkout
must select the same fork for Bevy's transitive dependencies in their **root**
Cargo.toml (Cargo does not inherit dependency patches):

```toml
[dependencies]
bevy = { version = "=0.20.0", features = ["dlss"] }
bevy_solarik = { path = "../bevy_solarik", features = ["dlss"] }

[patch.crates-io]
bevy_render = { path = "../bevy_solarik/vendor/bevy_render" }
bevy_pbr = { path = "../bevy_solarik/vendor/bevy_pbr" }
wgpu-core = { path = "../bevy_solarik/vendor/wgpu-core" }
wgpu-hal = { path = "../bevy_solarik/vendor/wgpu-hal" }
```

This fork is a development change; it is not included in `v0.1.0`.
See [renderer integration and validation](docs/renderer-fork.md).

```rust,ignore
use bevy::prelude::*;
use bevy_solarik::prelude::*;

fn main() {
    App::new()
        .add_plugins(DefaultPlugins)
        .add_plugins(SolarikPlugins)
        .add_systems(Startup, setup)
        .run();
}

fn setup(mut commands: Commands) {
    commands.spawn((
        Camera3d::default(),
        SolarikLighting::default(), // pulls in Hdr and the prepasses it needs
        Msaa::Off,
        bevy::anti_alias::dlss::Dlss::<bevy::anti_alias::dlss::DlssRayReconstructionFeature> {
            perf_quality_mode: bevy::anti_alias::dlss::DlssPerfQualityMode::Dlaa,
            reset: false,
        },
    ));
    // every mesh that should be lit, and light others, also needs RaytracingMesh3d
}
```

Development checkouts can generate a procedural sky with the optional [AtmospherePlugin](docs/atmosphere.md#application-setup). To use a supplied sky, insert `SolarikSkyLight` with a loaded cubemap handle. Its values should use the same radiance units as the scene:

```rust,ignore
commands.insert_resource(SolarikSkyLight {
    image: Some(sky_cubemap),
    intensity: 1.0,
});
```

Meshes need exactly `POSITION`, `NORMAL`, `UV_0` and `TANGENT` with u32 indices to go into the ray-traced scene; anything else stays raster-only. The camera's `Msaa` has to be off. `SolarikLighting::reset` drops screen-space and world-cache history for one frame on a camera cut, origin shift or material discontinuity, retaining GPU allocations. It automatically returns to false after extraction; separate upscalers may need their own reset. `SolarikPlugins::required_wgpu_features()` is what the GPU has to support; if it does not, the plugins log a warning and do nothing.

Imported glTF may need its u16 indices converted to u32 and tangents generated first. The larger scene tests use a separate local rig that is not included in this repository. Solarik and [bevy_dlss5](https://github.com/AlrikOlson/bevy_dlss5), the DLSS 5 Neural Rendering plugin, can share one NGX instance; the two plugins are separate repositories.

## Native graphics inspection

The optional `graphics_debug` feature exposes capture-only snapshots under
`scene::graphics_debug`, `realtime::graphics_debug` and the vendored public
`bevy_pbr::experimental::meshlet::graphics_debug` namespace. It adds `COPY_SRC`
to the corresponding production storage/indirect buffers; default features do
not change their usage flags or install readback systems.

`RaytracingSceneBindings::debug` records current buffers, logical ray instance
count, active/capacity TLAS entries, BLAS publication generation and material
change tick. The other helpers return labelled handles to current cache and
VG inputs, work statistics and software/hardware indirect arguments. Call them
after the actual render frame and before cleanup, then perform bounded explicit
GPU copies. Buffer capacity, sampled bytes and driver AS memory are distinct.
These APIs do not provide alpha traversal counts or hardware occupancy.

The owning application brackets capture only after deferred extraction has
completed. Keep capture/readback overhead separate from uncaptured performance.
No NVIDIA SDK or interception library is vendored by this feature.

## Requirements

- A GPU and backend with ray queries and bindless resources. Native Metal on Apple M5 Max runs the complete [reference and realtime capture](docs/reference-capture.md). `SolarikPlugins::required_wgpu_features()` lists the required feature flags.
- Bevy 0.20.0 and wgpu 30.0.1, with Rust 1.98.0 pinned by this checkout (Bevy requires at least 1.97.1). Use this crate in place of `bevy_solari`. Development checkouts require all root patches shown above; the historical `v0.1.0` setup does not.
- A zstd decoder for Bevy's KTX2 lookup tables. The default `zstd_rust` feature supplies one. For the C decoder, use `default-features = false` and enable `zstd_c`.
- For the optional `dlss` feature: NVIDIA DLSS SDK 310.9.1 (`DLSS_SDK`), `VULKAN_SDK` and libclang at build time, plus `nvngx_dlssd.dll` next to the executable. `dlss_wgpu` 6 requires the complete SDK including its D3D helper header even for Vulkan builds. Without this feature, the output is raw ReSTIR lighting with no denoiser.
- Composable shaders are WESL 0.6 modules with physical module imports and conditional `@if` attributes. Self-contained kernels remain WGSL. DLSS RR depth uses R32Float; local generic publication/readiness, material retention, meshlet and Vulkan storage/TLAS patches remain part of the development contract.

## Known limits

- The deferred rendering path is required. Authored double-sided masked diffuse transmission is supported by the reference pathtracer and bounded realtime primary/reflected foliage paths. GI secondary endpoints preserve the sampled leaf side during reuse; primary ReSTIR receiver payloads still lack foliage transmission. See [foliage setup and validation](docs/foliage.md).
- An emissive mesh can have at most 65,535 triangles. The scene can have at most 65,535 light sources in total.
- The first realtime GI bounce importance-samples the sky cubemap with hemisphere MIS. The world cache and specular paths retain their existing sampling. See [measurements and limits](docs/sky-sampling.md).
- Alpha testing adds GPU work. Thin glass transport applies to pathtracer camera/BSDF rays and realtime glossy paths; primary panes composite after opaque lighting. Reference and realtime direct-light shadows and GI connections include pane tint and Fresnel loss. Smooth reflections see finite point/spot spheres and directional disks. Rough/volumetric refraction remains unsupported.
- This is still an experimental renderer. Check the reference pathtracer when judging lighting changes.

## Building

From a standalone clone:

```text
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo nextest run --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

`cargo nextest` is a separate test runner; `cargo test --workspace` also works. A clone uses its own `target/` directory. Set `CARGO_TARGET_DIR` if you want to share a build cache.

## Credits and license

Originally based on `bevy_solari` 0.19.1 by JMS55 and the Bevy contributors. Solarik is developed independently under its [own contribution and validation criteria](CONTRIBUTING.md). The [historical source comparison](docs/upstream-0.19.1.diff) is an archived provenance snapshot and is not maintained as a current diff.

Licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), your choice.
