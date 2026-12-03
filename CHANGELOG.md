# Changelog

## Unreleased

- Realtime cameras can opt into four samples per sharp reflection pixel. At equal lighting time, RGB error in the dressing-room mirror fell from 0.229 to 0.0129 across four seeds. Camera resets also reach temporal reconstruction. [Single-frame comparison and measured GPU cost](docs/reflection-antialiasing.md).

- Realtime mirrors now retain directional reflections when diffuse lighting moves into the world cache. At equal lighting GPU time, the reflected dressing mirror’s linear RGB error fell 39%. [Before-and-after screenshots, cost and reproduction](docs/glossy-cache.md).

- A headless command now captures the reference film, realtime HDR lighting and the actual SDR camera target for two reproducible scenes. Independent seeds and a calibrated light panel quantify uncertainty. Compact view bindings let the realtime renderer and the reference path tracer run on Apple M5 Max with Metal. [Drafting-lamp comparisons and commands](docs/reference-capture.md).

- Each reference camera now retains its own scene-linear samples. Split-screen views draw in the correct viewport, exposure changes apply on the next dispatch, and a camera reset survives a skipped frame. [Workshop screenshot comparison and GPU checks](docs/pathtracer-convergence.md#camera-history-and-exposure).

- Polished dielectrics and partial metals now preserve both their diffuse color and sharp reflections in ray-traced lighting. The reference and realtime paths track each sampled mirror event through straight glass, and rough Fresnel evaluation handles GPU rounding at normal incidence. [Measurements and GPU reproduction](docs/mixed-scattering.md).

- Reference and realtime glossy paths now preserve bright indirect radiance during Russian roulette. Black paths terminate cleanly, and saturated colors use their strongest channel to determine survival. [GPU measurements](docs/pathtracer-convergence.md#path-survival-under-a-unit-sky).

- Planetary clouds cast shadows. With a weather map, ray-traced lighting dims a directional light by the cloud its ray crosses on the way to each surface point, and the atmosphere pass dims the sunlight scattered by air below the cloud base the same way. The cloud is looked up where the sun ray meets it, so a shadow lies down-sun of its cloud and further off the lower the sun. Darkness is the flux that leaves the bottom of the cloud, direct and diffuse, from the conservative Eddington slab already used for cloud brightness; a GPU test checks it against that field (within 0.002). A cloud of optical depth 30 under a high sun passes about a third of the light. Shadows are as sharp as the weather map's texels; the built-in noise cover casts none. Composite cost rose by 0.1 to 0.2 ms at 1080p.

- Directional light now crosses the planetary atmosphere on its way to each surface point. Ray-traced lighting multiplies a directional light's transmission by the transmittance of the air between the shaded point and space, integrated over the same Rayleigh, Mie and ozone profiles the atmosphere pass uses, so a low sun is dimmer and redder at the ground than a high one and a planet seen from orbit darkens towards its terminator. `PlanetaryAtmosphere` gains `world_centre`, the planet's centre in the lit scene. A production-WGSL GPU test compares the transmittance with 64-bit quadrature (within 0.01 down to 10 degrees of elevation, 0.02 at the horizon). Sky light at a surface point still comes from the observer's sky map.

- Test fixtures: six GPU tests that stopped compiling when `ray_max_distance()` and the cloud uniform were added run again.

- Rough surfaces seen at grazing angles are no longer dark. Diffuse light is now reduced by the specular lobe's directional albedo from the split-sum table instead of the Fresnel reflectance of a smooth interface, which the table reproduces at zero roughness; the smooth value removed about 90% of the diffuse light at a view cosine of 0.02 whatever the roughness. A shading normal that faces away from the direction it is seen from is mirrored into the visible hemisphere instead of shading black, which had outlined the silhouettes of normal-mapped surfaces in dark pixels. A production-WGSL GPU test covers both.

- Planetary clouds can be driven by an application-supplied cube weather map (cover, cloud-top height, extinction scale) in a configurable shell, with an adiabatic vertical profile, independent-column treatment of partial cover, mip selection by footprint and sub-texel detail. `PlanetaryAtmosphere` gains `cloud_base`, `cloud_top`, `weather` and `cloud_detail`; the built-in noise cover remains when no map is given. [Details](docs/atmosphere.md#optional-spherical-world-mode-development).

- Planetary cloud lighting: droplet phase from the Jendersie & d'Eon (2023) HG + Draine fit with the forward peak delta-scaled, a marched sun optical depth, and a closed-form delta-Eddington diffuse field for multiple scattering. Thick cloud now reflects like thick cloud; a GPU test compares slab albedo and radiance with Monte Carlo. [Model, measured error and limits](docs/atmosphere.md#optional-spherical-world-mode-development).

- Planetary clouds are integrated on their own ray intervals instead of sharing the clear-air quadrature, and cloud extinction accepts physical liquid-cloud values (up to 0.2 m⁻¹). Cloud-march convergence error fell from 11.2% to 0.51%. Lookup fields are now clear air only. [Details and cost](docs/atmosphere.md#optional-spherical-world-mode-development).

- Optional GPU clear-sky atmosphere: Rayleigh/Mie scattering, ozone, multiple scattering, attenuated sun/moon lighting, photometric stars and aerial perspective. The visible sky, raster environment and ray-traced transport share physical radiance units. [Controls, numerical validation and limits](docs/atmosphere.md).

- Solarik now includes its own `bevy_render` fork. The CPU-visible entity lookup uses the list's main-entity ordering, preserving visible meshes while their materials load. Applications using development checkouts must apply the root Cargo patch documented in the README; tagged `v0.1.0` is unchanged.

- Realtime primary foliage now uses a depth-matched, four-path/four-vertex estimator with two-sided diffuse transport and stable leaf DLSS guides. Existing opaque pixels and caches retain their shading; [Bistro validation and measured cost](docs/foliage.md) document the limits.

- Reference foliage transmission: authored two-sided masked materials split diffuse energy across both hemispheres, with matching sampling/MIS PDFs and outgoing visibility offsets. CPU packing, production diffuse GPU contracts and a three-card backlight capture validate the implementation.

- Primary realtime glass now composites tinted transmission and ray-traced reflections after opaque rendering. Ready views suppress only TLAS-present pane draws, retaining raster fallback and deterministic background DLSS guides. Eleven production WGSL cases and an analytic scene validate transport.

- Realtime glossy reflections now resolve thin glass with tinted transmission, bounded pane chains and emission weighting. Glass stops DLSS primary-surface replacement; primary camera glass is handled by the compositor. The production transport GPU test covers both DLSS guide variants.

- Reference-pathtracer thin glass: Fresnel reflection, tinted straight-through transmission, texture-alpha coverage and two-sided outgoing offsets. [GPU and integrated scene validation, reproduction and limits](docs/glass.md).

- Sky cubemap importance sampling with cosine-hemisphere MIS for the first realtime GI bounce; black-sky fallback and counted zero samples.
- GPU sampling validation and [Bistro brightness and cost measurements](docs/sky-sampling.md). The measured baseline already meets the brightness target; faster convergence is not established.

## 0.1.0 — 2026-09-06

First tagged release, based on `bevy_solari` 0.19.1.

- Sky cubemap lighting on rays that leave the scene.
- Point and spot lights with Bevy's units and falloff.
- Alpha-tested foliage and light rays that pass through blended materials.
- A reference pathtracer that accumulates while the camera is still.
- Power-weighted light selection, with [measurements](docs/light-sampling.md) from the Bistro scene.
- Optional DLSS Ray Reconstruction.

Tested on Windows, Vulkan and an RTX 4090. Glass refraction, leaf transmission and sky importance sampling are still missing. See the [README](README.md) for setup and the current limits.
