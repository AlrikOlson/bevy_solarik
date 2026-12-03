# Reflections between dressing-room mirrors

Two facing mirrors reveal a lighting error that a single polished object can hide. The original realtime renderer replaced a reflection with diffuse irradiance after three opaque hits, turning a sequence of warm and cool bulbs into a cloudy patch. The revised renderer keeps tracing the reflected direction. A flat mirror reflects another mirror, a bulb or the room according to what its ray actually hits.

![Original realtime, revised realtime and an independent path trace of the dressing mirrors, with enlarged views at a common exposure](images/glossy-cache-vanity.png)

## Equal GPU time

Each realtime variant received **900 ms of base lighting GPU time per seed** on an Apple M5 Max using native Metal at 600 × 384. We ran seeds 17 and 811 twice, reversing the order of the variants for the timing repeat. Each budget finished within one lighting pass of the target. The held-out path trace used seeds 1019, 2027, 3121 and 4079 at 2,048 paths each. The measurements use scene-linear EXRs. All preview images use the same exposure and display transform.

| Estimate | Mean GPU ms per lighting pass | Completed passes per seed | Native RGB RMSE | RGB RMSE after 4 × 4 averaging | Mean luminance |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original realtime | 5.085 | 169–184 | 0.3754 | 0.21515 | 0.10432 |
| Realtime, up to 8 opaque hits | 5.666 | 156–163 | 0.2290 | 0.08816 | 0.08661 |
| Realtime, up to 24 sharp hits | 5.656 | 156–166 | 0.2294 | 0.06407 | 0.10124 |
| Realtime, up to 64 sharp hits | 6.003 | 141–158 | 0.2296 | 0.06366 | 0.10197 |
| Reference path tracer, same 900 ms | 2.430 | 364–379 | 0.0159 | 0.00419 | 0.10241 |
| Held-out reference, 8,192 paths/pixel | — | 2,048 | — | — | 0.10243 |

The region is the reflected mirror aperture at pixels `x = 289..398`, `y = 126..177` (end exclusive, origin at the first scanline). Each row compares mean estimate RGB with the held-out reference. RMSE weights channels equally. For the area measurement we average non-overlapping 4 × 4 blocks, omitting the incomplete blocks at the edges. Luminance uses linear Rec. 709 weights.

The selected 24-hit limit reduced native-pixel error by **39%** and area-averaged error by **70%** from the original. Mean GPU time per pass rose **11.2%**, and median time for an app update through GPU completion rose from 17.07 to 17.70 ms. Pass timestamps cover the base lighting compute work. CPU preparation, rasterization, the transparent compositor and export readback fall outside that GPU metric.

The progressive path tracer was both cheaper per pass and more accurate for this small static scene. Extending the realtime limit from 24 to 64 slightly brightened the deepest reflection but bought less than 1% further area-averaged improvement. A separate 1,200 × 768 capture, averaged to 600 × 384 in linear light, cut native-pixel error to 0.1150. Thin reflected bulbs retained substantial error at native resolution in this comparison. A subsequent native-resolution experiment measured spatial sampling, camera motion and disocclusion. Full-app physical Vulkan parity for this vanity remains open. [Sharp reflection antialiasing](reflection-antialiasing.md).

## What the cache represents

The world cache holds diffuse irradiance. At the third opaque hit, or sooner when a broad path covers a cache cell, Solarik uses that irradiance only for the diffuse part of the material. A cosine-weighted sample integrates the diffuse BRDF, including the dielectric coating and metallic fraction, under the cell’s direction-independent illumination approximation. A pure metal skips the diffuse lookup.

A separate ray follows the specular lobe. For rough reflections, direct light sampling and that continuation use matching conditional GGX densities. For ideal reflections, the discrete reflected direction owns any emitter it reaches. This preserves colored specular reflection and prevents direct diffuse light from being counted twice. The cache still cannot describe incoming angular variation for diffuse scattering. [PBRT’s path integrator](https://pbr-book.org/4ed/Light_Transport_I_Surface_Reflection/A_Better_Path_Tracer) and [NVIDIA’s cache integration guide](https://github.com/NVIDIA-RTX/SHARC/blob/main/docs/Integration.md).

General glossy paths can encounter eight opaque surfaces. An uninterrupted chain of ideal reflections can reach 24. Each path also has a ceiling of 99 glossy traversal queries, shared with alpha-blended panes. The existing consecutive-pane limit is 32. Russian roulette ends many paths earlier. At the final allowed surface, direct light receives full sampling weight and any remaining indirect reflection is truncated. Two-sided surface transport and direct-light visibility use their own established bounds.

## Reproduce

```sh
cargo run --locked -p solarik-reference -- --scene vanity --mode realtime --size 600x384 --gpu-ms 900 --out target/vanity-realtime
cargo run --locked -p solarik-reference -- --scene vanity --mode reference --size 600x384 --gpu-ms 900 --out target/vanity-budget-reference
cargo run --locked -p solarik-reference -- --scene vanity --mode reference --size 600x384 --samples 2048 --seeds 1019,2027,3121,4079 --out target/vanity-independent
cargo test --locked --test mixed_scattering --test glossy_glass --test glossy_foliage --test path_roulette -- --ignored --test-threads=1
```

For the historical comparison use the same vanity scene, capture tool and GPU timing on both variants. In a separate checkout, use the original `src/realtime/specular_gi.wesl` and `src/scene/brdf.wesl` from `057aadc` for the baseline. The subject has 74 ray instances, including brass-trimmed mirrors, dressing lights, a compact and bottles. [Capture output and timing details](reference-capture.md).

The GPU controls rotate an environment while keeping its diffuse irradiance fixed. They compare a dielectric, a half-metal and a pure metal to independent analytic expectations at the third opaque hit, and exercise an earlier diffuse-to-cache handoff. Finite mesh and analytic lights, a clear pane, two-sided foliage, primary-surface replacement and worst-case path counts provide additional regressions. The controls run on physical Metal and software Vulkan.
