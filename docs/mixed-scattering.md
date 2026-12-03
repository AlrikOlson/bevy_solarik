# Light transport on smooth mixed materials

Solarik treats an ideal mirror reflection as a discrete event. The ray has
one possible direction, and its weight is the Fresnel reflectance divided by
the probability of selecting that lobe. `BrdfSample.solid_angle_pdf` is zero
for this event. A diffuse or rough GGX sample carries the evaluated continuous
BSDF times the incident cosine, divided by the mixture’s solid-angle density.

Direct-light sampling evaluates the continuous lobes. A sampled mirror ray
owns the light it reaches, including after crossing a straight-through pane.
Continuous rays and finite emissive geometry share light through multiple
importance sampling. The realtime primary glossy pass samples only the
specular lobe because ReSTIR shades the diffuse primary separately. Subsequent
glossy vertices sample both lobes. The existing three-vertex glossy budget
still ends in the world cache.

These sampling conventions are described in PBRT’s BSDF interface and appear in
Mitsuba’s smooth plastic material. [PBRT, BSDF representation](https://pbr-book.org/4ed/Reflection_Models/BSDF_Representation).
[Mitsuba, smooth plastic](https://github.com/mitsuba-renderer/mitsuba3/blob/master/src/bsdfs/plastic.cpp).

## GPU controls

The test fixes the camera at normal incidence and uses a base color of
(0.8, 0.35, 0.12), reflectance 0.5 and metallicities 0, 0.5 and 1. It runs
the reference kernel, bounded surface path, glossy secondary path and
specular-only primary against the same procedural lighting. A ring light
misses the ideal reflection direction. Separate finite-source controls use
emissive geometry and an analytic light, with and without a clear pane.

For smooth materials under a unit sky, the expected result in each channel is
`F0 + base × (1 − metallic) × (1 − F0)² × 20/21`. The last factor integrates
Schlick transmission over the cosine-weighted exit hemisphere. The disk and
ring controls use the integral over their angular bounds. A rough GGX
control uses independent CPU quadrature with 8,192 cosine intervals. The
fixture supplies a closed-form split-sum table so its material response can
be integrated independently. Mesh intersection, light visibility and sky
radiance come from the test scene.

Each cell gives mean **linear red** over 32,768 paths. The test compares all
three channels with an absolute tolerance of 0.012. Directional density and
continuous BSDF evaluations have a tolerance of 0.00001.

| Material and light | Expected | Reference | Surface | Glossy secondary |
| --- | ---: | ---: | ---: | ---: |
| Smooth dielectric, uniform sky | 0.7422 | 0.7400 | 0.7416 | 0.7401 |
| Half-metal, analytic disk behind a clear pane | 0.4684 | 0.4711 | 0.4690 | 0.4674 |
| Smooth metal, ring outside the mirror direction | 0 | 0 | 0 | 0 |
| Rough metal, uniform sky | 0.7327 | 0.7338 | 0.7329 | 0.7325 |

At revision `e958e64`, the dielectric sky result was 0.970 in the reference
path, 0.969 in the surface path and 0.276 at a glossy secondary vertex. The
corrected specular-only primary returns exactly 0.04 for that dielectric
under the same sky. Apple M5 Max Metal and Mesa Lavapipe 26.3.1 software
Vulkan passed the controls on December 2, 2026. The test also covers a rough
reflection where a computed cosine rounded to 1.000000119 on Vulkan.

```sh
cargo test --locked --test mixed_scattering -- --ignored
```

Set `SOLARIK_MIXED_CAPTURE` to a directory to save the floating-point control
images. Set `SOLARIK_MIXED_PREVIEW` to save three material spheres lit by a
studio environment, with 4,096 samples per pixel. Colors are scene-linear RGB
Portable Float Maps. The preview uses the production BSDF at analytic sphere
intersections. The opposing dressing mirrors exercise the cache in a full scene. Hardware DLSS output remains unmeasured. [Directional cache response and equal-time images](glossy-cache.md).
