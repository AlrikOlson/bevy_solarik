# Compare Solarik with Tungsten on CC0 benchmark scenes

Solarik's reference path tracer and its realtime renderer can render 19 standard scenes from Benedikt Bitterli's [Rendering Resources](https://benedikt-bitterli.me/resources/). Each scene archive includes an image rendered by the Tungsten path tracer. The benchmark test compares both Solarik renderers with that image, tile by tile.

![Glass of Water: Tungsten, Solarik reference path tracer at 4,096 samples per pixel, Solarik realtime mean of 60 frames](images/guides/benchmark-glass-of-water.jpg)

From left to right: Tungsten, the Solarik reference path tracer after 4,096 samples per pixel, and the mean of 60 Solarik realtime frames. All three images use the same tone mapping, and each Solarik image is 640 x 360 pixels. The [measurements](#glass-of-water) list the differences.

## Fetch the scenes

The archives are not stored in this repository. `tools/reference-capture/benchmark/scenes.json` lists each scene's download URL, SHA-256 checksum, author and licence. The fetch script downloads an archive, checks its SHA-256 and unpacks it into `target/benchmark-scenes/<id>/`. It refuses an archive member whose path would leave that directory.

```bash
python3 tools/reference-capture/benchmark/fetch.py                 # all 19 scenes, 1.0 GB unpacked
python3 tools/reference-capture/benchmark/fetch.py glass-of-water  # one scene
```

Set `SOLARIK_BENCHMARK_SCENES` to read the scenes from another directory.

| Id | Scene | Author | Shapes read | Importer notes |
|---|---|---|---:|---|
| `glass-of-water` | Glass of Water | aXel | 17 | Air bubbles in ice become cavities of index 1. Conductor `specular_reflectance` maps onto F0 only. |
| `water-caustic` | Water Caustic | Benedikt Bitterli | 10 | |
| `volumetric-caustic` | Volumetric Caustic | Benedikt Bitterli | 8 | |
| `cornell-box` | Cornell Box | Benedikt Bitterli | 8 | |
| `veach-mis` | Veach, MIS | Benedikt Bitterli | 9 | Beckmann becomes GGX. Conductor `specular_reflectance` maps onto F0 only. |
| `veach-bidir` | Veach, Bidir Room | Benedikt Bitterli | 14 | Beckmann becomes GGX. |
| `veach-ajar` | Veach, Ajar | Benedikt Bitterli | 22 | Beckmann becomes GGX. A textured `specular_reflectance` becomes 1. |
| `material-testball` | Material Test Ball | Benedikt Bitterli | 4 | The `coating` BSDF becomes grey diffuse. |
| `teapot` | Utah Teapot | Benedikt Bitterli | 3 | |
| `teapot-full` | Utah Teapot (full) | Benedikt Bitterli | 5 | Exterior media are skipped. |
| `bathroom` | Contemporary Bathroom | Mareck | 856 | Conductor `specular_reflectance` maps onto F0 only. |
| `bedroom` | Bedroom | SlykDrako | 72 | Beckmann becomes GGX. Conductor `specular_reflectance` maps onto F0 only. |
| `lamp` | Little Lamp | UP3D | 51 | Conductor `specular_reflectance` maps onto F0 only. |
| `car` | Old vintage car | piopis | 48 | |
| `car2` | Pontiac GTO 67 | thecali | 63 | |
| `house` | Victorian Style House | MrChimp2313 | 272 | |
| `spaceship` | 4060.b Spaceship | thecali | 91 | Beckmann becomes GGX. Conductor `specular_reflectance` maps onto F0 only. |
| `hair-curl` | Hair Curls | Benedikt Bitterli | 0 | Hair curves and the `sunsky` emitter are skipped. |
| `furball` | Fur Ball | Benedikt Bitterli | 0 | Hair curves and the `sunsky` emitter are skipped. |

All 19 scenes are licensed CC0-1.0. `Subject::Benchmark(index)` in `solarik-reference` loads a scene by its index in `scenes.json`.

## What the importer reads

`solarik_reference::mitsuba::parse` reads Mitsuba 3 `scene_v3.xml` files and Mitsuba 0.6 `scene_v0.6.xml` files. It converts the 0.6 camelCase parameter names to Mitsuba 3 names and substitutes `<default>` values for `$name` references. `solarik_reference::obj::read_obj` reads the Wavefront OBJ meshes. `solarik_reference::scene::benchmark::setup` turns the parsed scene into Bevy entities. It records every element that it skips or approximates as a note, and the test prints these notes.

- **Camera.** The perspective sensor's `to_world` matrix, field of view, `fov_axis` and near clip plane are used. Mitsuba's camera looks along its local +z axis with +x to the left of the image. The importer converts the field of view to Bevy's vertical field of view for the film's aspect ratio.
- **Shapes.** OBJ meshes, `rectangle` ([-1, 1]² facing +z), `cube` ([-1, 1]³), `sphere` and `disk` are read. Each shape's transform is baked into its vertices, and normals are transformed by the inverse transpose. A transform that mirrors the shape, or `flip_normals`, reverses the triangle winding. `face_normals` produces flat normals. An OBJ without normals gets smooth normals.
- **Texture coordinates.** The OBJ v coordinate is replaced by 1 - v, as Mitsuba's `flip_tex_coords` default does. `bitmap` textures (PNG, JPEG, EXR) and `checkerboard` textures are read with their `to_uv` transforms.
- **Lights.** An `area` emitter becomes the shape material's emissive radiance, emitted from the front face only, as in Mitsuba. An `envmap` (EXR, PFM or Radiance HDR) is resampled into a cubemap for `SolarikSkyLight`. Each cubemap face has a quarter of the map's width in texels, clamped to 64–1,024. A `constant` emitter becomes a uniform sky. Point, directional and `sunsky` emitters are skipped.

### BSDF mapping

| Mitsuba BSDF | Solarik `StandardMaterial` | Known difference |
|---|---|---|
| `diffuse` | `base_color` = reflectance, `reflectance` = 0, `perceptual_roughness` = 1 | None measured. |
| `conductor`, `roughconductor` | `metallic` = 1. `base_color` = exact conductor Fresnel reflectance at normal incidence from `eta` and `k`, times `specular_reflectance`. `perceptual_roughness` = √alpha. | Solarik uses Schlick's Fresnel approximation, which rises to 1 at grazing incidence. Mitsuba's Fresnel term stays at `specular_reflectance` at grazing incidence, and for real conductors it dips below its normal-incidence value between 70° and 85°. See [Glass of Water](#glass-of-water). |
| `plastic`, `roughplastic` | `base_color` = diffuse reflectance. `reflectance` = √(F0 / 0.16), with F0 = ((n − 1)/(n + 1))², capped at 1. `perceptual_roughness` = √alpha. | Mitsuba's plastic includes internal reflection between the coating and the diffuse base. Solarik adds a specular lobe to a diffuse lobe. Not yet measured. |
| `dielectric`, `roughdielectric` | `specular_transmission` = 1, `thickness` = 1 (solid transport), `ior` = interior index / exterior index, `cull_mode` = none | Solarik takes an absolute index for the volume inside each closed mesh. A relative index below 1, such as an air bubble inside ice, becomes air of index 1. |
| `thindielectric` | Thin glass: `specular_transmission` = 1, `thickness` = 0, `AlphaMode::Blend`, double-sided | None measured. |
| `twosided` | `double_sided` = true, `cull_mode` = none | None. |
| `mask` | The opacity map is stored in the base colour texture's alpha channel, with `AlphaMode::Mask(0.5)` | Opacity between 0 and 1 is rounded to 0 or 1. |
| `bumpmap` | Skipped | The surface renders without its bump detail. |
| `null` | The shape is skipped unless it emits light | None. |
| Beckmann microfacet distribution | GGX with the same alpha | GGX has a longer tail of reflection at angles far from the mirror direction. |
| `coating`, hair, participating media | Skipped, or replaced by grey diffuse for `coating` | These scenes are not comparable yet. |

## Run the comparison

```bash
python3 tools/reference-capture/benchmark/fetch.py glass-of-water
SOLARIK_BENCHMARK_CAPTURE=target/benchmark-captures \
  cargo test --release -p solarik-reference --bins glass_of_water -- --ignored --nocapture
```

The test reduces Tungsten's 1280 x 720 image to 640 x 360 by averaging each 2 x 2 block of pixels. It renders the reference path tracer to 4,096 samples per pixel. It renders 30 realtime frames to let temporal accumulation settle, then averages the next 60 frames. It divides the image into an 8 x 8 grid of tiles and prints, for each tile, the ratio of Solarik's mean luminance to Tungsten's. A tile whose Tungsten mean is less than 5% of the image mean is printed as `-`. `SOLARIK_BENCHMARK_CAPTURE` writes the three images as scene-linear EXR files. The run takes 65 seconds on an Apple M5 Max.

The test currently asserts only that both images exist. Each difference listed below is an open renderer task. The task that removes a difference adds its tolerance assertion to the test.

## Glass of Water

Measured on 2026-12-05. Each grid shows the ratio of Solarik to Tungsten for each tile. Row 0 is the top of the image, and rows 6 and 7 show the floor.

Reference path tracer, 4,096 samples per pixel. Whole image 1.081 of Tungsten. 33 of 64 tiles are within 5%.

```text
 1.01  1.01  1.01  1.01  1.00  1.00  1.01  1.01
 1.02  1.01  1.01  1.01  1.01  1.01  1.01  1.02
 1.03  1.02  1.01  1.02  1.04  1.01  1.02  1.03
 1.05  1.04  1.02  1.05  1.07  1.02  1.03  1.05
 1.07  1.07  1.07  1.16  1.12  1.06  1.07  1.07
 1.04  1.06  1.09  1.06  1.07  1.11  1.09  1.04
 1.42  1.36  1.35  1.42  1.38  1.21  1.21  1.39
 1.34  1.37  1.41  1.54  1.55  1.57  1.57  1.33
```

Realtime, mean of 60 frames. Whole image 1.075 of Tungsten. 21 of 64 tiles are within 10%.

```text
 0.91  0.88  0.82  1.00  1.03  1.15  1.17  1.19
 0.93  0.89  0.80  0.92  0.99  1.12  1.16  1.19
 0.96  0.89  0.83  0.96  1.09  1.10  1.17  1.20
 0.94  0.91  0.88  1.05  1.07  1.15  1.19  1.25
 1.00  0.94  0.96  1.06  1.14  1.22  1.26  1.29
 1.07  1.00  1.08  1.15  1.13  1.28  1.23  1.36
 1.38  1.26  1.32  1.35  1.38  1.25  1.22  1.62
 1.28  1.25  1.22  1.57  1.39  1.76  1.84  1.55
```

### Fixed: black back faces of double-sided materials in realtime

Before this comparison, the realtime image was 0.431 of Tungsten. The backdrop tiles were 0.00 to 0.04. The backdrop is a two-sided metal whose front face points away from the camera. Bevy's `prepare_world_normal` flipped the normal of a double-sided back face only for meshes without tangents. `apply_normal_mapping` flips it only when the material has a normal map. Solarik adds tangents to every ray-traced mesh, so a double-sided back face without a normal map kept the normal of its front face. Each direct-light shadow ray started on the far side of the surface and hit the surface itself.

`vendor/bevy_pbr/src/render/pbr_functions.wesl` now flips the normal in every case that does not call `apply_normal_mapping`. Upstream issue [bevyengine/bevy#26599](https://github.com/bevyengine/bevy/issues/26599) describes the same fault. The `two_sided_tests` GPU test renders two white double-sided squares, one facing the camera and one facing away. Before the fix the far-facing square measured 0.0000 against 0.4202 for the facing square. After the fix it measures 0.4216 against 0.4202.

### Open: metal Fresnel at grazing angles (both renderers)

The floor tiles are 1.21 to 1.57 of Tungsten in the reference. The floor and the backdrop are rough conductors with GGX alpha 0.1 and `specular_reflectance` 0.578596. A test build set the metal Fresnel's grazing value to 0.578596 instead of 1. In that build the reference floor tiles fell to 1.11–1.23 and the whole image to 1.038 of Tungsten.

The remaining difference comes from the shape of the conductor Fresnel curve. For the backdrop's green channel, the exact Fresnel term is 0.296 at 80° incidence. Schlick's approximation gives 0.405 at 80°, even with the grazing value set to 0.578596. OpenPBR's metal model represents both effects: a specular weight that multiplies the whole Fresnel term, and an F82 tint that sets the reflectance at 82° incidence.

### Open: realtime rough-metal reflections

In the top row of tiles, the realtime backdrop goes from 0.82 of Tungsten on the left to 1.19 on the right. The reference measures 1.00 to 1.01 on the same row. Diagonal streaks are visible across the realtime backdrop and floor. Tungsten has a bright reflection of the light behind the glass. In the realtime image this reflection is spread across the backdrop.

### Open: realtime glass, water and ice

The realtime glass, water and ice show bright single-pixel speckles that Tungsten does not have. The caustic at the base of the glass is missing.
