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

The test reduces Tungsten's 1280 x 720 image to 640 x 360 by averaging each 2 x 2 block of pixels. It renders the reference path tracer to 4,096 samples per pixel. It renders 30 realtime frames to let temporal accumulation settle, then averages the next 60 frames. It divides the image into an 8 x 8 grid of tiles and prints, for each tile, the ratio of Solarik's mean luminance to Tungsten's. It prints a third grid with the ratio of the realtime image to the reference path tracer's image. A tile whose mean in the image under the ratio is less than 5% of that image's mean is printed as `-`. `SOLARIK_BENCHMARK_CAPTURE` writes the three images as scene-linear EXR files. The run takes 64 seconds on an Apple M5 Max.

The test asserts that every realtime tile is within 10% of the same tile of the reference path tracer. Each difference from Tungsten listed below is an open renderer task. The task that removes a difference adds its tolerance assertion to the test.

## Glass of Water

Measured on 2026-12-05. Row 0 of each grid is the top of the image, and rows 6 and 7 show the floor.

Reference path tracer, 4,096 samples per pixel, against Tungsten. Whole image 1.080 of Tungsten. 33 of 64 tiles are within 5%.

```text
 1.01  1.01  1.01  1.01  1.00  1.00  1.01  1.01
 1.02  1.01  1.01  1.01  1.01  1.01  1.01  1.02
 1.03  1.02  1.01  1.02  1.04  1.01  1.02  1.03
 1.05  1.04  1.02  1.05  1.07  1.02  1.03  1.05
 1.07  1.07  1.07  1.16  1.12  1.06  1.07  1.07
 1.04  1.06  1.09  1.06  1.06  1.11  1.09  1.04
 1.42  1.36  1.34  1.42  1.38  1.21  1.21  1.39
 1.34  1.37  1.41  1.54  1.55  1.58  1.57  1.33
```

Realtime, mean of 60 frames, against Tungsten. Whole image 1.075 of Tungsten. 40 of 64 tiles are within 10%.

```text
 1.02  1.01  0.96  1.03  1.01  1.04  1.04  1.05
 1.06  1.05  0.98  0.97  0.96  1.00  1.03  1.04
 1.10  1.04  0.98  0.96  1.09  0.99  1.02  1.04
 1.09  1.06  1.01  1.07  1.06  1.01  1.04  1.08
 1.11  1.08  1.07  1.08  1.12  1.06  1.07  1.08
 1.14  1.11  1.14  1.14  1.12  1.15  1.09  1.10
 1.51  1.36  1.37  1.35  1.39  1.22  1.19  1.49
 1.39  1.38  1.30  1.49  1.49  1.55  1.57  1.39
```

Realtime, mean of 60 frames, against the reference path tracer. Whole image 0.995 of the reference. 64 of 64 tiles are within 10%.

```text
 1.00  1.00  0.95  1.02  1.01  1.03  1.03  1.04
 1.04  1.03  0.97  0.97  0.96  1.00  1.01  1.02
 1.07  1.02  0.97  0.95  1.05  0.98  1.01  1.01
 1.04  1.02  0.98  1.02  0.99  1.00  1.00  1.03
 1.03  1.01  1.00  0.93  1.01  1.00  1.00  1.01
 1.09  1.05  1.05  1.07  1.05  1.03  1.00  1.05
 1.06  1.00  1.02  0.95  1.00  1.00  0.99  1.07
 1.03  1.00  0.93  0.97  0.96  0.98  1.00  1.04
```

### Fixed: black back faces of double-sided materials in realtime

Before this comparison, the realtime image was 0.431 of Tungsten. The backdrop tiles were 0.00 to 0.04. The backdrop is a two-sided metal whose front face points away from the camera. Bevy's `prepare_world_normal` flipped the normal of a double-sided back face only for meshes without tangents. `apply_normal_mapping` flips it only when the material has a normal map. Solarik adds tangents to every ray-traced mesh, so a double-sided back face without a normal map kept the normal of its front face. Each direct-light shadow ray started on the far side of the surface and hit the surface itself.

`vendor/bevy_pbr/src/render/pbr_functions.wesl` now flips the normal in every case that does not call `apply_normal_mapping`. Upstream issue [bevyengine/bevy#26599](https://github.com/bevyengine/bevy/issues/26599) describes the same fault. The `two_sided_tests` GPU test renders two white double-sided squares, one facing the camera and one facing away. Before the fix the far-facing square measured 0.0000 against 0.4202 for the facing square. After the fix it measures 0.4216 against 0.4202.

### Open: metal Fresnel at grazing angles (both renderers)

The floor tiles are 1.21 to 1.57 of Tungsten in the reference. The floor and the backdrop are rough conductors with GGX alpha 0.1 and `specular_reflectance` 0.578596. A test build set the metal Fresnel's grazing value to 0.578596 instead of 1. In that build the reference floor tiles fell to 1.11–1.23 and the whole image to 1.038 of Tungsten.

The remaining difference comes from the shape of the conductor Fresnel curve. For the backdrop's green channel, the exact Fresnel term is 0.296 at 80° incidence. Schlick's approximation gives 0.405 at 80°, even with the grazing value set to 0.578596. OpenPBR's metal model represents both effects: a specular weight that multiplies the whole Fresnel term, and an F82 tint that sets the reflectance at 82° incidence.

### Fixed: realtime reflections on rough metal were displaced

Before this fix, the realtime backdrop tiles went from 0.80 of the reference path tracer on the left of the image to 1.31 on the right. Diagonal streaks crossed the backdrop and the floor.

When one pixel covers at most 0.00125 radians, the realtime renderer traces lighting rays for one pixel of each cell of 2 x 2, 3 x 3 or 4 x 4 pixels. The traced position moves one pixel to the right in each frame and one row down after each row of the cell. The other pixels of the cell copy the lighting of the nearest traced pixel. The denoiser blends the new lighting of each traced pixel with the lighting stored in the previous frame, which is that pixel's history. A traced pixel was a copying pixel in the previous frame, and the denoiser read its history from the pixel it had copied. That pixel lay one pixel to the same side in every frame, so the history moved one pixel per frame across the image.

Each copying pixel now also records the pixel that was traced in its own cell, and the denoiser reads the history from that pixel. It reads the copied pixel only when the cell's traced pixel has another material, lies on another plane or faces another direction. A second change applies to cells 2 or 4 pixels wide, where a copying pixel can be equally far from two traced pixels. It now copies the traced pixel of its own cell. The earlier rule always copied the pixel to the right or below, which moved a reflection 0.9 pixels left and up.

The `coarse_shading_tests` GPU test renders the reflection of a square light on a rough metal floor with cells 2, 3 and 4 pixels wide. It measures the distance between the luminance-weighted centre of the denoised reflection and the centre of the reflection rendered without the denoiser, where every pixel traces its own rays. Each value is taken from the mean of 288 frames.

| Cell width | Before, pixels (x, y) | After, pixels (x, y) |
| ---: | ---: | ---: |
| 2 | (-5.39, -2.88) | (-0.12, 0.12) |
| 3 | (4.32, 1.19) | (-0.33, -0.11) |
| 4 | (4.08, 0.21) | (-0.06, -0.03) |

On Glass of Water the realtime tiles are now 0.93 to 1.09 of the reference, and 40 of 64 tiles are within 10% of Tungsten, where 21 were before. On the backdrop outside the glass, the standard deviation of one pixel's luminance over 60 frames fell from 15.6% to 12.5% of its mean. The median frame time at 1280 x 720 on an Apple M5 Max rose from 53.19 ms to 53.73 ms (240 frames per run, mean of three runs).

### Open: realtime grain on rough metal

The realtime backdrop and floor show grain 3 to 10 pixels wide that the reference does not have. On the backdrop outside the glass, the luminance of one realtime pixel varies over 60 frames with a standard deviation of 12.5% of its mean. In the 60-frame mean, the means of 4 x 4 pixel blocks deviate 6.0% from a Gaussian blur of 24 pixels. In the reference they deviate 4.5%. The opaque denoiser averages at most 32 unfiltered samples around each traced pixel in one frame and gives that frame a weight of at least 1/16 against the history.

### Open: the realtime backdrop is too bright next to the floor

The backdrop darkens toward the floor. In a reference render of the scene without the glass, water and ice, the mean luminance of columns 0 to 239 falls from 0.206 at row 200 to 0.075 at row 265. The realtime image is 16% to 20% brighter than the reference in rows 255 to 269 of these columns. The opaque denoiser averages the pixels inside a disc around each pixel. Next to the floor it rejects the part of the disc that lies on the floor, so the average holds only the brighter backdrop pixels above.

### Open: realtime glass, water and ice

The realtime glass, water and ice show bright single-pixel speckles that Tungsten does not have. The caustic at the base of the glass is missing.
