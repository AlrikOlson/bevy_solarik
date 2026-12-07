# Compare Solarik with Tungsten on CC0 benchmark scenes

Solarik's reference path tracer and its realtime renderer can render 17 of the 19 standard scenes from Benedikt Bitterli's [Rendering Resources](https://benedikt-bitterli.me/resources/). Each scene archive includes an image rendered by the Tungsten path tracer. The benchmark tests compare both Solarik renderers with that image, tile by tile. The [survey](#survey-of-all-scenes) lists the result and the cause of each difference for every scene.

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
| `volumetric-caustic` | Volumetric Caustic | Benedikt Bitterli | 8 | The interior medium is skipped. The cube with a `null` BSDF that bounds the medium is skipped. |
| `cornell-box` | Cornell Box | Benedikt Bitterli | 8 | |
| `veach-mis` | Veach, MIS | Benedikt Bitterli | 9 | Beckmann becomes GGX. Conductor `specular_reflectance` maps onto F0 only. |
| `veach-bidir` | Veach, Bidir Room | Benedikt Bitterli | 14 | Beckmann becomes GGX. |
| `veach-ajar` | Veach, Ajar | Benedikt Bitterli | 22 | Beckmann becomes GGX. A textured `specular_reflectance` becomes 1. |
| `material-testball` | Material Test Ball | Benedikt Bitterli | 4 | The `coating` BSDF becomes grey diffuse. |
| `teapot` | Utah Teapot | Benedikt Bitterli | 3 | |
| `teapot-full` | Utah Teapot (full) | Benedikt Bitterli | 5 | Interior and exterior media are skipped. |
| `bathroom` | Contemporary Bathroom | Mareck | 856 | Conductor `specular_reflectance` maps onto F0 only. |
| `bedroom` | Bedroom | SlykDrako | 72 | Beckmann becomes GGX. Conductor `specular_reflectance` maps onto F0 only. |
| `lamp` | Little Lamp | UP3D | 51 | Conductor `specular_reflectance` maps onto F0 only. |
| `car` | Old vintage car | piopis | 48 | |
| `car2` | Pontiac GTO 67 | thecali | 63 | |
| `house` | Victorian Style House | MrChimp2313 | 272 | The environment map's largest value is 174,123, above the 65,504 of a 16-bit float: the sky cube stores the map divided by 2.658, and the sky light's intensity is multiplied by 2.658. |
| `spaceship` | 4060.b Spaceship | thecali | 91 | Beckmann becomes GGX. Conductor `specular_reflectance` maps onto F0 only. |
| `hair-curl` | Hair Curls | Benedikt Bitterli | 0 | Hair curves and the `sunsky` emitter are skipped. |
| `furball` | Fur Ball | Benedikt Bitterli | 0 | Hair curves and the `sunsky` emitter are skipped. |

All 19 scenes are licensed CC0-1.0. `Subject::Benchmark(index)` in `solarik-reference` loads a scene by its index in `scenes.json`.

## What the importer reads

`solarik_reference::mitsuba::parse` reads Mitsuba 3 `scene_v3.xml` files and Mitsuba 0.6 `scene_v0.6.xml` files. It converts the 0.6 camelCase parameter names to Mitsuba 3 names and substitutes `<default>` values for `$name` references. `solarik_reference::obj::read_obj` reads the Wavefront OBJ meshes. `solarik_reference::scene::benchmark::setup` turns the parsed scene into Bevy entities. It records every element that it skips or approximates as a note, and the test prints these notes.

- **Camera.** The perspective sensor's `to_world` matrix, field of view, `fov_axis` and near clip plane are used. Mitsuba's camera looks along its local +z axis with +x to the left of the image. The importer converts the field of view to Bevy's vertical field of view for the film's aspect ratio.
- **Shapes.** OBJ meshes, `rectangle` ([-1, 1]² facing +z), `cube` ([-1, 1]³), `sphere` and `disk` are read. Each shape's transform is baked into its vertices, and normals are transformed by the inverse transpose. A transform that mirrors the shape, or `flip_normals`, reverses the triangle winding. `face_normals` produces flat normals. An OBJ without normals gets smooth normals.
- **Texture coordinates.** The OBJ v coordinate is replaced by 1 - v, as Mitsuba's `flip_tex_coords` default does. `bitmap` textures (PNG, JPEG, EXR) and `checkerboard` textures are read with their `to_uv` transforms.
- **Lights.** An `area` emitter becomes the shape material's emissive radiance. Mitsuba and Tungsten emit from the front face of the shape only, also under a `twosided` BSDF. Solarik emits from the front face of a single-sided material and from both faces of a double-sided one, so the importer makes every emitting shape single-sided; see [emission from back faces](#emission-from-back-faces). An `envmap` (EXR, PFM or Radiance HDR) is resampled into a cubemap for `SolarikSkyLight`. Each cubemap face has a quarter of the map's width in texels, clamped to 64–1,024. The cube texture holds 16-bit floats, so radiance above 65,504 is stored as 65,504 and the importer notes the number of affected pixels. In the realtime renderer the camera's background is a Bevy `Skybox` of the same cubemap. A `constant` emitter becomes a uniform sky. Point, directional and `sunsky` emitters are skipped.
- **Named elements.** A `<ref>` can name a BSDF, texture or medium at any depth of the file. A shape that refers to an unknown id is an error.

### BSDF mapping

| Mitsuba BSDF | Solarik `StandardMaterial` | Known difference |
|---|---|---|
| `diffuse` | `base_color` = reflectance, `reflectance` = 0, `perceptual_roughness` = 1 | None measured. |
| `conductor`, `roughconductor` | `metallic` = 1. `base_color` = exact conductor Fresnel reflectance at normal incidence from `eta` and `k`, times `specular_reflectance`. `perceptual_roughness` = √alpha. | Solarik uses Schlick's Fresnel approximation, which rises to 1 at grazing incidence. Mitsuba's Fresnel term stays at `specular_reflectance` at grazing incidence, and for real conductors it dips below its normal-incidence value between 70° and 85°. See [Glass of Water](#glass-of-water). |
| `plastic`, `roughplastic` | `base_color` = diffuse reflectance. `reflectance` = √(F0 / 0.16), with F0 = ((n − 1)/(n + 1))², capped at 1. `perceptual_roughness` = √alpha. | Mitsuba's plastic includes internal reflection between the coating and the diffuse base. Solarik adds a specular lobe to a diffuse lobe. Not yet measured. |
| `dielectric`, `roughdielectric` | `specular_transmission` = 1, `thickness` = 1 (solid transport), `ior` = interior index / exterior index, `cull_mode` = none | Solarik takes an absolute index for the volume inside each closed mesh. A relative index below 1, such as an air bubble inside ice, becomes air of index 1. |
| `thindielectric` | Thin glass: `specular_transmission` = 1, `thickness` = 0, `AlphaMode::Blend`, double-sided | None measured. |
| `twosided` | `double_sided` = true, `cull_mode` = none. A shape that emits light stays single-sided, with `cull_mode` = none. | The back face of an emitting shape reflects no light. Only the 2 emitters of `veach-bidir` have a `twosided` BSDF that reflects light (50%). |
| `mask` with an opacity bitmap | The opacity map is stored in the base colour texture's alpha channel, with `AlphaMode::Mask(0.5)` | Opacity between 0 and 1 is rounded to 0 or 1. |
| `mask` with a constant opacity | `AlphaMode::Blend` with the opacity as the base colour's alpha: the share 1 − opacity of the light passes straight through | None measured. |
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

## Survey of all scenes

```bash
python3 tools/reference-capture/benchmark/fetch.py
SOLARIK_BENCHMARK_CAPTURE=target/benchmark-captures \
  cargo test --release -p solarik-reference --bins survey -- --ignored --nocapture
```

The `survey` test renders every scene of the manifest at half of Tungsten's film size in each direction. The reference path tracer renders 1,024 samples per pixel; `SOLARIK_BENCHMARK_SAMPLES` sets another count. The realtime renderer renders 30 settle frames, and the test then takes each pixel's mean and standard deviation over the next 60 frames. `SOLARIK_BENCHMARK_SETTLE=400` sets another number of settle frames. `SOLARIK_BENCHMARK_ONLY=car,car2` limits the run to the named scenes. `SOLARIK_BENCHMARK_DIFFUSE=1` loads every material without specular transmission as a diffuse reflector of its base colour (reflectance 0, metallic 0, roughness 1) in both renderers; the importer's notes then name the variant. `SOLARIK_BENCHMARK_COVERAGE=taa` renders the realtime images with Bevy's temporal antialiasing, as the showcase recorder does. `SOLARIK_BENCHMARK_COVERAGE=grid` moves the sample position inside each pixel to the four centres of a 2 x 2 grid, one centre per frame, and runs no antialiasing pass. The test prints one table row per scene, then one line per scene with the importer's notes. With `SOLARIK_BENCHMARK_CAPTURE` it also writes `{scene}-deviation.exr`, whose red channel holds each realtime pixel's standard deviation of luminance and whose green channel holds its mean luminance. The run of all scenes takes 174 seconds on an Apple M5 Max.

The realtime images use the default [lighting rate](showcase.md#lighting-rays-per-pixel), in which the pixels of a square cell share one set of lighting rays. At the survey's image sizes the cells are 4 pixels wide in `water-caustic`, `volumetric-caustic` and `cornell-box`; 3 pixels in `glass-of-water`, `veach-mis`, `material-testball`, `teapot`, `teapot-full`, `car2` and `house`; 2 pixels in `veach-bidir` and `lamp`; and 1 pixel in `veach-ajar`, `bathroom`, `bedroom`, `car` and `spaceship`.

Measured on 2026-12-06 on an Apple M5 Max:

| Scene | Size | Reference / Tungsten | Tiles within 5% | Within 10% | Worst tile | Realtime / reference | Tiles within 10% | Worst tile | Deviation, median tile | Deviation, highest tile | Frame ms |
|---|---|---:|---:|---:|---|---:|---:|---|---:|---|---:|
| `glass-of-water` | 640 x 360 | 1.080 | 32 of 64 | 45 | (5, 7) 1.57 | 0.996 | 64 of 64 | (0, 5) 1.09 | 16.5% | (6, 6) 223.9% | 36.0 |
| `water-caustic` | 512 x 512 | 1.114 | 2 of 64 | 3 | (6, 5) 0.03 | 0.692 | 2 of 39 | (3, 3) 0.00 | 6.9% | (4, 2) 27.7% | 3.4 |
| `volumetric-caustic` | 512 x 512 | 1.744 | 2 of 64 | 2 | (3, 0) 7.31 | 0.481 | 33 of 64 | (3, 0) 0.01 | 1.9% | (0, 7) 7.0% | 4.3 |
| `cornell-box` | 512 x 512 | 1.001 | 63 of 63 | 63 | (1, 5) 1.00 | 0.975 | 55 of 63 | (2, 0) 0.84 | 2.7% | (1, 6) 9.6% | 2.3 |
| `veach-mis` | 640 x 360 | 1.039 | 17 of 59 | 27 | (6, 6) 1.68 | 0.993 | 62 of 62 | (0, 7) 0.91 | 1.7% | (2, 3) 255.6% | 2.5 |
| `veach-bidir` | 512 x 512 | 1.027 | 29 of 64 | 52 | (4, 4) 1.26 | 0.928 | 32 of 64 | (4, 4) 0.67 | 4.9% | (4, 5) 103.3% | 5.5 |
| `veach-ajar` | 640 x 360 | 1.757 | 0 of 64 | 0 | (2, 7) 7.65 | 0.751 | 5 of 64 | (1, 5) 0.53 | 11.8% | (4, 5) 141.3% | 7.5 |
| `material-testball` | 640 x 360 | 1.263 | 0 of 64 | 3 | (3, 4) 7.56 | 0.960 | 13 of 64 | (6, 5) 1.69 | 2.1% | (5, 5) 16.0% | 2.5 |
| `teapot` | 640 x 360 | 1.079 | 9 of 64 | 13 | (7, 7) 0.43 | 0.944 | 23 of 64 | (7, 7) 2.25 | 1.9% | (5, 4) 18.9% | 2.9 |
| `teapot-full` | 640 x 360 | 1.064 | 7 of 64 | 12 | (3, 4) 3.48 | 0.906 | 15 of 64 | (1, 7) 0.37 | 2.9% | (2, 3) 104.0% | 5.6 |
| `bathroom` | 512 x 512 | 1.021 | 19 of 52 | 26 | (3, 5) 1.91 | 0.973 | 40 of 55 | (6, 0) 0.78 | 9.2% | (7, 2) 160.4% | 11.7 |
| `bedroom` | 640 x 360 | 1.035 | 18 of 60 | 35 | (1, 6) 2.09 | 0.953 | 24 of 61 | (0, 5) 0.71 | 9.9% | (3, 0) 58.3% | 28.9 |
| `lamp` | 512 x 512 | 1.037 | 15 of 64 | 32 | (0, 2) 0.66 | 0.999 | 62 of 64 | (2, 2) 0.77 | 2.7% | (4, 1) 33.2% | 7.3 |
| `car` | 640 x 360 | 1.087 | 37 of 64 | 47 | (1, 5) 1.79 | 0.961 | 59 of 64 | (1, 5) 0.58 | 19.2% | (1, 5) 161.3% | 8.4 |
| `car2` | 640 x 360 | 0.715 | 0 of 64 | 1 | (6, 2) 0.63 | 0.963 | 52 of 64 | (1, 5) 0.80 | 1.5% | (4, 5) 160.8% | 7.0 |
| `house` | 640 x 360 | 1.263 | 3 of 64 | 5 | (0, 6) 0.19 | 0.993 | 62 of 64 | (2, 6) 0.88 | 5.2% | (2, 6) 31.2% | 8.9 |
| `spaceship` | 640 x 360 | 1.004 | 62 of 64 | 63 | (6, 3) 1.26 | 0.996 | 63 of 64 | (6, 3) 0.81 | 1.0% | (3, 4) 112.1% | 6.2 |

`hair-curl` and `furball` hold only hair curves, which the importer does not read.

- **Reference / Tungsten** is the mean luminance of the reference path tracer's image divided by the mean luminance of Tungsten's image. The image is divided into 8 x 8 tiles. The next two columns count the tiles whose ratio is within 5% and within 10% of 1. A tile whose Tungsten mean is below 5% of the image mean is not counted. The worst tile is the tile whose ratio is farthest from 1 on a logarithmic scale, written as (column, row) from the top left.
- **Realtime / reference** holds the same ratios for the mean of 60 realtime frames against the reference path tracer.
- **Deviation** is the standard deviation of each realtime pixel's luminance over the 60 frames, summed over a tile and divided by the tile's summed mean luminance. It measures the change of the image between consecutive frames of a still camera.
- **Frame ms** is the median time of one realtime frame at the listed size.

The realtime image of an interior gets brighter for about 300 frames after the scene starts: the mean luminance of `bedroom`, with each pixel's luminance limited to 1.5, is 0.433 in frame 1, 0.472 in frame 60, 0.495 in frame 180 and 0.499 in frame 300. The table above measures frames 31 to 90. The same build after 400 settle frames:

| Scene | Realtime / reference | Tiles within 10% | Worst tile | Deviation, median tile | Deviation, highest tile | Frame ms |
|---|---:|---:|---|---:|---|---:|
| `bathroom` | 0.961 | 35 of 55 | (3, 1) 1.47 | 7.0% | (7, 2) 158.3% | 11.6 |
| `bedroom` | 0.977 | 57 of 61 | (0, 5) 0.85 | 7.3% | (3, 0) 53.8% | 28.1 |
| `car` | 0.960 | 59 of 64 | (1, 5) 0.59 | 18.4% | (1, 5) 164.0% | 8.5 |
| `house` | 0.992 | 62 of 64 | (2, 6) 0.88 | 5.3% | (2, 6) 31.1% | 8.6 |

A second run of the build of 2026-12-05 repeated `bathroom`, `bedroom` and `car` within 0.002 of the ratio and 0.2% of the median deviation. The row of `house` in both tables was measured after its sky image became a light on 2026-12-06 ([Sunlight from an environment map](#causes-of-the-differences)); three runs with the same number of settle frames now agree within 0.001 of the ratio and within 1 tile. Before that, `house` differed from run to run. Five runs of the build of 2026-12-05 measured a ratio of 0.947 to 0.971 and a median deviation of 5.1%, 5.4%, 8.5%, 8.5% and 9.3%. Three runs of the build before it measured 0.950 to 0.963 and 11.5%, 12.7% and 14.6%. In three of the five runs and in one of the three, two or three tiles of the house's right wing are above 1.10 times the reference's luminance, and the brightest of them has 1.56 to 1.92 times: the realtime image holds patches of light more than 10 pixels wide on the walls of the right wing. In the other four runs no tile is above 1.02, and the same tiles have 0.52 to 0.94 of the reference. The reference image of that time held isolated white pixels on those walls. The cause was the sun of the sky image: a pixel or a cache cell received its light only when a ray that was drawn from the surface pointed at it.

A pixel of Tungsten's image that is not finite is left out of every mean. `water-caustic` has 1 such pixel.

### Causes of the differences

Tungsten's own scene description of each scene, `scene.json` in the scene's Tungsten archive, was compared with the Mitsuba file that the importer reads. The first cause is fixed. A test build of the path tracer measured the second.

#### Emission from back faces

Tungsten and Mitsuba emit light from the front face of an emitting surface only. Until 2026-12-06 Solarik's reference path tracer added a surface's emission when a ray hit either face, and so did the realtime reflection, mirror and glass passes. Light sampling took the front face only. The Cornell box light is a rectangle that faces down, 0.02 scene units below the ceiling of a room 2 units high. In the reference image its back face lit the ceiling around it.

Both renderers now apply one rule: a surface emits from its front face, and from both faces when its material is double-sided ([lighting guide](lighting.md#what-the-renderer-samples)). The importer makes every emitting shape single-sided. Whole-image ratios before and after the fix:

| Scene | Reference / Tungsten before | After | Realtime / reference before | After |
|---|---:|---:|---:|---:|
| `cornell-box` | 1.183, 0 of 63 tiles within 5% | 1.001, 63 of 63 | 0.821 | 0.969 |
| `veach-bidir` | 1.173, 0 of 64 | 1.027, 29 of 64 | 0.730 | 0.828 |
| `veach-ajar` | 2.076, 0 of 64 | 1.757, 0 of 64 | 0.559 | 0.657 |
| `volumetric-caustic` | 2.985, 0 of 64 | 1.744, 2 of 64 | 0.277 | 0.475 |
| `water-caustic` | 1.869, 1 of 64 | 1.114, 2 of 64 | 0.412 | 0.692 |

The mean luminance of the reference image fell by 12% to 42% in these five scenes and by at most 0.11% in the other twelve. The mean luminance of every realtime image changed by less than 1%, because realtime light sampling already emitted from the front face. The realtime / reference ratios rose because the reference no longer holds the light of the back faces.

The `emitter_sides_tests` GPU test renders a 6 m square emitter between two rows of five receivers: a diffuse surface, three metals with perceptual roughness 0.5, 0.12 and 0, and a mirror. Its six cases are a single-sided emitter, a double-sided emitter, a single-sided emitter under a transform that mirrors the mesh, a single-sided emitter drawn without back-face culling and seen from behind, and the first and the fourth case behind a slab of glass 5 cm thick. Before the fix, in a version of the test with four receivers per row, the reference lit every receiver behind the single-sided emitter (0.51 of the emitter's radiance on the diffuse receiver, 0.74 to 0.80 on the two metals and the mirror), the realtime renderer lit the two metals and the mirror behind it (0.73 to 0.80), and the realtime diffuse receiver behind the double-sided emitter measured 0.00000 where the reference measured 0.51. After the fix every receiver behind a face that does not emit measures at most 0.00014 of the emitter's radiance in both renderers, and each lit realtime receiver is 0.973 to 1.003 of the reference.

#### Path length

Tungsten ends every path after a fixed number of segments, counting the camera ray as segment 1. The limit is 64 segments for 11 scenes and lower for 8 scenes. Solarik's path tracer has no limit: it ends a path by Russian roulette only. A test build of 2026-12-05 with front-face emission and Tungsten's limit measured the right column:

| Scene | Tungsten's limit, segments | Reference / Tungsten | With the limit |
|---|---:|---:|---:|
| `veach-mis` | 2 | 1.039, 17 of 59 tiles within 5% | 1.018, 44 of 59 |
| `veach-bidir` | 6 | 1.027, 29 of 64 | 0.997, 62 of 64 |
| `lamp` | 6 | 1.037, 15 of 64 | 1.035, 16 of 64 |
| `volumetric-caustic` | 6 | 1.744, 2 of 64 | 1.695, 2 of 64 |
| `water-caustic` | 8 | 1.114, 2 of 64 | 1.045, 2 of 64 |
| `veach-ajar` | 12 | 1.757, 0 of 64 | 1.547, 0 of 64 |
| `bathroom` | 16 | 1.021, 19 of 52 | 1.021, 19 of 52 |
| `glass-of-water` | 32 | 1.080, 32 of 64 | 1.078, 33 of 64 |

`veach-mis` holds direct light only in Tungsten's image, so its metal plates are black outside the reflections of the lights. The reference without the limit also shows the plates reflecting the lit walls.

#### Texture transform in ray-traced hits

A ray-traced hit ignores `StandardMaterial::uv_transform`. The floors of `teapot`, `teapot-full` and `material-testball` carry a checkerboard whose transform multiplies the texture coordinates by 10. The reference path tracer draws the checkerboard without the transform, so each square is 10 times as wide as in Tungsten's image. The realtime renderer takes the surfaces that the camera sees from the rasterized image, which applies the transform, so its floor matches Tungsten's. It takes reflections and indirect light from ray-traced hits, which do not apply the transform.

#### Environment light

The reference path tracer samples the environment map by its brightness: at each point where a path scatters it draws one sky direction from a table of the map and traces a shadow ray, and it weights that sample against the BSDF-sampled ray ([Sample the sky in the reference path tracer](sky-sampling.md#sample-the-sky-in-the-reference-path-tracer)). Before 2026-12-06 it reached the environment only when a BSDF sample left the scene. The brightest pixel of the `car` map has radiance 27.1 and the map's mean luminance is 0.35; the pixel noise of the reference image of `car` at 1,024 samples per pixel fell from 0.205 to 0.044. The `house` map holds 7 pixels above 65,504, with a largest value of 174,123, which carry 49.7% of the irradiance on a horizontal surface. The sky cube texture stores 16-bit floats with a largest value of 65,504, so the importer divides the map by 2.658 and multiplies the sky light's intensity by 2.658. The reference image of `house` held 272 isolated pixels above 10 and holds none above 3.4 now. Tungsten does not read this map: its scene has an analytic sky and sun ([Scene files](#scene-files)). The realtime renderer reads the same table of the map ([The sky table](sky-sampling.md#the-sky-table)).

#### Diffuse base of a plastic

Tungsten and Mitsuba compute the diffuse reflection of a `plastic` or `roughplastic` as (1 − F<sub>i</sub>) (1 − F<sub>o</sub>) / n² · ρ / (1 − ρ F<sub>int</sub>) · cos θ / π. ρ is `diffuse_reflectance`, n is the refractive index of the coating, F<sub>i</sub> and F<sub>o</sub> are the coating's Fresnel reflectances for the arriving and the leaving direction, and F<sub>int</sub> is the share of the base's diffuse light that the coating reflects back onto the base: 0.596 at n = 1.5. The Mitsuba files set `nonlinear` to true, which selects this formula. For light that arrives and leaves within a few degrees of the surface normal at n = 1.5, the diffuse term of a plastic with ρ = 0.3 equals that of an uncoated diffuse surface with a reflectance of 0.150. With ρ = 0.8 it equals a reflectance of 0.627.

The importer copies ρ into the base colour without this conversion, so the diffuse base of an imported plastic is brighter than Tungsten's. In `bathroom` the reference path tracer's image is 1.93 times Tungsten's on the wood cabinet (pixels 260 to 500 by 310 to 390 of the 512 x 512 image) and 1.38 times on the tiled floor (190 to 330 by 425 to 500). Both materials are `roughplastic` with a texture. `bathroom` holds 7 plastic materials, `spaceship` 6, `car2` 4, `bedroom`, `car` and `lamp` 2 each, and `teapot` 1. The importer does not apply the conversion yet.

#### Scene files

The Mitsuba files differ from the Tungsten scenes that produced the images:

- `car2`: the Tungsten scene multiplies the environment map by 1.5. The Mitsuba file omits the factor. The unshadowed ground has luminance 0.0703 in Tungsten's image. The Mitsuba file's map and ground reflectance give 0.0468, and the reference measures 0.0465 to 0.0469.
- `car`, `car2`: the car paint is a clear coat over rough aluminium in Tungsten (`smooth_coat`; in `car` index 1.5, thickness 0.75 and absorption 1.110, 0.926, 0; in `car2` index 1.3, thickness 1 and absorption 1.367, 0.926, 2.015). The Mitsuba files replace it by a rough conductor.
- `house`: the Tungsten scene is lit by an analytic sky and a sun. The Mitsuba file uses a photographed environment map.
- `veach-ajar`: the floor is a rough conductor whose reflectance is a checkerboard of 0.8 and 0.2. The importer does not read a textured `specular_reflectance` and uses 1. A test build with reflectance 0.5 and the 12-segment limit is 1.048 of Tungsten, with the tiles above the floor between 0.98 and 1.11.
- The Mitsuba files state Tungsten's path length limit plus 1.

#### Missing capabilities

- **Clear coat.** `material-testball` is a clear coat (index 1.7, thickness 5, absorption 0.1, 0.2, 0.5) over rough copper. Solarik's ray-traced material has no coat layer, and the importer replaces the BSDF by grey diffuse.
- **Participating media.** `volumetric-caustic` fills the room with a gas that scatters light (scattering coefficient 1 per scene unit). The importer skips it, so the beam of light that the glass sphere focuses in the gas is absent. The tea of `teapot-full` absorbs light (absorption 0.1486, 0.321, 0.736 per scene unit); the importer skips it and the tea is colourless.
- **Caustics from surface lights.** `water-caustic` is lit through a water surface by a light of 0.005 x 0.004 scene units. Tungsten rendered it with a photon map. The reference path tracer finds these light paths only when a BSDF sample hits the light: with the 8-segment limit its mean is 1.045 of Tungsten, but 2 of 64 tiles are within 5%, because the light arrives in isolated bright pixels. The realtime renderer focuses light through glass and water for directional lights only and is 0.692 of the reference.
- **Hair.** `hair-curl` and `furball`.
- **Metal Fresnel.** See [Glass of Water](#open-metal-fresnel-at-grazing-angles-both-renderers). The floor tiles of `glass-of-water` are 1.21 to 1.57 of Tungsten. In the `veach-ajar` test build with floor reflectance 0.5, the floor tiles are 1.13 to 1.47 of Tungsten.

#### Not attributed to a cause

Six scenes are within 5% of Tungsten on the whole image and hold tiles outside 5%. Tungsten's [path length](#path-length) limit moves `veach-bidir` from 29 to 62 of 64 tiles within 5% and `veach-mis` from 17 to 44 of 59. `spaceship` has 62 of 64. `bathroom` has 19 of 52 tiles within 5%, `bedroom` 18 of 60 and `lamp` 15 of 64; the limit moves no tile of `bathroom` and 1 tile of `lamp`. `bathroom`, `bedroom` and `lamp` hold plastic materials ([Diffuse base of a plastic](#diffuse-base-of-a-plastic)); the number of their tiles that this conversion moves outside 5% has not been measured. The importer notes for these scenes name two more approximations whose effect has not been measured separately: GGX in place of the Beckmann distribution, and a conductor `specular_reflectance` below 1 that scales the reflectance at normal incidence only.

#### Realtime renderer against the reference path tracer

- **Shadows of light from emitting surfaces.** The floor of the realtime Cornell box has almost no shadow next to the two boxes. Tungsten's image and the reference image show both shadows. The realtime renderer traces one shadow ray per pixel and filters the shadow over the penumbra width only in a scene with at most 3 directional or sphere lights and no emitting mesh. The Cornell box is lit by an emitting mesh, so its direct light passes through the opaque denoiser. In `bathroom` the same denoiser averages the shadow that each drawer edge of the wood cabinet casts on the drawer front below it: the realtime image keeps 79% of the reference's differences between adjacent 4 x 4 pixel means there, and 97% with the denoiser off ([Denoising](denoising.md#lighting-detail)).
- **Rooms lit after several bounces.** `veach-ajar` is 0.751 of the reference and `veach-bidir` 0.928 (0.685 and 0.922 before a cache update followed the specular lobe of the surface that its ray hits). The reference has no limit on the path length. Against a test build of the reference with Tungsten's path length, the realtime images of 2026-12-05 were 0.758 and 0.856. The [world cache audit](world-cache-audit.md) compares the cache's cells with path-traced irradiance: after 400 frames the cells of `veach-ajar` hold 0.910 to 0.914 of the path-traced light and the cells of `veach-bidir` 0.975 to 0.978. Before 2026-12-06 a cell stored a point that could lie off its surface, and the cells held 0.862 and 0.776; with that cause removed, `veach-bidir` rose from 0.828 to 0.922 of the reference in this survey. Three causes remain: an update that reads a cell without a value adds zero, the history limit lowers the mean of updates with rare bright samples, and a shadow ray of a cache update counts solid glass as an occluder. Test builds of the first two and a variant of the scene with diffuse materials, on the renderer before 2026-12-06, brought the cells of `veach-ajar` to 0.975. Since 2026-12-06 an update follows the specular lobe; the cells at the far wall of `veach-ajar` hold 0.875 to 0.877 of the path-traced irradiance, where they held 0.773. In `veach-bidir` with those test builds, the cells of the table top within 1.6 m x 1.58 m around the glass egg held 0.245 of the path-traced irradiance and the cells of the rest of the table top held 0.961. After a reset of the cache `veach-ajar` has 65.4% to 66.6% of its final brightness at frame 30 and stays within 5% of it from frame 139 to 154.
- **Sunlight from an environment map.** The sky image of `house` holds the sun, and since 2026-12-06 the realtime renderer samples such an image as a light: two light samples per camera pixel and the light sample of each world cache update, each with one shadow ray ([A sky with concentrated light is a light](sky-sampling.md#a-sky-with-concentrated-light-is-a-light)). In six runs with 30 settle frames 63 of 64 tiles are within 10% of the reference (37 before). In 15 runs with 0 to 240 settle frames no realtime pixel is above 10 where the reference is below 1 (1,589 such pixels before, summed over the runs). In three runs of the [world cache audit](world-cache-audit.md#the-house) the cells hold 0.926 to 0.931 of the path-traced light (0.557, 1.087 and 1.072 before). Before that change a pixel or a cache cell received the sun's light only when a ray that was drawn from the surface pointed at the sun, with a probability of 1 in 48,900 on a surface that faces it. Three differences remain. The reference shows sharp shadows of the roofs, and the realtime image shows shadows with soft edges, because the sky's light passes through the opaque denoiser: in the test with a sun-sized disc the realtime shadow edge is 67.9 pixels wide and the reference's 23.1. The reference shows the separate boards of the walls, and the realtime image shows the walls without them. The worst tile, the lattice under the porch, has 0.88 of the reference. A frame takes 8.8 to 8.9 ms where it took 7.2 to 7.3 ms in alternating runs of both builds.
- **Change between frames.** The highest tile of the deviation column is above 100% in 9 scenes. The realtime images of `car`, `spaceship` and `veach-mis` show the cause: isolated bright or dark pixels on chrome, glass and glossy metal that differ from frame to frame. The median tile is 9.2% in `bathroom`, 9.9% in `bedroom`, 19.2% in `car` and 5.2% in `house` (9.1% before its sky image became a light). Before 2026-12-06 the four scenes measured 10.5%, 10.4%, 19.3% and 4.7% after 30 settle frames, and 7.0%, 7.3%, 18.4% and 8.9% after 400. 30 frames after a reset the image of `house` has 99.9% of its settled brightness in three runs of the [world cache audit](world-cache-audit.md#change-between-frames-and-after-a-reset), and it is within 5% from the first frame. Before its sky image became a light it had 120.4% to 124.5% at frame 30 and was within 5% from frame 135 to 272. Five runs of `house` on 2026-12-05 measured 5.1% to 9.3% after 400 settle frames; it measures 5.3% now. Before the opaque denoiser averaged textured surfaces over nearby pixels, the four scenes measured 23.4%, 20.6%, 18.8% and 18.4% ([Denoising](denoising.md)). In `car` the tiles of the ground and the backdrop measure 0.4% to 0.9% and the tiles of the car body 15% to 164%.
- **Light that grows with the number of frames.** The plain wall next to the window of `bathroom` is 0.85 to 0.87 of the reference after 30 frames and 1.11 to 1.13 after 400 frames, in three runs of the [world cache audit](world-cache-audit.md#the-bathroom-wall). Before 2026-12-06 it was 0.99 after 30 settle frames and 1.24 to 1.73 after 400, in 21 runs: cells stored points 2 cm to 5 cm outside the room, beyond the corner at the window wall, and the other cells received that light through their updates. What remains: the cells that the wall's indirect rays read hold 5.5% to 7.4% more than the path-traced irradiance at their stored points, and 4.6% to 4.9% of those lookups read a cell whose stored point is hidden from the point that the ray reaches. A cell's value follows its updates with a time constant of 16 updates, so the light of each further bounce arrives 16 updates later than the bounce before it. That is the rise after frame 30.
- **Light near an occluder.** In a test scene with a board 8 cm above a floor under a uniform sky, the realtime floor within 0.5 m of the board's front edge is 0.87 to 0.90 of the reference without the denoiser. At 1 m to 2 m in front of the edge the denoised floor is 0.99 of the reference.
- **Textures seen from far away.** The importer loads each texture with one mip level. The floor of `bathroom` has white joints between black tiles that are narrower than a pixel at 512 x 512: the realtime image shows them as isolated white pixels, and the reference path tracer averages 1,024 positions per pixel.
- **Temporal antialiasing.** With `SOLARIK_BENCHMARK_COVERAGE=taa` and 400 settle frames the realtime image of `bathroom` is 0.486 of the reference; with one fixed sample position per pixel it is 0.960. The tiled floor has 0.508 of the reference's brightness, the mirror 0.449 and the window with blinds 0.427. With `SOLARIK_BENCHMARK_COVERAGE=grid`, which moves the sample position inside each pixel and runs no antialiasing pass, the three have 0.93 to 0.99 in two runs, so Bevy's antialiasing pass removes the light. That pass averages each pixel's colour divided by 1 + its largest channel over frames, which weighs a dark frame more than a bright frame, and it moves the average of the previous frames to within one standard deviation of the current 3 x 3 pixel neighbourhood. Which of the two steps removes how much has not been measured. The wood cabinet has 1.023 with `taa`, where it had 0.760 before the opaque denoiser averaged textured surfaces. The showcase videos are recorded with temporal antialiasing ([Denoising](denoising.md#recorded-video)).
- **Frame time.** `glass-of-water` takes 36.0 ms per frame and `bedroom` 27.5 ms at 640 x 360. Every other scene takes 2.3 to 11.3 ms. Frame times of one build differ by up to 0.9 ms between sessions on this machine; [alternating runs of two builds](denoising.md#cost) compare them.
- **At 1920 x 1080.** The [showcase videos](showcase.md#benchmark-scenes) render eight of the scenes at 1920 x 1080 with every pixel tracing its own lighting rays. Each video uses the tone map that the scene's Tungsten scene file names, so its first frame has the brightness and contrast of Tungsten's published image where the renderers agree. The videos show six more realtime defects: grain on walls seen in a mirror (`bathroom`, `bedroom`), a pattern of light and dark pixels on curtains that pass 46.9% of the light (`bedroom`), rough glass that shows as clear glass (`bedroom`), glass bulbs without the reflection of the emitting window (`bathroom`), squares of constant colour 8 to 12 pixels wide on water and ice (`glass-of-water`), and an orange fill with grain in window panes of `house` from 8.7 s or 8.8 s: in the panes of the balcony door in two of five recordings of the renderer of 2026-12-06, whose cache cells move their stored point before each update ([world cache audit](world-cache-audit.md#what-the-world-cache-does)), and in the ground-floor window panes in three of six recordings of earlier builds; the recording made after the sky image kept the sun's full radiance and the recording made after the sky image became a light show dark panes. Median frame times are 28.55 ms (`lamp`) to 152.75 ms (`bedroom`).

### Images

Each image shows, from left to right, Tungsten's image, the reference path tracer at 1,024 samples per pixel and the mean of 60 realtime frames, with the same tone mapping.

![Glass of Water: Tungsten, Solarik reference path tracer, Solarik realtime](images/guides/benchmark-survey-glass-of-water.jpg)

`glass-of-water`

![Water Caustic: Tungsten, Solarik reference path tracer, Solarik realtime](images/guides/benchmark-survey-water-caustic.jpg)

`water-caustic`

![Volumetric Caustic: Tungsten, Solarik reference path tracer, Solarik realtime](images/guides/benchmark-survey-volumetric-caustic.jpg)

`volumetric-caustic`

![Cornell Box: Tungsten, Solarik reference path tracer, Solarik realtime](images/guides/benchmark-survey-cornell-box.jpg)

`cornell-box`

![Veach, MIS: Tungsten, Solarik reference path tracer, Solarik realtime](images/guides/benchmark-survey-veach-mis.jpg)

`veach-mis`

![Veach, Bidir Room: Tungsten, Solarik reference path tracer, Solarik realtime](images/guides/benchmark-survey-veach-bidir.jpg)

`veach-bidir`

![Veach, Ajar: Tungsten, Solarik reference path tracer, Solarik realtime](images/guides/benchmark-survey-veach-ajar.jpg)

`veach-ajar`

![Material Test Ball: Tungsten, Solarik reference path tracer, Solarik realtime](images/guides/benchmark-survey-material-testball.jpg)

`material-testball`

![Utah Teapot: Tungsten, Solarik reference path tracer, Solarik realtime](images/guides/benchmark-survey-teapot.jpg)

`teapot`

![Utah Teapot (full): Tungsten, Solarik reference path tracer, Solarik realtime](images/guides/benchmark-survey-teapot-full.jpg)

`teapot-full`

![Contemporary Bathroom: Tungsten, Solarik reference path tracer, Solarik realtime](images/guides/benchmark-survey-bathroom.jpg)

`bathroom`

![Bedroom: Tungsten, Solarik reference path tracer, Solarik realtime](images/guides/benchmark-survey-bedroom.jpg)

`bedroom`

![Little Lamp: Tungsten, Solarik reference path tracer, Solarik realtime](images/guides/benchmark-survey-lamp.jpg)

`lamp`

![Old vintage car: Tungsten, Solarik reference path tracer, Solarik realtime](images/guides/benchmark-survey-car.jpg)

`car`

![Pontiac GTO 67: Tungsten, Solarik reference path tracer, Solarik realtime](images/guides/benchmark-survey-car2.jpg)

`car2`

![Victorian Style House: Tungsten, Solarik reference path tracer, Solarik realtime](images/guides/benchmark-survey-house.jpg)

`house`

![4060.b Spaceship: Tungsten, Solarik reference path tracer, Solarik realtime](images/guides/benchmark-survey-spaceship.jpg)

`spaceship`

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
