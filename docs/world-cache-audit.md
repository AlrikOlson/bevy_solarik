# Compare world cache cells with path-traced irradiance

The realtime renderer stores indirect diffuse light in the world cache. The cache audit is a GPU test that compares the cache's stored values with irradiance that the reference path tracer measures at the same points. It runs on seven [CC0 benchmark scenes](benchmark-scenes.md) and reports which rule of the cache causes each difference. This page describes the measurement, the results of 2026-12-06 and the five causes that the results name.

## What the world cache does

The cache divides space into cubic cells. A cell is 0.15 m wide at the camera, and the width doubles at 15 m, 45 m and 105 m from the camera. Below each of these distances a lookup already picks the doubled width with a probability that rises from 0 to 1: the cube of the fractional part of log2(1 + distance / 15 m). A lookup at the end of a ray that is shorter than the cell width uses 0.15 m. A cell holds one record: a stored point, a stored normal and a stored irradiance.

**Lookup.** A camera pixel takes its indirect diffuse light from one ray per frame. Where the ray ends on a surface, the renderer moves that point by a random offset of up to half a cell width along each of two directions in the surface's tangent plane. It reads the record of the cell that contains the moved point and matches the surface normal, multiplies the stored irradiance by the surface's base colour and divides by π. When the cell has no record, the lookup creates one and stores the moved point and the surface normal in it. A record is deleted when no lookup reads it for 10 frames.

**Update.** In each frame the renderer updates up to 40,000 cells. One update takes one light sample at the cell's stored point, chosen among 32 candidates and tested with one shadow ray. It also traces one cosine-distributed ray from the stored point. Where that ray ends on a surface, the update looks up the cell of that point, multiplies its stored irradiance by the base colour of the surface and adds the product. A ray that leaves the scene adds π times the sky's radiance.

**History.** A cell's stored irradiance is a running average of its updates. A new update gets the weight 1/N. N is the number of updates counted so far, with two limits. The first limit is 16 when at most 40,000 cells can be updated, and 16 × (40,000 / number of cells that can be updated) otherwise. The second limit falls from 32 toward 1 as the recent change of the cell's luminance grows relative to the luminance.

## Run the audit

```bash
python3 tools/reference-capture/benchmark/fetch.py
SOLARIK_CACHE_AUDIT_CAPTURE=target/cache-audit \
  cargo test --release -p solarik-reference --bins world_cache_against_path_traced_irradiance -- --ignored --nocapture
```

The test prints one report per scene. It audits `cornell-box`, `veach-ajar`, `veach-bidir`, `bathroom`, `bedroom`, `lamp` and `house` at half of Tungsten's film size in each direction. The seven scenes take 333 seconds on an Apple M5 Max. The test fails only when a step of the measurement fails: the reports state measurements and assert no limits.

- `SOLARIK_CACHE_AUDIT_SCENES=veach-ajar,lamp` limits the run to the named scenes.
- `SOLARIK_CACHE_AUDIT_CAPTURE=<directory>` writes, per scene, the report (`<id>.txt`), the reference image and the realtime images after 30 and 400 frames as scene-linear EXR files, one CSV file per copy of the cache with one row per lookup (`<id>-30.csv`, `<id>-400.csv`), the mean luminance of each frame after the reset and after the lights are switched off (`<id>-response.csv`), and the cache's counters in each frame (`<id>-counters.csv`).
- `SOLARIK_BENCHMARK_DIFFUSE=1` renders, in both renderers, a variant of each scene in which every material without specular transmission is a diffuse reflector of its base colour (reflectance 0, metallic 0, roughness 1).

## What the audit measures

1. The realtime renderer renders the scene. After 30 and after 400 frames the test copies the whole cache from the GPU. In the 60 frames after the first copy and the 256 frames after the second it sums each record's stored irradiance and the square of its luminance. This gives each cell's mean and standard deviation over time. The test reads the cache's counters in every frame.
2. The test resets the cache and the pixel histories and records the mean luminance of each of the next 300 frames. It then sets every emitter, the sky and the camera's sky background to zero and records 300 more frames.
3. The reference path tracer renders the scene with 1,024 samples per pixel.
4. For every second pixel of every second row, the test finds the pixel's surface point, traces one cosine-distributed ray from it and finds the point where that ray ends. This is a point that the pixel's indirect ray reads in some frame. This page calls it a *point read*.
5. For each point read the test computes the cell twice on the CPU, each time with its own random numbers for the cell width and the offset, and looks the cell up in each copy of the cache. A CPU model of the cache's table ([`cache_table.rs`](../tools/reference-capture/src/cache_table.rs)) repeats the shader's arithmetic; a GPU test compares the model's cells with the cells that the shader creates.
6. The path tracer measures the irradiance at each point read, and at the stored point and stored normal of each cell found, with 4,096 paths per point ([probes](#measure-the-light-at-a-point)).
7. More rays test whether each stored point is visible from the point read, whether a surface lies within 1 cm of it, and where 8 update rays from it end.

The report compares three pairs of values:

- a cell's stored irradiance with the path-traced irradiance at the cell's stored point: the error of the cell's updates;
- the path-traced irradiance at the stored point with that at the point read: the error of using one stored point for a whole cell;
- the stored irradiance with the path-traced irradiance at the point read: the error that the pixel receives.

The *light ratio* of a set of lookups is the light that the audited pixels reflect from the cells' values, divided by the light that they reflect from the path-traced irradiance at the points read. Each lookup counts with the base colour of the pixel's surface times the base colour of the point read. A light ratio of 1 means that the pixels receive the correct amount of light from the cache in total.

## Results

Measured on 2026-12-06 on an Apple M5 Max, after 400 frames. Cell values are means over the following 256 frames.

| Scene | Points read | Light ratio of the cells | Stored points / points read | Cells / stored points | Lookups within 10% | Within 25% | Image after 30 frames | After 400 frames |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cornell-box` | 48,322 | 0.954 | 0.976 | 0.976 | 61.6% | 87.2% | 0.967 | 0.975 |
| `veach-ajar` | 57,596 | 0.862 | 0.992 | 0.865 | 20.8% | 62.3% | 0.667 | 0.868 |
| `veach-bidir` | 51,936 | 0.776 | 0.884 | 0.879 | 26.3% | 60.2% | 0.832 | 0.840 |
| `bathroom` | 60,849 | 0.945 | 0.935 | 1.107 | 28.1% | 55.5% | 0.955 | 0.975 |
| `bedroom` | 53,980 | 1.017 | 1.032 | 0.986 | 55.9% | 82.7% | 0.954 | 0.975 |
| `lamp` | 17,921 | 0.792 | 0.853 | 0.913 | 38.4% | 72.2% | 0.973 | 0.964 |
| `house` | 16,060 | 0.654 | 0.984 | 0.683 | 27.5% | 55.7% | 0.961 | 0.965 |

- **Light ratio of the cells** is the light ratio of all lookups that return a value.
- **Stored points / points read** is the same ratio with the path-traced irradiance at the cells' stored points in place of the cells' values.
- **Cells / stored points** is the summed cell value divided by the summed path-traced irradiance at the stored points, over the lookups whose stored point is visible from the point read.
- **Lookups within 10%** and **within 25%** are the shares of lookups whose cell value is within that distance of the path-traced irradiance at the point read. Lookups whose path-traced irradiance is below 1% of the scene's mean are left out.
- **Image** is the mean luminance of 60 realtime frames divided by the mean luminance of the reference image.

Two path-traced measurements of 4,096 paths at one point agree within 10% at 99.6% of the points in `cornell-box`, 55.2% in `veach-ajar`, 52.5% in `veach-bidir`, 71.4% in `bathroom`, 95.0% in `bedroom`, 96.8% in `lamp` and 79.8% in `house`. They agree within 25% at 100.0%, 92.3%, 84.5%, 96.7%, 99.9%, 99.6% and 89.1%. A share of lookups within 10% cannot exceed these numbers. The light ratios are sums over 32,000 to 122,000 lookups and do not have this limit.

### Cells and lookups

| Scene | Cells with a record | Cells updated per frame | Counted updates per cell, median | Cells whose stored point is off the surface | Lookups that read a hidden cell | Update rays that read a cell without a value | Update rays that read a hidden cell |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cornell-box` | 3,215 | 3,117 | 32 | 25.8% | 3.8% | 2.1% | 4.7% |
| `veach-ajar` | 43,093 | 40,000 of 41,558 | 32 | 15.5% | 2.1% | 0.6% | 2.9% |
| `veach-bidir` | 11,642 | 11,421 | 32 | 22.0% | 3.6% | 0.7% | 4.4% |
| `bathroom` | 25,226 | 24,554 | 32 | 61.6% | 16.2% | 0.8% | 23.0% |
| `bedroom` | 64,895 | 40,000 of 63,037 | 32 | 52.7% | 12.1% | 1.4% | 19.3% |
| `lamp` | 85,727 | 40,000 of 81,408 | 9 | 15.5% | 19.0% | 7.5% | 22.5% |
| `house` | 64,021 | 40,000 of 58,624 | 7 | 51.4% | 29.2% | 6.0% | 42.9% |

- A stored point is **off the surface** when no surface whose normal is within 25° of the stored normal lies within 1 cm of the point along the stored normal.
- A cell is **hidden** from a point when geometry lies on the straight line between the point and the cell's stored point.
- The last column is a share of the update rays that read a stored value.

No lookup waited for a record, and at most 23 lookups per frame found all 3 slots of their cell occupied by other cells.

### Change between frames and after a reset

| Scene | Standard deviation / mean of a cell's value over 256 frames, median | 90th percentile | Lookups whose cell's largest value is above 4 times its mean | Frame after a reset from which the image stays within 5% of its final brightness | Brightness 30 frames after the reset |
|---|---:|---:|---:|---:|---:|
| `cornell-box` | 0.081 | 0.243 | 0.2% | 0 | 97.5% |
| `veach-ajar` | 0.229 | 0.365 | 2.0% | 154 | 60.9% |
| `veach-bidir` | 0.383 | 0.668 | 11.7% | 2 | 96.8% |
| `bathroom` | 0.266 | 0.444 | 3.1% | 12 | 96.8% |
| `bedroom` | 0.177 | 0.303 | 1.2% | 24 | 95.5% |
| `lamp` | 0.199 | 0.625 | 5.4% | 2 | 101.6% |
| `house` | 0.243 | 0.619 | 8.0% | 49 | 105.6% |

The first three columns weigh each cell by the number of lookups that read it. In an earlier run `house` stayed within 5% from frame 216. In every scene the first frame after every emitter is set to zero has 0.0% of the lit brightness: the cache discards its values when the view's direct light falls by 50% or more ([temporal response](temporal-response.md)).

## Causes of the differences

Four test builds changed one rule each. A test build is a temporary change of one shader line or of the scene; none of them is part of the renderer of 2026-12-06. The table states the light ratio of the cells after 400 frames.

| Scene | Renderer | A | A + B | A + B + C | A + B + C + D |
|---|---:|---:|---:|---:|---:|
| `cornell-box` | 0.954 | 1.001 | 1.011 | not run | not run |
| `veach-ajar` | 0.862 | 0.884 | 0.923 | 0.949 | 0.975 |
| `veach-bidir` | 0.776 | 0.963 | 0.965 | 0.965 | not run |
| `bathroom` | 0.945 | 0.980 | 1.009 | 1.015 | not run |
| `bedroom` | 1.017 | 0.963 | 0.957 | 0.998 | not run |
| `lamp` | 0.792 | 0.937 | 0.975 | 0.975 | 0.971 |
| `house` | 0.654 | 0.648 | 0.909 | not run | not run |

- **A:** a new cell stores the surface point that the lookup asked about, in place of the moved point.
- **B:** an update ray that reads a cell without a value traces a path of up to 4 surface interactions, in place of adding zero.
- **C:** every material without specular transmission is a diffuse reflector (`SOLARIK_BENCHMARK_DIFFUSE=1`), in both renderers.
- **D:** the second limit of the history, which falls with the recent change of the cell's luminance, is removed.

An update reads the values of other cells, so a loss at one bounce is passed on to every later bounce. Example: in a room whose surfaces reflect 80% of the light, the indirect light is the sum of 0.8^n over the bounces n = 1, 2, 3 and so on, which is 4 times the direct light. A rule that loses 1% of the light at each bounce changes the sum to that of 0.792^n, which is 3.81: the indirect light is 4.8% lower. A cause therefore changes the light ratio of a closed room by more than the cause's own share of one update. The change that the table shows for each test build depends on the order in which the builds are combined: C alone and D alone each change the light ratio of every scene by less than 0.03.

### 1. A cell stores a point that is off the surface

A lookup moves the point before it selects the cell, and a new cell stores the moved point. Near an edge the moved point lies in the air beside the surface or inside a neighbouring object. Every later update of the cell samples light at that point. 15.5% to 61.6% of the cells with a record have a stored point that is off the surface.

With test build A, 0.0% to 3.2% of the lookups read a cell whose stored point is off the surface (2.7% to 29.6% without it), and the path-traced irradiance at the stored points is 0.995 to 1.011 of that at the points read in six scenes (`house`: 0.937). `cornell-box` reaches 1.001, `veach-bidir` 0.963, `bathroom` 0.980 and `lamp` 0.937. `bedroom` falls from 1.017 to 0.963: in the renderer its stored points receive 1.032 of the light at the points read and its updates return 0.986 of the light at the stored points, and test build A removes the first of these two errors.

### 2. An update that reads a cell without a value adds zero

A record has no value until its first update completes. An update ray that ends in such a cell adds zero. 0.6% to 7.5% of the update rays read a cell without a value. In `lamp` and `house` 40,000 of 81,408 and of 58,624 cells are updated per frame and a record is deleted after 10 frames without a lookup: the median cell has 9 and 7 counted updates after 400 frames, where it has 32 in the other five scenes.

Test build B raises `house` from 0.648 to 0.909, `veach-ajar` from 0.884 to 0.923, `lamp` from 0.937 to 0.975 and `bathroom` from 0.980 to 1.009. After a reset, the image of `veach-ajar` has 87% of its final brightness at frame 30 and stays within 5% of it from frame 96. With A alone it has 60% at frame 30 and stays within 5% from frame 152.

### 3. An update leaves out specular reflection

An update multiplies the irradiance of the cell that its ray reads by the base colour of that surface. The product is the light that a diffuse reflector of that colour reflects. It leaves out the light that the surface reflects specularly, and it treats a metal as a diffuse reflector of its base colour. The floor of `veach-ajar` is a rough conductor with a GGX roughness of 0.1.

Test build C makes the product exact by changing the scene. On top of A and B, `bedroom` moves from 0.957 to 0.998 and `veach-ajar` from 0.923 to 0.949. Along `veach-ajar`, in 8 slabs from the door to the far wall, the ratio of cell values to path-traced irradiance at the stored points runs from 0.956 to 0.789 with A and B and from 0.956 to 0.904 with A, B and C.

### 4. The second history limit lowers the mean of updates with rare bright samples

The second limit of the history is 32 − 31 × r^(1/8). r is the running mean of the change of the cell's luminance per update, in which a new change counts with the weight 1/8, divided by the cell's luminance. Example with N = 16: an update of 17 times the cell's value doubles the value. r is then 1/16 and the second limit is 10.1, so the next update gets the weight 1/10.1 in place of 1/16, and the following updates remove the bright update's contribution in fewer updates than a constant weight would. An update of 0 lowers the value by 1/16 of it; r is then 1/120 and the second limit is 15.0. A bright update shortens the history more than a dark update does. The cell's mean over time is therefore below the mean of its updates when few updates carry a large share of the light.

On top of A, B and C, test build D moves `veach-ajar` from 0.949 to 0.975, and the ratio along the room is 0.968 to 0.985 in all 8 slabs. `lamp` stays at 0.971 to 0.975. `veach-ajar` is lit through the gap of a door.

The first limit of the history is 16 updates in `cornell-box`, `veach-bidir` and `bathroom`, 15.4 in `veach-ajar`, 10.9 in `house`, 10.2 in `bedroom` and 7.9 in `lamp`. A cell with a shorter history changes more between frames.

### 5. Light that passes through solid glass

A shadow ray of a cache update counts a solid glass object as an occluder, and an update ray that passes through solid glass adds zero. The path tracer follows the light through the glass. In `veach-bidir` with test builds A, B and C, the cells of the table top hold 0.717 of the path-traced irradiance at their stored points. A glass egg stands on the table. Within the rectangle of 1.6 m x 1.58 m around the egg (x −3.2 m to −1.6 m, z −1.56 m to 0.02 m) the cells hold 0.245: a mean cell value of 1.09 against a path-traced irradiance of 4.47, in 1,059 lookups. The cells of the rest of the table top hold 0.961, in 4,659 lookups. The floor holds 0.965 and the surfaces of every other orientation hold 0.940 to 0.994. This cause is located by the position of the cells. No test build has measured it.

### What remains

With A, B, C and D the light ratio is 0.975 in `veach-ajar` and 0.971 in `lamp`. With A, B and C it is 0.965 in `veach-bidir`, 1.015 in `bathroom` and 0.998 in `bedroom`, and with A and B it is 1.011 in `cornell-box`. In `lamp` with A and B, the cells whose 8 update rays read no hidden cell and no cell without a value hold 0.996 of the path-traced irradiance (75.0% of the lookups); the cells with one update ray that reads a hidden cell hold 0.738 and those with two hold 0.611.

## The bathroom wall

The plain wall next to the window of `bathroom` (columns 200 to 280, rows 20 to 130 of the 512 x 512 image) is brighter than the reference, and brighter after 400 frames than after 30:

| Build | Image / reference after 30 frames | After 400 frames | Light ratio of the rectangle's lookups after 30 frames | After 400 frames |
|---|---:|---:|---:|---:|
| Renderer, run 1 | 0.996 | 1.325 | 1.074 | 1.280 |
| Renderer, run 2 | 1.361 | 1.705 | 1.508 | 1.708 |
| A | 0.829 | 1.109 | 0.897 | 1.076 |
| A + B | 1.055 | 1.132 | 1.059 | 1.115 |
| A + B + C | 0.923 | 1.054 | 1.007 | 1.104 |

The last two columns are the light ratio of the lookups that the rectangle's pixels make. They differ from the image columns by at most 0.15, so the wall's brightness comes from the values of the cache cells that its indirect rays read. In run 2 after 400 frames the 4,394 lookups of the rectangle divide into four groups:

| Cell that the lookup reads | Share of the lookups | Path-traced irradiance at the stored point / at the point read | Cell value / path-traced irradiance at the stored point | Share of the excess |
|---|---:|---:|---:|---:|
| Stored point off the surface, hidden from the point read | 6.8% | 7.107 | 0.915 | 46.9% |
| Stored point on the surface, hidden from the point read | 4.2% | 2.135 | 1.210 | 10.5% |
| Stored point on the surface, visible from the point read | 85.7% | 0.998 | 1.343 | 41.6% |
| Stored point off the surface, visible from the point read | 3.4% | 1.035 | 1.193 | 0.9% |

The excess is the light that the lookups return minus the light that the path-traced irradiance at the points read gives.

**Cells that store a point outside the room.** The 297 lookups of the first group read 81 cells. Three of these cells carry 42.4% of the rectangle's excess. Their stored points lie at x = −2.52 m to −2.55 m. The window wall is the plane x = −2.5 m, so these points lie 2 cm to 5 cm outside the room, and the path-traced irradiance there is 12.8 to 20.1. The points read lie inside the room, where the path-traced irradiance is 0.89 to 1.00. A lookup of a point on a wall that meets the window wall moved the point across the corner, and the new cell stored the moved point. In the first group the stored point lies a median of 0.10 m and at most 0.25 m from the point read.

**Cells whose updates read those cells.** The cells of the third group store a point on the surface, and the path-traced irradiance there equals that at the points read within 0.2%. These cells hold 1.343 times that irradiance after 400 frames (run 1: 1.234). Test build A changes only the point that a cell stores. With it no lookup of the rectangle reads a cell with a stored point off the surface, and the third group holds 1.053 times the path-traced irradiance at its stored points. The excess of the third group in the renderer therefore comes from the stored points of other cells, whose values reach these cells through their update rays.

**Difference between runs.** A cell stores the moved point of the lookup that created it, and that point differs from run to run. In run 1 the first group holds 5.3% of the lookups and its stored points receive 1.750 times the path-traced irradiance of the points read, where run 2 has 6.8% and 7.107. The wall measured 1.24 to 1.73 times the reference after 400 frames in 21 earlier runs.

**Rise between frame 30 and frame 400.** The third group holds 1.112 times the path-traced irradiance at its stored points after 30 frames and 1.343 after 400 (run 1: 1.015 and 1.234), while the ratio of the first group's stored points stays at 7.2 and 7.1. An update reads the values that other cells held in earlier frames. In this scene every cell is updated in every frame and a cell's value follows its updates with a time constant of 16 updates, so the light of each further bounce arrives with a further delay of that length. The surfaces of this room reflect 89% of the light. With test build A the third group rises from 0.859 to 1.053: the light of the later bounces is missing after 30 frames in every build.

**What remains with test build A.** The rectangle's lookups return 1.076 times the path-traced light (1.115 with A and B, 1.104 with A, B and C). 5.2% of the lookups read a cell whose stored point lies on a surface and is hidden from the point read; the path-traced irradiance at these stored points is 1.31 times that at the points read (1.58 and 1.33 in the other two builds). The other 94.8% read cells that hold 1.053 times the path-traced irradiance at their stored points (1.076 and 1.067).

## The house

`house` is lit by a sky image that contains the sun. Two runs of the renderer:

| Rectangle of the 640 x 360 image | Run 1, after 30 frames | After 400 frames | Run 2, after 30 frames | After 400 frames |
|---|---:|---:|---:|---:|
| Gable wall of the right wing, columns 440 to 500, rows 150 to 230 | 0.620 | 1.440 | 0.618 | 1.400 |
| Ground-floor wall and window panes behind the porch, columns 340 to 440, rows 270 to 310 | 0.774 | 2.192 | 0.769 | 0.666 |

The gable wall is 1.40 to 1.44 times the reference after 400 frames in both runs. In five runs of the renderer and of test builds, the image tile that contains this wall is 1.51 to 1.72 times the reference while the light ratio of the cells that its pixels read is 0.37 to 1.55: the excess does not follow those cells' values. The ground-floor rectangle holds a bright patch in run 1 and none in run 2. The realtime image shows bright patches of one cell's width and single black pixels on these walls.

The reference image of the gable rectangle has a mean of 0.406, a median of 0.197 and a largest pixel of 64.4: the reference path tracer reaches the sun of the sky image only with rays that are distributed by the cosine to the normal, so the sunlight arrives in few samples with large values, and the mean of the rectangle is 2.06 times its median. The path-traced irradiance of the audit has the same property: two measurements at one point differ by more than 25% at 10.9% of the points. The cell ratios of `house` are therefore less certain than those of the other six scenes.

## Limits of the audit

- The audit follows one indirect ray per audited pixel and 2 lookups per point read. A cell that few pixels read has few lookups.
- A ray that finds the first surface passes through glass, as the renderer's indirect rays do. Light that reaches a point through glass is in the path-traced irradiance and not in the cache ([cause 5](#5-light-that-passes-through-solid-glass)).
- 0 to 257 rays per scene report a hit position that is more than 1 cm plus 0.1% of the distance away from the point at the reported distance on the ray. The audit counts them as rays without a surface.
- The audit measures a still camera. It does not measure the cache while the camera or an object moves.
- Irradiance leaves out the reflecting surface's material. The audit does not measure the specular light of a pixel.

## Upstream Bevy Solari

Solarik's cache descends from Bevy Solari. Read from the main branch of Bevy on 2026-12-06:

- [Pull request 26626](https://github.com/bevyengine/bevy/pull/26626), merged on 2026-11-25, changes the lookup. A lookup reads the cell of the moved point only when that cell exists. Otherwise it reads, or creates, the cell of the unmoved point, and a new cell stores the unmoved point. A lookup searches 16 slots, where Solarik searches 3. This removes cause 1 and keeps every stored point inside its own cell.
- [Pull request 26677](https://github.com/bevyengine/bevy/pull/26677), merged on 2026-12-01, scales the recent change of a cell's luminance by min(16 / frames between updates, 8) before it limits the history, and never gives a new update less weight than the frames between two updates of the cell divided by the longest history.
- A lookup of a new cell returns zero and an update multiplies by the base colour, as in Solarik: causes 2 and 3 have no upstream change. The second history limit has the form that cause 4 describes.

## Measure the light at a point

The audit's path-traced values come from probes of the reference path tracer. With the `graphics_debug` feature, a camera that carries `Pathtracer` and `PathtracerProbes` traces its paths from the listed probes in place of its pixels:

```rust
use bevy_solarik::pathtracer::{PathtracerProbes, Probe};

commands.entity(camera).insert(PathtracerProbes(
    vec![
        // Irradiance on a surface at the origin that faces up.
        Probe::irradiance(Vec3::ZERO, Vec3::Y),
        // The first surface below a point 2 m above the origin.
        Probe::surface(Vec3::new(0.0, 2.0, 0.0), -Vec3::Y),
    ]
    .into(),
));
```

Film texel `i` (column `i % width`, row `i / width`) holds the result of probe `i`. An irradiance probe holds the mean over the traced paths of the light that arrives from the hemisphere around the normal, each direction weighted by the cosine of its angle to the normal. `Probe::hit` returns four probes that report the position, the normal, the base colour and the class of the first surface on a ray; `Probe::surface` reports the class and the distance. `reference_film` returns the film and its sample count, and `film_probes` returns the list whose results the film holds.

[Four GPU tests](../tools/reference-capture/src/probes.rs) compare probes with values that follow from each scene's description: within 1% of the sum over the area of a square emitter at four points, 0 behind the emitter's face that does not emit, π within 0.1% under a sky of radiance 1, and 10 within 1% under a sun of 10 lux with 0 in the shadow of a plate.
