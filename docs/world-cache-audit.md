# Compare world cache cells with path-traced irradiance

The realtime renderer stores indirect diffuse light in the world cache. The cache audit is a GPU test that compares the cache's stored values with irradiance that the reference path tracer measures at the same points. It runs on seven [CC0 benchmark scenes](benchmark-scenes.md) and reports which rule of the cache causes each difference. This page describes the measurement, the results of 2026-12-06, the rule for a cell's stored point that the first results led to, and the four causes of difference that remain.

## What the world cache does

The cache divides space into cubic cells. A cell is 0.15 m wide at the camera, and the width doubles at 15 m, 45 m and 105 m from the camera. Below each of these distances a lookup already picks the doubled width with a probability that rises from 0 to 1: the cube of the fractional part of log2(1 + distance / 15 m). A lookup at the end of a ray that is shorter than the cell width uses 0.15 m. A cell holds one record of 96 bytes: a stored point, a stored normal, a stored irradiance and one point that a lookup has offered for the next update.

**Lookup.** A camera pixel takes its indirect diffuse light from one ray per frame. Where the ray ends on a surface, the renderer computes two cells that match the surface normal. The *own cell* contains the point where the ray ends. The *moved cell* contains that point moved by a random offset of up to half a cell width along each of two directions in the surface's tangent plane. The lookup reads the moved cell when that cell holds irradiance. Otherwise it reads the own cell, and creates its record when there is none; a new record stores the point and the surface normal. The lookup multiplies the stored irradiance by the surface's base colour and divides by π. The offset makes neighbouring pixels read neighbouring cells in proportion to their distance from them. A record is deleted when no lookup reads it for 10 frames.

**Stored point.** This page calls the following the *stored-point rule*; the renderer has it since 2026-12-06. Every lookup offers its point and its normal to its own cell, when that cell has a record. With the offer the lookup draws a random 31-bit number, and the record keeps the offer with the largest number. The cell's next update moves the stored point and the stored normal to the kept offer and clears it. Each lookup whose own cell this is has the same chance to supply the stored point of the next update. Every stored point therefore lies on a surface inside its own cell, and a cell's irradiance is an average over the surface points that lookups reach inside the cell. The lookups that a cell's update makes offer their points in the same way as the lookups of pixels.

**Update.** In each frame the renderer updates up to 40,000 cells. One update takes one light sample at the cell's stored point, chosen among 32 candidates and tested with one shadow ray. It also traces one cosine-distributed ray from the stored point. Where that ray ends on a surface, the update looks up the cell of that point, multiplies its stored irradiance by the base colour of the surface and adds the product. A ray that leaves the scene adds π times the sky's radiance.

**History.** A cell's stored irradiance is a running average of its updates. A new update gets the weight 1/N. N is the number of updates counted so far, with two limits. The first limit is 16 when at most 40,000 cells can be updated, and 16 × (40,000 / number of cells that can be updated) otherwise. The second limit falls from 32 toward 1 as the recent change of the cell's luminance grows relative to the luminance.

## Run the audit

```bash
python3 tools/reference-capture/benchmark/fetch.py
SOLARIK_CACHE_AUDIT_CAPTURE=target/cache-audit \
  cargo test --release -p solarik-reference --bins world_cache_against_path_traced_irradiance -- --ignored --nocapture
```

The test prints one report per scene. It audits `cornell-box`, `veach-ajar`, `veach-bidir`, `bathroom`, `bedroom`, `lamp` and `house` at half of Tungsten's film size in each direction. The seven scenes take 330 seconds on an Apple M5 Max. The test fails only when a step of the measurement fails: the reports state measurements and assert no limits.

- `SOLARIK_CACHE_AUDIT_SCENES=veach-ajar,lamp` limits the run to the named scenes.
- `SOLARIK_CACHE_AUDIT_CAPTURE=<directory>` writes, per scene, the report (`<id>.txt`), the reference image and the realtime images after 30 and 400 frames as scene-linear EXR files, one CSV file per copy of the cache with one row per lookup (`<id>-30.csv`, `<id>-400.csv`), the mean luminance of each frame after the reset and after the lights are switched off (`<id>-response.csv`), and the cache's counters in each frame (`<id>-counters.csv`).
- `SOLARIK_BENCHMARK_DIFFUSE=1` renders, in both renderers, a variant of each scene in which every material without specular transmission is a diffuse reflector of its base colour (reflectance 0, metallic 0, roughness 1).

## What the audit measures

1. The realtime renderer renders the scene. After 30 and after 400 frames the test copies the whole cache from the GPU. In the 60 frames after the first copy and the 256 frames after the second it sums each record's stored irradiance and the square of its luminance. This gives each cell's mean and standard deviation over time. The test reads the cache's counters in every frame.
2. The test resets the cache and the pixel histories and records the mean luminance of each of the next 300 frames. It then sets every emitter, the sky and the camera's sky background to zero and records 300 more frames.
3. The reference path tracer renders the scene with 1,024 samples per pixel.
4. For every second pixel of every second row, the test finds the pixel's surface point, traces one cosine-distributed ray from it and finds the point where that ray ends. This is a point that the pixel's indirect ray reads in some frame. This page calls it a *point read*.
5. For each point read the test computes the own cell and the moved cell twice on the CPU, each time with its own random numbers for the cell width and the offset, and looks them up in each copy of the cache as the shader does. A CPU model of the cache's table ([`cache_table.rs`](../tools/reference-capture/src/cache_table.rs)) repeats the shader's arithmetic. A GPU test compares the model with the cells that the shader creates: every record reproduces its slot and its checksum from its stored point, stores the cell width of its level and is found by a lookup of its own cell, and no cell has two records.
6. The path tracer measures the irradiance at each point read, and at the stored point and stored normal of each cell found, with 4,096 paths per point ([probes](#measure-the-light-at-a-point)).
7. More rays test whether each stored point is visible from the point read, whether it lies on a surface, and where 8 update rays from it end.

The report compares three pairs of values:

- a cell's stored irradiance with the path-traced irradiance at the cell's stored point: the error of the cell's updates;
- the path-traced irradiance at the stored point with that at the point read: the difference of irradiance between two points of one cell;
- the stored irradiance with the path-traced irradiance at the point read: the error that the pixel receives.

A stored point moves before each update. The stored point in a copy of the cache is the point of the cell's last update, and the cell's stored irradiance is a running average of the updates at that point and at the points of the earlier updates. For one cell the first two comparisons therefore include the difference of irradiance between the last point and the earlier points. This page states them as sums over many cells.

The *light ratio* of a set of lookups is the light that the audited pixels reflect from the cells' values, divided by the light that they reflect from the path-traced irradiance at the points read. Each lookup counts with the base colour of the pixel's surface times the base colour of the point read. A light ratio of 1 means that the pixels receive the correct amount of light from the cache in total.

## Results

Measured on 2026-12-06 on an Apple M5 Max, after 400 frames. Cell values are means over the following 256 frames. Each table states the first of three runs. The rows of `house` in this table, in [Cells and lookups](#cells-and-lookups) and in [Change between frames and after a reset](#change-between-frames-and-after-a-reset) were measured after the reference path tracer began to sample the sky image by its brightness ([The house](#the-house)); the six other scenes have no sky, and their probes did not change.

| Scene | Points read | Light ratio of the cells | Stored points / points read | Cells / stored points | Lookups within 10% | Within 25% | Image after 30 frames | After 400 frames |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cornell-box` | 48,322 | 0.991 | 1.004 | 0.987 | 70.8% | 92.8% | 0.975 | 0.983 |
| `veach-ajar` | 57,596 | 0.898 | 0.994 | 0.899 | 28.4% | 73.7% | 0.686 | 0.904 |
| `veach-bidir` | 51,936 | 0.974 | 1.006 | 0.968 | 35.9% | 71.1% | 0.922 | 0.939 |
| `bathroom` | 60,849 | 0.998 | 0.995 | 1.023 | 36.1% | 72.6% | 0.971 | 0.986 |
| `bedroom` | 53,905 | 0.967 | 1.006 | 0.958 | 50.6% | 87.7% | 0.950 | 0.966 |
| `lamp` | 17,921 | 0.950 | 0.996 | 0.954 | 64.0% | 86.8% | 0.999 | 0.991 |
| `house` | 16,078 | 0.557 | 0.940 | 0.577 | 17.0% | 33.7% | 0.967 | 0.969 |

- **Light ratio of the cells** is the light ratio of all lookups that return a value.
- **Stored points / points read** is the same ratio with the path-traced irradiance at the cells' stored points in place of the cells' values.
- **Cells / stored points** is the summed cell value divided by the summed path-traced irradiance at the stored points, over the lookups whose stored point is visible from the point read.
- **Lookups within 10%** and **within 25%** are the shares of lookups whose cell value is within that distance of the path-traced irradiance at the point read. Lookups whose path-traced irradiance is below 1% of the scene's mean are left out.
- **Image** is the mean luminance of 60 realtime frames divided by the mean luminance of the reference image.

Two path-traced measurements of 4,096 paths at one point agree within 10% at 99.8% of the points in `cornell-box`, 55.8% in `veach-ajar`, 52.5% in `veach-bidir`, 71.3% in `bathroom`, 95.7% in `bedroom`, 97.2% in `lamp` and 95.8% in `house`. They agree within 25% at 100.0%, 92.1%, 83.8%, 97.1%, 99.8%, 99.6% and 99.5%. A share of lookups within 10% cannot exceed these numbers. The light ratios are sums over 32,000 to 122,000 lookups and do not have this limit.

### Before and after the stored-point rule

Until 2026-12-06 a new cell stored the moved point of the lookup that created it ([cause 1](#1-a-cell-stored-a-point-that-was-off-the-surface-removed)). The columns marked *now* state the range of three runs with the stored-point rule. The light ratio *before* is the range of three runs, and the other columns *before* are the last run before the change.

| Scene | Light ratio of the cells, before | Now | Lookups within 10%, before | Now | Within 25%, before | Now | Absolute error / light, before | Now |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cornell-box` | 0.945 to 0.954 | 0.990 to 0.992 | 61.6% | 70.6% to 70.8% | 87.5% | 92.8% | 0.116 | 0.078 |
| `veach-ajar` | 0.862 to 0.867 | 0.898 to 0.903 | 21.3% | 28.4% to 29.2% | 63.3% | 73.7% to 74.7% | 0.192 | 0.162 to 0.164 |
| `veach-bidir` | 0.756 to 0.776 | 0.973 to 0.975 | 25.3% | 35.6% to 35.9% | 59.4% | 70.5% to 71.1% | 0.289 | 0.154 |
| `bathroom` | 0.897 to 0.945 | 0.996 to 0.998 | 28.8% | 36.1% to 36.3% | 56.4% | 72.6% to 72.8% | 0.548 | 0.217 to 0.220 |
| `bedroom` | 1.007 to 1.023 | 0.960 to 0.967 | 56.0% | 49.1% to 50.6% | 82.6% | 87.6% to 87.7% | 0.260 | 0.147 to 0.149 |
| `lamp` | 0.792 to 0.796 | 0.949 to 0.951 | 38.7% | 63.8% to 64.0% | 72.4% | 86.7% to 86.8% | 0.242 | 0.100 |
| `house` | 0.654 to 1.970 | 0.676 to 1.129 | 28.0% | 36.1% to 37.5% | 54.7% | 67.1% to 69.5% | 2.174 | 0.770 to 1.199 |

**Absolute error / light** is the sum over the lookups of the absolute difference between the light that the pixel reflects from the cell's value and the light that it reflects from the path-traced irradiance at the point read, divided by the sum of the latter. The noise of the path-traced irradiance is part of it in every column.

| Scene | Image after 30 frames, before | Now | After 400 frames, before | Now |
|---|---:|---:|---:|---:|
| `cornell-box` | 0.968 | 0.975 to 0.976 | 0.975 | 0.983 to 0.984 |
| `veach-ajar` | 0.667 | 0.685 to 0.686 | 0.874 | 0.904 to 0.913 |
| `veach-bidir` | 0.826 | 0.921 to 0.924 | 0.832 | 0.938 to 0.939 |
| `bathroom` | 0.952 | 0.971 to 0.973 | 0.967 | 0.984 to 0.986 |
| `bedroom` | 0.952 | 0.950 to 0.951 | 0.975 | 0.965 to 0.966 |
| `lamp` | 0.974 | 0.999 | 0.965 | 0.991 |
| `house` | 0.968 | 0.965 to 0.999 | 0.968 | 0.965 to 0.971 |

`bedroom` is the one scene whose image and whose share of lookups within 10% are lower than before. [What remains](#what-remains) states the measured reason. The values of `house` differ between runs of one build by more than they differ between the builds. Both tables state `house` as measured with the reference path tracer of that time, which reached the sun of the sky image only through cosine-distributed rays; [The house](#the-house) states the values against the present reference.

### Cells and lookups

| Scene | Cells with a record | Cells updated per frame | Counted updates per cell, median | Cells whose stored point is off the surface | Lookups that read a hidden cell | Update rays that read a cell without a value | Update rays that read a hidden cell |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cornell-box` | 2,040 | 2,015 | 32 | 0.0% | 0.3% | 0.1% | 0.9% |
| `veach-ajar` | 33,942 | 33,165 | 32 | 0.0% | 1.5% | 0.1% | 2.0% |
| `veach-bidir` | 8,327 | 8,283 | 32 | 0.0% | 2.3% | 0.1% | 2.4% |
| `bathroom` | 16,300 | 16,090 | 32 | 0.5% | 12.1% | 0.3% | 16.2% |
| `bedroom` | 53,996 | 40,000 of 52,807 | 32 | 1.2% | 10.6% | 0.5% | 21.0% |
| `lamp` | 66,848 | 40,000 of 64,626 | 26 | 0.0% | 5.8% | 2.2% | 7.9% |
| `house` | 50,065 | 40,000 of 46,738 | 20 | 0.0% | 29.0% | 2.5% | 38.4% |

- A stored point is **off the surface** when none of 8 rays finds its surface. Ray k (k = 1 to 8) starts k × 1.25 mm in front of the stored point and runs against the stored normal. It finds the surface when it meets, within k × 1.25 mm + 1 cm, a surface whose normal is within 25° of the stored normal. One ray is not enough on a surface with partial coverage: a single ray passes through the curtain of `bedroom`, whose material covers 53.1% of its surface, with a probability of 46.9%.
- A cell is **hidden** from a point when geometry lies on the straight line between the point and the cell's stored point.
- The last column is a share of the update rays that read a stored value.

Before the stored-point rule the same columns were: 3,220, 43,092, 11,629, 25,212, 64,966, 85,792 and 64,272 cells with a record; 26.1%, 15.5%, 22.0%, 61.4%, 50.9%, 15.5% and 51.2% of the cells with a stored point off the surface; 3.8%, 2.0%, 3.6%, 15.9%, 12.3%, 18.9% and 29.4% of the lookups reading a hidden cell; and 2.0%, 0.7%, 0.6%, 0.8%, 1.4%, 7.5% and 6.1% of the update rays reading a cell without a value. The cache holds 17% to 37% fewer cells now. The median cell of `lamp` had 9 counted updates and that of `house` 7.

No lookup waited for a record. At most 9 lookups per frame found all 3 slots of their cell occupied by other cells. A lookup compares all 3 slots with its cell before it claims an empty one, so no cell has two records; before, 0, 14, 0, 7, 45, 181 and 122 cells of the seven scenes had two.

### Change between frames and after a reset

| Scene | Standard deviation / mean of a cell's value over 256 frames, median | 90th percentile | Lookups whose cell's largest value is above 4 times its mean | Frame after a reset from which the image stays within 5% of its final brightness | Brightness 30 frames after the reset |
|---|---:|---:|---:|---:|---:|
| `cornell-box` | 0.079 | 0.224 | 0.0% | 0 | 97.1% |
| `veach-ajar` | 0.219 | 0.354 | 1.9% | 161 | 59.4% |
| `veach-bidir` | 0.392 | 0.811 | 16.9% | 32 | 94.2% |
| `bathroom` | 0.239 | 0.440 | 2.3% | 3 | 97.5% |
| `bedroom` | 0.128 | 0.239 | 0.4% | 0 | 96.4% |
| `lamp` | 0.161 | 0.351 | 0.9% | 0 | 100.8% |
| `house` | 0.214 | 0.583 | 8.9% | 135 | 120.4% |

The first three columns weigh each cell by the number of lookups that read it. In three runs the image stays within 5% from frame 0, 159 to 161, 32 to 35, 3 to 4, 0, 0 and 135 to 272. Before the stored-point rule the medians of the first column were 0.081, 0.228, 0.379, 0.263, 0.178, 0.196 and 0.248, the 90th percentiles 0.234, 0.365, 0.650, 0.445, 0.302, 0.631 and 0.613, and the frames 0, 151, 3, 11, 24, 2 and 60. The cells of `veach-bidir` change more between frames than before: the 90th percentile rose from 0.650 to 0.811. A test build that never moves a stored point (rule 2 of [cause 1](#1-a-cell-stored-a-point-that-was-off-the-surface-removed)) measures 0.779, so the moving point accounts for 0.03 of that rise. In `house` the image is brighter than its final level in the first frames after a reset: frame 10 has 105.9% to 106.9% and frame 30 has 120.4% to 124.5% in three runs. While the sun of the sky image was stored as 65,504, the same frames had 102.7% to 103.6% and 111.6% to 112.5%, and before the stored-point rule 99.4% and 100.4%. The test build of rule 2 had 103.9% at frame 30. The cause is not measured. In every scene the first frame after every emitter is set to zero has 0.0% of the lit brightness: the cache discards its values when the view's direct light falls by 50% or more ([temporal response](temporal-response.md)).

## Causes of the differences

The audit of the renderer before the stored-point rule named five causes. The first is removed. Four remain.

Four test builds changed one rule each. A test build is a temporary change of one shader line or of the scene. All four were measured on the renderer before the stored-point rule, and none of them is part of the renderer. The table states the light ratio of the cells after 400 frames; the last column is the renderer with the stored-point rule, in three runs.

| Scene | Before | A | A + B | A + B + C | A + B + C + D | Now |
|---|---:|---:|---:|---:|---:|---:|
| `cornell-box` | 0.954 | 1.001 | 1.011 | not run | not run | 0.990 to 0.992 |
| `veach-ajar` | 0.862 | 0.884 | 0.923 | 0.949 | 0.975 | 0.898 to 0.903 |
| `veach-bidir` | 0.776 | 0.963 | 0.965 | 0.965 | not run | 0.973 to 0.975 |
| `bathroom` | 0.945 | 0.980 | 1.009 | 1.015 | not run | 0.996 to 0.998 |
| `bedroom` | 1.017 | 0.963 | 0.957 | 0.998 | not run | 0.960 to 0.967 |
| `lamp` | 0.792 | 0.937 | 0.975 | 0.975 | 0.971 | 0.949 to 0.951 |
| `house` | 0.654 | 0.648 | 0.909 | not run | not run | 0.676 to 1.129 |

- **A:** a new cell stores the surface point that the lookup asked about, in place of the moved point.
- **B:** an update ray that reads a cell without a value traces a path of up to 4 surface interactions, in place of adding zero.
- **C:** every material without specular transmission is a diffuse reflector (`SOLARIK_BENCHMARK_DIFFUSE=1`), in both renderers.
- **D:** the second limit of the history, which falls with the recent change of the cell's luminance, is removed.

An update reads the values of other cells, so a loss at one bounce is passed on to every later bounce. Example: in a room whose surfaces reflect 80% of the light, the indirect light is the sum of 0.8^n over the bounces n = 1, 2, 3 and so on, which is 4 times the direct light. A rule that loses 1% of the light at each bounce changes the sum to that of 0.792^n, which is 3.81: the indirect light is 4.8% lower. A cause therefore changes the light ratio of a closed room by more than the cause's own share of one update. The change that the table shows for each test build depends on the order in which the builds are combined: C alone and D alone each change the light ratio of every scene by less than 0.03.

### 1. A cell stored a point that was off the surface (removed)

Until 2026-12-06 a lookup moved the point before it selected the cell and read only the moved cell, and a new cell stored the moved point. Near an edge the moved point lies in the air beside the surface or inside a neighbouring object, and every later update of the cell sampled light at that point. 15.5% to 61.4% of the cells with a record had a stored point off the surface, 2.6% to 28.5% of the lookups read such a cell, and the path-traced irradiance at the stored points was 0.856 to 1.021 of that at the points read in the six interiors.

Six rules were measured with the audit, each in one run of the seven scenes:

| Rule | Cell that a lookup reads | Point that a cell stores | Absolute error / light | Root mean square error / mean light |
|---|---|---|---:|---:|
| 0, before | the moved cell | the moved point of the lookup that created the cell | 0.274 | 1.346 |
| 1, test build A | the moved cell | the point of the lookup that created the cell, before it was moved | 0.170 | 0.778 |
| 2 | the moved cell when it holds irradiance, the own cell otherwise | the point of the lookup that created the cell | 0.156 | 0.679 |
| 3 | as rule 2 | before each update: the point of one of the lookups that read the cell from inside it | 0.143 | 0.587 |
| 4 | as rule 2 | before each update: the point of one of the lookups that read the cell | 0.139 | 0.559 |
| 5, kept | as rule 2 | before each update: the point of one of the lookups whose own cell this is | 0.143 to 0.144 | 0.589 to 0.620 |

The two error columns are means over the six interiors. [Absolute error / light](#before-and-after-the-stored-point-rule) is defined above; the root mean square error is that of the same differences, divided by the mean light of a lookup. `house` is left out of the means because three runs of the kept rule give 0.770, 1.141 and 1.199 for it. Rule 2 is the lookup of [upstream Bevy Solari](#upstream-bevy-solari-and-kajiya). The values of rule 5 are four runs: one of the build with all six rules and three of the renderer.

Rules 3, 4 and 5 have the smallest error. In four of the six interiors the three rules differ by at most 0.002 in the absolute error, and the four runs of rule 5 differ by as much. Rule 4 is 0.019 to 0.025 lower than rule 5 in `bathroom`, where the four runs of rule 5 differ by 0.006, and 0.005 to 0.008 lower in `bedroom`, where they differ by 0.003. After 400 frames the images of the three rules are within 0.003 of each other in five interiors. In `veach-ajar` they span 0.905 to 0.913 of the reference, and three runs of rule 5 span 0.904 to 0.913.

Rule 5 is kept for two properties that rules 3 and 4 do not have together. Every lookup whose own cell this is has the same chance to supply the stored point: under rule 3 a lookup near the edge of its cell reads the neighbouring cell more often, and then supplies no point. Every stored point lies inside its own cell: under rule 4 a stored point lies up to half a cell width outside its cell, and the GPU test that checks the CPU model then finds the record of only 610 of 926 stored points. That test is how the audit knows that its CPU model computes the same cells as the shader.

With rule 5, 0.0% to 0.2% of the lookups read a cell whose stored point is off the surface, and the path-traced irradiance at the stored points is 0.991 to 1.008 of that at the points read in the six interiors, in three runs.

**Cost.** A record is 96 bytes, 32 more than before. A camera's cache buffer starts at 11,125,792 bytes (10.61 MiB), which is 524,288 bytes more than before. A lookup whose moved cell is not its own cell searches the 3 slots of both cells. Median frame times at the survey's film sizes, in alternating runs of the builds before and after: `cornell-box` 2.20 ms and 2.20 ms, `veach-bidir` 4.95 and 4.95, `veach-ajar` 7.10 and 7.00, `bathroom` 11.35 and 11.30, `lamp` 7.4 and 7.4, `house` 6.70 and 6.80 (+1.5%), `bedroom` 27.35 and 27.70 (+1.3%, 16 pairs of runs). Two test builds, one in which no lookup offers its point and one in which one lookup in eight does, measure within 0.3 ms of the kept rule in `bedroom` and the same 6.80 ms in `house`, so the offers are not the measurable part of that cost. At 1920 x 1080 with lighting rays for every pixel, the first 120 frames of the [showcase videos](showcase.md#benchmark-scenes) of `bathroom` take a median of 58.2 ms before and 58.6 ms after (+0.8%), and those of `bedroom` 150.1 ms and 152.0 ms (+1.3%); each value is the median of four alternating runs.

### 2. An update that reads a cell without a value adds zero

A record has no value until its first update completes. An update ray that ends in such a cell adds zero. 0.1% to 2.3% of the update rays read a cell without a value (0.6% to 7.5% before the stored-point rule, which lowered the number of cells by 17% to 37%). In `lamp` and `house` 40,000 of 64,626 and of 46,906 cells are updated per frame and a record is deleted after 10 frames without a lookup: the median cell has 26 and 20 counted updates after 400 frames, where it has 32 in the other five scenes.

On the renderer before the stored-point rule, test build B raised `house` from 0.648 to 0.909, `veach-ajar` from 0.884 to 0.923, `lamp` from 0.937 to 0.975 and `bathroom` from 0.980 to 1.009. After a reset, the image of `veach-ajar` had 87% of its final brightness at frame 30 and stayed within 5% of it from frame 96. With A alone it had 60% at frame 30 and stayed within 5% from frame 152. With the stored-point rule it has 59.4% to 59.9% at frame 30 and stays within 5% from frame 159 to 161.

### 3. An update leaves out specular reflection

An update multiplies the irradiance of the cell that its ray reads by the base colour of that surface. The product is the light that a diffuse reflector of that colour reflects. It leaves out the light that the surface reflects specularly, and it treats a metal as a diffuse reflector of its base colour. The floor of `veach-ajar` is a rough conductor with a GGX roughness of 0.1.

Test build C makes the product exact by changing the scene. On top of A and B, `bedroom` moved from 0.957 to 0.998 and `veach-ajar` from 0.923 to 0.949. Along `veach-ajar`, in 8 slabs from the door to the far wall, the ratio of cell values to path-traced irradiance at the stored points ran from 0.956 to 0.789 with A and B and from 0.956 to 0.904 with A, B and C.

### 4. The second history limit lowers the mean of updates with rare bright samples

The second limit of the history is 32 − 31 × r^(1/8). r is the running mean of the change of the cell's luminance per update, in which a new change counts with the weight 1/8, divided by the cell's luminance. Example with N = 16: an update of 17 times the cell's value doubles the value. r is then 1/16 and the second limit is 10.1, so the next update gets the weight 1/10.1 in place of 1/16, and the following updates remove the bright update's contribution in fewer updates than a constant weight would. An update of 0 lowers the value by 1/16 of it; r is then 1/120 and the second limit is 15.0. A bright update shortens the history more than a dark update does. The cell's mean over time is therefore below the mean of its updates when few updates carry a large share of the light.

On top of A, B and C, test build D moved `veach-ajar` from 0.949 to 0.975, and the ratio along the room was 0.968 to 0.985 in all 8 slabs. `lamp` stayed at 0.971 to 0.975. `veach-ajar` is lit through the gap of a door.

The first limit of the history is 16 updates in `cornell-box`, `veach-ajar`, `veach-bidir` and `bathroom`, 13.7 in `house`, 12.1 in `bedroom` and 9.9 in `lamp`. A cell with a shorter history changes more between frames.

### 5. Light that passes through solid glass

A shadow ray of a cache update counts a solid glass object as an occluder, and an update ray that passes through solid glass adds zero. The path tracer follows the light through the glass. In `veach-bidir` with test builds A, B and C, the cells of the table top held 0.717 of the path-traced irradiance at their stored points. A glass egg stands on the table. Within the rectangle of 1.6 m x 1.58 m around the egg (x −3.2 m to −1.6 m, z −1.56 m to 0.02 m) the cells held 0.245: a mean cell value of 1.09 against a path-traced irradiance of 4.47, in 1,059 lookups. The cells of the rest of the table top held 0.961, in 4,659 lookups. The floor held 0.965 and the surfaces of every other orientation held 0.940 to 0.994. This cause is located by the position of the cells. No test build has measured it.

### What remains

With the stored-point rule the light ratio of the cells is 0.990 to 0.992 in `cornell-box`, 0.996 to 0.998 in `bathroom`, 0.973 to 0.975 in `veach-bidir`, 0.960 to 0.967 in `bedroom`, 0.949 to 0.951 in `lamp` and 0.898 to 0.903 in `veach-ajar`. Causes 2 to 5 are unchanged.

**The image of `bedroom` is darker than before.** Of the 64 tiles of an 8 x 8 grid over the image after 400 frames, 39 are within 10% of the reference, where 57 were before, and the whole image is 0.966 of the reference, where it was 0.975. The median tile is 6.3% darker than before. Before the rule, the stored points of `bedroom` received 1.021 to 1.032 of the light at the points read, and the cells held 0.986 of the light at their stored points: two errors of opposite sign. Now the stored points receive 1.000 to 1.008 and the cells hold 0.953 to 0.958. The remaining loss matches cause 3: with every material diffuse, test builds A, B and C gave 0.998.

**Points that update rays offer.** The lookups that a cell's update makes offer their points like the lookups of pixels. An update ray reaches surface points that the pixels' rays reach less often. On the floor of `cornell-box`, the cells of the finest level that are 0.45 m or more from a wall, with 4 or more points read inside them, hold 0.954 to 0.962 of the mean path-traced irradiance of those points, in three runs; the two boxes of the scene cast their shadows there. The cells nearer to a wall hold 0.987 to 1.001. A test build in which update rays offer no point gives 0.995 to 0.999 in these groups and a light ratio of 0.993 for the scene. Its absolute error is 0.001 to 0.006 lower in the four scenes measured (`cornell-box`, `veach-ajar`, `bathroom`, `bedroom`), where two runs of the kept rule differ by up to 0.003. The test build is not part of the renderer: a cell that only update rays reach would keep the point of the lookup that created it, also after the geometry at that point has moved. The share of the offers that updates supply depends on the film. In each frame `cornell-box` has 2,015 update rays and at most 16,384 rays of pixels (512 x 512 pixels, of which one in 16 traces its own ray), `bathroom` has 16,090 and at most 262,144, and `bedroom` has 40,000 and at most 230,400.

**Hidden cells.** 0.3% to 29.0% of the lookups read a cell whose stored point is hidden from the point read: 12.1% in `bathroom`, 10.6% in `bedroom` and 29.0% in `house`. In `bathroom` the points that these 12.1% of the lookups read receive 57% to 58% of the path-traced light of all points read.

**Measured on the renderer before the rule.** With A, B, C and D the light ratio was 0.975 in `veach-ajar` and 0.971 in `lamp`. With A, B and C it was 0.965 in `veach-bidir`, 1.015 in `bathroom` and 0.998 in `bedroom`, and with A and B it was 1.011 in `cornell-box`. In `lamp` with A and B, the cells whose 8 update rays read no hidden cell and no cell without a value held 0.996 of the path-traced irradiance (75.0% of the lookups); the cells with one update ray that reads a hidden cell held 0.738 and those with two held 0.611.

## The bathroom wall

The plain wall next to the window of `bathroom` (columns 200 to 280, rows 20 to 130 of the 512 x 512 image) was brighter than the reference before the stored-point rule, and brighter after 400 frames than after 30. It measured 1.24 to 1.73 times the reference after 400 frames in 21 runs, and 1.471 in the last run before the change. With the stored-point rule it measures 1.130, 1.113 and 1.122.

| Build | Image / reference after 30 frames | After 400 frames | Light ratio of the rectangle's lookups after 30 frames | After 400 frames |
|---|---:|---:|---:|---:|
| Before, run 1 | 0.996 | 1.325 | 1.074 | 1.280 |
| Before, run 2 | 1.361 | 1.705 | 1.508 | 1.708 |
| Test build A | 0.829 | 1.109 | 0.897 | 1.076 |
| A + B | 1.055 | 1.132 | 1.059 | 1.115 |
| A + B + C | 0.923 | 1.054 | 1.007 | 1.104 |
| Now, run 1 | 0.861 | 1.130 | 0.926 | 1.105 |
| Now, run 2 | 0.854 | 1.113 | 0.911 | 1.088 |
| Now, run 3 | 0.874 | 1.122 | 0.932 | 1.102 |

The last two columns are the light ratio of the lookups that the rectangle's pixels make. They differ from the image columns by at most 0.15, so the wall's brightness comes from the values of the cache cells that its indirect rays read.

### Before the stored-point rule

In run 2 after 400 frames the 4,394 lookups of the rectangle divided into four groups:

| Cell that the lookup reads | Share of the lookups | Path-traced irradiance at the stored point / at the point read | Cell value / path-traced irradiance at the stored point | Share of the excess |
|---|---:|---:|---:|---:|
| Stored point off the surface, hidden from the point read | 6.8% | 7.107 | 0.915 | 46.9% |
| Stored point on the surface, hidden from the point read | 4.2% | 2.135 | 1.210 | 10.5% |
| Stored point on the surface, visible from the point read | 85.7% | 0.998 | 1.343 | 41.6% |
| Stored point off the surface, visible from the point read | 3.4% | 1.035 | 1.193 | 0.9% |

The excess is the light that the lookups return minus the light that the path-traced irradiance at the points read gives.

**Cells that stored a point outside the room.** The 297 lookups of the first group read 81 cells. Three of these cells carried 42.4% of the rectangle's excess. Their stored points lay at x = −2.52 m to −2.55 m. The window wall is the plane x = −2.5 m, so these points lay 2 cm to 5 cm outside the room, and the path-traced irradiance there is 12.8 to 20.1. The points read lie inside the room, where the path-traced irradiance is 0.89 to 1.00. A lookup of a point on a wall that meets the window wall moved the point across the corner, and the new cell stored the moved point. In the first group the stored point lay a median of 0.10 m and at most 0.25 m from the point read.

**Cells whose updates read those cells.** The cells of the third group stored a point on the surface, and the path-traced irradiance there equals that at the points read within 0.2%. These cells held 1.343 times that irradiance after 400 frames (run 1: 1.234). Test build A changes only the point that a cell stores. With it no lookup of the rectangle read a cell with a stored point off the surface, and the third group held 1.053 times the path-traced irradiance at its stored points. The excess of the third group therefore came from the stored points of other cells, whose values reached these cells through their update rays.

**Difference between runs.** A cell stored the moved point of the lookup that created it, and that point differs from run to run. In run 1 the first group held 5.3% of the lookups and its stored points received 1.750 times the path-traced irradiance of the points read, where run 2 had 6.8% and 7.107.

**Rise between frame 30 and frame 400.** The third group held 1.112 times the path-traced irradiance at its stored points after 30 frames and 1.343 after 400 (run 1: 1.015 and 1.234), while the ratio of the first group's stored points stayed at 7.2 and 7.1. An update reads the values that other cells held in earlier frames. In this scene every cell is updated in every frame and a cell's value follows its updates with a time constant of 16 updates, so the light of each further bounce arrives with a further delay of that length. The surfaces of this room reflect 89% of the light.

### With the stored-point rule

No lookup of the rectangle reads a cell whose stored point is off the surface. After 400 frames, in three runs:

| Cell that the lookup reads | Share of the lookups | Path-traced irradiance at the stored point / at the point read | Cell value / path-traced irradiance at the stored point | Share of the excess |
|---|---:|---:|---:|---:|
| Stored point visible from the point read | 95.1% to 95.4% | 1.007 to 1.009 | 1.055 to 1.074 | 66.3% to 78.5% |
| Stored point hidden from the point read | 4.6% to 4.9% | 0.984 to 1.621 | 0.980 to 1.456 | 21.5% to 33.7% |

The rectangle's lookups return 1.088 to 1.105 times the path-traced light, where they returned 1.280 to 1.708 before. Two parts remain. The cells whose stored point is visible hold 5.5% to 7.4% more than the path-traced irradiance at their stored points (34.3% more before the rule, 5.3% more with test build A). The lookups of hidden cells are 4.6% to 4.9% of the lookups and carry 21.5% to 33.7% of the excess. After 30 frames the wall is 0.854 to 0.874 of the reference: the light of the later bounces is still missing then, as it was with test build A (0.829).

## The house

`house` is lit by a sky image that contains the sun, 12.9° above the horizon. The 7 brightest pixels of the image carry 49.7% of the irradiance on a horizontal surface.

The reference path tracer and its irradiance probes sample the sky image by its brightness, and the importer keeps the sun's radiance of 174,123 ([Sample the sky in the reference path tracer](sky-sampling.md#sample-the-sky-in-the-reference-path-tracer)). Two probe measurements of 4,096 paths at one point agree within 25% at 99.4% to 99.5% of the points of `house`. Three runs against this reference:

| Measurement | Run 1 | Run 2 | Run 3 |
|---|---:|---:|---:|
| Light ratio of the cells after 400 frames | 0.557 | 1.087 | 1.072 |
| Stored points / points read | 0.940 | 0.938 | 0.944 |
| Lookups within 10% | 17.0% | 16.8% | 16.8% |
| Lookups within 25% | 33.7% | 33.2% | 34.3% |
| Image / reference after 30 and after 400 frames | 0.967 and 0.969 | 0.997 and 0.976 | 0.969 and 0.980 |
| Gable wall of the right wing, columns 440 to 500, rows 150 to 230 | 1.203 and 1.666 | 0.992 and 1.959 | 1.100 and 1.840 |
| Ground-floor wall and window panes behind the porch, columns 340 to 440, rows 270 to 310 | 0.586 and 0.622 | 0.561 and 0.630 | 0.611 and 1.811 |
| Brightness 30 frames after a reset | 120.4% | 123.0% | 124.5% |
| Frame after a reset from which the image stays within 5% of its final brightness | 135 | 135 | 272 |

**The cells lack the sunlight.** A cache update reaches the sun only when its one cosine-distributed ray points at it. The sun pixels cover 6.42 × 10⁻⁵ sr, so a ray from a surface that faces the sun points at them with a probability of 1 in 48,900. In run 1 after 400 frames, 81.8% of the lookups read a cell whose standard deviation over 256 frames is below 0.4 of its mean, and these cells hold 0.43 to 0.56 of the path-traced irradiance at their stored points. The other 18.2% read a cell with a larger standard deviation, and these cells hold 1.11 times it. The scene's light ratio depends on the few cells that hold a sun sample when the cache is copied: it is 0.557 in run 1 and 1.07 to 1.09 in runs 2 and 3.

**The image.** The whole image is 0.967 to 0.997 of the reference; 48.6% of its pixels show the sky, which both renderers read from the same image. The reference shows the gable wall of the right wing evenly lit; the realtime image shows it with bright patches and single black pixels, and the rectangle is 1.67 to 1.96 times the reference after 400 frames. The ground-floor wall behind the porch is 0.56 to 0.63 of the reference in five of six measurements and 1.81 in one. Of the 64 tiles of the [survey](benchmark-scenes.md#survey-of-all-scenes) image, 36 to 37 are within 10% of the reference.

**Measured against the earlier reference.** Until the change above, the reference path tracer reached the sun only through cosine-distributed rays, and the sun was stored as 65,504. The reference image of the gable rectangle then had a mean of 0.406, a median of 0.197 and a largest pixel of 64.4, and two probe measurements at one point differed by more than 25% at 10.1% of the points. Against that reference, the gable rectangle was 0.62 of it after 30 frames and 1.40 to 1.44 after 400 frames before the stored-point rule, and 0.85 to 0.92 and 1.22 to 1.25 with the rule; the light ratio of the cells was 0.654 to 1.970 before the rule and 0.676 to 1.129 with it.

**Rare bright updates.** A cache update traces one cosine-distributed ray, and a ray that leaves the scene adds π times the sky's radiance: up to π × 174,123 = 547,023 for a ray that points at the sun. The following counts were measured while the sun was stored as 65,504, when one update could take a sample of up to 205,787 for a ground cell whose irradiance without the sun is about 1.2. In the copy of the cache after 30 frames, 6 to 15 of the 10,300 to 10,900 cells that the audited pixels read hold a value above 20: 13 in a run of the renderer before the stored-point rule, 10 in a run of the test build of rule 2, and 7, 6 and 15 in three runs of the renderer with the rule. The largest value is 9,509 before the rule, 5,994 with rule 2, and 5,432, 487 and 6,493 with the rule. In four of the five runs the brightest cell is the same cell of the ground in front of the house: an update takes the direction of its ray from the cell's slot in the table and the frame number, so a cell receives the same direction in the same frame of every run. After 400 frames, 6 cells hold a value above 20 before the rule and 7 to 8 with it, and the largest value is 16,435 before the rule and 1,981 to 4,334 with it. The realtime image then holds pixels with a mean above 10. Counted over 15 [survey](benchmark-scenes.md#survey-of-all-scenes) runs of `house` (three each with 0, 30, 60, 120 and 240 settle frames), 786 pixels have such a mean with the stored-point rule and 451 before it. With 30 settle frames, 2 of 6 runs with the rule hold 106 and 108 such pixels, with means up to 85, in blocks on the upper-floor wall beside the small window next to the bay window. A third run holds 56 such pixels, with means up to 24, on the gable of the right wing. None of 6 runs before the rule holds a pixel above 18. With 120 and 240 settle frames the largest pixel is 16 to 42 with the rule and 24 to 56 before it. The reference image of that time held 272 pixels above 10, as isolated pixels of up to 66; the present one holds none above 3.4. How one bright cell becomes a block of pixels is not measured: the indirect-light pass keeps a pixel's sample over frames and shares it with neighbouring pixels.

## Limits of the audit

- The audit follows one indirect ray per audited pixel and 2 lookups per point read. A cell that few pixels read has few lookups.
- A ray that finds the first surface passes through glass, as the renderer's indirect rays do. Light that reaches a point through glass is in the path-traced irradiance and not in the cache ([cause 5](#5-light-that-passes-through-solid-glass)).
- 0 to 257 rays per scene report a hit position that is more than 1 cm plus 0.1% of the distance away from the point at the reported distance on the ray. The audit counts them as rays without a surface.
- The audit measures a still camera. It does not measure the cache while the camera or an object moves. A stored point moves only to the point of a lookup, so a cell that no lookup has as its own cell keeps its point after the geometry there has moved.
- Irradiance leaves out the reflecting surface's material. The audit does not measure the specular light of a pixel.
- The test of whether a stored point lies on a surface counts some points on fine geometry as off the surface. In `bedroom` it counts 1.2% of the cells and 205 of 107,673 lookups. At least 135 of those lookups lie on the carpet, a mesh of 1,050,000 triangles that form fibres up to 2.7 cm tall: a test ray that misses the fibre of the stored point meets a fibre whose normal differs by more than 25°.

## Upstream Bevy Solari and kajiya

Solarik's cache descends from Bevy Solari. Read from the main branch of Bevy on 2026-12-06:

- [Pull request 26626](https://github.com/bevyengine/bevy/pull/26626), merged on 2026-11-25, changes the lookup. A lookup reads the cell of the moved point only when that cell exists. Otherwise it reads, or creates, the cell of the unmoved point, and a new cell stores the unmoved point. This is rule 2 of [cause 1](#1-a-cell-stored-a-point-that-was-off-the-surface-removed). Solarik's lookup differs in three points: it reads the moved cell only when that cell holds irradiance, it searches 3 slots where upstream searches 16, and it moves the stored point before each update, where upstream keeps the point of the lookup that created the cell.
- [Pull request 26677](https://github.com/bevyengine/bevy/pull/26677), merged on 2026-12-01, scales the recent change of a cell's luminance by min(16 / frames between updates, 8) before it limits the history, and never gives a new update less weight than the frames between two updates of the cell divided by the longest history.
- A lookup of a new cell returns zero and an update multiplies by the base colour, as in Solarik: causes 2 and 3 have no upstream change. The second history limit has the form that cause 4 describes.

[kajiya](https://github.com/EmbarkStudios/kajiya)'s irradiance cache also moves the point of an entry (`assets/shaders/ircache/lookup.hlsl`, read on 2026-12-06). Each lookup votes for its own point, and the votes of one frame have the same chance. A lookup has a rank: 0 when its path starts at the camera, and 1 more than the entry's rank when a ray of the cache itself makes it. A lookup votes only when its rank is at most the entry's rank, so the rays of the cache do not move the point of an entry that a camera path reaches. Solarik gives the lookups of pixels and of updates the same chance; [What remains](#what-remains) states the measured effect.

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
