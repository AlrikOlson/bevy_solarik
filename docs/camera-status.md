# Find out what your game camera rendered

The desk can stay visible while its lighting shader is broken. The raster pass can still draw the paper, pencil and lamp. To find out where a frame got to, read `SolarikCameraStatus` on the camera that produced it.

## Read a report during play

Add this system to your game with `app.add_systems(Update, inspect_camera)`. Press F3 to print one snapshot per Solarik camera. A newly spawned camera gets its first report after Bevy submits its render graph.

```rust
use bevy::prelude::*;
use bevy_solarik::SolarikCameraStatus;

fn inspect_camera(
    keys: Res<ButtonInput<KeyCode>>,
    cameras: Query<&SolarikCameraStatus>,
) {
    if keys.just_pressed(KeyCode::F3) {
        for camera in &cameras {
            if let Some(frame) = camera.latest() {
                info!(
                    "Camera {:?}, frame {}, output {}, realtime {}, progressive {}",
                    frame.camera, frame.frame, frame.output, frame.realtime, frame.reference
                );
            }
        }
    }
}
```

Look at `output` first. It tells you whether the target can receive a frame. The lighting fields tell you whether their passes actually submitted GPU work. A submitted pass can still be running on the GPU.

## Check a live edit across cameras

Read `latest().scene_revision` on each camera after a completed frame. Cameras drawing the same published world report the same revision. A revision change tells you that the renderer accepted a change that affects lighting history. Camera-local accumulation and output status are reported separately.

Bevy's inherited visibility controls whether a ray mesh or assembly participates in the scene. For an invisible caster, spawn `RaytracingMesh3d` and `RaytracingShadowOnly` with a material. Omit `Mesh3d` to keep the raster pass from drawing it. The caster still blocks lights through successive edits.

When replacing a rigid ray mesh in `Assets<Mesh>`, read `SolarikMeshRevisions::get(handle.id())` from `bevy_solarik::scene`. Its `accepted` counter advances once a replacement has drawable buffers and a ray acceleration structure. A rejected save leaves the previous mesh on screen. Its `error` identifies the repair, such as adding the first UV set. A newer save can supersede one waiting for the mesh upload budget. [Replacing a mesh in play](mesh-edits.md).

In the fitting-room replay on an Apple M5 Max, paint, visibility and lighting reached both image targets on the first GPU-complete frame. At 1080p the single-camera p99 was 7.29–7.33 ms. Two cameras reached 13.83–13.89 ms p99 and used 1,316 MiB. Creating the second camera during the paint edit took 26.57–28.08 ms against a 16.67 ms frame budget. [Headless live-edit replay](../tools/reference-capture/src/live_scene_tests.rs) · [Matched Cycles image comparison](../tools/reference-capture/validation/compare_live_edits.py).

## Stream a material library during play

Keep the ordinary Bevy image and material handles. Register a sampled D2 image or D2 array with an authored mip chain when you load it. Set the game's upload budget once with `app.insert_resource(bevy::render::render_asset::RenderAssetBytesPerFrame::new(64 * 1024))`. The scene requests full detail for a mesh, an assembly member or a material explicitly requested for preparation.

```rust
use bevy::prelude::*;
use bevy_solarik::scene::StreamedImageAssets;

fn paint_prop(world: &mut World, prop: Entity) {
    let paint: Handle<Image> = world.resource::<AssetServer>().load("materials/paint.ktx2");
    world.resource_mut::<StreamedImageAssets>().0.insert(paint.id());
    let material = world.resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial {
        base_color_texture: Some(paint),
        ..default()
    });
    world.entity_mut(prop).insert(MeshMaterial3d(material));
}
```

A small complete mip chain can draw immediately. Bevy fills a separate full-resolution texture across frames and publishes it when every layer and mip is ready. Saving to the same image handle supersedes an unfinished transfer. Removing the last scene use releases full detail and retains the coarse image. A zero-byte budget holds the previous drawable. A positive budget smaller than the smallest complete array preview or texel block allows one minimum transfer to make progress.

Read `latest().material_residency` on a camera to see the occupied texture and scan-array counts. If `capacity` reports a requested count and device limit, `deferred_materials` tells you how many complete materials are waiting. Sharing a map or removing a scene reference frees room on the next publication. The renderer keeps previously admitted materials drawable while the table is full.

In the fitting room, the game loaded 5,001 unused materials, painted the head blue, then opened a second camera while painting it orange. Both cameras showed the edit on their first completed frame. At a 64 KiB upload budget the 512-pixel paint reached full detail 22 frames after each save. At 1080p, streaming saved 148 MiB of peak GPU allocation. Retaining source mips increased peak process RSS by 125 MiB in a separate run. The reflected floor and the back of the leaf still show substantial lighting noise. [GPU replay](../tools/reference-capture/src/material_approach_tests.rs) · [Image and frame-time comparison](../tools/reference-capture/validation/compare_material_approach.py).

![Streamed and fully resident Solarik beside Cycles before the edit, on approaching the blue prop, and after repainting it orange](images/guides/material-approach.png)

### Frame time with two streamed views

In the opaque-lighting compaction measurements on Apple M5 Max Metal, the moving material replay finished faster in all 12 matched trials with two 1920 × 1080 cameras. **Frames over 16.67 ms fell from 1,194 to 86 out of 1,452.** The median of the 12 per-run p99s fell from 20.84 to 16.62 ms. Seven runs met the 16.67 ms p99 target. In the slowest pair, the previous renderer took 33.22 ms p99 and the current renderer took 31.23 ms.

The four comparison runs selected before tuning used both lighting seeds and both renderer orders. Their p99 fell from 19.74–20.20 ms to 15.73–16.61 ms. Opening the second camera and repainting the prop took 29.25–35.22 ms. All 120 subsequent frames in each of those four runs met the budget. Across all 12 trials, opening the second camera took up to 48.29 ms.

| Median across the 12 runs, except peak memory | Before compaction | With compaction |
| --- | ---: | ---: |
| Two cameras, median completed frame | 17.86 ms | 13.61 ms |
| Two cameras, p95 | 19.77 ms | 15.79 ms |
| Two cameras, p99 | 20.84 ms | 16.62 ms |
| One camera, p99 | 11.61 ms | 9.76 ms |
| Peak Metal allocation | 1,338.39 MiB | 1,335.08 MiB |

The camera builds a list of surfaces that need opaque lighting. Direct, indirect and glossy shading use that list and reuse light samples. A newly visible pixel gets the full spatial denoising filter. A stable pixel can spread the same filter positions over two frames. The material upload limit remained 64 KiB per frame, and the paint reached full detail in 22 frames after both edits.

![The same native-resolution mirror crop in the previous renderer, the current renderer and Blender Cycles. The reflected blue checker, woven cloth and cutout leaf are visible at the same exposure.](images/guides/streamed-reflected-materials.png)

The three crops show the same frame at the same exposure. Against a 512-sample Cycles image, mean absolute error across the full 1080p frame was 0.00515 before and 0.00517 after, in scene-linear RGB. The reflected paint and dim leaf still show grain. At 320 × 180 the direct and reflected cutout silhouettes matched the previous renderer pixel for pixel at both measured poses. At 1080p the direct silhouette also matched exactly. Seventeen pixels changed in the reflection, where overlap with the independent Cycles silhouette moved from 98.79% to 98.72%.

### Opening a second camera

Two cameras of the same resolution can reuse the GPU storage that passes direct and indirect light samples between dispatches. Each camera keeps its own lighting history. Across twelve paired 1080p material replays on M5 Max Metal, the second camera added **465.70 MiB on entry**, down from 592.75 MiB. Peak allocation fell from **1,335.08 to 1,208.03 MiB**. The median opening frame fell from **34.02 to 30.86 ms**. [Resource lifetime](../src/realtime/prepare.rs).

The median two-camera frame took 14.50 ms after the change, compared with 14.55 ms before. The median of the twelve per-run p99s went from 17.47 to 18.20 ms, including camera entry. Three runs in each build met the 16.67 ms p99 target. Across all 1,452 dual-camera frames per build, frames over budget fell from 269 to 190. Six native images kept mean absolute scene-linear error within 0.00001 of the previous renderer's error against Blender Cycles. [Material and camera replay](../tools/reference-capture/src/material_approach_tests.rs).

### When full-detail paint arrives

With two moving 1920 × 1080 views on M5 Max Metal, the frame that replaced the 16-pixel orange preview with the 512-pixel paint took **16.28 ms at the median**, compared with 16.83 ms before. It met 16.67 ms in 11 of 20 runs, compared with 10. GPU timestamps put diffuse lighting at 1.50–1.54 ms across the two views, down from 2.48 ms. The combined surface passes took 10.92 ms, down from 11.26–11.42 ms.

Across all 20 balanced pairs on the shared workstation, the median two-camera p99 went from 16.91 to 17.47 ms. Frames over 16.67 ms went from 392 to 340 out of 2,420. The ordinary median frame took 13.87 ms, compared with 13.70 ms. The second camera still took 33.82 ms at the median to open, and peak Metal allocation was 1208.03 MiB. The slowest current run reached 87.61 ms at p99. [Offscreen replay](../tools/reference-capture/src/material_approach_tests.rs).

When only an opaque color texture changes, the renderer can keep its sampled surface positions and normals. It discards their old lighting and recomputes it against the new paint. In the mirror, pixels on the same matte triangle can share newly computed shading after each pixel traces visibility. Newly visible detail in an emissive texture gets two samples across the reflected pixel. Across both seeds and cameras, reflected-paint mean absolute error on the update frame fell from 0.0264–0.0276 to 0.0211–0.0233 against a matched 512-sample Cycles image. [Compare the update frame and its darkest reflected paint](../tools/reference-capture/validation/compare_material_publication.py).

For a control with the full paint uploaded before the camera starts moving, set `SOLARIK_MATERIAL_RESIDENT_PAINT=1`. To open the second view before the orange repaint, set `SOLARIK_MATERIAL_SECOND_FRAME=100`. The ordinary replay opens it on frame 121. Both versions publish the streamed full-detail paint on frame 143 when using the ordinary upload path. [Headless replay](../tools/reference-capture/src/material_approach_tests.rs).

Set `SOLARIK_MATERIAL_PROFILE=1` for a separate diagnostic replay. In `frames.json`, each row records the time spent editing, updating through submission and waiting for completion. Each camera has its own `view_stages_ms` row indexed by `stage_labels`, including the camera's first draw. The profiling pass changes command encoding, so use ordinary runs for frame-budget comparisons.

To replay a single seed offscreen, set a fresh output directory. Each frame includes the game update and waits for GPU completion. Repeat with seed `17` to use the same camera path with a different lighting seed.

```sh
SOLARIK_MATERIAL_WIDTH=1920 SOLARIK_MATERIAL_SEED=811 \
  SOLARIK_MATERIAL_CAPTURE="$PWD/target/two-streamed-views-811" \
  cargo test --locked --release -p solarik-reference --bin solarik-reference \
  measure_material_approach -- --ignored --test-threads=1
```

### Closing and reopening a camera during play

Set `SOLARIK_MATERIAL_CAMERA_CYCLE=1` in the replay above to open an independently moving second camera, remove it on frame 162 and open a fresh one on frame 178. Set `SOLARIK_MATERIAL_SECOND_FRAME=100` to open it before the repaint, or `121` to open it on the edit. Each camera keeps its last completed lighting and surface history. Cameras with matching render sizes share the temporary textures used to calculate their next images. [Camera replay](../tools/reference-capture/src/material_approach_tests.rs) · [Lighting history](../src/realtime/denoise.rs).

Across 16 matched pairs on Apple M5 Max Metal, opening the second native 1080p camera took **23.46 ms** at the median, down from **32.48 ms**. It opened faster in every pair. Reopening took **22.52 ms**, down from **28.74 ms**. Peak device allocation fell from **1,208.03 to 1,105.67 MiB**. All 32 opening and reopening frames in the revised renderer exceeded the 16.67 ms budget.

The ordinary two-camera frame took 14.49 ms at the median, compared with 14.47 ms before. Across 1,848 dual-camera frames, misses fell from 393 to 378. The timing varied by scenario. In runs where the camera opened before the edit, 324 of 1,008 dual-camera frames missed the deadline, up from 273. In runs where both events coincided, misses fell from 120 to 54 of 840 frames. All runs used two image targets and waited for GPU completion. [Offscreen harness](../tools/reference-capture/src/material_approach_tests.rs).

### Lighting history and the 60 Hz frame budget

The renderer now stores each indirect-light history sample in 32 bytes, down from 48. When a second 3D camera is about to draw, the GPU can begin the preceding camera's work while the CPU records the next view. Both cameras retain their own full-resolution history. [History representation](../src/realtime/realtime_bindings.wesl) · [Camera schedule](../src/realtime/mod.rs).

Across **24 matched pairs** on Apple M5 Max Metal, the median second-camera opening fell from **22.60 to 20.21 ms**, with faster openings in 23 pairs. Reopening fell from 19.88 to 19.44 ms. The ordinary two-camera frame fell from 13.92 to 13.43 ms. The median per-run steady p99 fell from 16.19 to 15.59 ms. Peak device allocation fell from **1,105.67 to 1,010.75 MiB**.

All 48 openings and reopenings still exceeded 16.67 ms. Across the full 2,772 two-camera frames per build, the number over budget rose from 215 to 228 on the shared workstation. The first images in both camera orders showed the current paint directly and in the mirror. The highest change in whole-image mean absolute error against the Cycles paint reference was under 0.00003 scene-linear units. [Headless reference replay](../tools/reference-capture/src/material_approach_tests.rs).

Each camera now starts with 16,384 lighting records of 96 bytes and keeps 1,048,576 world-space hash addresses. The cache buffer is 10.61 MiB on arrival. Completed GPU counts drive growth when a new view reveals dense geometry. A surface that exhausts the pool traces fresh lighting for that sample. Removing a camera releases its pool. If the viewport’s full-resolution GI buffer exceeds the device limit, the camera reports the required and available bytes. [Cache allocation](../src/realtime/world_cache.rs) · [Surface shading](../src/realtime/specular_gi.wesl).

On the next 24 matched pairs the demand-sized cache reduced peak live allocation from 1,010.75 to **900.75 MiB**. Opening the second camera went from 20.63 to **19.76 ms** at the median and reopening went from 19.64 to **19.16 ms**. Two of the 48 first images met 16.67 ms. Over all 2,772 two-camera frames per build the number over budget fell from 250 to 220. The first 16 pairs had more missed frames with the change, and the eight confirmation pairs had fewer. [Headless camera harness](../tools/reference-capture/src/material_approach_tests.rs).

Set `SOLARIK_MATERIAL_CACHE_COUNTS=1` in the headless material replay to record resident capacity, occupied records, pending addresses and exhausted hash probes. The same capture counts the 8×8 shading blocks submitted by the last view sharing the target dimensions. With `SOLARIK_MATERIAL_CACHE_GALLERY=1`, the replay reveals 289 curved objects, returns to the fitting room and resets both cameras. [Reference replay](../tools/reference-capture/src/material_approach_tests.rs).

Direct and indirect lighting can now use the same intermediate buffer because their spatial passes run in sequence. Matching viewports also share the optical visibility image for the duration of each camera's base and composite passes. Each camera retains its own full-resolution temporal samples, including when every visible surface needs native shading. [Lighting resources](../src/realtime/prepare.rs) · [Optical visibility ownership](../src/realtime/camera_visibility.rs).

In 16 paired 1080p replays on M5 Max Metal, peak allocation went from **900.75 to 868.62 MiB**. The median two-camera frame went from 13.27 to 13.15 ms. Median cold opening went from 19.46 to 19.87 ms and reopening went from 19.35 to 19.24 ms. All 32 admissions exceeded 16.67 ms in each build. Set `SOLARIK_MATERIAL_CACHE_GALLERY=polished` to exercise a sudden change to full native shading. [Two-camera replay](../tools/reference-capture/src/material_approach_tests.rs).

### Lighting on the first image

A newly opened camera can use diffuse light that a nearby active camera has already measured. Both cameras must see the same published scene. The renderer checks the GPU sky revision and looks up the world-space cell at the same physical size and surface orientation. The arriving camera traces its own visible surfaces, reads the current materials and starts its own lighting history. This happens automatically for cameras within one metre whose viewing directions differ by at most 45 degrees. [World-space lookup](../src/realtime/world_cache_query.wesl) · [Camera selection](../src/realtime/world_cache.rs).

In the 289-object gallery, the first 1080p image's scene-linear RGB error against Blender Cycles at 512 samples fell from **40.22% to 30.40%** in one draw order and **39.97% to 29.40%** in the other. The new images averaged 6.6–6.9% darker than Cycles. Opening during a paint edit yielded 38.23–38.94% error. Re-uploading identical sky pixels preserves accumulated lighting, and a visible sky change takes effect on that frame. [Gallery replay](../tools/reference-capture/src/material_approach_tests.rs) · [Live sky replay](../tools/reference-capture/src/sky_edit_tests.rs).

In 16 matched 1080p M5 Max replays, the median saving within each pair was 0.68 ms on opening and 0.82 ms on reopening. Every reopening was faster. All 32 admissions still exceeded 16.67 ms. The median time from startup to the first ready camera rose from 649 to 693 ms. [Completed-frame benchmark](../tools/reference-capture/src/material_approach_tests.rs).

## Follow a shader edit

**1. Find the source of the error.** In this desk scene we switched the camera to progressive rendering and edited its shader. The desk was still visible. The camera reported `PipelineFailed` with the name `pathtracer_pipeline` and a compiler message pointing at the unfinished expression in `pathtracer.wesl`.

![The game still shows a raster-lit desk with a turquoise sheet while the progressive shader has a syntax error](images/guides/camera-shader-error.png)

**2. Restore the expression.** After the fix the same camera reported `Dispatched`. In the first samples you can see grain around the lamp and the shadow across the sheet.

![The progressive pass resumes with visible grain and shadow underneath the desk lamp](images/guides/camera-shader-repaired.png)

When a shader asset or one of its imports is still loading, the camera reports `WaitingForPipeline`. Give the asset time to load. A `PipelineFailed` report includes the compiler’s reason so you can fix the source.

## Follow a window through a hide and restore

**1. Show the window.** On an Apple M5 Max, this Bevy window reported `Ready` with a realtime dispatch. The sheet beneath the pencil was cream.

![The visible game window shows a cream sheet underneath the pencil](images/guides/camera-window-before.png)

**2. Hide the window and make an edit.** Metal temporarily stopped supplying a drawable, the texture the window can present. The report returned `WindowWithoutDrawable` with the window entity. The shared scene stayed ready. While the window was hidden, the game painted the sheet turquoise.

**3. Show the window again.** The same camera and window resumed rendering. The first settled capture shows the paint edit.

![The restored game window shows the turquoise sheet under the same pencil](images/guides/camera-window-restored.png)

If a visible camera reports `WaitingForScene`, check that its subject has a prepared mesh and material. `DeviceUnavailable` gives you the missing feature, limit or texture support on the opened device. [Mesh setup](../README.md#give-the-light-something-to-hit) · [Device settings](renderer-fork.md#check-what-the-games-gpu-device-can-run).
