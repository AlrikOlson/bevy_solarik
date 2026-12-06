# Capture a scene and measure its lighting

For a picture of what the camera displayed, open the display PNG. To see how much light reached a pixel, open the EXR. The lamp demonstrates why you might want both.

## Make a first capture

Run this in the checkout on a GPU that supports ray queries. It renders the same desk with realtime lighting and the progressive path tracer.

```sh
cargo run --locked -p solarik-reference -- --scene desk --mode both --out target/desk-pair
```

Open `target/desk-pair/desk-realtime-17-display.png`. The default is 256 × 160, 16 samples per seed, with seeds 17 and 811. Use a new output directory for each run. The exporter publishes it after writing the manifest.

**1. Open the displayed frame.** The drafting lamp and paper show what the player’s camera actually wrote to its 8-bit target.

![The green drafting lamp above a pencil and a sheet of paper](images/first-desk-display.png)

**2. Inspect the film behind that frame.** In the recorded comparison below, look at the bright bulb after re-exposure. The floating-point reference film retains light values above the display ceiling.

![Camera display beside a re-exposure of the unclamped HDR film of the lamp](images/reference-desk-hdr.png)

## Choose a budget

| Flag | What to choose |
| --- | --- |
| `--scene` | `desk` for a lamp and paper, `calibration` for a known emitter, `vanity` for facing mirrors, `kitchen` for a water-filled glass, or `actor` for an animated face and sleeve in a mirror. `arcade` streams fluted columns around a moving shutter. `all` renders all six. `actor-baked` uses independent rigid poses. `kitchen-panes` uses straight-through panes. `kitchen-counter` removes the tumbler and water for the opaque lighting control. Without `--scene`, the tool renders the desk and calibration panel. |
| `--mode` | `realtime`, `reference` or `both`. For the kitchen and actor, `geometry` exports four frozen poses and 121 updates. For the arcade it exports exact triangles and the 120-frame walkthrough. [Arcade authoring and timing](paged-geometry.md). |
| `--size` | For example `720x450`. |
| `--samples` or `--gpu-ms` | A fixed count, or a lighting-pass time budget per seed on an adapter with timestamps. |
| `--seeds` | At least two distinct integers, for example `17,811`. |
| `--coverage` | `fixed`, `grid`, `taa` or `spatial` for realtime [reflection coverage](reflection-antialiasing.md). |

## Reading a capture

| File | Contents |
| --- | --- |
| `SCENE-MODE-SEED.exr` | Unclamped scene-linear R, G and B as 32-bit floats and a 32-bit unsigned `samples` channel. |
| `SCENE-MODE-SEED.png` | The exported estimate displayed with per-channel Reinhard mapping and the sRGB transfer function. |
| `SCENE-realtime-SEED-last.exr` | Scene-linear RGB for the final realtime frame, including active temporal reconstruction. Its `samples` channel is one. |
| `SCENE-MODE-SEED-display.png` | The actual final 8-bit sRGB camera target from the last measured frame. Highlights can clip here. |
| `manifest.json` | Camera pose and lens, EV100, seed, sample interpretation, adapter, driver, backend, checkout revision and dirty status, per-frame timings, radiance statistics and error estimates. |

Each reference pixel carries its completed path count. Realtime samples are frames with correlated history. The main realtime EXR averages them. The `-last.exr` preserves the final frame as displayed before exposure and display encoding.

The tool waits for the ray scene and a completed lighting dispatch before measuring. `frame_ms` includes the app update through GPU completion. `lighting_gpu_ms` isolates the measured compute pass. Neither time includes file export. [Equal-time example](glossy-cache.md#equal-gpu-time).

## Kitchen waterline

Render the 121-frame camera move through the tumbler. Replays save the actual camera output at four poses, timed frames through GPU completion, peak device allocation where available, and a settled estimate from each seed. The last part of the motion moves the eye through the outer wall and into the water. The frame timer includes the game edit and excludes image readback and encoding.

```sh
cargo run --release --locked -p solarik-reference -- --scene kitchen --replay --mode both --size 320x180 --motion-reference-spp 1024 --samples 1024 --seeds 17,811 --out target/kitchen
```

The progressive camera traces the requested number of paths at each moving pose. Its first scattering decision uses randomized stratification within each seed. The default is one. The realtime camera completes one game frame at each pose. Use `--denoising raw` to capture the realtime lighting estimator or `--denoising spatiotemporal` to capture the normal reconstructed output. Both preserve scene-linear HDR for comparison. Each seed has its own trajectory and four moving EXRs.

The pose files contain the game’s camera, triangles, transforms and optical parameters. Render the four poses in background Blender Cycles using two independent seeds. The comparison measures spoon edges and flat patches in the actual moving frames and in the settled images. It keeps the raw and radiance-converted submerged values.

```sh
for pose in front slide return inside
do
  for seed in 17 811
  do
    blender --background --python-exit-code 1 --python tools/reference-capture/validation/kitchen_cycles.py -- \
      target/kitchen/scene-"$pose".json target/kitchen-cycles/"$pose"-"$seed".exr \
      --samples 512 --seed "$seed" --device METAL
  done
done
for size in 1280x720 1920x1080
do
  cargo run --release --locked -p solarik-reference -- --scene kitchen --replay --mode realtime \
    --size "$size" --samples 1 --out target/kitchen-"$size"
done
uv run --no-project --with numpy --with openexr --with pillow python \
  tools/reference-capture/validation/compare_kitchen.py target/kitchen target/kitchen-cycles \
  target/kitchen-comparison --profiles target/kitchen-1280x720 target/kitchen-1920x1080 --require-targets
```

Open `kitchen-motion.png` for the actual frame in transit and `kitchen-comparison.png` for the two-seed settled estimates. The checker writes `visual-targets.json` and `frame-targets.json` before returning a failing status for a missed target. At 320 × 180 the limits are 2 pixels for either edge of the handle and 5% for a flat HDR patch. At native resolution both p95 and p99 must fit 33.33 ms at 720p and 16.67 ms at 1080p, with a 2 GiB allocation limit. [Glass authoring and matched images](glass.md#bend-a-spoon-at-the-waterline).

To time Cycles on the same moving geometry, export the 121 transforms for each resolution and replay them in a single background process. This measures the object and camera edits through the completed Cycles image with persistent render data. Each renderer reports its own warm-up time. Run one GPU workload at a time.

```sh
for size in 1280x720 1920x1080
do
  cargo run --release --locked -p solarik-reference -- --scene kitchen --mode geometry \
    --size "$size" --out target/kitchen-motion-source-"$size"
  source_dir=target/kitchen-motion-source-"$size"
  blender --background --python-exit-code 1 --python tools/reference-capture/validation/kitchen_cycles.py -- \
    "$source_dir/scene-front.json" target/kitchen-cycles-"$size" \
    --trajectory "$source_dir/trajectory.json" --samples 1 --seed 17 --device METAL
done
```

For the opaque lighting control, use `--scene kitchen-counter` in a static Solarik capture and `--no-media` with the Cycles front pose. Keep exposure, seed count, samples, and patch coordinates fixed across both renderers.

### Focused sunlight

The ignored game test adds the public sun and shutter to the kitchen and renders ten shots offscreen. It moves the glass, closes and opens the shutter, widens the sun disk and edits the counter and the two dielectrics. Each shot times eight frames and saves the light field, the exported triangles, the light and each camera frame. `SOLARIK_CAUSTIC_EMPTY_FIELD=1` renders the same frames with the focused light removed. The checker traces the exported meshes in Mitsuba with its own launch plane and Fresnel sampling. Like the renderer, it bends light at the exported vertex normals, uses the face normal where an interpolated normal would send light to the wrong side of a face, and counts light that reached the counter after any contact with glass or water. For every shot it compares power, patch centre and RMS width on the counter. `--verify` fails at 3% power per channel, 2 mm centre distance or 3 mm width difference, and requires the light stored in the first frame after each edit to match the eighth frame. For the white-counter shot it also compares the camera image, minus the empty-field image, against the reference at frames 1 and 8 and at the last frame that each series completed within `--frame-budget-ms`. That comparison fails at 5% mean luminance error.

```sh
SOLARIK_CAUSTIC_CAPTURE="$PWD/target/focused-sun/final" SOLARIK_CAUSTIC_WIDTH=1920 SOLARIK_CAUSTIC_ALL_FRAMES=1 \
  cargo test --release --locked -p solarik-reference --bin solarik-reference \
  sunlight_follows_the_water_glass -- --ignored --nocapture
SOLARIK_CAUSTIC_CAPTURE="$PWD/target/focused-sun/empty" SOLARIK_CAUSTIC_WIDTH=1920 SOLARIK_CAUSTIC_ALL_FRAMES=1 SOLARIK_CAUSTIC_EMPTY_FIELD=1 \
  cargo test --release --locked -p solarik-reference --bin solarik-reference \
  sunlight_follows_the_water_glass -- --ignored --nocapture
for seed in 17 811
do
  uv run --no-project --with mitsuba --with numpy --with openexr python \
    tools/reference-capture/validation/caustic_flux.py target/focused-sun/final target/focused-sun/compared \
    --verify --frame-budget-ms 16.67 --empty target/focused-sun/empty --seed "$seed" \
    --shots open moved blocked unblocked wide colored diffuse neutral hard_sun
done
```

[Measured results and limits](glass.md#focus-sunlight-through-the-glass).

### Caustic bench

`validation/caustic_cases.json` describes five cases: a lens at its focal distance, the same lens with a second glass object outside the view, the lens 0.34 m from the table, a glass ball 0.15 m above the table, and a red glass ball 0.1 m above it. `validation/caustic_lens.py` traces 16,777,216 rays per case through the exact shapes and writes power, centre, half-power radius, chromaticity and a 1 mm ring profile to `validation/caustic_reference.json`. It also saves each case's table irradiance to `target/caustic-reference-<case>.npy`.

The ignored bench test renders each case three times offscreen: the full scene, the scene with the stored light removed, and the table without the glass. The first minus the second, divided by the mean of the third over the table, is the light that reached the table through the glass, in units of the open table's irradiance. The test fails when power is outside 0.9 to 1.1 times the reference, when the half-power radius is outside 1/1.5 to 1.5 times the reference, when the chromaticity differs by more than 0.02 in u′v′, or, for the three cases whose patch has no dark centre (the lens 0.34 m from the table and both balls), when any pixel of the patch is below 25% of the reference at its distance from the centre. Pixels near the edge of the body's shadow are excluded from the last test, because the direct light there is a random estimate in each frame.

```sh
uv run --no-project --with numpy python tools/reference-capture/validation/caustic_lens.py
SOLARIK_CAUSTIC_CAPTURE="$PWD/target/caustic-bench" \
  cargo test --release -p solarik-reference --bins caustic_bench -- --ignored --nocapture
```

`SOLARIK_CAUSTIC_CASE=ball-raised` renders one case. With `SOLARIK_CAUSTIC_CAPTURE` set, the test writes OpenEXR files for each case: `<case>-full`, `<case>-direct` (the stored light removed) and `<case>-focused` (the quotient above), and `<case>-dark`, the pixels that the patch test checked.

### Original kitchen capture

![Converged Cycles beside the exact progressive and realtime game frames as the glass slides, returns and the eye enters the water](images/guides/kitchen-motion.png)

On an Apple M5 Max with native Metal, the worst moving realtime spoon-edge error was 1.62 px. The progressive edge reached 7.83 px in a single frame and 0.30 px after settling. The speckling on the counter remains visible throughout the motion. With both optical bodies removed and 2,048 samples per seed, the left and right counter patches still measured 7.8% and 8.8% darker than Cycles.

| Completed Solarik frame | 720p | 1080p |
| --- | ---: | ---: |
| p95 / p99 in one 121-frame run | 46.35 / 58.26 ms | 93.38 / 122.13 ms |
| Peak Metal allocation | 335.61 MiB | 549.73 MiB |
| Limit for both percentiles | 33.33 ms | 16.67 ms |

On the same trajectory, Blender Cycles 5.3.0 Beta at one sample per pixel recorded 273.72 / 281.84 ms at 720p and 209.98 / 252.95 ms at 1080p. Reversing the measurement order gave 180.70 / 191.62 ms and 191.65 / 199.36 ms respectively. The images in the left column use 512 samples per seed to provide a quality reference. At the submerged eye that column uses the radiance convention described in the [glass guide](glass.md#bend-a-spoon-at-the-waterline).

### Per-camera reconstruction

The stone counter was 0.94% and 1.07% from Cycles at the two fixed control patches with the tumbler and water removed. Both renderers used the same opaque material and 2,048 samples per seed. With the glass restored, the camera follows each smooth interface and shades the surface where the ray arrives. Through water, light leaving the counter depends on that new direction.

![First-seed camera frames alongside the progressive reference and Cycles during the dive](images/guides/kitchen-lighting-reconstruction.png)

`SolarikDenoising::Spatiotemporal` is the default on a realtime camera. Before camera effects it averages the diffuse light and the specular light of each opaque pixel, stored without the surface's colour, with nearby pixels of the same plane and with previous frames. It uses the depth, normal, roughness, motion and recent luminance deviation of each pixel ([Denoising of opaque surfaces](denoising.md)). A changed light, seed, target or projection invalidates history. `SolarikDenoising::Raw` exposes directly sampled lighting. A camera using DLSS Ray Reconstruction delegates reconstruction to that provider.

The image shows the moving frames for seed 17. Across both seeds, the largest realtime HDR patch error was 4.36% and the largest spoon-edge error was 1.24 pixels. The corresponding progressive results were 4.54% and 0.15 pixels. This comparison used 1,024 progressive paths at each pose, 256 frames per settled realtime image and 512 Cycles paths per seed. The original realtime moving counter reached 17.81% error outside the water.

On the M5 Max, each of the four native 1080p replays completed all 121 game frames within 16.67 ms. The table gives p99 for both measurement orders. Reversing the run also reversed the seed order. Timing includes the game edit, the camera reset and Metal completion.

| Native resolution | Seed 17, first / repeat | Seed 811, first / repeat | Peak Metal allocation |
| --- | ---: | ---: | ---: |
| 1280 × 720 | 11.11 / 11.98 ms | 11.30 / 11.21 ms | 664 MiB |
| 1920 × 1080 | 13.71 / 12.77 ms | 13.38 / 12.04 ms | 1,276 MiB |

At 1080p, frame time at p99 had previously been 63.92 and 75.55 ms on this dive. The final native frames stayed within 4.61% of the calibrated Cycles patches and 0.44 reference pixels of the spoon edges. An earlier busy-workstation repeat reached 20.50 and 29.53 ms p99 at 1080p.

![Native Cycles and Solarik frames on the approach and under water, shown with the same exposure](images/guides/kitchen-native-lighting.png)

Both columns start from the 1920 × 1080 scene-linear images. The moving renderer preserves the waterline and the reflected counter. Grain remains on the copper and in bright reflections. Warm-up before the final 1080p replay took 10.44 seconds on the first launch after the shader change and 0.56 seconds on the repeat. An earlier cold Metal shader compilation took 66.10 seconds. Use `--require-visual-targets` to check the four poses and both trajectories. Use `--require-targets` with both native profiles to check frame time, allocation and the moving native images against the same rays in Cycles.

## Animated fitting room

Capture the ordinary skinned and morphed actor and its independent control. The control preloads the rigid meshes for every animation sample. Both game runs hold frame 52 and cut the camera at frame 72.

```sh
for subject in actor actor-baked
do
  cargo run --locked --release -p solarik-reference -- --scene "$subject" --replay \
    --mode both --size 320x180 --samples 128 --seeds 17,811 --out target/"$subject"
done
for pose in rest expression sleeve both
do
  for seed in 17 811
  do
    blender --background --python-exit-code 1 --python tools/reference-capture/validation/kitchen_cycles.py -- \
      target/actor/scene-"$pose".json target/actor-cycles/"$pose"-"$seed".exr --samples 512 --seed "$seed" --device METAL
  done
done
for size in 1280x720 1920x1080
do
  cargo run --locked --release -p solarik-reference -- --scene actor --replay --mode realtime \
    --size "$size" --samples 1 --seeds 17,811 --out target/actor-"$size"
done
uv run --no-project --with numpy --with openexr --with pillow --with scipy python \
  tools/reference-capture/validation/compare_actor.py target/actor target/actor-baked target/actor-cycles \
  target/actor-comparison --profiles target/actor-1280x720 target/actor-1920x1080
```

`comparison.png` shows the moving game frame, the moving baked control, and Cycles at the game exposure. `comparison.json` reports errors in the displayed images, the settled estimates, silhouette edges and reprojected motion, plus the frame budgets. The game replay also checks current and previous GPU vertices, indices, a missing joint, removal and reinsertion.

To profile Cycles on the same moving actor, run the geometry export and background trajectory command from the kitchen example with `--scene actor` and `scene-rest.json`. Keep the exported `actor-vertices.f32le` beside `trajectory.json`. For an isolated Metal build, refit and closest-hit measurement, run `cargo run --locked --release -p solarik-reference --example actor_blas -- metal target/actor-blas.json`. The example also accepts `vulkan` on a ray-query-capable Vulkan adapter. [Authoring and measurements](animated-meshes.md).

## Subsurface studio and videos

The `studio` scene moves a key light behind a bust, opens its jaw and edits the wax colour and marble scattering distance while it runs. `studio-opaque` is the same scene with ordinary opaque materials, for cost comparisons. `--video` encodes the first replay trajectory as `SCENE-MODE.mp4` (H.264) at 60 frames per second. It needs `ffmpeg` and writes no window.

```sh
cargo run --locked --release -p solarik-reference -- --scene studio --replay --video \
  --mode realtime --size 1920x1080 --seeds 17,811 --out target/studio
```

`--scene subsurface` renders the slab and wedge cases compared with Blender Cycles. [Commands, measurements and limits](subsurface.md).

## Noise and lag of a moving light

`--frames` saves every frame of the first replay trajectory as a scene-linear EXR in `SCENE-MODE-frames/`. A reference replay with `--motion-reference-spp N` renders each frame with N samples per pixel and no history. The `sun-fence` scene turns a sun over a picket fence by 1 degree per frame for 60 frames, jumps it by 90 degrees at frame 60, switches it off at frame 90 and on again at frame 105. `validation/motion_noise.py` compares the realtime frames with the reference frames per region and per event: noise, flicker, bias, the error in each of the 8 frames after an event and the light left after the sun switches off. Its header defines each measure.

```sh
cargo run --locked --release -p solarik-reference -- --scene sun-fence --replay --frames \
  --mode realtime --size 640x360 --seeds 17,811 --out target/sun-fence-realtime
cargo run --locked --release -p solarik-reference -- --scene sun-fence --replay --frames \
  --mode reference --motion-reference-spp 512 --size 640x360 --seeds 17,811 --out target/sun-fence-reference
uv run --no-project --with numpy --with openexr --with pillow python \
  tools/reference-capture/validation/motion_noise.py sun-fence \
  target/sun-fence-realtime/sun-fence-realtime-frames \
  target/sun-fence-reference/sun-fence-reference-frames target/sun-fence.json --plot target/sun-fence.png
```

The `studio` scene takes the same commands; its reference used 1024 samples per pixel. [Measurements](temporal-response.md#history-through-light-and-object-changes).

## Drafting lamp

The bulb on this 43-instance desk measured scene-linear RGB **(16, 9, 3)**. Its display PNG recorded **(255, 255, 255)**. Reduce exposure by four stops and the EXR still has an amber bulb. The clipped PNG has lost the channel ratios.

To reproduce the published comparison, keep the desk, lens and pose fixed.

```sh
cargo run --locked -p solarik-reference -- --scene desk --mode reference --size 720x450 --samples 1024 --out target/desk-reference
cargo run --locked -p solarik-reference -- --scene desk --mode realtime --size 720x450 --samples 64 --out target/desk-realtime
```

![Mean reference and realtime images of the drafting desk on the physical Apple GPU](images/reference-desk-realtime.png)

On Apple M5 Max Metal the two-seed mean luminance was 0.14606 in the path trace and 0.14191 in realtime, a −2.84% difference. Scene-linear RGB RMSE was 0.05284. The reference jitters samples within each pixel, which matters on pencil edges and fine markings.

## Calibration and uncertainty

The panel emits linear `(8, 2, 0.5)` against an unlit background. Its projected fractional coverage gives the expected RGB in each pixel. Full interior and background pixels matched exactly in the 96 × 64 Metal control.

```sh
cargo run --locked -p solarik-reference -- --scene calibration --mode reference --size 96x64 --samples 4 --seeds 17,811 --out target/panel-check
```

The two seeds produced RGB RMSE of 0.1355 and 0.1326 against a predicted 0.1273. The manifest estimates error from independent seeds. Two seeds give a coarse estimate. [Area-light radiance](https://pbr-book.org/4ed/Light_Sources/Area_Lights) · [OpenEXR channels](https://openexr.com/en/latest/TechnicalIntroduction.html).

### Check a change in world scale

The panel is 1.7 m wide. At 3 m from the camera it covers 136 horizontal pixels in the 320 × 200 realtime image. The test moves the same Bevy entity along the view direction and keeps the lens fixed.

**1. Move the panel to 6 m.** Its width drops to 68 pixels. The warm rectangle marks the part of the image where the panel emits light.

![A distant emissive panel centred in a 320 by 200 camera frame](images/guides/panel-distant.png)

**2. Double its width and height at 6 m.** It covers 136 pixels again. Move the camera 45 cm sideways and the enlarged panel shifts about 18 pixels. The original panel at 3 m shifts about 36.

![The same panel twice as wide in the same camera frame after a uniform scale edit](images/guides/panel-resized.png)

Run the comparison on a ray-query GPU. Open the files ending in `-display.png` for the views above. The test checks the four panel edges in both the realtime and progressive renderers. [Projection test and Bevy transforms](../tools/reference-capture/src/projection_tests.rs).

```sh
SOLARIK_PROJECTION_CAPTURE="$PWD/target/panel-motion" cargo test --locked \
  -p solarik-reference --bin solarik-reference scaling_with_depth_preserves_size_and_changes_parallax \
  -- --ignored --nocapture
```

## Play the desk

This replay opens a 1280 × 720 native window and changes the paper on frame 32. Use a dedicated graphical session isolated from anyone’s working desktop for a presentation measurement. For a background rendering check, use the [headless drafting desk capture](#drafting-lamp). The native replay checks the display before creating its event loop. On macOS use a separate graphical login from the active console user. The replay needs ray queries, GPU timestamps and a fresh output directory.

```sh
cargo run --locked --release -p solarik-reference --features playback --example desk_playback -- --isolated-display --profile low --path approach --launch cold --capture --out target/desk-play-1
```

**1. Watch the pencil on the pad.** The camera stops moving before the input so you can see the colour of the paper under the lamp.

![Cream paper beneath a yellow pencil, with clothbound notebooks behind it](images/desk-paper-white.jpg)

**2. Follow the same sheet after the edit.** The game gives the sheet a blue material. Look for the yellow pencil against the blue sheet and the cream page edges in the notebooks.

![The same view with blue paper under the pencil and cream pages in the notebooks](images/desk-paper-blue.jpg)

Open `report.json` in the output directory. It includes every CPU and GPU frame time, the intervals between submissions, peak GPU allocations and the first frame in which the paper reaches half its settled colour change. The game saves 15 window images when you pass `--capture`. It encodes them after play.

Run the command again with `--launch warm` and a new output directory. Omit `--capture` to time the same motion without reading images back. Choose `--profile full` for 1920 × 1080 and `--path crossing` for the second approach and seed.

## Frame budgets for play

The drafting desk also serves as a test of how the game responds while you move. These targets were set on December 3, 2026 for an Apple M5 Max running native Metal on macOS 26.5.2. At revision `0d45a0d`, the fixed 256 × 160 desk capture took a median 15.55 ms per update and GPU wait for seed 17. A windowed game at 1080p has a different workload.

| Target | Full resolution | Lower cost |
| --- | ---: | ---: |
| Output and internal render size | 1920 × 1080 | 1280 × 720 |
| Display cadence | 60 Hz | 30 Hz |
| CPU and GPU frame time, 95th percentile | 16.67 ms | 33.33 ms |
| CPU and GPU frame time, 99th percentile | 20.83 ms | 41.67 ms |
| Peak GPU allocations | 1,536 MiB | 1,024 MiB |
| First visible paper edit | 2 frames and 50 ms | 2 frames and 100 ms |
| First lit frame after launch, cold / warm process | 4 s / 2 s | 4 s / 2 s |

Both profiles use Bevy temporal antialiasing and the realtime lighting defaults. Start a fresh game for each condition, then restart it immediately for the warm run. Each process creates its own GPU resources. The operating system and driver manage their caches across launches. Gameplay timing starts after 16 lighting frames.

Follow the numbered game frames. Approach the desk, hold the view from frame 24 through 47, and change the paper at frame 32. Cut to a second view at frame 72. In the held-out replay the camera approaches from the opposite side with a different sampling seed. By the fourth frame after the cut, a tracked edge should land within two output pixels of its settled position. Compare the same replay with image capture on and off.

## Adapters

The published desk pair ran on native Metal on Apple M5 Max. Select Vulkan with `WGPU_BACKEND=vulkan`. On macOS add `--features wgpu/vulkan-portability` before Cargo’s `--` separator. The tested MoltenVK adapter lacked ray queries. The recorded Lavapipe full-app run crashed during driver execution. Physical Vulkan parity for the published pair remains open.
