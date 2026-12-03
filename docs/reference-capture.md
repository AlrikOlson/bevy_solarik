# Capture a game scene in scene-linear HDR

Run this command from the checkout with a ray-query-capable GPU. It renders a calibrated emissive panel and a drafting desk through Bevy’s real scene publication, reference path tracer and realtime lighting passes. Both scenes build their meshes, lights and materials in memory.

```sh
cargo run --locked -p solarik-reference -- --out target/reference-capture
```

The default run uses 256 × 160 pixels, 16 samples per seed, and seeds 17 and 811. Each camera has fixed position, perspective, exposure and seed. The output directory must be new. Images become visible at that path after the run finishes and the manifest has been written.

The CLI accepts `--scene calibration|desk|vanity|all`, `--mode reference|realtime|both`, `--size WIDTHxHEIGHT`, either `--samples N` or `--gpu-ms N`, and `--seeds N,N,...`. Use `--coverage fixed|grid|taa|spatial` to select realtime coverage. The default is fixed raster. The optional vanity has two facing dressing-room mirrors for testing deep reflections. [Coverage modes and comparison](reflection-antialiasing.md). Supply at least two different seeds. For an existing game camera, insert `SolarikSamplingSeed(seed)` to choose its sampling sequence. A changed seed starts a fresh history for that camera.

The README shows a smaller first run that captures just the desk in realtime. Its guide comparison uses two independent game captures on an Apple M5 Max with Metal, seed 17, 256 × 160, and 16 completed frames. The change puts the command and its output filename on the first screen. The two low-sample captures have visible noise. [First-frame guide comparison](images/first-frame-guide.png).

## Reading a capture

| File | Contents |
| --- | --- |
| `SCENE-MODE-SEED.exr` | Unclamped scene-linear R, G and B as 32-bit floats and a 32-bit unsigned `samples` channel. |
| `SCENE-MODE-SEED.png` | The exported estimate displayed with per-channel Reinhard mapping and the sRGB transfer function. |
| `SCENE-realtime-SEED-last.exr` | Scene-linear RGB for the final realtime frame, including active temporal reconstruction. Its `samples` channel is one. |
| `SCENE-MODE-SEED-display.png` | The actual final 8-bit sRGB camera target from the last measured frame. Highlights can clip here. |
| `manifest.json` | Camera pose and lens, EV100, seed, sample interpretation, adapter, driver, backend, checkout revision and dirty status, per-frame timings, radiance statistics and error estimates. |

The reference RGB comes from its RGBA32F accumulation film. The exporter checks that **every GPU pixel** reports the requested path count in alpha. For realtime, it reads Bevy’s RGBA16F main texture after each completed lighting pass and divides RGB by the camera exposure. Its exported count is the number of frames contributing to the arithmetic mean. ReSTIR reuses and correlates samples between those frames.

Warm-up waits for every expected mesh in the top-level ray-tracing acceleration structure, a bound scene and a successful lighting dispatch. Each seed then starts fresh. Timings cover one app update through completion of its GPU work, excluding the subsequent export readback and file encoding. The tool runs the realtime renderer and the progressive path tracer separately on the same device. The optional `lighting_gpu_ms` array measures the reference compute pass or the complete realtime base lighting compute pass with hardware timestamps. Rasterization, the primary transparent compositor and CPU preparation are outside these pass timings. A time budget stops each seed on the first completed pass that reaches the requested sum. The sample count and elapsed time show the actual work. Sample-limited captures also work on devices without usable timestamps. [Equal-time mirror comparison](glossy-cache.md).

## Drafting lamp

The lamp uses an open enamel shade, a separate lining, emissive bulb, articulated arms and brass pivot caps. Its 43 ray instances also include the writing pad, pencil and notebooks. The realtime render and the reference path trace use the same transforms, standard materials and lighting.

![An 8-bit camera capture and the new floating-point film re-exposed on the same drafting lamp](images/reference-desk-hdr.png)

The marked bulb pixel recorded scene-linear RGB **(16, 9, 3)** and display RGB **(255, 255, 255)**. Both crops reduce exposure by four stops. For the display crop, decode the saved camera PNG to linear RGB, divide by 16 and re-encode as sRGB. For the film crop, multiply the EXR by the manifest’s camera exposure, divide by 16 and apply the same sRGB transfer. The full desk uses the exporter’s fixed preview curve.

![Mean reference and realtime images of the drafting desk on the physical Apple GPU](images/reference-desk-realtime.png)

To reproduce the two desk estimates at the pictured resolution, run these commands with fresh output paths.

```sh
cargo run --locked -p solarik-reference -- --scene desk --mode reference --size 720x450 --samples 1024 --out target/desk-reference
cargo run --locked -p solarik-reference -- --scene desk --mode realtime --size 720x450 --samples 64 --out target/desk-realtime
```

The Apple M5 Max Metal measurements average the two independent seed images. Reference mean luminance was 0.14606 and realtime mean luminance was 0.14191, a difference of −2.84%. Whole-image RGB RMSE was 0.05284. The reference jitters primary rays across pixel footprints. The realtime G-buffer uses a raster sample per pixel, which contributes to differences at silhouettes and fine markings.

## Calibration and uncertainty

The panel emits constant radiance **(8, 2, 0.5)** against black. The independent control projects its physical dimensions through the camera and integrates its fractional area inside each pixel. Expected RGB equals that area fraction times emitted RGB. The reference checks the maximum error of fully covered and empty pixels, then compares image RMSE with the Monte Carlo variance predicted from the fractional edge pixels. The realtime check uses a tolerance appropriate to its half-float source. [Area-light radiance](https://pbr-book.org/4ed/Light_Sources/Area_Lights) and [OpenEXR channel types](https://openexr.com/en/latest/TechnicalIntroduction.html).

At 96 × 64 and four reference paths per pixel on Metal, the panel interior and background matched exactly. Seeds 17 and 811 produced RGB RMSE of 0.1355 and 0.1326. The independent prediction was 0.1273. Reversing the seed order in a new process reproduced both reference films exactly. The manifest reports the RMS standard error of the seed mean, computed from between-seed sample variance at each pixel and color channel. Two seeds give a coarse estimate. More independent seeds improve it.

## Adapters

The complete capture was verified on an Apple M5 Max with native Metal. Use `WGPU_BACKEND=vulkan` to select Vulkan explicitly on a supported device. On macOS, a Vulkan build also needs `--features wgpu/vulkan-portability` before Cargo’s `--` separator. On this Mac, MoltenVK lacked ray queries. The tool reported the missing feature and exited before publishing any capture.

Mesa 26.3.1 Lavapipe with LLVM 23.1.6 on macOS ARM64 crashed in driver execution during the full application run. Its standalone shader and ray-query checks cover a narrower workload. Hardware Vulkan parity for the two published desk images is still open.
