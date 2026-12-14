# Changelog

## Unreleased

Development uses Bevy 0.20.0. Applications need the [root dependency patches and lockfile setup](README.md#light-a-scene-in-your-game). The changes below apply to this checkout.

### Mirrors, materials and lighting

- Small lights in a dressing-room mirror stay more visible when a realtime camera uses `SolarikReflectionAntialiasing`. At equal lighting time the measured mirror error fell from 0.229 to 0.0129. [Images and cost](docs/reflection-antialiasing.md).
- Deep mirror reflections keep their direction when rough diffuse lighting moves into the world cache. A sharp chain can follow up to 24 opaque hits. [Facing mirrors](docs/glossy-cache.md).
- Smooth dielectrics and partial metals retain their diffuse colour alongside the sharp highlight. Rough surfaces retain diffuse energy at grazing angles. Bright paths now use the probability that actually kept them alive. [Mixed materials](docs/mixed-scattering.md) · [Path survival](docs/pathtracer-convergence.md#path-survival-under-a-unit-sky).
- Thin glass panes show tinted transmission, cast coloured shadows and reflect the room. Camera-visible panes are composited after opaque rendering. [Glass material and limits](docs/glass.md).
- A shadow ray gathers the panes between a surface and a light in one traversal. It used to start a new traversal at each pane. The light it lets through is that of the walk it replaces: on three kitchen-panes seeds the mean luminance differs by 0.003 % or less. [Shadow transport through panes](docs/glass.md#reference-and-glossy-shadow-transport).
- A camera pixel with no pane, diffuse layer or closed medium in front of it leaves the glass pass after one short ray that visits only such instances. [Shadow transport through panes](docs/glass.md#reference-and-glossy-shadow-transport).
- A realtime camera with `SolarikLightingRate::EveryPixel` traces lighting rays for every pixel. The default shares them in cells up to 4 × 4 pixels, which show as blocks 4 pixels wide on chrome and car paint at 1920 × 1080. [Cell widths, images and frame times](docs/showcase.md#lighting-rays-per-pixel).
- Backlit, double-sided leaf cards scatter light through the sheet. Realtime cameras, bounded reflections, the cache and secondary indirect samples handle their respective parts of that path. [Foliage setup](docs/foliage.md).

**1. Before the reflection sampler.** At the centre of the dressing-room mirror, small bulbs drop between the fixed pixel centres.

![The original fixed-raster view of small bulbs in a dressing-room mirror](docs/images/guides/coverage-fixed.png)

**2. With four samples per mirror pixel.** The row reads more clearly at the same lighting-time budget. The enlargement uses the same pixel boundaries as the first frame.

![The same mirror bulbs after enabling four spatial reflection samples](docs/images/guides/coverage-spatial.png)

### Sky and atmosphere

- A GPU atmosphere supplies skylight, aerial perspective and attenuated sun and moon. The environment cubemap excludes the visible source disks. [Atmosphere setup](docs/atmosphere.md#application-setup).
- Planetary scenes support weather-map cloud cover, a finite cloud shell, directional-light shadows and air attenuation at each surface point. The renderer integrates clouds separately from clear air and uses a droplet phase model and an approximate diffuse field. [Planetary mode](docs/atmosphere.md#optional-spherical-world-mode-development).
- The first realtime GI bounce now importance-samples the sky along with the surface hemisphere. The historical Bistro baseline already met the brightness target. [Cost and noise measurements](docs/sky-sampling.md).

### Captures and integration

- Scene preparation follows the instances that changed. When only some instances move or change mesh or material, Solarik publishes those slots again and keeps the material table, mesh sources and bind group from the previous frame. A streamed texture that replaces its image is patched into the texture arrays in place. A driving game's scene of about 16,800 instances, about 1,000 of them moving each frame, was measured over a 22 s drive at 2560 × 1440 on an RTX 4090. There `scene.prepare` fell from 27–32 ms to 9.1–9.6 ms a frame, and the frame from 62–65 ms to 47 ms at p50. `scene.prepare` is the render-world system that publishes instances, materials and lights, including encoding and submitting the TLAS build. That build still encodes every instance and takes 6.4 ms of what is left. [Random-edit equality test](src/scene/instance_publication_tests.rs).
- Pipelines compile several times faster the first time, and the log says what is compiling. On an RTX 4090 the driver compiled the kitchen-panes realtime pipelines one after another in about 510 s; it now takes 105 to 117 s, of which the glass pass is 72 to 88 s (416 s before, with 10 GB of memory against 2.2 GB) and the glossy pass 8 to 15 s (109 s before). The driver's compile time grows with the square of the code it inlines, so each large estimator is now reached through one call site per pass. Pipelines compile side by side on their own threads, and a batch that takes more than two seconds logs each pipeline's stage and time. [Compile times and how to measure them](docs/pipeline-compile.md).
- With the `dlss` feature, Solarik creates one Ray Reconstruction feature as a trial before a camera can ask Bevy for one. Where NGX cannot create it, as with an empty `nvngx_dlssd.dll`, Solarik removes `DlssRayReconstructionSupported` and logs NGX's reason. A camera then keeps Solarik's own denoiser instead of panicking the render thread. [Ray Reconstruction setup](docs/renderer-fork.md#enable-optional-dlss-ray-reconstruction).
- A game can turn Solarik off after Bevy opens the device by inserting `SolarikDeviceStatus::declined()` from a plugin added before `SolarikPlugins`. Solarik then compiles no pipelines and publishes no geometry. [Device check](docs/renderer-fork.md#check-what-the-games-gpu-device-can-run).
- A realtime camera now lights the part of the render target selected by its Bevy viewport. Moving the drafting-desk camera away from the target origin keeps the lamp and paper visible. [Drafting-desk regression](tools/reference-capture/src/viewport_tests.rs).

- Eight CC0 benchmark scenes are recorded as 10 s MP4 videos at 1920 × 1080 with the tone curve of the scenes' Tungsten images. The guide shows the first frame of each video next to the scene's Tungsten image, states the mean brightness of the frame as a share of the image's, and lists the video's visible defects. [Showcase videos](docs/showcase.md#benchmark-scenes).
- The showcase recorder and the replay capture write each video as one MP4 (H.264) file. They no longer write a WebM file, and the guide links MP4 files.
- The bundled headless tool saves the displayed camera image, the unclamped reference film, realtime HDR and per-seed timings. [Run the desk or calibration panel](docs/reference-capture.md).
- A reference camera retains its own scene-linear film. Viewport placement and exposure changes preserve the appropriate history. [Camera regression](docs/pathtracer-convergence.md#camera-history-and-exposure).
- Visible meshes that are waiting for a material stay in Bevy’s retry queue. In the Bistro, the Vespa body and potted shrubs now survive loading. [Renderer fork](docs/renderer-fork.md).
- Six GPU fixture builds were repaired after ray-range and cloud-uniform changes. The [contributor guide](CONTRIBUTING.md) lists the checks.

## 0.1.0 — 2026-09-06

The first tag targeted Bevy 0.19.1 and was tested on Windows with an RTX 4090 and Vulkan.

- A cubemap lights ray misses. Point and spot lights use Bevy’s units and falloff.
- Alpha-tested masks open holes in foliage. Blended materials permit ray traversal.
- A stationary reference camera accumulates samples. Direct-light selection favours brighter lights. [Bistro measurements](docs/light-sampling.md).
- NVIDIA DLSS Ray Reconstruction is available as an optional feature.

Thin-glass transport, authored leaf transmission and sky importance sampling first appeared in later development builds.
