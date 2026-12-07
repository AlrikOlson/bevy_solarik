# Use Solarik’s patched Bevy renderer

When adding Solarik to an existing game, check which renderer Cargo chose. The game and its dependencies need the same patched `bevy_render` and `bevy_pbr`. Mixed versions can fail to compile or lose the scene-readiness APIs the game relies on.

## Check the application dependency tree

Put all four patches in the **game workspace root**. For a new game use the setup and lockfile instructions in the [README](../README.md#light-a-scene-in-your-game). Then run these commands from the game.

```sh
cargo tree -d
cargo tree -i bevy_render@0.20.0
cargo tree -i bevy_pbr@0.20.0
```

Look for the `vendor/bevy_render` and `vendor/bevy_pbr` paths at 0.20.0. The matching wgpu-core and wgpu-hal forks are 30.0.1. Solarik’s composable shaders use WESL 0.6. The Windows DLSS feature also needs the full NVIDIA SDK.

Here is the bundled game's dependency tree. Both patched Bevy crates resolve inside its workspace.

![Cargo output with bevy_pbr and bevy_render at 0.20.0 under vendor](images/guides/renderer-tree.png)

## Check what the game’s GPU device can run

After adding `SolarikPlugins`, read `SolarikDeviceStatus` from a startup system. It checks the adapter’s capabilities and the flags the game enabled when it opened the device.

```rust
use bevy::prelude::*;
use bevy_solarik::SolarikDeviceStatus;

fn report_renderer(status: Res<SolarikDeviceStatus>) {
    info!("Realtime lighting is {}", status.realtime);
    info!("Progressive rendering is {}", status.reference);
}
```

Register it with `app.add_systems(Startup, report_renderer)`. A missing feature report names the flag and tells you whether to change the game’s `WgpuSettings` or choose another adapter. An ordinary Bevy material can still use raster lighting when the device leaves ray queries disabled.

**1. Open the desk.** These captures use two device configurations on an Apple M5 Max. The camera, lights and cream sheet are the same in each.

| Solarik lighting on Metal | Bevy raster lighting on Metal |
| --- | --- |
| ![The cream sheet on a desk lit with Solarik](images/guides/device-solarik-paper.png) | ![The same cream sheet lit with Bevy raster lighting](images/guides/device-raster-paper.png) |

**2. Paint the sheet turquoise.** The lamp and notebooks keep their materials. Look at the paper underneath the yellow pencil to see the edit in both frames.

| Solarik lighting on Metal | Bevy raster lighting on Metal |
| --- | --- |
| ![Only the sheet has changed to turquoise in the Solarik image](images/guides/device-solarik-turquoise.png) | ![The raster camera shows the turquoise sheet in the same position](images/guides/device-raster-turquoise.png) |

The M5 Max also runs the desk through MoltenVK 1.4.1. That driver reports ray queries as unavailable. Bevy drew the material edit with raster lighting. [MoltenVK desk frames](../vendor/wgpu-hal/LOCAL_PATCH.md#draw-a-lit-scene-through-moltenvk).

Once the device admits a path, check what reached the game camera. [Read the camera’s frame report](camera-status.md).

A game can also turn Solarik off once Bevy has opened the device. From the `finish` of a plugin added before `SolarikPlugins`, insert `SolarikDeviceStatus::declined()`. Bevy finishes plugins in the order they were added, so Solarik's plugins take that status in place of their own check and install nothing: no pipelines, no geometry, and Bevy's opaque renderer stays as the game set it. A driving game does this when its camera stays raster for lack of Ray Reconstruction. On an AMD Radeon integrated GPU, Solarik's installed but unused paths had lost the device 25 seconds into such a run.

## Enable optional DLSS Ray Reconstruction

Add a feature in the game's root manifest so Bevy and Solarik enable DLSS together.

```toml
[features]
ray-reconstruction = ["bevy/dlss", "bevy_solarik/dlss"]
```

On the realtime camera, insert `bevy::anti_alias::dlss::Dlss<DlssRayReconstructionFeature>` from Bevy’s DLSS module. Select `DlssPerfQualityMode::Dlaa` for native resolution and initialize `reset` to `false`. Once the NVIDIA SDK and runtime are installed, start the game with `cargo run --features ray-reconstruction`. [SDK and driver requirements](../README.md#requirements).

Insert it only where the `DlssRayReconstructionSupported` resource exists. Bevy inserts that resource from the GPU and driver without loading `nvngx_dlssd.dll`, then creates the feature on the camera's first frame with `expect`: an empty `nvngx_dlssd.dll` panicked the render thread with `Failed to create DlssRenderContext: OutOfDate`. With the `dlss` feature, Solarik creates one Ray Reconstruction feature as a trial when its realtime path installs. Where NGX cannot create it, Solarik removes the resource, logs NGX's reason and records it in `RayReconstructionTrial`, so the camera keeps Solarik's own denoiser. A game that decides before Solarik's plugins finish calls `bevy_solarik::ray_reconstruction::try_ray_reconstruction(app)` from its own plugin's `finish`; the trial runs once.

## Build the original tag

The September 2026 release used a different Bevy version. To reproduce that release’s NVIDIA setup, use its tagged dependency in a Bevy 0.19.1 game.

```toml
[dependencies]
bevy = { version = "=0.19.1", features = ["dlss"] }
bevy_solarik = { git = "https://github.com/AlrikOlson/bevy_solarik", tag = "v0.1.0", features = ["dlss"] }
```

## Missing geometry during asynchronous loading

A telling symptom in the Bistro was a Vespa headlamp hanging in mid-air. The body and nearby shrubs sometimes failed to appear even after hundreds of frames at a fixed pose. The depth image was missing those meshes too.

The CPU visibility list is sorted by main-world entity. The old lookup searched render-entity order. A visible mesh waiting for a material could fall out of the retry queue. The patch searches by main entity and then verifies the render entity.

```sh
cargo test --locked -p bevy_render --lib visibility_retry_tests
```

In the regression the old lookup retained one of four visible meshes. The corrected version retained all four and rejected stale IDs.

**Look beneath the headlamp.** This crop from the archived fixed Bistro view shows the blue Vespa’s body beneath its headlamp and the pots beside the cafe. The two visibility tests above exercise the retry logic.

![Crop of a blue scooter parked outside the Bistro with its body present beneath the headlamp](images/guides/bistro-scooter.png)

## Bounded shader loops on Metal

Upstream Bevy creates shader modules with all of wgpu's runtime checks off. The patched `RenderDevice::create_shader_module` leaves bounds checks off and turns loop bounding on. With loop bounding, naga adds a 64-bit iteration counter to every loop. In Metal an infinite loop is undefined behaviour, so without the counter the compiler may treat a loop that it cannot prove finite as unreachable and remove code that depends on it.

On an Apple M5 Max this removed all direct light in Solarik's textured shader variant when the scene contained solid glass. In the kitchen with only its sun lit, adding a 1×1 white texture to the counter reduced the mean frame luminance to 29.0% of the untextured frame.

The test compares the per-pixel median luminance of 9 frames before and after the edit, and compares the textured counter with the reference path tracer at 1,024 samples per pixel. A single frame is not a reliable measure in this scene: in about one frame in five, one pixel inside the water glass is 100 to 1,000 times brighter than the mean, and one such pixel raises the mean of a 384 × 216 frame by up to 39%. With loop bounding the median luminance changes by 0.1% to 0.3% and the textured counter is 0.4% brighter than the reference. With the current shaders the edit keeps the light also without loop bounding (median ratio 0.998), so the test no longer reproduces the removed code; it remains as a check against its return.

```sh
cargo test --release -p solarik-reference --bins shader_compile_tests -- --ignored
```

A 1080p recording of the marble bust measured 11.23 and 11.33 ms median frame time with loop bounding, and 11.17 ms without it.

## GPU preparation diagnostics

The diagnostics recorder starts before `RenderSystems::ExtractCommands`. This keeps the atmosphere and environment-filter passes that run before the render graph begins. Timestamp spans for a lighting pass and the application frame measure different work.

Enable `graphics_debug` when you need capture-time scene, cache or meshlet buffer information. Inspect the current frame before cleanup. Record the overhead of readback separately. [Atmosphere timings](atmosphere.md#measured-cost-at-4k).

## Bistro evidence

Two patched 4K launches restored the body and shrubs. Production runs at 128 and 512 warm-up frames retained them. The scene used RTX 4090, Vulkan and native-resolution DLSS Ray Reconstruction. [Bistro images and attribution](../README.md#bistro-in-solarik).

[PBR changes](../vendor/bevy_pbr/SOLARIK_PATCH.md) · [wgpu-core](../vendor/wgpu-core/LOCAL_PATCH.md) · [wgpu-hal](../vendor/wgpu-hal/LOCAL_PATCH.md) · [meshopt](../vendor/meshopt/SOLARIK_PATCH.md).
