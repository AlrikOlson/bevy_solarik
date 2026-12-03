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

## Enable optional DLSS Ray Reconstruction

Add a feature in the game's root manifest so Bevy and Solarik enable DLSS together.

```toml
[features]
ray-reconstruction = ["bevy/dlss", "bevy_solarik/dlss"]
```

On the realtime camera, insert `bevy::anti_alias::dlss::Dlss<DlssRayReconstructionFeature>` from Bevy’s DLSS module. Select `DlssPerfQualityMode::Dlaa` for native resolution and initialize `reset` to `false`. Once the NVIDIA SDK and runtime are installed, start the game with `cargo run --features ray-reconstruction`. [SDK and driver requirements](../README.md#requirements).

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

**1. Check which renderer the game loads.** This excerpt is from the dependency tree for the bundled consumer. Both patched Bevy crates resolve inside the workspace.

![Cargo output with bevy_pbr and bevy_render at 0.20.0 under vendor](images/guides/renderer-tree.png)

**2. Check a mesh that used to go missing.** This crop from the archived fixed Bistro view shows the blue Vespa’s body beneath its headlamp and the pots beside the cafe. The two visibility tests above exercise the retry logic.

![Crop of a blue scooter parked outside the Bistro with its body present beneath the headlamp](images/guides/bistro-scooter.png)

## GPU preparation diagnostics

The diagnostics recorder starts before `RenderSystems::ExtractCommands`. This keeps the atmosphere and environment-filter passes that run before the render graph begins. Timestamp spans for a lighting pass and the application frame measure different work.

Enable `graphics_debug` when you need capture-time scene, cache or meshlet buffer information. Inspect the current frame before cleanup. Record the overhead of readback separately. [Atmosphere timings](atmosphere.md#measured-cost-at-4k).

## Bistro evidence

Two patched 4K launches restored the body and shrubs. Production runs at 128 and 512 warm-up frames retained them. The scene used RTX 4090, Vulkan and native-resolution DLSS Ray Reconstruction. [Bistro images and attribution](../README.md#bistro-in-solarik).

[PBR changes](../vendor/bevy_pbr/SOLARIK_PATCH.md) · [wgpu-core](../vendor/wgpu-core/LOCAL_PATCH.md) · [wgpu-hal](../vendor/wgpu-hal/LOCAL_PATCH.md) · [meshopt](../vendor/meshopt/SOLARIK_PATCH.md).
