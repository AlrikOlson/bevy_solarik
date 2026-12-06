# bevy_solarik

Solarik is a full realtime renderer for Bevy games. Build your scene with Bevy meshes, materials, lights and cameras.

Bevy’s raster passes find the surfaces the camera sees. Solarik traces the light reaching them. Exposure and tone mapping shape the displayed frame. Use the progressive path tracer to inspect a shadow or reflection one sample at a time.

Play the lamp game from this checkout. Press **Space** to move the light and watch the block’s shadow change sides.

```sh
cargo run --locked -p solarik-reference --features playback --example lamp_game
```

[Open the game source](tools/reference-capture/examples/lamp_game.rs) · [Build it in your own project](#light-a-scene-in-your-game) · [Render the drafting desk](#render-a-drafting-desk).

## The knight on e6

**1. Come down to board height.** In this progressive render, the studio lights pick out the grooves in the knight’s mane. Look just behind its ear for the veins in the stone.

![The nearest knight’s carved mane and stone veins in focus, with a second knight and enamel pawns behind](docs/images/chess-knight.jpg)

**2. Pull back to see the move.** The knight on e6 threatens the king on g7 and the rook on c7. Follow the narrow reflection along the board’s brass rim.

![A carved knight on e6 forks a rook and king on a brass-trimmed marble board](docs/images/chess-fork.jpg)

<details>
<summary>See the elevated view through the realtime game camera</summary>

This is a single displayed frame on an Apple M5 Max with Bevy’s temporal antialiasing. Look at the reflection under the rook and the texture of the marble squares.

![The realtime camera looks across the same chess position, with light reflecting off the brass and stone](docs/images/chess-live.jpg)

</details>

For each large portrait, the path tracer accumulated 1,536 samples before the display capture. [Recreate the three shots and get the chess set](docs/readme-captures.md#render-the-knight-fork).

## Render a drafting desk

From this checkout, run the desk scene on a GPU with ray queries. An enamel lamp lights the paper, a pencil and a stack of notebooks.

```sh
cargo run --locked -p solarik-reference -- --scene desk --mode realtime --out target/first-desk
```

Open `target/first-desk/desk-realtime-17-display.png`. Use a fresh output directory for each run. [Capture settings and HDR output](docs/reference-capture.md).

![A green drafting lamp lights the paper and pencil on a wooden desk](docs/images/first-desk-display.png)

<a id="usage"></a>

## Light a scene in your game

From the directory that contains the `bevy_solarik` checkout, create a new game beside it.

```sh
cargo new --bin lamp-game
cd lamp-game
```

Keep Cargo’s generated `[package]` section. Replace the empty `[dependencies]` section in the new game’s `Cargo.toml` with the following. Cargo reads the patches from the game’s workspace root.

```toml
[dependencies]
bevy = "=0.20.0"
bevy_solarik = { path = "../bevy_solarik" }

[patch.crates-io]
bevy_render = { path = "../bevy_solarik/vendor/bevy_render" }
bevy_pbr = { path = "../bevy_solarik/vendor/bevy_pbr" }
wgpu-core = { path = "../bevy_solarik/vendor/wgpu-core" }
wgpu-hal = { path = "../bevy_solarik/vendor/wgpu-hal" }
```

Before building a **new game**, copy the checkout’s Rust toolchain and lockfile into the game directory. Rustup will select Rust 1.98.0 there. The lockfile keeps Bevy’s internal crates at versions that match the patched renderer.

```sh
cp ../bevy_solarik/rust-toolchain.toml ../bevy_solarik/Cargo.lock .
```

In an existing game, keep its lockfile and check the selected versions with `cargo tree -d`. Align the Bevy dependencies to the checkout before building with the patches.

Copy the [complete lamp game](tools/reference-capture/examples/lamp_game.rs) into `src/main.rs`, or follow the three Rust blocks below. They draw a block on a floor and let you move the lamp while the game runs.

## Set up the camera

Install Solarik after Bevy’s plugins and add `SolarikLighting` to the game camera. Solarik prepares the textures for lighting. A fixed exposure makes the shadow easy to follow when you move the lamp.

```rust
use bevy::{camera::Exposure, prelude::*};
use bevy_solarik::prelude::*;

fn main() {
    App::new()
        .add_plugins((DefaultPlugins, SolarikPlugins))
        .add_systems(Startup, (add_camera, add_scene))
        .add_systems(Update, move_lamp)
        .run();
}

fn add_camera(mut commands: Commands) {
    commands.spawn((
        Camera3d::default(),
        SolarikLighting::default(),
        Exposure { ev100: 4.0 },
        Transform::from_xyz(3.0, 2.5, 4.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
}
```

## Give the light something to hit

Use a single lamp and turn off ambient fill so you can see where its light falls. Enable the lamp’s shadow maps for games using raster lighting.

Prepare the cube once, then give the block and floor the same mesh handle. Bevy draws the surfaces you see directly. Solarik uses that geometry when a ray hits either surface.

```rust
#[derive(Component)]
struct Lamp;

fn add_scene(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    commands.insert_resource(GlobalAmbientLight::NONE);
    let mut cube = Mesh::from(Cuboid::new(1.0, 1.0, 1.0));
    prepare_raytracing_mesh(&mut cube).expect("the cube has positions, normals and UVs");
    let mesh = meshes.add(cube);

    let block = Transform::from_xyz(0.0, 0.5, 0.0);
    let floor = Transform::from_xyz(0.0, -0.1, 0.0)
        .with_scale(Vec3::new(7.0, 0.2, 7.0));

    for (pose, colour) in [(block, Color::srgb(0.65, 0.18, 0.08)), (floor, Color::WHITE)] {
        commands.spawn((
            Mesh3d(mesh.clone()),
            RaytracingMesh3d(mesh.clone()),
            MeshMaterial3d(materials.add(StandardMaterial::from(colour))),
            pose,
        ));
    }

    commands.spawn((
        Lamp,
        PointLight { intensity: 1800.0, radius: 0.08, shadow_maps_enabled: true, ..default() },
        Transform::from_xyz(-2.0, 2.5, 1.0),
    ));
}
```

### Ray trace a glTF scene

Add `RaytraceDescendants` to the entity that holds a `SceneRoot`. Solarik prepares each mesh asset below that entity once and gives every mesh entity a `RaytracingMesh3d`. Meshes that finish loading later are included. A mesh that cannot be ray traced keeps its raster drawing and receives a `RaytracingImportError` component that names the reason, for example a missing normal attribute.

```rust
fn add_model(mut commands: Commands, assets: Res<AssetServer>) {
    commands.spawn((
        SceneRoot(assets.load("table.glb#Scene0")),
        RaytraceDescendants,
    ));
}
```

## Move the lamp during play

Add this last function and run `cargo run` from the game directory. Press **Space** once the window opens.

```rust
fn move_lamp(keys: Res<ButtonInput<KeyCode>>, mut lamps: Query<&mut Transform, With<Lamp>>) {
    if keys.just_pressed(KeyCode::Space) {
        for mut lamp in &mut lamps {
            lamp.translation.x = -lamp.translation.x;
        }
    }
}
```

**1. Start the game.** With the lamp on the left, follow the long shadow to the right of the block.

![The lit block casts a long shadow to the right](docs/images/guides/lamp-window-left.png)

**2. Press Space.** The lamp moves to the other side. The shadow now falls to the left while the camera stays still.

![The same block now casts its shadow to the left](docs/images/guides/lamp-window-right.png)

These frames came from the game window on an Apple M5 Max. The speckle on the floor is visible in individual realtime frames. [Compare the same shadows with a progressive render](docs/readme-captures.md#the-lamp-you-can-move).

If a prop is missing from a reflection, pass its mesh to `prepare_raytracing_mesh` before adding it to `Assets<Mesh>`. The error names the input that needs attention, such as a missing first UV set. A painted mesh can keep its vertex colours. [Open a model from your game](docs/readme-captures.md#open-a-model-from-your-game) · [Replace a mesh during play](docs/mesh-edits.md).

<a id="what-changed"></a>

## Choose a guide

| In your scene | Read |
| --- | --- |
| A window, leaf or lamp needs to transmit or cast light | [Lights and materials](docs/lighting.md) · [Glass](docs/glass.md) · [Foliage](docs/foliage.md) |
| A sky or planet needs to light the landscape | [Atmosphere setup](docs/atmosphere.md#application-setup) · [Sky sampling](docs/sky-sampling.md) |
| A character changes expression or bends a limb in a mirror | [Animated meshes](docs/animated-meshes.md) |
| Skin, wax or stone needs light under its surface | [Subsurface scattering](docs/subsurface.md) |
| Highlights break up in a moving mirror | [Reflection antialiasing](docs/reflection-antialiasing.md) · [Facing mirrors](docs/glossy-cache.md) |
| A room stays bright after sunset | [Lighting history](docs/temporal-response.md) · [Reference convergence](docs/pathtracer-convergence.md) |
| A sun or lamp shadow needs a sharp edge | [Shadow edges](docs/shadow-edges.md) |
| A textured wall, floor or cabinet changes between frames under constant light | [Denoising of opaque surfaces](docs/denoising.md) |
| A surface has a directional or measured finish | [Gaussian dielectric](docs/gaussian-dielectrics.md) · [Dusty terrain](docs/lommel-seeliger.md) · [Scanned detail](docs/surface-detail.md) · [Directional emission](docs/collimated-emission.md) |
| A night sky needs stars, rings or a faint glow | [Sky images](docs/photometric-sky.md) · [Stellar disks](docs/stellar-disks.md) · [Rings](docs/rings.md) · [Thin volumes](docs/thin-volumes.md) |
| A camera turns toward a bright window | [Exposure and optical scatter](docs/camera-optics.md) |
| You need the actual light level at a pixel | [Scene-linear capture](docs/reference-capture.md) · [Lantern measurements](docs/aperture-lights.md) |
| You need to compare Solarik with another renderer on standard scenes | [CC0 benchmark scenes](docs/benchmark-scenes.md) |
| Indirect light in a room is darker or brighter than in the path-traced image | [World cache audit](docs/world-cache-audit.md) |
| You need the path-traced irradiance at a point of a scene | [Probes of the path tracer](docs/world-cache-audit.md#measure-the-light-at-a-point) |

[Recreate the guide screenshots with the bundled capture example](docs/readme-captures.md#recreate-the-guide-screenshots).

[Watch twelve showcase videos and record them again](docs/showcase.md). Eight use CC0 benchmark scenes: two cars, a spaceship, a house, a bedroom, a bathroom, a desk lamp and a glass of water. The guide shows the first frame of each next to the scene's Tungsten image. Four use glTF models: a marble bust under candles, sunlight focused through glass, a chess focus pull and a spotlight in smoke.

## Bistro in Solarik

The same street was captured in daylight, at dusk and after the night lighting settled on an RTX 4090. [Camera settings and frame comparisons](docs/readme-captures.md#current-bistro-images).

<details>
<summary>See the three Bistro captures</summary>

**Daylight.** Look for the sunlit pavement and the shadows under the awnings.

![Daylight on the Bistro street](docs/images/bistro-day.png)

**Dusk.** The terrace lights pick out the tables as the sky dims.

![The Bistro terrace at dusk](docs/images/bistro-night.png)

These 4K development captures use an RTX 4090 with Vulkan and DLSS Ray Reconstruction. Day settled for 512 fixed-camera frames, dusk for 1,024. The scene supplies the exposure and lights. The [capture record](docs/readme-captures.md) gives the revisions, remaining noise and settings.

The import converts the materials, corrects the interior scale and adds lamps, leaf transmission and a procedural sky. [Amazon Lumberyard Bistro via NVIDIA ORCA](https://developer.nvidia.com/orca/amazon-lumberyard-bistro) · [glTF conversion](https://github.com/qian-o/GLTF-Assets) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

<a id="day-to-night-response"></a>

**Night.**

![Bistro at a fixed night state after the indirect lighting settled](docs/images/bistro-temporal-response.png)

This 1280 × 720 night view accumulated 4,096 warm-up frames. For the moving sunset, see the pavement and wall measurements in the [transition test](docs/temporal-response.md).

</details>

## Requirements

- **Hardware.** Solarik’s ray-traced lighting needs a GPU and backend with ray queries and bindless resources. The lamp game can also draw with Bevy’s raster lighting and shadow maps. The desk capture runs on native Metal on Apple M5 Max. Use `SolarikDeviceStatus` in a startup system to see which paths your game’s device can run. [Device check and raster fallback](docs/renderer-fork.md#check-what-the-games-gpu-device-can-run).
- **Development checkout.** Bevy 0.20.0, wgpu 30.0.1 and WESL 0.6.0. Rust 1.98.0 is pinned. The default `zstd_rust` feature decodes Bevy’s KTX2 lookup tables. For the C decoder, select `default-features = false` and `zstd_c`.
- **Optional NVIDIA denoising.** Enable `dlss` on both Bevy and Solarik. Build with the full NVIDIA DLSS SDK 310.9.1 (`DLSS_SDK`), `VULKAN_SDK` and libclang. On Windows put `nvngx_dlssd.dll` next to the executable. The default build shows raw lighting. [Renderer fork](docs/renderer-fork.md).

The historical `v0.1.0` release uses Bevy 0.19.1. Its tagged dependency and feature set differ from this checkout. [Releases](https://github.com/AlrikOlson/bevy_solarik/releases) · [Changelog](CHANGELOG.md).

## Known limits

- Realtime surface shading uses the deferred path. Primary ReSTIR receivers still lack two-sided leaf transmission. [Foliage coverage](docs/foliage.md).
- Each emissive mesh supports up to 65,535 triangles. A scene supports up to 65,535 light sources total.
- Smooth, closed glass and water refract and absorb light along the modeled path. Thin panes support straight-through tint and reflection. The moving kitchen measured 12.04–13.71 ms p99 at 1080p on the M5 Max. [Spoon and window examples](docs/glass.md).
- The default traversal distance is 100,000 render units. `SolarikRaySettings::new(max_distance, relative_min_distance)` validates custom limits. A positive coordinate-relative floor can skip close occluders. Reset histories when changing it.

## Native graphics inspection

To find out what reached the player, read `SolarikCameraStatus` on the camera. It reports the target, lighting dispatch and shader errors for the last completed render graph. [Inspect a camera during play](docs/camera-status.md).

Enable `graphics_debug` for capture-only snapshots of scene buffers, active ray instances, cache inputs and meshlet work. Read after rendering and before cleanup. For path-tracer dispatch timing, enable Bevy’s `RenderDiagnosticsPlugin` and read `render/pathtracer`. [Diagnostics and their scope](docs/renderer-fork.md#gpu-preparation-diagnostics).

## Building

```sh
cargo check --workspace --all-targets
cargo test --workspace
```

[Contributor checks and capture procedure](CONTRIBUTING.md).

## Credits and license

Solarik began with `bevy_solari` 0.19.1 by JMS55 and the Bevy contributors. [Historical source comparison](docs/upstream-0.19.1.diff).

The chess set is *A Beautiful Game* by Moeen and Mujtaba Sayed, © 2020 Academy Software Foundation. Ed Mackey made the 2022 glTF conversion. The captures use a new position, studio lights and enamel pawn caps. [Model credits](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/e124e8d8d7330a5372bc2b4d00d39a4a9d7997ea/Models/ABeautifulGame/README.md) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

For the Solarik code, choose either the [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) license.
