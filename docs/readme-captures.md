# Recreate the images in the guides and README

The chess set, drafting desk and small lamp example can all run from this checkout. The Bistro archive records the Windows build used to make those street scenes.

## Render the knight fork

The three shots use the same chess position, materials and lights. Start with the elevated camera, then move down beside the knight to see the stone up close.

**1. Look across the board in realtime.** The green enamel caps reflect the studio lights. This is a single displayed frame after 128 lighting frames, with Bevy’s temporal antialiasing enabled.

![A realtime view across a marble board with emerald pawn caps and two opposing knights](images/chess-live.jpg)

**2. Hold the camera still.** With the progressive path tracer, the reflection along the brass trim settles and the checker pattern is easier to follow beneath the pieces.

![The same position from the same angle after the progressive path tracer has settled](images/chess-fork.jpg)

**3. Move to board height.** Focus on the grooves just behind the knight’s ears. The other pieces fall out of focus as they get farther from the camera.

![Close view of the knight’s carved mane, with an enamel pawn and a second knight beyond the focus plane](images/chess-knight.jpg)

### Get the chess set

Moeen and Mujtaba Sayed made *A Beautiful Game*. The MaterialX model is © 2020 Academy Software Foundation. The glTF conversion is © 2022 Ed Mackey. This scene moves the pieces into a knight fork, finishes the round pawn caps in enamel and adds the table, backdrop and lighting. [Model and credits](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/e124e8d8d7330a5372bc2b4d00d39a4a9d7997ea/Models/ABeautifulGame/README.md) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

From the root of this checkout, download the GLB into a local asset directory.

```sh
mkdir -p target/chess-assets
model=target/chess-assets/A-Beautiful-Game.glb
source_url=https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets
revision=e124e8d8d7330a5372bc2b4d00d39a4a9d7997ea
curl --fail --location \
  "$source_url/$revision/Models/ABeautifulGame/glTF-Binary/ABeautifulGame.glb" \
  --output "$model"
openssl dgst -sha256 "$model"
```

The file’s SHA-256 is `bd7133b4b322aae97c589b8839dae8155ad2546acb35ae32a127e722a959d007`.

### Run the cameras

Keep the same shell open so `$model` points to the download. The final arguments set the width and the lighting budget. Each command saves a camera PNG in `target/chess-captures`.

```sh
cargo run --locked -p solarik-reference --features showcase --example guide_frames -- \
  chess-live target/chess-captures "$model" 1600 128
cargo run --locked -p solarik-reference --features showcase --example guide_frames -- \
  chess-wide target/chess-captures "$model" 1920 1536
cargo run --locked -p solarik-reference --features showcase --example guide_frames -- \
  chess-knight target/chess-captures "$model" 1920 1536
```

The captures ran on an Apple M5 Max with Metal. The example waits until the ray scene contains all 28 instances, changes the sample seed to 23, then requests Bevy’s next display frame when the camera reaches its budget.

| Output | Display size | What the camera does |
| --- | --- | --- |
| `chess-live.png` | 1600 × 900 | Realtime lighting and Bevy TAA at the elevated camera |
| `chess-wide.png` | 1920 × 1080 | Progressive lighting at the same position and 28° vertical field of view |
| `chess-knight.png` | 1920 × 1080 | Progressive lighting and a 30° lens at f/4, focused on the near knight |

All three use AgX tone mapping at EV100 0.85. The close-up uses Solarik’s cinematic lens with a 24 mm sensor height. The README JPEGs preserve the camera framing and colour. You can change the piece positions, softboxes and camera poses in the [chess example](../tools/reference-capture/examples/guide_frames/chess.rs).

## Open a model from your game

To see the chess set as it comes from the artists, keep `$model` pointed at the download above. To try a prop from your game, set `model` to the path of its rigid GLB. The studio opens the first scene, preserves its materials and the placement of its parts, and fits the camera around it.

Export a rigid triangle mesh with positions, normals and a first UV set. The studio keeps vertex colours, generates missing tangents and accepts 16-bit indices or unindexed triangles. A failed import names the file, the part and the channel that needs attention.

```sh
cargo run --locked -p solarik-reference --features showcase --example guide_frames -- \
  model-live target/source-chess-studio "$model" 1280 96
cargo run --locked -p solarik-reference --features showcase --example guide_frames -- \
  model-reference target/source-chess-studio "$model" 1280 384
```

**1. Check the arrangement in realtime.** Open `model-live.png`. Both ranks of pieces on each side are in their starting squares. Follow the stone edge from the near rook to the corner of the board.

![The full chess set from a low angle, with two ranks of dark pieces at the front and ivory pieces across the board](images/guides/model-studio-live.jpg)

**2. Compare the same view with progressive lighting.** Open `model-reference.png`. Look between the near pieces, where their shadows meet the polished squares. Both images are 1280 × 720 and came from the same M5 Max.

![The progressive view of the same chessboard, with shadows beneath the near rooks and highlights on the polished board](images/guides/model-studio-reference.jpg)

### Check paint and cutouts

The two small charts in the checkout use the same four surfaces. One stores the paint in a texture. The other stores linear RGBA at the corners of each strip. You can use the pair to check how an exporter handles vertex paint. [Texture chart](../tools/reference-capture/assets/vertex-colours/texture-paint.glb) · [Vertex-colour chart](../tools/reference-capture/assets/vertex-colours/vertex-paint.glb).

```sh
charts=tools/reference-capture/assets/vertex-colours
cargo run --locked -p solarik-reference --features showcase --example guide_frames -- \
  model-live target/paint-texture "$charts/texture-paint.glb" 1024 128
cargo run --locked -p solarik-reference --features showcase --example guide_frames -- \
  model-reference target/paint-vertices "$charts/vertex-paint.glb" 1024 256
```

**1. Look across the texture chart in realtime.** Red runs into blue across the top strip. The middle strip reveals the slate backing for its left half. Amber gradually covers the backing along the bottom.

![A colour chart with a red-to-blue strip, a green cutout that starts halfway across and an amber strip that fades in from the left](images/guides/paint-texture-live.jpg)

**2. Open the progressively lit vertex-colour chart.** The middle strip turns green at the same place. Its material alpha is 0.9 and its cutoff is 0.45, so the mask opens when interpolated vertex alpha reaches 0.5.

![The vertex-painted chart under progressive lighting, with the green cutout edge midway across and blue at the right of the top strip](images/guides/paint-vertex-reference.jpg)

In a game, give `prepare_raytracing_mesh` the mesh before adding it to `Assets<Mesh>`. The README uses the same call on its cube. [Prepare a mesh and attach it to an entity](../README.md#give-the-light-something-to-hit).

### Reload a prop during play

When Bevy reports a changed mesh, prepare a copy and stage it on the entity that already draws the prop. Supply the material registration you want that entity to use.

```rust
use bevy::prelude::{Entity, Mesh, World};
use bevy_solarik::{
    material::MaterialRegistration,
    publication::{PreparedProduct, PublicationError, Replacement},
};

fn stage_edit(
    world: &mut World,
    entity: Entity,
    edited_mesh: Mesh,
    material: MaterialRegistration,
) -> Result<Replacement, PublicationError> {
    let prepared = PreparedProduct::new(edited_mesh, material)?;
    prepared.stage(world, entity)
}
```

Keep the returned `Replacement` between frames. Call `edit.try_publish(world)` on each update. While it returns `Ok(None)`, the previous prop stays on screen. `Ok(Some(published))` gives you the new revision. If preparation fails, show the asset name and the error. For a board exported without UVs the game reported `worktop.glb, Drawing board panel: add the first UV set (TEXCOORD_0) to the mesh export`.

For frequent edits, include tangents in the export. On an M5 Max, preparing a 5,128-triangle painted board took 62–63 ms when the game generated tangents. With tangents in the file the same step took 0.64–0.66 ms. These are CPU timings from three edits in a debug build. The board kept its colour and stayed visible through a rejected edit.

## Drafting desk

The game-facing desk guide uses a 256 × 160 realtime Metal capture, seed 17, after 16 completed frames. Run the following from this repository and open `desk-realtime-17-display.png` in the new directory.

```sh
cargo run --locked -p solarik-reference -- --scene desk --mode realtime --out target/readme-desk
```

[Desk scene and HDR comparison](reference-capture.md#drafting-lamp) · [First-frame guide comparison](images/first-frame-guide.png).

## The lamp you can move

The two block-and-floor images in the README are actual camera frames from its Rust example. A headless Bevy run triggered the same Space-key system the interactive game uses. Both positions were sampled for 64 completed frames at 320 × 200, EV100 4 and seed 17 on native Metal (Apple M5 Max). The saved PNG is the last displayed frame for the position.

**1. Identify the bundled scene.** The green shade, paper and pencil identify the desk in the first capture command. Its camera and materials ship with this checkout.

![The drafting-desk frame produced by the bundled headless capture tool](images/first-desk-display.png)

**2. Identify the interactive example.** The block and its long shadow belong to the small game in the README. Its lamp position can change while the app is running.

![The README game frame with the block casting its shadow to the right](images/guide-lamp-left.png)

## Recreate the guide screenshots

From the repository root, run the same shot twice with a different setting. These commands render the masked leaf against a light panel and save two camera PNGs.

```sh
cargo run --locked -p solarik-reference --example guide_frames -- leaf-opaque target/guide-frames
cargo run --locked -p solarik-reference --example guide_frames -- leaf-transmitting target/guide-frames
```

Open `leaf-opaque.png`, then `leaf-transmitting.png`. The outline should stay put as the leaf turns green. The example uses a 512 × 288 camera, Reinhard tone mapping and seed 17 for the progressive path tracer. Sky and volume controls read the actual camera background and depth passes. The published examples were captured on an Apple M5 Max with Metal.

<details>
<summary>Shot names for the other guides</summary>

| Subject | First shot | Next shot |
| --- | --- | --- |
| Lantern housing and footprint | `lantern-housing` | `lantern-floor` |
| Sun elevation | `atmosphere-day` | `atmosphere-sunset` |
| Exposure meter | `optics-manual` | `optics-adapted` |
| Emission direction | `display-aimed` | `display-turned` |
| Dielectric roughness | `gaussian-smooth` | `gaussian-rough` |
| Window tint | `glass-clear` | `glass-tint` |
| Dusty surface at two phases | `regolith-full` | `regolith-side` |
| Calibrated sky and point sources | `photometry-field` | `photometry-catalogue` |
| Ring inclination | `ring-open` | `ring-grazing` |
| Ring shadow on a surface | `ring-lit` | `ring-shadow` |
| Apparent stellar radius | `star-near` | `star-far` |
| Width of a texture swatch | `detail-fine` | `detail-broad` |
| Glow with a depth occluder | `volume-open` | `volume-occluded` |
| Two emitters with power in a 1-to-9 ratio | `emitters-pair` | The light-sampling guide plots 10,000 selections. |

The leaf mask, scan swatch, test sky and other calibration inputs are generated in the [capture example](../tools/reference-capture/examples/guide_frames/). Their known inputs make it possible to change just one variable.

</details>

### Where the other figures come from

- The desk comparison uses the reference camera at one and 1,024 samples. The mirror enlargements use matching regions of the seed-17 realtime means. They preserve native pixel boundaries. [Desk and film](reference-capture.md) · [Mirror transport](glossy-cache.md) · [Reflection sampling](reflection-antialiasing.md).
- The three polished spheres are crops from one linear GPU preview, all displayed with the same Reinhard and sRGB transform. Set `SOLARIK_MIXED_PREVIEW` when running the mixed-material fixture to save the original floating-point image. [Studio shader](../tests/mixed_scattering_preview.wgsl).
- The light-selection plot counts seeded draws from the CPU alias table. The sky plots show the first 2,500 directions from a 65,536-ray GPU control run on Metal. Orange marks the cap `z > 0.5` in both plots. [Alias table](../src/scene/light_sampling.rs) · [Sky fixture and input fields](../tests/sky_sampling.rs).
- The mesh diagrams draw the indices returned by the local simplifier for the UV fixtures. The instance readouts show the Vulkan writer’s bytes for two sample records. The forest charts plot the historical CPU timing ranges. [Mesh fixtures](../vendor/bevy_pbr/src/meshlet/lod_attributes.rs) · [Instance writer](../vendor/wgpu-hal/LOCAL_PATCH.md) · [Forest workload](../vendor/wgpu-core/LOCAL_PATCH.md).
- The scooter close-up is a crop of the corrected Bistro capture at `fbcabb3`. The fixed night view is reduced from the README image. The scene is Amazon Lumberyard Bistro, distributed under CC BY 4.0. [Original corrected view](https://github.com/AlrikOlson/bevy_solarik/blob/fbcabb3/docs/images/bistro-day.png) · [Bistro asset and attribution](../README.md#credits-and-license).

## Current Bistro images

| README image | Resolution | Pose | Warmup frames |
| --- | --- | --- | ---: |
| bistro-day.png | 3840×2160 | Timeline 750 / 1800 | 512 |
| bistro-night.png (dusk) | 3840×2160 | Timeline 1520 / 1800 | 1024 |
| bistro-temporal-response.png | 1280×720 | Static -14° sun control | 4096 |

All three were captured on an RTX 4090, Vulkan, Studio driver 616.56, on September 7, 2026. The file named “night” shows the terrace at dusk. The third image holds the sun at −14°.

- **Renderer and game** — Solarik `c531ee0`, playground `fc946ff`, DLSS5 `ee359d5`, plus integration changes. Executable SHA-256 `44d81039a0bb8c47cd5cc61dddf11f794ebfdaa46e1c4a0a9bfd75b2e62bb0c1`.
- **Light and lens** — High atmosphere quality, density scales 1, Mie asymmetry 0.8, aerial distance 2,000 m, IBL scale 1, day/night EV100 12.5/5.0.
- **Presentation** — Native DLSS Ray Reconstruction, `SCENE_FX=blur`, no Neural Rendering or extra grading. Camera and light remain fixed throughout each warm-up.

## How much the images were still changing

Each run starts fresh at the same pose. The rectangles are in pixels from the upper left. Values compare regional mean luminance after decoding the display PNG to linear RGB.

| View / region | Rectangle x, y, width, height | Warmup frames | Change | Absolute change |
| --- | --- | --- | ---: | ---: |
| Day pavement | 430, 1930, 550, 190 | 128 to 512 | +1.21% | +0.000161 |
| Day facade | 2250, 100, 900, 450 | 128 to 512 | +3.89% | +0.001207 |
| Day wall | 1110, 1180, 500, 330 | 128 to 512 | +2.78% | +0.000221 |
| Dusk pavement | 100, 1720, 760, 250 | 512 to 1024 | +0.56% | +0.000057 |
| Dusk facade | 130, 150, 670, 450 | 512 to 1024 | -0.55% | -0.000523 |
| Dusk wall | 2150, 1660, 510, 280 | 512 to 1024 | +0.33% | +0.000010 |
| Night pavement | 40, 560, 230, 120 | 2048 to 4096 | -0.54% | -0.000278 |
| Night facade | 40, 40, 200, 140 | 2048 to 4096 | -0.66% | -0.001785 |
| Night cafe wall | 900, 500, 220, 100 | 2048 to 4096 | -3.17% | -0.000166 |

Dark interiors, soft foliage and stochastic variation remain. A region can settle before a neighbouring one does. The [transition test](temporal-response.md) follows a moving sunset.

## Historical images with the corrected Bistro interior

The exterior requires import scale 0.625 and the interior 1.0. The old import shrank both. Correcting the interior aligned eight facade anchors within 0.004 mm. Rays through the cafe panes then hit real room surfaces.

September 6 source bases were Solarik `df9a05a`, playground `740e78a` and DLSS5 `e8b2703`. The executable hash was `3a996f4bad28d5fc5ed428e41546ec78a9c65924406b2450d9844cf25b514056`. The following table and commands belong to that build.

| View / region | Rectangle x, y, width, height | Warmup comparison | Luminance change | Absolute change |
| --- | --- | --- | ---: | ---: |
| Day pavement | 430, 1930, 550, 190 | 128 to 512 | +2.68% | +0.000358 |
| Day facade | 2250, 100, 900, 450 | 128 to 512 | +2.86% | +0.000899 |
| Day wall | 1110, 1180, 500, 330 | 128 to 512 | +5.51% | +0.000425 |
| Dusk pavement | 100, 1720, 760, 250 | 512 to 1024 | +1.12% | +0.000113 |
| Dusk facade | 130, 150, 670, 450 | 512 to 1024 | -2.64% | -0.002523 |
| Dusk wall | 2150, 1660, 510, 280 | 512 to 1024 | -2.20% | -0.000067 |
| Night pavement | 40, 560, 230, 120 | 512 to 1024 | -2.38% | -0.001226 |
| Night facade | 40, 40, 200, 140 | 512 to 1024 | +0.37% | +0.001001 |
| Night cafe wall | 900, 500, 220, 100 | 512 to 1024 | -3.38% | -0.000163 |
| Night pavement | 40, 560, 230, 120 | 1024 to 2048 | +1.50% | +0.000756 |
| Night facade | 40, 40, 200, 140 | 1024 to 2048 | -0.20% | -0.000537 |
| Night cafe wall | 900, 500, 220, 100 | 1024 to 2048 | +11.65% | +0.000543 |
| Night pavement | 40, 560, 230, 120 | 2048 to 4096 | -0.86% | -0.000441 |
| Night facade | 40, 40, 200, 140 | 2048 to 4096 | -0.94% | -0.002534 |
| Night cafe wall | 900, 500, 220, 100 | 2048 to 4096 | -5.82% | -0.000303 |

<details>
<summary>Reproduce the corrected-interior captures in the separate Bistro rig</summary>

```bash
SCENE=bistro NR_RES=3840x2160 NR_START=750 NR_TIMELINE=1800 NR_CAPTURE=1 NR_WARMUP=512 SCENE_FX=blur SCENE_DIAG=0 NR_OUT=../artifacts/bevy-sponza/glass-leak-readme-day-512 python tools/launch.py capture off
SCENE=bistro NR_RES=3840x2160 NR_START=1520 NR_TIMELINE=1800 NR_CAPTURE=1 NR_WARMUP=1024 SCENE_FX=blur SCENE_DIAG=0 NR_OUT=../artifacts/bevy-sponza/glass-leak-readme-dusk-1024 python tools/launch.py capture off
SCENE=bistro NR_RES=1280x720 NR_START=0 NR_TIMELINE=1800 NR_CAPTURE=1 NR_WARMUP=4096 SCENE_FX=blur SCENE_DIAG=0 SCENE_SUN=-14,-14,90,90 SCENE_CAM_FROM=4,1.6,12 SCENE_LOOK_FROM=-3,3,-3 SCENE_FOV=50 NR_OUT=../artifacts/bevy-sponza/glass-leak-temporal-4096 python tools/launch.py capture off
```

</details>

## Earlier GPU atmosphere images (undersized interior)

Both scene imports used scale 0.625. Bright patches behind some windows therefore included the empty world. Keep these measurements with that import when comparing changes to the atmosphere.

| View / region | Rectangle x, y, width, height | Warmup comparison | Luminance change | Absolute change |
| --- | --- | --- | ---: | ---: |
| Day pavement | 430, 1930, 550, 190 | 128 to 512 | +1.36% | +0.000181 |
| Day facade | 2250, 100, 900, 450 | 128 to 512 | +0.07% | +0.000022 |
| Day wall | 1110, 1180, 500, 330 | 128 to 512 | +5.40% | +0.000425 |
| Dusk pavement | 100, 1720, 760, 250 | 512 to 1024 | +1.31% | +0.000132 |
| Dusk facade | 130, 150, 670, 450 | 512 to 1024 | +2.16% | +0.001998 |
| Dusk wall | 2150, 1660, 510, 280 | 512 to 1024 | +3.76% | +0.000111 |
| Night pavement | 40, 560, 230, 120 | 512 to 1024 | +1.59% | +0.000831 |
| Night facade | 40, 40, 200, 140 | 512 to 1024 | -0.64% | -0.001730 |
| Night cafe wall | 900, 500, 220, 100 | 512 to 1024 | -8.35% | -0.000450 |
| Night pavement | 40, 560, 230, 120 | 1024 to 2048 | -2.42% | -0.001282 |
| Night facade | 40, 40, 200, 140 | 1024 to 2048 | +1.57% | +0.004248 |
| Night cafe wall | 900, 500, 220, 100 | 1024 to 2048 | +4.43% | +0.000219 |

## Earlier GI foliage endpoint images

This run used Solarik `e76ec36` plus the GI endpoint change and playground `90f532a`. Endpoint samples preserve which side of a leaf a ray reached. [Foliage transport](foliage.md#restir-gi-endpoints).

| View / region | Rectangle x, y, width, height | Warmup comparison | Luminance change |
| --- | --- | --- | ---: |
| Day pavement | 430, 1930, 550, 190 | 128 to 512 | -2.53% |
| Day facade | 2250, 100, 900, 450 | 128 to 512 | -0.37% |
| Day wall | 1110, 1180, 500, 330 | 128 to 512 | +1.25% |
| Dusk pavement | 100, 1720, 760, 250 | 512 to 1024 | -2.79% |
| Dusk facade | 130, 150, 670, 450 | 512 to 1024 | +0.62% |
| Dusk wall | 2150, 1660, 510, 280 | 512 to 1024 | -0.58% |
| Night pavement | 40, 560, 230, 120 | 1024 to 2048 | +2.32% |
| Night facade | 40, 40, 200, 140 | 1024 to 2048 | +1.16% |
| Night wall | 900, 500, 220, 100 | 1024 to 2048 | -5.84% |

## Earlier foliage cache propagation images

These runs measured indirect light passing through leaves in the world cache. Source bases were Solarik `37794eb` plus the cache change and playground `90f532a`.

| View / region | Rectangle x, y, width, height | 128 to 512 | 512 to 1024 |
| --- | --- | --- | --- |
| Cafe pavement | 430, 1930, 550, 190 | -2.48% | — |
| Cafe upper facade | 2250, 100, 900, 450 | -1.13% | — |
| Cafe wall | 1110, 1180, 500, 330 | +1.77% | — |
| Dusk pavement | 100, 1720, 760, 250 | +6.62% | +0.59% |
| Dusk facade | 130, 150, 670, 450 | +1.27% | +0.63% |
| Dusk cafe wall | 2150, 1660, 510, 280 | +7.92% | +2.80% |

## Earlier reflected foliage images

Solarik `fbcabb3` plus the reflected-foliage change and playground `90f532a` supplied these 128- and 512-warm-up comparisons.

| View / region | Rectangle x, y, width, height | Change |
| --- | --- | --- |
| Cafe pavement | 430, 1930, 550, 190 | +1.25% |
| Cafe upper facade | 2250, 100, 900, 450 | +2.21% |
| Cafe wall | 1110, 1180, 500, 330 | +1.89% |
| Dusk pavement | 100, 1720, 760, 250 | +3.98% |
| Dusk facade | 130, 150, 670, 450 | -0.20% |
| Dusk cafe wall | 2150, 1660, 510, 280 | -0.41% |

## Earlier renderer visibility fix

The Vespa body and potted shrubs survived separate 128- and 512-frame warm-up runs on the corrected renderer. The earlier launches had sometimes kept the headlamp while dropping the body. [Visibility failure and regression](renderer-fork.md#bistro-evidence).

## Earlier aperture-light audit

Solarik `bb4104d` and local rig `6eb7fcf` supplied the earlier frame-100 day and frame-400 night images. The [lantern audit](aperture-lights.md) gives unclipped pavement regions and the reference sampling budgets.

The Bistro is the Amazon Lumberyard Bistro via NVIDIA ORCA, using the qian-o glTF conversion. [Scene](https://developer.nvidia.com/orca/amazon-lumberyard-bistro) · [Conversion](https://github.com/qian-o/GLTF-Assets) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

[Complete historical capture recipes, build hashes and region measurements](https://github.com/AlrikOlson/bevy_solarik/blob/1b271e68f5f6f83eec0a3a3cf09c7eb00529c90b/docs/readme-captures.md).
