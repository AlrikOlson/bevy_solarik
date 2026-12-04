# Contribute to Solarik

A report is easiest to act on when another person can get the same frame. A mesh, a light and a camera are often enough. For a large change, open an issue first so the design can be discussed.

## Choosing renderer work

Solarik’s ambition is to outperform the best shipping game renderers, including Unreal, in visual quality, physical realism, performance and the experience of making a game. Start a feature with a scene someone wants to build. A filled water glass is a good example. The developer sets the glass and water properties, slides the glass across a table and sees the spoon bend at the waterline.

Before each implementation task and each roadmap update, check current primary research and a shipping renderer against the code and scene at hand. Record what would change the choice. After every completed task, refresh the roadmap using its measured result. Give a missing capability that changes what a player can see priority over polish, and keep the frame budget attached to that capability.

- **Build the visible capability.** Check what Bevy and Solarik already provide. Give the missing behavior an author control and identify who owns the geometry, material, lighting or camera state it needs. Another scene should be able to use the same change.
- **Give the shot a budget.** Pick the hardware, resolution, memory limit and frame-time target before tuning. Measure the full frame through motion and a live edit. Keep cold starts, slow frames and any quality loss alongside the typical frame.
- **Compare fairly.** Match assets, camera, motion, lights, exposure and hardware. Compare image quality at equal frame time and time to comparable quality. Use an independent physical reference for realism or the artist’s intended sequence for an invented world. State where each renderer wins and which comparisons remain open.
- **Keep verification off the working desktop.** Render into image targets and replay input inside the game. Actual window presentation, input focus and restoration require an isolated graphical session. Record offscreen GPU results and presentation results with their own timing boundaries.

<a id="reporting-a-problem"></a>

## Report a problem

1. Describe what the player sees and what you expected. “The old lamp is still visible in the mirror after I move it” identifies an object, an action and a result.
2. Include the smallest scene or code that produces it. Give the camera pose, resolution and exposure if they affect the result.
3. Include GPU, driver, backend, OS, Bevy version, Solarik revision and optional features. Say whether the progressive reference shows the same issue. [Open an issue](https://github.com/AlrikOlson/bevy_solarik/issues).

<a id="making-a-change"></a>

## Make a matched comparison

For a visual change, capture the same scene at the same pose, exposure and sample budget on both revisions. For a timing change, say exactly what the timer includes. For a guide, try the instructions from a clean game and record what the reader sees.

```sh
cargo run --locked -p solarik-reference -- --scene desk --mode both --out target/review-desk
```

Use a fresh output path on the other revision. Include the camera PNG for appearance or the EXR for light levels. Refresh affected README images and check the full-resolution frames. [Capture formats](docs/reference-capture.md#reading-a-capture).

**1. Show the symptom.** This is the old realtime result. A reviewer can see where the reflected bulbs end inside the mirror.

![Enlargement of the old mirror aperture where the bulb row fades out](docs/images/guides/mirror-old.png)

**2. Show the same pixels after the change.** The deeper bulbs return. Both crops use the same camera, exposure, seed and 900 ms lighting budget. Include those settings so someone else can make the comparison.

![The identical mirror crop with the deeper bulb reflections restored](docs/images/guides/mirror-sharp.png)

## Run the checks

```sh
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo nextest run --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

`cargo test --workspace` is available without `cargo-nextest`. For a change to DLSS, check and test with `--features dlss` on a configured machine. Name the checks and devices you actually ran. [SDK requirements](README.md#requirements).

<a id="writing-for-the-next-developer"></a>

## Write about what changed

In a guide, put the call or command next to the step that needs it. Give the reader something to follow in the picture. “Press Space and watch the block’s shadow move to the left” connects a visible result to an action they can try. When a result depends on the scene, camera or device, name the one you measured.

In code, explain a reason the next maintainer needs, such as which frame owns a GPU buffer or why a pass must run before transparency. Judge a change against Solarik’s documented behaviour, physical controls and repeatable scene measurements.

## Credit contributors and assets

If you change a pictured object, start with the source that placed it in the scene.

| Object you see | Where to edit it |
| --- | --- |
| Green lamp, ruled paper or notebooks | The [drafting desk](tools/reference-capture/src/scene.rs) builds the lamp and tags the sheet so the game can change its colour. |
| Bulbs and bottles in the dressing mirror | The [dressing stations](tools/reference-capture/src/scene/vanity.rs) place two facing counters. The burgundy bottle sits on the rear counter. Look for it in the mirror. |
| Striped window, leaf or box lantern | The [guide scenes](tools/reference-capture/examples/guide_frames/studio.rs) set the geometry and light for those pictures. |
| The knight in the README | The [chess example](tools/reference-capture/examples/guide_frames/chess.rs) places the pieces and builds the studio. The [capture instructions](docs/readme-captures.md#get-the-chess-set) identify the original artists, download and license. |

For a new model, give its dimensions in metres, name the material slots a game can edit, and record the triangle count and texture memory of the version it loads. Include a wide view for placement and a close view of the part a reader will inspect. Keep contributor and license notices with the work, including the source of any model or image you adapt.
