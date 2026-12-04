# Stream architectural geometry

A camera entering the stone arcade can see through several rows of fluted columns, both directly and in a wall mirror. A nearby column can disappear from the camera frustum and stay visible in the mirror during a turn. Give each column a reusable coarse surface that preserves those openings and a detailed surface that can arrive later. [Arcade geometry and camera path](../tools/reference-capture/src/scene/arcade.rs).

![The offscreen game frame during a fast turn, with fluted columns in front of the wall mirror](images/guides/paged-arcade.png)

## Author a region

Prepare both meshes from CPU data. Clone a `GeometryPage` when several entities share the same geometry. Supply the maximum difference between parent and detail surfaces in local metres. The material, visibility and transform stay on the game entity. Solarik selects the drawable for ordinary raster or meshlet raster and ray queries together. [Page API](../src/scene/paging.rs).

```rust
use bevy::prelude::*;
use bevy_solarik::scene::paging::{GeometryPage, PagedMesh3d};

fn spawn_column(
    commands: &mut Commands,
    parent: &GeometryPage,
    carving: Mesh,
    stone: Handle<StandardMaterial>,
    pose: Transform,
) -> Result<(), Box<dyn std::error::Error>> {
    let detail = GeometryPage::new(carving)?;
    commands.spawn((
        PagedMesh3d::new(parent.clone(), detail, 0.021)?,
        MeshMaterial3d(stone),
        pose,
    ));
    Ok(())
}
```

The example uses a 21 mm displacement bound, twelve shared fluted parents and 72 detailed carvings. Author a bound for your own surfaces. For native meshlets, enable the `meshlet` feature, install Bevy’s `MeshletPlugin` on a supported device and attach the packed mesh compiled from each surface with `GeometryPage::with_meshlets`. Bevy’s meshlet renderer still selects its internal LOD and performs occlusion culling.

`GeometryPageBudget` defaults to 8 MiB of live page payload, 512 KiB of new payload per update and one physical pixel of projected error. One pool serves all active cameras. Roots stay resident, and an outgoing page still consumes its bytes until the render queue signals completion. Size each page to fit one upload and leave room for the roots plus at least one replacement. Preload roots during scene loading when the first visible frame needs complete coverage. The immutable CPU meshes remain available to restage an evicted page. Inspect `GeometryPageUsage` for admitted bytes, retiring bytes and instances waiting for their first drawable.

## Measured frame cost

Six 120-frame runs on an Apple M5 Max with native Metal approached the arcade, passed a moving shutter and turned inside the hall. The timer includes the game update, geometry publication, lighting and completion of the offscreen GPU submission. All four paths began with the same resident parents and 28 warmup frames. Offline mesh compilation, device allocation queries and image readback fell outside the timer. The 1080p budget was 16.67 ms.

| 1080p path | First frame requesting detail | Median | p95 | p99 | Peak Metal allocation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary, all at once | 19.47–20.34 ms | 11.26–11.60 ms | 14.07–14.66 ms | 14.48–15.23 ms | 713 MiB |
| Ordinary, streamed | 9.31–10.36 ms | 11.38–12.14 ms | 14.04–14.62 ms | 14.22–14.96 ms | 682 MiB |
| Meshlets, all at once | 24.55–26.22 ms | 12.74–13.21 ms | 15.54–16.07 ms | 15.91–16.62 ms | 760 MiB |
| Meshlets, streamed | 10.99–11.28 ms | 12.86–13.09 ms | 15.64–16.16 ms | 15.82–16.84 ms | 712 MiB |

All 720 streamed ordinary frames met the budget. Four streamed meshlet frames exceeded it in one run, peaking at 16.92 ms. At 720p, streamed p99 was 13.74–14.29 ms for ordinary meshes and 15.16–15.51 ms for meshlets against 33.33 ms. The timed launches had individual 1080p warmup frames as long as 280 ms. A separate first launch of the 640 × 360 capture spent up to 3.0 s in one startup frame. The table measures picking up detail after the renderer is ready.

The full source payload was 12.27 MiB for ordinary geometry and 23.75 MiB with packed meshlets and ray geometry. Streaming peaked at 7.97 and 7.82 MiB. The largest admitted batches were 349 and 339 KiB respectively. The Metal allocation includes the offscreen images, ray structures and persistent renderer buffers.

## Check the picture and the work

All 137 ray instances remained present through the walkthrough. At six full-resolution poses, the direct column silhouettes, the reflected silhouettes and the rasterized foreground boundary stayed within one pixel of the exact triangles. Ordinary raster lost zero foreground pixels to clear. At the shutter pose, 14 meshlet pixels became clear and five became covered along existing edges. Every changed coverage pixel was adjacent to the original boundary.

At entry, pixel rays directly hit 25,490 distinct column triangles with streaming and 33,265 with exact geometry. Native meshlet LOD presented 793 candidate clusters with streaming, 903 with all detail resident and 2,808 with the finest LOD forced. At the shutter pose, 870 of the streamed path’s 915 candidates reached rasterization. Geometric depth complexity across the six poses ranged from 2.06 to 3.87 intersections per pixel, capped at 16. Actual fragment invocations depend on the GPU.

Blender Cycles 5.3.0 Beta rendered the same triangles, transforms, shutter and camera motion on the same Metal device. With persistent render data and one sample per moving frame, 1080p p95 was 73.27 ms and p99 was 74.89 ms, with 5,606 MiB of peak device allocation. At 720p p99 was 63.55 ms. A separate 64-sample Cycles still at 640 × 360 gave mean linear luminance of 0.729 at entry. Two one-frame realtime seeds gave 0.731 and 0.730. Their per-pixel RMS difference was 0.168 in scene-linear luminance. The grain is visible on the stone and in the mirror. Equal-quality frame cost remains open.

```sh
python3 tools/reference-capture/validation/arcade_benchmark.py --out target/arcade-timing
python3 tools/reference-capture/validation/arcade_benchmark.py --probes --out target/arcade-images
uv run --with numpy --with scipy --with pillow python tools/reference-capture/validation/compare_arcade.py \
  target/arcade-images/exact target/arcade-images/paged-meshlet \
  --require-one-pixel --output target/arcade-images/paged-meshlet/differences.json
cargo run --release --locked -p solarik-reference -- --scene arcade --mode geometry \
  --size 1920x1080 --out target/arcade-source
blender --background --python-exit-code 1 --python tools/reference-capture/validation/kitchen_cycles.py -- \
  target/arcade-source/scene-exact.json target/arcade-cycles \
  --trajectory target/arcade-source/trajectory.json --samples 1 --seed 17 --device METAL
```
