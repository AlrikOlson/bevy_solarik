# Animate a mesh in shadows and reflections

A facial morph and a bent sleeve can share the same Bevy animation clip. Give each primitive the same mesh handle for drawing and ray tracing. The actor's silhouette, its reflection and its cast shadow will follow the posed triangles.

![Four frames of the fitting-room actor, the independently baked actor and the same pose in Blender Cycles](images/guides/actor-poses.png)

The rows show rest, an extended jaw, a bent sleeve and both motions together after a camera cut. The first two columns are the actual moving game frames. The last column is a 512-sample Cycles render at the game's exposure. Grain remains visible in the mirror.

## Add an animated primitive

Prepare the authored triangle mesh before adding it to `Assets<Mesh>`. Keep its normals, first UV set, morph deltas and joint attributes. Solarik fills in missing tangents and converts indices to 32-bit. The game keeps the source, skeleton, material and `AnimationPlayer` editable.

```rust
use bevy::{mesh::skinning::SkinnedMesh, prelude::*};
use bevy_solarik::scene::{
    MeshPreparationError, RaytracingMesh3d, prepare_raytracing_mesh,
};

fn spawn_sleeve(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    mut mesh: Mesh,
    skin: SkinnedMesh,
    material: Handle<StandardMaterial>,
    transform: Transform,
) -> Result<Entity, MeshPreparationError> {
    prepare_raytracing_mesh(&mut mesh)?;
    let mesh = meshes.add(mesh);
    Ok(commands.spawn((
        Mesh3d(mesh.clone()),
        RaytracingMesh3d(mesh),
        MeshMaterial3d(material),
        skin,
        transform,
    )).id())
}
```

Supply four joint indices and four nonnegative weights per vertex. The weights sum to one. For a morph, put `MeshMorphWeights::Reference(weights_entity)` on the primitive and animate `MorphWeights` on the referenced entity. `MeshMorphWeights::Value` also accepts per-instance weights. A primitive can use both. Morph deltas apply before joint transforms. [Fitting-room meshes, rig and clip](../tools/reference-capture/src/scene/actor.rs).

## What changes during a frame

Each entity owns its current and previous posed vertices. Entities can share the authored mesh and play different poses. The raster draw, ray acceleration structure and velocity prepass read one resident vertex range per entity. The camera still owns its view and projection history.

A shape change updates the vertices and acceleration structure. All native Metal pose updates for a frame share one queue submission. A frame with no new static geometry skips the static build. A repeated pose clears the old vertex motion with one upload. A missing joint or a replacement that is still loading keeps the last drawable pose. A newly resident mesh starts with zero local deformation velocity. Automatic culling bounds follow the pose. Games using `NoAutoAabb` own their bounds.

On native Metal, a fixed triangle topology can reuse its acceleration structure through a refit. A changed allocation or opacity requirement starts a new full build. Other backends rebuild the existing structure for a changed shape. On the Apple M5 Max, the first measured face and sleeve runs took 0.62 and 0.61 ms per refit at the median, compared with 1.06 and 0.99 ms per full build. Tracing 57,600 closest-hit rays took 0.26–0.28 ms for either policy. Software Vulkan showed no consistent refit advantage across two runs.

## Fitting-room measurements

On Apple M5 Max Metal, the game replayed the same 121-frame clip with the animated actor and with an independently baked mesh for each pose. Two runs reversed both the seeds and the order of the animated and baked controls. The timer includes the game update and GPU completion. Blender Cycles 5.3.0 Beta used the same triangles and camera, persistent scene data and one path per pixel for timing. Its 512-path frames supply the image reference. Both renderers ran offscreen.

| Output | Animated game p95 / p99 | Baked game p95 / p99 | Cycles p95 / p99 | Peak allocation, animated game / Cycles |
| --- | ---: | ---: | ---: | ---: |
| 1280 × 720 | 6.39 / 6.49 ms | 6.49 / 6.86 ms | 64.03 / 67.86 ms | 386 MiB / 5.41 GiB |
| 1920 × 1080 | 7.68 / 8.01 ms | 7.76 / 8.09 ms | 71.98 / 72.38 ms | 662 MiB / 5.43 GiB |

The table gives the worst percentile across four game replays and two Cycles replays at each size. All 484 animated frames in the matched 1080p runs finished within 8.31 ms against a 16.67 ms budget. Across seeds and run orders, animated p99 ranged from 7.53 to 8.01 ms and baked p99 from 7.50 to 8.09 ms. Game warm-up at this size took 0.57–0.58 seconds on a populated driver cache. Preloading all rigid poses used another 66 MiB. Each animated replay grouped 218 refits into 119 GPU submissions. The held pose cleared velocity without an acceleration build.

The same animated build missed budget in other runs on the shared workstation. One 1080p replay reached 37.18 ms p99 and missed 55 of 121 frames. At 720p another reached 56.47 ms p99 against 33.33 ms. In one slow 1080p frame the lighting pass alone took 29.1 ms while the animation held its pose. The matched runs establish the cost of animation in this shot. Frame pacing under competing load remains a release concern.

At 320 × 180, direct and mirror silhouettes and every visible cast-shadow pixel matched the resident CPU-baked control at all four poses. The GPU triangles used the same indices and their current and previous positions agreed within 0.00000015 m. The largest motion-vector error was 0.31 pixels, including 0.19 at the cut and under 0.003 on 31 newly exposed samples. Across both seeds the actual game frames differed from Cycles by 2.13–2.37% mean absolute error on the 8-bit display scale. [Capture and compare the actor](reference-capture.md#animated-fitting-room).
