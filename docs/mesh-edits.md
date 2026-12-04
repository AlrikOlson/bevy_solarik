# Replace a mesh while the game is running

Keep the camera on a prop while an artist saves a new version. The game can keep drawing the current mesh until its replacement is ready. This example follows a 5,128-triangle drawing board through three saves.

## 1. Load the first version

Start with an entity that has a `Transform`. Give its first mesh and every later replacement to the same entity. Use a `MaterialRegistration` for the surface you want the prop to draw. The first board here has a plain material and 32-bit indices.

![A plain, cream-coloured drawing board in the game camera](images/guides/board-loaded.png)

Load your model through Bevy’s asset server. For a glTF primitive, wait until the mesh exists in `Assets<Mesh>`. On a later save, take the new mesh from Bevy’s `AssetEvent::Modified`. Prepare a copy so the asset server keeps ownership of the imported mesh.

```rust
use bevy::prelude::*;
use bevy_solarik::{
    material::MaterialRegistration,
    publication::{PreparedProduct, PublicationError, Replacement},
};

fn stage_edit(
    world: &mut World,
    prop: Entity,
    mesh: Mesh,
    material: MaterialRegistration,
) -> Result<Replacement, PublicationError> {
    let next = PreparedProduct::new(mesh, material)?;
    next.stage(world, prop)
}
```

A game that constructs the mesh itself can pass it directly to `stage_edit`.

## 2. Save a painted version

This save adds a linear RGBA vertex colour and uses 16-bit indices. Solarik keeps the paint, converts the indices and generates tangents if the export omitted them. Look for the grain across the face of the board.

![The same board with pale and darker streaks of vertex paint across its face](images/guides/board-painted.png)

Keep the staged `Replacement` between updates. Register the resource below with `app.init_resource::<PendingEdit>()` and add `publish_edit` to `Update`. When staging succeeds, put the returned replacement in `PendingEdit`.

```rust
use bevy::prelude::*;
use bevy_solarik::publication::Replacement;

#[derive(Resource, Default)]
struct PendingEdit(Option<Replacement>);

fn publish_edit(world: &mut World) {
    let Some(mut edit) = world.resource_mut::<PendingEdit>().0.take() else {
        return;
    };
    match edit.try_publish(world) {
        Ok(None) => world.resource_mut::<PendingEdit>().0 = Some(edit),
        Ok(Some(done)) => info!("Published mesh revision {}", done.epoch.value()),
        Err(cause) => warn!("Mesh edit failed: {cause}"),
    }
}
```

The raster camera waits for the mesh buffers, material and compiled pipelines. When the device supports the ray scene, the same edit also waits for the new acceleration structure. The previous prop stays visible during both uploads.

## 3. Fix a rejected export

The third save removed the first UV set. Preparing the mesh returned an error immediately. The game included the filename and entity name in its message.

```text
worktop.glb, Drawing board panel: add the first UV set (TEXCOORD_0) to the mesh export
```

![The previously painted board remains visible after the broken file arrives](images/guides/board-uv-error.png)

Restore the UV set in the source model, export again and stage that save. The rejected frame above matched the previous painted frame at every pixel.

If you edit this kind of prop frequently, export its tangents. On an M5 Max in a development build, two warm saves reached the first raster draw in 92–95 ms when the game generated tangents and 30–31 ms when the GLB supplied them. [Try vertex paint with the bundled charts](readme-captures.md#check-paint-and-cutouts).
