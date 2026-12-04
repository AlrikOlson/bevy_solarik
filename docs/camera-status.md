# Find out what your game camera rendered

The desk can stay visible while its lighting shader is broken. The raster pass can still draw the paper, pencil and lamp. To find out where a frame got to, read `SolarikCameraStatus` on the camera that produced it.

## Read a report during play

Add this system to your game with `app.add_systems(Update, inspect_camera)`. Press F3 to print one snapshot per Solarik camera. A newly spawned camera gets its first report after Bevy submits its render graph.

```rust
use bevy::prelude::*;
use bevy_solarik::SolarikCameraStatus;

fn inspect_camera(
    keys: Res<ButtonInput<KeyCode>>,
    cameras: Query<&SolarikCameraStatus>,
) {
    if keys.just_pressed(KeyCode::F3) {
        for camera in &cameras {
            if let Some(frame) = camera.latest() {
                info!(
                    "Camera {:?}, frame {}, output {}, realtime {}, progressive {}",
                    frame.camera, frame.frame, frame.output, frame.realtime, frame.reference
                );
            }
        }
    }
}
```

Look at `output` first. It tells you whether the target can receive a frame. The lighting fields tell you whether their passes actually submitted GPU work. A submitted pass can still be running on the GPU.

## Follow a shader edit

**1. Find the source of the error.** In this desk scene we switched the camera to progressive rendering and edited its shader. The desk was still visible. The camera reported `PipelineFailed` with the name `pathtracer_pipeline` and a compiler message pointing at the unfinished expression in `pathtracer.wesl`.

![The game still shows a raster-lit desk with a turquoise sheet while the progressive shader has a syntax error](images/guides/camera-shader-error.png)

**2. Restore the expression.** After the fix the same camera reported `Dispatched`. In the first samples you can see grain around the lamp and the shadow across the sheet.

![The progressive pass resumes with visible grain and shadow underneath the desk lamp](images/guides/camera-shader-repaired.png)

When a shader asset or one of its imports is still loading, the camera reports `WaitingForPipeline`. Give the asset time to load. A `PipelineFailed` report includes the compiler’s reason so you can fix the source.

## Follow a window through a hide and restore

**1. Show the window.** On an Apple M5 Max, this Bevy window reported `Ready` with a realtime dispatch. The sheet beneath the pencil was cream.

![The visible game window shows a cream sheet underneath the pencil](images/guides/camera-window-before.png)

**2. Hide the window and make an edit.** Metal temporarily stopped supplying a drawable, the texture the window can present. The report returned `WindowWithoutDrawable` with the window entity. The shared scene stayed ready. While the window was hidden, the game painted the sheet turquoise.

**3. Show the window again.** The same camera and window resumed rendering. The first settled capture shows the paint edit.

![The restored game window shows the turquoise sheet under the same pencil](images/guides/camera-window-restored.png)

If a visible camera reports `WaitingForScene`, check that its subject has a prepared mesh and material. `DeviceUnavailable` gives you the missing feature, limit or texture support on the opened device. [Mesh setup](../README.md#give-the-light-something-to-hit) · [Device settings](renderer-fork.md#check-what-the-games-gpu-device-can-run).
