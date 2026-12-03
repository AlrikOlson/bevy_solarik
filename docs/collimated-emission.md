# Give an emissive surface a viewing direction

Use a directional emission profile for a display or optical aperture whose brightness changes with viewing angle. Look straight along its axis for peak brightness, then walk sideways to see the edge fade.

## Register the direction

Use the handle of the `StandardMaterial` that rays see. This example points a one-degree aperture along world +Z.

```rust
use bevy::prelude::*;
use bevy_solarik::scene::collimated::{CollimatedEmission, CollimatedMaterials};

fn aim_display(
    profiles: &mut CollimatedMaterials,
    material: &Handle<StandardMaterial>,
) {
    let angle = 1.0_f32.to_radians();
    let profile = CollimatedEmission::new(Vec3::Z, angle).expect("valid axis and angle");
    profiles.0.insert(material.id(), profile);
}
```

The material’s emissive RGB sets peak radiance. Its alpha still controls coverage. Use a finite, nonzero world axis and an angular radius between zero and 0.1 radians, exclusive. Update the axis when the surface rotates and remove the registration when retiring the material.

**1. Aim along the centre line.** In this reference render each point on the flat display has the same emission axis. The round patch in the middle sends light toward this camera.

![A round amber spot in the middle of a dark, framed display](images/guides/display-aimed.png)

**2. Rotate the emission axis.** The camera and frame stay still. The bright patch moves left and the centre goes dark once it falls outside the cone.

![The amber spot shifts to the left side of the same display](images/guides/display-turned.png)

## Match raster and ray shading

The shared shader helper `collimated_weight` leaves the inner 90% of the tangent radius at full brightness and fades to zero at the edge. Triangles emit from their front face. Custom raster materials must apply the same angular weight to their emission.

Use `RaytracingMaterial3d` to give a custom raster surface a standard ray material. Install the mesh first and flush deferred commands before replacing its required raster material.

## Check the light output

A narrow bright aperture can put very little light into the room. For a planar emitter, the flux bound is `luminance × area × π × sin²(radius)`. The ordinary area sampler can miss a narrow footprint at low sample counts.

```sh
cargo test --locked --test collimated --test emitter_mis -- --include-ignored --test-threads=1
```

These controls check direction, integrated output and emitter-selection weights. The profile describes the light leaving the aperture.
