# Light a Bevy scene

Start with one light and one object. Move the light to see what casts a shadow. Add the sky once you can tell direct light from the light coming back off nearby surfaces. [Complete Bevy game](../README.md#light-a-scene-in-your-game).

## Hang a lamp

A Bevy `PointLight` is enough to light other objects. `intensity` is luminous flux in lumens. Give the emitter a radius so polished surfaces can reflect its shape.

```rust
use bevy::prelude::*;

fn hang_lamp(mut commands: Commands) {
    commands.spawn((
        PointLight {
            intensity: 800.0,
            radius: 0.04,
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(0.0, 2.0, 0.0),
    ));
}
```

On a grey floor, the patch directly below the lamp should be brighter than a patch farther away. If the camera needs to see the bulb itself, give it emissive geometry. The analytic light supplies the illumination. [Lantern measurements](aperture-lights.md) · [Specular reflections of finite lights](glass.md#analytic-light-reflections).

**1. Place the point light on the left.** Here the game uses Bevy’s raster lighting. `shadow_maps_enabled` gives the block a cast shadow. The room has a single lamp and its `GlobalAmbientLight` is set to `NONE`.

![A block lit from the left casts a rightward shadow](images/guides/lamp-raster-left.png)

**2. Move the same light to the right.** The shadow crosses the block’s base. Press Space in the README example to make this change during play.

![The block now casts a shadow in the other direction](images/guides/lamp-raster-right.png)

With Solarik lighting active, rays test which points on the floor can see the lamp. The same two positions give the shadow its familiar shape. [Play the game and see its realtime frames](../README.md#move-the-lamp-during-play).

## Let the sky light the scene

Give Solarik an HDR cubemap in the same linear radiance units as the other lights. A ray that leaves the scene can then bring skylight back to a leaf, a mirror or a patch of floor.

```rust
use bevy::prelude::*;
use bevy_solarik::prelude::SolarikSkyLight;

fn set_sky(commands: &mut Commands, cubemap: Handle<Image>) {
    commands.insert_resource(SolarikSkyLight { image: Some(cubemap), intensity: 1.0 });
}
```

Edits to the cubemap reach each realtime camera on its next render. The cameras share the sky’s sampling table and keep their own lighting histories. [Two-camera sky edit](sky-sampling.md#edit-the-light-while-two-cameras-are-running).

A cubemap of 16-bit floats holds radiance up to 65,504. The sun in a photographed sky can be brighter: the brightest pixel of the `house` benchmark map has 174,123. Divide such an image by its largest value / 65,504 and set `intensity` to the same factor. The sky lookup multiplies the image by `intensity`, so the renderers read the original radiance. The benchmark importer does this. [Radiance above 65,504](sky-sampling.md#sample-the-sky-in-the-reference-path-tracer).

A sky image may contain the sun or another small bright region. Solarik measures the variance of the image's luminance over all directions. Where it is above 100, which is the case for a sky whose light comes evenly from less than 1/101 of the sphere, it samples the image as a light: every realtime camera pixel and every world cache update traces shadow rays towards directions that are drawn by the image's brightness, so the sun of the image casts shadows and lights the surfaces that face it. On the `house` benchmark, 63 of 64 image tiles are then within 10% of the reference path tracer, where 37 were before. The shadows of such a sun are softer than the reference's: the edge of a shadow is 2.9 times as wide in the test with a sun-sized disc. The shadow edge of a `DirectionalLight` with the sun's disk is 1.4% and 2.2% wider than the exact width in the two cases of the [shadow edges](shadow-edges.md) page. [A sky with concentrated light is a light](sky-sampling.md#a-sky-with-concentrated-light-is-a-light).

For an outdoor scene with a moving sun, the optional atmosphere can generate this cubemap. Its visible sun disk and the direct light are supplied separately. [Atmosphere setup](atmosphere.md#application-setup) · [Sky importance sampling](sky-sampling.md).

## Choose what a ray sees

| Surface | Material choice | What to look for |
| --- | --- | --- |
| Window | `AlphaMode::Blend`, `specular_transmission = 1.0` | A tinted view and a reflection of the room. [Glass](glass.md). |
| Leaf card | `Mask`, double-sided, deferred, positive `diffuse_transmission` | Holes cast no leaf shadow. A backlit leaf picks up light from behind. [Foliage](foliage.md). |
| Partly covered surface | `Blend`, `specular_transmission = 0.0` | Covered parts scatter like the base material. [Diffuse coverage](glass.md#diffuse-alpha-coverage). |
| Polished painted object | Smooth `StandardMaterial` with a diffuse base | Diffuse colour survives alongside the sharp highlight. [Mixed scattering](mixed-scattering.md). |

## What the renderer samples

When a scene has one to three point, spot or directional lights and no emissive meshes, realtime opaque shading samples each light from the receiving surface. A sphere light presents a disk whose size depends on its radius and distance. With the opaque denoiser on, the default, every camera pixel traces one shadow ray per light towards a random point of its disk, and a separate pass filters the shadows only across the width of their penumbra. [Shadow edges](shadow-edges.md). With `SolarikDenoising::Raw`, every pixel chooses one light using the receiver’s material response and traces its shadow; dividing the selected contribution by its probability preserves the expected light from every source. [Visible-disk sampler](../src/realtime/analytic_direct.wesl) · [Open and partially occluded Cycles control](../tools/reference-capture/validation/analytic_light_disk.py).

For larger light sets and emissive meshes, realtime shading reuses light samples across pixels and frames. The proposal table weighs sources by estimated power. Emissive mesh area follows the instance transform. Point and spot lights use Bevy’s intensity conversion, range and cone falloff. [Light sampling measurements](light-sampling.md).

An emissive mesh emits from its front face: the face whose vertices run counter-clockwise, which is the face that back-face culling keeps. A material with `double_sided = true` emits from both faces. The reference path tracer, every realtime pass and the rasterised image apply this rule to light samples, to rays that reach the emitter after a reflection or a refraction, and to the emitter's own pixels. With `cull_mode = None` the camera sees the back face of a single-sided emitter without emission. A transform that mirrors the mesh reverses the order of its vertices, so the other face emits. The power estimate of a double-sided emitter counts both faces. [GPU test with six cases](../tools/reference-capture/src/emitter_sides_tests.rs).

Other renderers, read from their source code on 2026-12-06: pbrt-v4 and Mitsuba 3 emit from the side of the surface normal and have a setting per light that makes both sides emit (`twoSided` in pbrt-v4's [`DiffuseAreaLight`](https://github.com/mmp/pbrt-v4/blob/master/src/pbrt/lights.h), `twosided` in Mitsuba 3's [`area` emitter](https://github.com/mitsuba-renderer/mitsuba3/blob/master/src/emitters/area.cpp), which also doubles the emitter's power). Falcor emits from the front face only, also when the material is double-sided ([`StandardMaterial.slang`](https://github.com/NVIDIAGameWorks/Falcor/blob/master/Source/Falcor/Rendering/Materials/StandardMaterial.slang)). Blender Cycles emits from both faces of every emitting surface ([`emissive.h`](https://github.com/blender/blender/blob/main/intern/cycles/kernel/closure/emissive.h)). Solarik ties the choice to `double_sided` because a rasteriser draws the emission of both faces of a double-sided material and of the front face only under back-face culling, so the light that a surface casts matches the faces that the image shows.

By default a realtime camera with a perspective projection shares lighting rays in square cells 1 to 4 pixels wide: in each frame one pixel of a cell traces lighting rays and the other pixels of the cell copy the lighting of the nearest traced pixel. A cell is 4 pixels wide at 1920 × 1080 with a vertical field of view of up to 49.3°. `SolarikLightingRate::EveryPixel` on the camera traces lighting rays for every pixel. [Cell widths, images and frame times](showcase.md#lighting-rays-per-pixel).

The scene holds one sampling table of the sky image, which both renderers read. Where the sky's light is concentrated, the realtime renderer samples the image as a light: two light samples per camera pixel and the light sample of each world cache update, each with one shadow ray. For every other sky, a camera pixel's first indirect ray draws half of its directions from the table and half from the cosine-weighted hemisphere, and the world cache and specular paths read the sky when a ray leaves the scene. The reference path tracer draws a sky direction by the sky's brightness at every point where a path scatters. [Sky sampling](sky-sampling.md).

The world cache stores the indirect diffuse light of the realtime renderer in cells of 0.15 m and more. Before each update a cell moves its stored point to the surface point of one of the lookups that reached it, so the update samples light on a surface inside the cell. A GPU test compares the stored irradiance of the cells with irradiance that the reference path tracer measures at the same points, in seven benchmark scenes. An update also follows the specular lobe of the surface that its ray hits, so a wall that a metal floor lights by reflection receives that light. On 2026-12-06 the cells of the six interiors hold 0.910 to 0.995 of the path-traced light, where they held 0.756 to 1.023 before both changes, and the test names the causes of the remaining difference. [World cache audit](world-cache-audit.md).

The reference and glossy paths compare surface and emitter probabilities in solid angle. For an emitter at distance `d`, the conversion is `p_solid = p_area × d² / |cos(emitter)|`. In the unit-square test the measured irradiance factor was 0.55412862 against the analytic 0.55412644. [Light sampling derivation](https://www.pbr-book.org/3ed-2018/Light_Transport_I_Surface_Reflection/Sampling_Light_Sources).

## Check the result

Keep the light, pose and exposure fixed. Let the progressive path tracer accumulate, then compare scene-linear pixels. The desk tool saves both renderers’ images and their settings.

```sh
cargo run --locked -p solarik-reference -- --scene desk --mode both --out target/lit-desk
```

To check the solid-angle conversion directly, run the production shader fixture on a supported Vulkan device.

```sh
cargo test --locked --test emitter_mis -- --ignored --test-threads=1
```

[Reading a capture](reference-capture.md#reading-a-capture) · [Checking the reference sample count](pathtracer-convergence.md).

[Derivations and sampling measurements behind the lighting implementation](https://github.com/AlrikOlson/bevy_solarik/blob/1b271e68f5f6f83eec0a3a3cf09c7eb00529c90b/docs/lighting.md).
