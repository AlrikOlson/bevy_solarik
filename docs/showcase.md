# Showcase videos

Each of these twelve videos is a recording of Solarik's realtime renderer. Every frame is one realtime frame at 1920 × 1080, rendered offscreen on an Apple M5 Max through Metal. The scene advances 1/60 s per frame, so each video plays at 60 frames per second. The frame time of a frame covers the pose update, the Bevy app update and the wait for the GPU to finish. Reading the frame back and encoding the video are not included. A video whose median frame time is above 16.7 ms plays faster than the renderer produced it.

The linked files are 1280 × 720 MP4 (H.264) copies of at most 4 MB each. Their compression removes part of the grain that the defect lists below describe; the lists describe the 1920 × 1080 recordings. Record a video again to get the 1920 × 1080 MP4 file. The bathroom, bedroom, house and lamp videos were recorded on 2026-12-06 with the present renderer, in which each [world cache](world-cache-audit.md) cell moves its stored point before each update. The house video was recorded after the realtime renderer began to sample the scene's sky image, which contains the sun, as a light ([A sky with concentrated light is a light](sky-sampling.md#a-sky-with-concentrated-light-is-a-light)). The other eight were recorded with an earlier build, the old vintage car on 2026-12-05 and seven on 2026-12-06. Recorded again with the present renderer, the still image of each of those eight differs from that of the build before the change by a mean absolute difference of 0.08 to 0.63 of 255 levels per colour channel, so their copies were kept. Since then a world cache update also follows the specular lobe of the surface that its ray hits ([world cache audit](world-cache-audit.md#3-an-update-left-out-specular-reflection-changed)). Recorded again with that renderer, frames 60, 300 and 540 of the bathroom and bedroom videos differ from the published recordings by a mean absolute difference of 1.7 to 2.5 of 255 levels, and their mean levels differ by 0.2 to 1.1 of 255, so these copies were kept too.

## Benchmark scenes

These eight videos use scenes from [Benedikt Bitterli's Rendering Resources](https://benedikt-bitterli.me/resources/). Papers on rendering use these scenes to compare renderers. Every scene is CC0. The recorder imports each scene's Mitsuba file as [Compare Solarik with Tungsten on CC0 benchmark scenes](benchmark-scenes.md) describes.

Each scene is published with an image from Tungsten, an offline path tracer. Each section below shows Tungsten's image on the left and the first frame of the video on the right. In the first frame only the scene's own lights are on. The lights that a video adds start at 0 and rise during the video. Six videos start at the scene's own camera. The bathroom video starts at the position and direction of the scene's own camera with a wider frame, and the lamp video starts at another position. Their sections state why.

The Tungsten scene file of each scene names the tone map of its published image. Seven scenes name `filmic`, the curve of Hejl and Burgess-Dawson. The house names `gamma`: the value, limited to the range 0 to 1, to the power 1/2.2. Applied to a scene's EXR image, the named tone map reproduces the scene's published PNG image with a largest error of 0.0039 of the display range, which is the rounding to 8 bits. Each video uses the tone map of its scene. Seven videos use an exposure of 1, as Tungsten's images do, so a first frame has the brightness and contrast of Tungsten's image wherever the two renderers and the two scene files agree. The Pontiac video has an exposure of 1.5, and its section states why. Each section states the mean luma of the first frame as a share of the mean luma of Tungsten's image, and how many of the 64 tiles of an 8 × 8 grid have a mean luma within 10% of Tungsten's.

The scenes' radiance values have no stated unit. The lux and lumen values of the added lights are in the scale of those values.

In all eight videos every pixel traces its own lighting rays. See [Lighting rays per pixel](#lighting-rays-per-pixel).

| Video | Length | Median frame time | 99th percentile |
| --- | --- | --- | --- |
| [Pontiac GTO 67](#pontiac-gto-67) | 10 s | 48.50 ms | 52.36 ms |
| [4060.b Spaceship](#4060b-spaceship) | 10 s | 29.40 ms | 30.88 ms |
| [Old vintage car](#old-vintage-car) | 10 s | 49.78 ms | 55.10 ms |
| [Victorian Style House](#victorian-style-house) | 10 s | 47.73 ms | 58.01 ms |
| [Bedroom](#bedroom) | 10 s | 152.75 ms | 167.75 ms |
| [Contemporary Bathroom](#contemporary-bathroom) | 10 s | 60.39 ms | 69.02 ms |
| [Little Lamp](#little-lamp) | 10 s | 28.55 ms | 30.12 ms |
| [Glass of Water](#glass-of-water) | 10 s | 135.45 ms | 160.34 ms |

None of these eight videos reaches the 16.7 ms that 60 frames per second allows. At the default lighting rate the first 120 frames of the bathroom video take a median of 41.3 ms, the bedroom's 125.6 ms, the old vintage car's 38.4 ms and the house's 34.8 ms ([Denoising of opaque surfaces](denoising.md#cost) states 32.0 ms for the house, measured before its sky image became a light). In the house recording 49 of the 600 frames took about 9.5 ms longer than the median, 37 of them 6 frames after the one before; the other 551 frames have a 99th percentile of 49.57 ms. The recorder compresses each frame to PNG on 6 threads while the next frame renders, and such frames appear when other applications use the processor at the same time.

Each section lists the defects that are visible in its video. [Causes of the differences](benchmark-scenes.md#causes-of-the-differences) states the causes that are measured. Where a section states the change of luma between consecutive frames, the value is the mean absolute difference of 8-bit luma between frames 120 and 121, 300 and 301, and 540 and 541 of the 1920 × 1080 recording, given as the range of the three values. Camera motion and grain both add to it.

All twelve videos use Bevy's temporal antialiasing. Measured on the bathroom scene with a still camera at 512 × 512, that antialiasing pass removes light from surfaces that hold detail narrower than a pixel: the tiled floor has 51%, the mirror 45% and the window with blinds 43% of the reference path tracer's brightness. With sample positions that move inside each pixel in the same way and no antialiasing pass, the three have 93% to 99% ([measurement](denoising.md#recorded-video)).

### Pontiac GTO 67

The video starts at the scene's own camera, 17.1 scene units from the car measured along the ground. The camera moves 94° around the front of the car and ends 15 units from it. The scene's environment map lights the paint, the chrome and the ground. A sun is added. Its illuminance rises from 0 to 5 lux in the first 1.5 s, its azimuth turns 85° in 10 s and its elevation falls from 36° to 32°. The scene has no emitting meshes, so every pixel traces one shadow ray to the sun and the [shadow edges](shadow-edges.md) keep the width that the sun's disk gives them.

![Left: Tungsten's image of a green 1967 coupe on a grey ground. Right: the first frame of the video from the same camera](images/showcase/benchmark-car2.jpg)

[Watch the video (MP4, 1.7 MB)](videos/benchmark-car2-720p.mp4)

The mean luma of the first frame is 98% of the mean luma of Tungsten's image, and 55 of 64 tiles are within 10%. Tungsten's scene multiplies the environment map by 1.5. The Mitsuba file omits that factor, so the video's exposure is 1.5.

Visible defects:

- The paint shows grain 1 to 2 pixels wide that changes between frames.
- The interior seen through the side windows shows grain, and the grille holds isolated bright pixels.
- Tungsten's scene has a clear coat over the paint. The Mitsuba file replaces it by rough metal, and Solarik's ray-traced material has no coat layer, so the paint lacks the coat's sharp reflection.

Scene: [Pontiac GTO 67](https://benedikt-bitterli.me/resources/) by thecali, CC0.

### 4060.b Spaceship

The video starts at the scene's own camera, 3.9 scene units from the ship measured along the floor. The camera turns 83° toward the engines and rises 1.7 units. The scene's own lights are two emitting ceiling panels, an emitting lamp under the nose, a red emitting panel in the cockpit and a constant environment of radiance 0.3. A sphere light with a radius of 0.08 units is added behind the ship. It rises from 0 to 400 lumens in the first 1.5 s and moves 6 units in 10 s, and the shadow of the ship on the floor moves with it.

![Left: Tungsten's image of a chrome spaceship with a glass canopy on a dark floor. Right: the first frame of the video from the same camera](images/showcase/benchmark-spaceship.jpg)

[Watch the video (MP4, 2.1 MB)](videos/benchmark-spaceship-720p.mp4)

The mean luma of the first frame is 97% of the mean luma of Tungsten's image, and 57 of 64 tiles are within 10%.

Visible defects:

- The cockpit seen through the glass canopy shows grain.
- The dark engine nozzles hold isolated bright pixels.
- A camera ray does not draw a sphere light, although a mirror ray or a ray through glass does. The added light therefore shows only as reflections on the hull and as light on the floor.

Scene: [4060.b Spaceship](https://benedikt-bitterli.me/resources/) by thecali, CC0.

### Old vintage car

The video starts at the scene's own camera, 10.5 scene units from the car measured along the ground. The camera turns 86° around the front of the car, rises 2.2 units and ends 12 units from the car. The scene's environment map lights the car and the ground. A sun is added. Its illuminance rises from 0 to 5 lux in the first 1.5 s, its azimuth turns 70° in 10 s and its elevation falls from 38° to 32°. Every pixel traces one shadow ray to the sun.

![Left: Tungsten's image of a violet 1930s saloon car with whitewall tyres. Right: the first frame of the video from the same camera](images/showcase/benchmark-car.jpg)

[Watch the video (MP4, 2.1 MB)](videos/benchmark-car-720p.mp4)

The mean luma of the first frame is 96% of the mean luma of Tungsten's image, and 55 of 64 tiles are within 10%.

Visible defects:

- The paint shows grain 1 to 2 pixels wide that changes between frames. The change of luma between consecutive frames is 2.2 to 3.5 of 255 levels in this video and 1.5 to 2.2 in the Pontiac video.
- The chrome grille and the bumper hold isolated bright pixels.
- The paint has no clear coat, for the same reason as the Pontiac's.

Scene: [Old vintage car](https://benedikt-bitterli.me/resources/) by piopis, CC0.

### Victorian Style House

The video starts at the scene's own camera, 49.6 scene units from the house measured along the ground. The camera turns 32° toward the front of the house and ends 44 units from it. The scene's environment map, a photograph of a sky, lights the 272 shapes of the house. The photograph contains the sun, 12.9° above the horizon, and the renderer samples the photograph as a light: every pixel traces two shadow rays towards directions drawn by its brightness. A second sun is added. Its illuminance rises from 0 to 1.5 lux in the first 1.5 s, its azimuth turns 70° in 10 s and its elevation rises from 30° to 42°. The shadows of the railings, eaves and window frames move with it.

![Left: Tungsten's image of a white two-storey wooden house with a porch. Right: the first frame of the video from the same camera](images/showcase/benchmark-house.jpg)

[Watch the video (MP4, 2.3 MB)](videos/benchmark-house-720p.mp4)

The mean luma of the first frame is 96.7% of the mean luma of Tungsten's image, and 16 of 64 tiles are within 10%. Tungsten rendered its image with an analytic sky and sun. The Mitsuba file has a photographed sky instead, so the two images differ in the sky, in the direction of the light on the house and in the shadows.

Visible defects:

- The light of the sky photograph passes through the opaque denoiser, which widens its shadow edges. The edge of the photographed sun's shadow on the gable is 14 to 22 pixels wide at 9 s. For a sun of this size the test of the [shadow edges](shadow-edges.md#limits) page measures an edge 2.9 times as wide as the reference's. The light of the added sun has its own shadow filter and does not pass through that denoiser.
- Window frames, railings, the columns of the porch and the shaded porch show grain 1 to 2 pixels wide in every frame.
- Before the sky image became a light, groups of separate bright pixels appeared on the gable and on the back wall of the balcony between 7.0 s and 8.7 s. This recording shows none. The window panes stay dark, as in the recording before it.
- The `gamma` tone map turns every value above 1 into white. At 9 s, 7.9% of the pixels have all three channels at 250 or above: the clouds and parts of the walls that face the photographed sun.

Scene: [Victorian Style House](https://benedikt-bitterli.me/resources/) by MrChimp2313, CC0.

### Bedroom

The video starts at the scene's own camera, and the camera moves 1.4 scene units into the room. Two emitting window panes light the room, and the walls, the floor and the furniture reflect that light onto each other. A sphere light with a radius of 0.06 units is added under the ceiling lamp. It rises from 0 to 40 lumens between second 4 and second 6. The room has a mirror, four lamp shades of rough glass and curtains that pass 46.9% of the light straight through.

![Left: Tungsten's image of a bedroom with a wooden bed, a wardrobe and two tall windows. Right: the first frame of the video from the same camera](images/showcase/benchmark-bedroom.jpg)

[Watch the video (MP4, 2.4 MB)](videos/benchmark-bedroom-720p.mp4)

The mean luma of the first frame is 100% of the mean luma of Tungsten's image, and 49 of 64 tiles are within 10%. 11 of the 16 tiles of the two bottom rows, which show the wooden floor, the carpet and the bed, have 1.11 to 1.38 times the luma of Tungsten's image. The wooden floor and the wooden furniture are `roughplastic` materials, which the importer converts with a brighter diffuse base than Tungsten's ([Diffuse base of a plastic](benchmark-scenes.md#diffuse-base-of-a-plastic)).

Visible defects:

- The median frame time is 9.2 times the 16.7 ms that 60 frames per second allows.
- The curtains show as a pattern of light and dark pixels. Tungsten's image shows an even mix of curtain and wall.
- The four lamp shades show as clear glass with bright pixels. Tungsten's image shows an even blur.
- The mirror above the chest of drawers holds isolated bright pixels.

Scene: [Bedroom](https://benedikt-bitterli.me/resources/) by SlykDrako, CC0.

### Contemporary Bathroom

The video starts at the position and direction of the scene's own camera. Tungsten's image is square with a 55° field of view. The video frame has the same vertical field of view and is 16:9, so it shows more of the room on both sides. The camera moves 0.66 scene units toward the wash basins and turns 32° toward the mirror. One emitting window lights the room through the slats of a blind. Four sphere lights with a radius of 0.02 units are added inside four glass pendant bulbs. Each rises from 0 to 3 lumens between second 2 and second 4.

![Left: Tungsten's image of a bathroom with a window blind, a wall mirror, a wooden cabinet and a bathtub. Right: the first frame of the video from the same camera position, with a wider frame](images/showcase/benchmark-bathroom.jpg)

[Watch the video (MP4, 3.7 MB)](videos/benchmark-bathroom-720p.mp4)

In the part of the frame that Tungsten's image covers, the mean luma of the first frame is 103% of the mean luma of Tungsten's image, and 49 of 64 tiles are within 10%. The 9 tiles that show the wood cabinet have 1.21 to 1.52 times the luma of Tungsten's image. The wood is a `roughplastic` material, which the importer converts with a brighter diffuse base than Tungsten's ([Diffuse base of a plastic](benchmark-scenes.md#diffuse-base-of-a-plastic)).

Visible defects:

- The wall, the shelf and the wallpaper seen in the mirror carry grain 1 to 2 pixels wide that changes every frame. The same wall seen directly is smooth. The change of luma between consecutive frames is 2.6 to 5.1 of 255 levels. It was 4.0 to 6.8 before the denoiser averaged the wood and the floor tiles over nearby pixels.
- Tungsten's image shows the reflection of the window as a bright arc on each glass bulb. The bulbs in the video lack it.
- A glass bulb seen in the mirror is a grey disc with grain. Tungsten's image shows refracting glass.
- In the far part of the floor, next to the bathtub, the white joints between the tiles show as rows of separate dots. The joints are narrower than a pixel there, and the floor texture has one mip level.
- The median frame time is 3.6 times the 16.7 ms that 60 frames per second allows.

Scene: [Contemporary Bathroom](https://benedikt-bitterli.me/resources/) by Mareck, CC0.

### Little Lamp

The video starts with a view direction 12° to the side of the scene's own camera's and 4.7 scene units farther from the lamp, with a vertical field of view of 25° in place of 35°. From the scene's own camera the backdrop does not fill a 16:9 frame. The camera turns 35° around the lamp. The scene's own lights are an emitting ceiling panel, an emitting sphere with a radius of 6 units at a height of 80 units, and the emitting bulb. A sphere light with a radius of 0.15 units is added under the bulb. It rises from 0 to 1,500 lumens between second 3 and second 5 and lights the inside of the shade and the floor under it.

![Left: Tungsten's image of a black desk lamp with a cable on a grey backdrop. Right: the first frame of the video, 12 degrees to the side and farther away](images/showcase/benchmark-lamp.jpg)

[Watch the video (MP4, 1.2 MB)](videos/benchmark-lamp-720p.mp4)

The dark stripes on the floor at the left are the shadows of the lamp arms. Tungsten's image shows the same stripes.

Visible defects:

- The rim of the base, the arm joints and the inside of the shade show grain 1 to 2 pixels wide.
- The bare metal parts of the arms are darker than in Tungsten's image.
- A camera ray does not draw a sphere light, so no bright sphere shows under the bulb.

Scene: [Little Lamp](https://benedikt-bitterli.me/resources/) by UP3D, CC0.

### Glass of Water

The video starts at the scene's own camera, 25.7 scene units from the glass. The camera approaches to 17 units measured along the table, turns 14° and rises 3.7 units. One emitting panel above the camera lights the scene. A sphere light with a radius of 0.6 units is added above and behind the glass. It rises from 0 to 5,000 lumens in the first 1.5 s and moves 16 units in 10 s.

![Left: Tungsten's image of water poured into a glass with ice cubes on a table. Right: the first frame of the video from the same camera](images/showcase/benchmark-glass-of-water.jpg)

[Watch the video (MP4, 3.7 MB)](videos/benchmark-glass-of-water-720p.mp4)

The mean luma of the first frame is 95% of the mean luma of Tungsten's image, and 39 of 64 tiles are within 10%.

This video differs from Tungsten's image more than the other seven. Visible defects:

- The water, the inside of the glass and the bands of air bubbles in the ice are dark grey to black. In Tungsten's image they are bright.
- The puddles and the faces of the ice cubes show squares of constant colour 8 to 12 pixels wide.
- The inside of the glass and the ice show grain that changes every frame. The change of luma between consecutive frames is 3.5 to 4.3 of 255 levels.
- The median frame time is 8.1 times the 16.7 ms that 60 frames per second allows.

Scene: [Glass of Water](https://benedikt-bitterli.me/resources/) by aXel, CC0.

## Lighting rays per pixel

By default a realtime camera with a perspective projection shares lighting rays between pixels. The image is divided into square cells. In each frame one pixel of each cell traces lighting rays, and the other pixels of the cell copy the lighting of the nearest traced pixel. The traced pixel changes from frame to frame. The cell width follows the angle that one pixel covers at the centre of the image:

| Angle of one pixel | Cell | Vertical field of view at 1920 × 1080 |
| --- | --- | --- |
| at most 0.00085 radians | 4 × 4 pixels | up to 49.3° |
| at most 0.001 radians | 3 × 3 pixels | up to 56.7° |
| at most 0.00125 radians | 2 × 2 pixels | up to 68.0° |
| above 0.00125 radians | 1 pixel | above 68.0° |

With 4 × 4 cells, 1 of 16 pixels traces lighting rays in a frame. On chrome and on car paint the cells show as blocks 4 pixels wide.

Add `SolarikLightingRate::EveryPixel` to a realtime camera to trace lighting rays for every pixel:

```rust
use bevy::prelude::*;
use bevy_solarik::prelude::SolarikLightingRate;

fn trace_every_pixel(world: &mut World, camera: Entity) {
    world.entity_mut(camera).insert(SolarikLightingRate::EveryPixel);
}
```

The default is `SolarikLightingRate::Automatic`. In a showcase description, set `"lighting_rate": "every_pixel"` in `camera`.

![Two crops of the spaceship's hull at 1920 × 1080, enlarged 2 times. Left: 4 × 4 cells, with blocks on the chrome and the fittings. Right: every pixel, with smooth chrome](images/showcase/lighting-rate-spaceship.jpg)

The two crops show the same 480 × 270 pixel region of the spaceship scene from the scene's own camera, with 4 × 4 cells on the left and every pixel on the right. The cockpit behind the glass canopy, at the left edge of both crops, shows grain at both settings.

Median frame time of 120 frames at 1920 × 1080 from each scene's own camera, with only the scene's own lights. All five cameras use 4 × 4 cells by default. The row of the house was measured after its sky image became a light; before, it measured 30.74 ms and 35.20 ms:

| Scene | 4 × 4 cells | Every pixel |
| --- | --- | --- |
| 4060.b Spaceship | 12.73 ms | 27.48 ms |
| Pontiac GTO 67 | 33.49 ms | 44.24 ms |
| Victorian Style House | 32.83 ms | 43.21 ms |
| Bedroom | 122.55 ms | 146.76 ms |
| Glass of Water | 71.26 ms | 117.05 ms |

## glTF scenes

These four videos use downloaded glTF models and the default lighting rate.

| Video | Length | Median frame time | 99th percentile |
| --- | --- | --- | --- |
| [Marble bust](#marble-bust-and-candles) | 8 s | 12.80 ms | 21.72 ms |
| [Sunlit glass](#sunlight-through-a-lens-wine-bottles-and-a-glass-ball) | 10 s | 41.82 ms | 46.76 ms |
| [Chess focus pull](#chess-set-with-a-focus-pull) | 10 s | 22.58 ms | 25.29 ms |
| [Smoke](#candles-and-a-moving-spotlight-in-smoke) | 10 s | 13.57 ms | 22.36 ms |

### Marble bust and candles

A spot light moves from the left of the bust to its right and dims from 600 to 220 lumens. Light enters the marble and the candle wax, travels under the surface and leaves at another point (subsurface scattering). The renderer follows each path as a random walk inside the closed mesh. The flames are small emissive ellipsoids that light the bust and the brass.

![A marble bust on a black plinth lit from the side, with a brass candelabra of lit candles beside it](images/showcase/marble-bust.jpg)

[Watch the video (MP4, 1.4 MB)](videos/marble-bust-720p.mp4)

Models: [Marble Bust 01](https://polyhaven.com/a/marble_bust_01) by Rico Cilliers and [Brass Candleholders](https://polyhaven.com/a/brass_candleholders) by Tina, both CC0.

### Sunlight through a lens, wine bottles and a glass ball

The sun is 32° above the horizon, behind the objects, so the shadows fall toward the camera. The distance from a magnifying glass to its light patch, measured along the sunlight, goes from 340 mm to 179 mm and back to 224 mm, and a glass ball moves 0.2 m across the table. Both focus sunlight onto the wood (caustics). The faces of this lens model are half-ellipsoids, not parts of a sphere: the centre of the lens has a focal length of 429 mm and the steeper outer part focuses closer. The patch is therefore smallest at the start, 340 mm from the table. At 0, 2, 4 and 10 s the position and size of the patch match a trace of the two faces. Wine and glass absorb light by colour as it travels through them.

![Four wine bottles, a magnifying glass and a glass ball on a wooden table, with long shadows and patches of focused sunlight](images/showcase/sunlit-glass.jpg)

[Watch the video (MP4, 1.2 MB)](videos/sunlit-glass-720p.mp4)

Visible defects:

- The light that passes through the steep outer part of the lens shows as separate radial streaks in the lens shadow. The trace of the lens faces spreads it evenly.
- The bottle shadows are almost black, although the red and white wine pass part of the light.
- The median frame time is 2.5 times the 16.7 ms that 60 frames per second allows.

Models: [Magnifying Glass 01](https://polyhaven.com/a/magnifying_glass_01) by Nazar Borodavka, [Wine Bottles 01](https://polyhaven.com/a/wine_bottles_01) by Rico Cilliers and Jurita Burger, and [Wooden Table 02](https://polyhaven.com/a/wooden_table_02) by Serhii Khromov, all CC0.

### Chess set with a focus pull

The sun is 20° above the horizon, behind the board. The camera lens has an f/2 aperture. Its focus moves from the white queen in front to the black king at the back, and the pieces outside the focus plane blur by their distance from it (depth of field). The pawn tops are solid glass that refracts the sunlight.

![A low view across a chess board in late sunlight, with the nearest white pieces in focus and the black pieces blurred behind them](images/showcase/chess-focus.jpg)

[Watch the video (MP4, 1.5 MB)](videos/chess-focus-720p.mp4)

Model: *A Beautiful Game* by Moeen and Mujtaba Sayed, © 2020 Academy Software Foundation. Ed Mackey made the glTF conversion. [Model and credits](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/e124e8d8d7330a5372bc2b4d00d39a4a9d7997ea/Models/ABeautifulGame/README.md) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The table is [Wooden Table 02](https://polyhaven.com/a/wooden_table_02) by Serhii Khromov, CC0. The video moves the camera, sets the pawn tops to glass with an index of refraction of 1.5 and adds the table and lighting.

### Candles and a moving spotlight in smoke

A 2,400 lumen spot light shines from behind and above the candles onto the front of the table. Smoke fills a 4 × 2.6 × 2.6 m box and scatters part of the beam toward the camera. The smoke's density texture shifts by 0.012, 0.020 and 0.004 texture widths per second along x, y and z. The light moves 0.8 m to the left during the video, so the shadows of the candleholders move across the table.

![Three brass candleholders with lit candles on a wooden table in a dark room, crossed by a diagonal beam of light through smoke](images/showcase/smoke-lantern.jpg)

[Watch the video (MP4, 2.7 MB)](videos/smoke-lantern-720p.mp4)

In the 1920 × 1080 recording, single faint orange pixels flicker on the dark back wall, which only the candle flames light. Their cause is not yet measured.

Models: [Brass Candleholders](https://polyhaven.com/a/brass_candleholders) by Tina and [Wooden Table 02](https://polyhaven.com/a/wooden_table_02) by Serhii Khromov, both CC0.

## Record a video

Run this from the root of the checkout, with Python 3 and FFmpeg installed:

```sh
python3 tools/reference-capture/showcase/record.py benchmark-car2
```

The script reads `tools/reference-capture/showcase/benchmark-car2.json`. For a benchmark scene it downloads the scene's archive from the address in `tools/reference-capture/benchmark/scenes.json`, checks the archive's SHA-256 and unpacks it into `target/benchmark-scenes`. For a glTF scene it downloads each model file from the address in the description, at a fixed revision, and stops if the file's SHA-256 checksum differs from the recorded value. Files that are already present with the correct checksum are not downloaded again. The script then renders offscreen and opens no window. It writes these files to `target/showcase`:

| File | Content |
| --- | --- |
| `benchmark-car2.mp4` | The video, H.264 at 1920 × 1080 |
| `benchmark-car2.vtt` | A caption that names the features, the scene or models, authors, licences, the lighting rate, the tone curve and the frame times |
| `benchmark-car2.json` | Every frame time, the GPU adapter, the lighting rate, the tone curve and the credits |
| `benchmark-car2-still.png` | One frame at the time the description names |

Options after the name go to the recorder:

| Option | Effect |
| --- | --- |
| `--width 960` | Render at 960 pixels wide, with the height at 9/16 of the width |
| `--frames 120` | Record only the first 120 frames |
| `--at 5.5` | Render one still image at 5.5 s instead of a video |
| `--seed 2` | Use 2 as the seed of the lighting samples. Two stills of one time with different seeds differ only by sampling noise |

The benchmark names are `benchmark-car2`, `benchmark-spaceship`, `benchmark-car`, `benchmark-house`, `benchmark-bedroom`, `benchmark-bathroom`, `benchmark-lamp` and `benchmark-glass-of-water`. The glTF names are `marble-bust`, `sunlit-glass`, `chess-focus` and `smoke-lantern`.

## Write a scene description

A description is a JSON file in `tools/reference-capture/showcase`. Times are in seconds. Distances are in metres in a glTF scene and in the scene's own units in a benchmark scene. A value that changes over time is a list of `{"t": seconds, "v": value}` keys. The value passes through every key on a smooth curve that stays between each pair of neighbouring keys, so a light keyed 0, 0, 100 and 100 lumens never goes below 0 or above 100. The value is at rest at the first key, at the last key and at every key where it turns back.

| Field | Content |
| --- | --- |
| `benchmark` | `{"id": "car2"}` loads a complete scene of the benchmark set by its id in `scenes.json`: its shapes, materials, emitting surfaces and environment map |
| `assets` | Each model's name, author, licence, source page and files, with a URL and SHA-256 for every file |
| `instances` | Where each model stands: position, rotation in degrees (yaw, pitch, roll) and scale |
| `materials` | Changes by glTF material name: `dielectric` (solid glass or liquid with an index of refraction and an absorption colour), `subsurface` (mean free path in millimetres per colour channel), `emissive` or `hidden` |
| `props` | Boxes, spheres and ellipsoids with a material, optionally attached to an instance |
| `lights` | A sun (elevation, azimuth and disk size), point lights or spot lights, in lux for the sun and lumens for the others. A benchmark scene also keeps its own emitting surfaces and environment map |
| `camera` | Eye and target positions, field of view, exposure, an optional lens with an f-number and a focus point, an optional `lighting_rate` of `automatic` (the default) or `every_pixel`, and an optional `tone_curve` of `agx` (the default), `filmic` or `gamma` |
| `sky`, `fog` | Sky colours, and a box of drifting smoke with its density and scattering |

`filmic` and `gamma` are the tone maps that Tungsten names so. With either, the recorder renders scene-linear values to a half-float target without Bevy's tone mapping, and applies the tone map when it writes each frame. `gamma` turns every value above 1 into white. An `exposure_ev100` of −0.263 multiplies scene radiance by 1, and each step of −1 doubles that factor.

The recorder adds `RaytraceDescendants` to each glTF model so that every mesh in the glTF scene is ray traced. See [Ray trace a glTF scene](../README.md#ray-trace-a-gltf-scene).
