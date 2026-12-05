# Showcase videos

Each of these four videos records Solarik's realtime renderer on downloaded glTF models. Every frame is one realtime frame at 1920 × 1080 and 60 frames per second, rendered offscreen on an Apple M5 Max through Metal. The frame time of a frame covers the pose update, the Bevy app update and the wait for the GPU to finish. Reading the frame back and encoding the video are not included.

The linked files are 1280 × 720 WebM copies. Record a video again to get the 1920 × 1080 MP4 (H.264) and WebM (VP9) files.

| Video | Length | Median frame time | 99th percentile |
| --- | --- | --- | --- |
| [Marble bust](#marble-bust-and-candles) | 8 s | 11.36 ms | 19.77 ms |
| [Sunlit glass](#sunlight-through-a-lens-wine-bottles-and-a-glass-ball) | 10 s | 44.81 ms | 52.68 ms |
| [Chess focus pull](#chess-set-with-a-focus-pull) | 10 s | 24.37 ms | 25.97 ms |
| [Smoke](#candles-and-a-moving-spotlight-in-smoke) | 10 s | 13.65 ms | 18.22 ms |

The sunlit glass and the chess videos were recorded again after the [shadow edge](shadow-edges.md) change, which keeps the edges of their sun shadows as wide as the sun's disk makes them. Frame times differ between recording sessions: the chess video's median frame time before that change was 22.21 ms in the first recording session and 23.41 ms in a later one. In that later session it was 23.85 ms after the change.

## Marble bust and candles

A spot light moves from the left of the bust to its right and dims from 600 to 220 lumens. Light enters the marble and the candle wax, travels under the surface and leaves at another point (subsurface scattering). The renderer follows each path as a random walk inside the closed mesh. The flames are small emissive ellipsoids that light the bust and the brass.

![A marble bust on a black plinth lit from the side, with a brass candelabra of lit candles beside it](images/showcase/marble-bust.jpg)

[Watch the video (WebM, 1.0 MB)](videos/marble-bust-720p.webm)

Models: [Marble Bust 01](https://polyhaven.com/a/marble_bust_01) by Rico Cilliers and [Brass Candleholders](https://polyhaven.com/a/brass_candleholders) by Tina, both CC0.

## Sunlight through a lens, wine bottles and a glass ball

The sun is 32° above the horizon, behind the objects, so the shadows fall toward the camera. The distance from a magnifying glass to its light patch, measured along the sunlight, goes from 340 mm to 179 mm and back to 224 mm, and a glass ball moves 0.2 m across the table. Both focus sunlight onto the wood (caustics). The faces of this lens model are half-ellipsoids, not parts of a sphere: the centre of the lens has a focal length of 429 mm and the steeper outer part focuses closer. The patch is therefore smallest at the start, 340 mm from the table. At 0, 2, 4 and 10 s the position and size of the patch match a trace of the two faces. Wine and glass absorb light by colour as it travels through them.

![Four wine bottles, a magnifying glass and a glass ball on a wooden table, with long shadows and patches of focused sunlight](images/showcase/sunlit-glass.jpg)

[Watch the video (WebM, 0.7 MB)](videos/sunlit-glass-720p.webm)

This video also shows faults that are open in the plan. The light that passes through the steep outer part of the lens shows as separate radial streaks in the lens shadow, where the trace of the lens faces spreads it evenly. The bottle shadows are almost black, although the red and white wine pass part of the light. The frame time of 45 ms is 2.7 times the 16.7 ms that 60 frames per second allows.

Models: [Magnifying Glass 01](https://polyhaven.com/a/magnifying_glass_01) by Nazar Borodavka, [Wine Bottles 01](https://polyhaven.com/a/wine_bottles_01) by Rico Cilliers and Jurita Burger, and [Wooden Table 02](https://polyhaven.com/a/wooden_table_02) by Serhii Khromov, all CC0.

## Chess set with a focus pull

The sun is 20° above the horizon, behind the board. The camera lens has an f/2 aperture. Its focus moves from the white queen in front to the black king at the back, and the pieces outside the focus plane blur by their distance from it (depth of field). The pawn tops are solid glass that refracts the sunlight.

![A low view across a chess board in late sunlight, with the nearest white pieces in focus and the black pieces blurred behind them](images/showcase/chess-focus.jpg)

[Watch the video (WebM, 1.1 MB)](videos/chess-focus-720p.webm)

Model: *A Beautiful Game* by Moeen and Mujtaba Sayed, © 2020 Academy Software Foundation. Ed Mackey made the glTF conversion. [Model and credits](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/e124e8d8d7330a5372bc2b4d00d39a4a9d7997ea/Models/ABeautifulGame/README.md) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The table is [Wooden Table 02](https://polyhaven.com/a/wooden_table_02) by Serhii Khromov, CC0. The video moves the camera, sets the pawn tops to glass with an index of refraction of 1.5 and adds the table and lighting.

## Candles and a moving spotlight in smoke

A 2,400 lumen spot light shines from behind and above the candles onto the front of the table. Smoke fills a 4 × 2.6 × 2.6 m box and scatters part of the beam toward the camera. The smoke's density texture shifts by 0.012, 0.020 and 0.004 texture widths per second along x, y and z. The light moves 0.8 m to the left during the video, so the shadows of the candleholders move across the table.

![Three brass candleholders with lit candles on a wooden table in a dark room, crossed by a diagonal beam of light through smoke](images/showcase/smoke-lantern.jpg)

[Watch the video (WebM, 2.0 MB)](videos/smoke-lantern-720p.webm)

In the 1920 × 1080 recording, single faint orange pixels flicker on the dark back wall, which only the candle flames light. Their cause is not yet measured.

Models: [Brass Candleholders](https://polyhaven.com/a/brass_candleholders) by Tina and [Wooden Table 02](https://polyhaven.com/a/wooden_table_02) by Serhii Khromov, both CC0.

## Record a video

Run this from the root of the checkout, with Python 3 and FFmpeg installed:

```sh
python3 tools/reference-capture/showcase/record.py sunlit-glass
```

The script reads `tools/reference-capture/showcase/sunlit-glass.json`. It downloads each model file from the address in that file, at a fixed revision, and stops if the file's SHA-256 checksum differs from the recorded value. Files that are already present with the correct checksum are not downloaded again. The script then renders offscreen and opens no window. It writes these files to `target/showcase`:

| File | Content |
| --- | --- |
| `sunlit-glass.mp4`, `sunlit-glass.webm` | The video, H.264 and VP9 |
| `sunlit-glass.vtt` | A caption that names the features, models, authors, licences and frame times |
| `sunlit-glass.json` | Every frame time, the GPU adapter and the model credits |
| `sunlit-glass-still.png` | One frame at the time the description names |

Options after the name go to the recorder:

| Option | Effect |
| --- | --- |
| `--width 960` | Render at 960 pixels wide, with the height at 9/16 of the width |
| `--frames 120` | Record only the first 120 frames |
| `--at 5.5` | Render one still image at 5.5 s instead of a video |

The other names are `marble-bust`, `chess-focus` and `smoke-lantern`.

## Write a scene description

A description is a JSON file in `tools/reference-capture/showcase`. Times are in seconds and distances in metres. A value that changes over time is a list of `{"t": seconds, "v": value}` keys, and the recorder interpolates linearly between the keys.

| Field | Content |
| --- | --- |
| `assets` | Each model's name, author, licence, source page and files, with a URL and SHA-256 for every file |
| `instances` | Where each model stands: position, rotation in degrees (yaw, pitch, roll) and scale |
| `materials` | Changes by glTF material name: `dielectric` (solid glass or liquid with an index of refraction and an absorption colour), `subsurface` (mean free path in millimetres per colour channel), `emissive` or `hidden` |
| `props` | Boxes, spheres and ellipsoids with a material, optionally attached to an instance |
| `lights` | A sun (elevation, azimuth and disk size), point lights or spot lights, in lux for the sun and lumens for the others |
| `camera` | Eye and target positions, field of view, exposure and an optional lens with an f-number and a focus point |
| `sky`, `fog` | Sky colours, and a box of drifting smoke with its density and scattering |

The recorder adds `RaytraceDescendants` to each model so that every mesh in the glTF scene is ray traced. See [Ray trace a glTF scene](../README.md#ray-trace-a-gltf-scene).
