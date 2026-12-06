# Denoising of opaque surfaces

The realtime renderer traces one set of lighting rays per pixel or per cell of pixels in each frame, so the light it estimates for a pixel differs from frame to frame. The opaque denoiser lowers that difference. It averages each pixel's light with the light of nearby pixels of the same surface and with the light of the previous frames.

Before this change the lighting passes stored each pixel's light multiplied by the surface's colour, and the denoiser averaged two pixels only when their base colour and roughness were identical. On a surface with a base colour texture almost no neighbouring pixel passed that test. The wood, the tiles and the fabric of the benchmark interiors were therefore averaged over the previous frames only.

Now the lighting passes store the light without the surface's colour. The denoiser averages it over pixels that lie in the same plane and whose lobes have the same shape; it does not compare base colours. A last pass multiplies each pixel's averaged light by that pixel's own colour. The light on a surface with a texture is averaged over the same pixels as the light on a surface of one colour, and the texture itself is not averaged.

![The frame at 5 s of the bathroom video, wood cabinet and tiled floor: the earlier build on the left, the current build on the right](images/guides/denoising-bathroom.jpg)

On the wood cabinet of the [`bathroom` benchmark scene](benchmark-scenes.md), the standard deviation of a pixel's luminance over 60 frames of a still camera fell from 84.1% of the pixel's mean to 5.5%.

## Where it applies

The method applies to every realtime camera with `SolarikDenoising::Spatiotemporal`, the default.

- **Diffuse light** is averaged on every opaque surface that has a diffuse lobe, at every roughness.
- **Specular light** is averaged where the perceptual roughness is above 0.15. A narrower lobe reflects a different part of the scene at each pixel, so its light is averaged over the previous frames of the same pixel only.
- **Mirrors** (metalness 1 and a perceptual roughness of 0.03 or less) keep their own filter. See [Reflection antialiasing](reflection-antialiasing.md).
- **Light under the surface** of a subsurface material keeps its own filter. See [Subsurface scattering](subsurface.md).
- **Direct light of one to three point, spot or directional lights** in a scene without emissive meshes skips this denoiser. See [Shadow edges](shadow-edges.md).

With `SolarikDenoising::Raw` every pixel shows the light that the lighting passes stored for it in that frame.

## Measurements

Measured on 2026-12-05 and 2026-12-06 on an Apple M5 Max. "Before" is the build before this change.

### Control scene

The test renders a square with a base colour texture next to a square with the mean colour of that texture, both under the same light. The noise of a square is the standard deviation of a pixel's value over 60 consecutive frames divided by its mean, averaged over the pixels of the square. Each cell gives the textured square, then the plain square.

| Case | Image, before | Image, now | Filtered diffuse light, now |
| --- | ---: | ---: | ---: |
| Still camera | 0.0664, 0.0026 | 0.0027, 0.0026 | 0.0027, 0.0026 |
| Temporal antialiasing | 0.0083, 0.0013 | 0.0040, 0.0012 | 0.0027, 0.0025 |
| One traced pixel per 2 × 2 pixel cell | 0.0808, 0.0030 | 0.0031, 0.0030 | 0.0024, 0.0023 |
| Perceptual roughness 0.12 | 0.0927, 0.0902 | 0.0131, 0.0123 | 0.0029, 0.0029 |

- With temporal antialiasing the renderer moves the sample position inside each pixel in each frame, so each pixel samples the texture at a different position in each frame. The image of the textured square therefore changes under constant light. The filtered diffuse light, which excludes the base colour, has the same noise on both squares.
- In the 2 × 2 case the textured square now shares lighting rays inside each cell: the renderer traces 1.0 blocks of pixels per lit tile where it traced 2.0.
- At a perceptual roughness of 0.12 the diffuse light is now averaged over nearby pixels. Before, a surface at a perceptual roughness of 0.15 or less was not averaged over nearby pixels at all. The specular light of a lobe this narrow is still averaged over the previous frames only and causes most of the remaining image noise.

### Benchmark interiors

The [survey](benchmark-scenes.md#survey-of-all-scenes) renders each scene with a still camera and takes each pixel's standard deviation of luminance over 60 frames. The deviation of a tile or a rectangle is the summed standard deviation of its pixels divided by their summed mean luminance. The image is divided into 8 × 8 tiles.

| Scene | Median tile, 30 settle frames | Median tile, 400 settle frames |
| --- | ---: | ---: |
| `bathroom` | 23.4% → 9.9% | 18.1% → 6.9% |
| `bedroom` | 20.6% → 10.7% | 16.4% → 6.7% |
| `house` | 18.4% → 9.5% | 11.5% to 14.6% (three runs) → 5.1% to 9.3% (five runs) |
| `car` | 18.8% → 19.3% | not measured → 18.4% |

The realtime image of an interior gets brighter for about 300 frames after the scene starts ([Limits](#limits)). With 30 settle frames the 60 measured frames lie inside that rise, and a part of their deviation is the rise. A second run after 400 settle frames repeats `bathroom` (6.9%), `bedroom` (6.9%) and `car` (18.4%). `house` differs from run to run with both builds: five runs of this build measure 5.1%, 5.4%, 8.5%, 8.5% and 9.3%, and three runs of the build before it measure 11.5%, 12.7% and 14.6%. In three of the five runs and in one of the three, two or three tiles of the house's right wing are above 1.10 times the reference's luminance; in the other four runs no tile is above 1.02 ([survey](benchmark-scenes.md#survey-of-all-scenes)). In `car` the tiles that show the ground and the backdrop measure 0.4% to 0.9%, and the tiles that show the car body 15% to 164%: chrome and metal paint on curved panels ([Limits](#limits)).

Rectangles of the `bathroom` and `bedroom` images after 400 settle frames, against one reference image of 1,024 samples per pixel. Brightness is the mean luminance of the realtime image divided by the reference's. Detail is defined below.

| Rectangle | Deviation | Brightness | Detail at 4 × 4 pixels |
| --- | ---: | ---: | ---: |
| `bathroom` wood cabinet | 84.1% → 5.5% | 1.008 → 1.002 | 0.973 → 0.788 |
| `bathroom` tiled floor, centre | 113.1% → 4.3% | 1.003 → 0.945 | 0.976 → 0.949 |
| `bathroom` tiled floor, left | 65.8% → 15.2% | 0.985 → 0.956 | 0.992 → 0.945 |
| `bathroom` tiled floor, right | 109.0% → 5.3% | 1.056 → 1.014 | 1.021 → 1.003 |
| `bathroom` bathtub | 17.0% → 12.9% | 1.012 → 1.005 | 1.057 → 1.061 |
| `bathroom` mirror | 17.4% → 17.2% | 0.946 → 0.944 | 1.138 → 1.140 |
| `bathroom` window with blinds | 2.9% → 1.6% | 0.954 → 0.944 | 1.104 → 1.115 |
| `bathroom` plain wall | 2.2% → 2.5% | 1.370 → 1.590 | no detail |
| `bedroom` wood wardrobe | 43.8% → 2.0% | 0.967 → 0.957 | 1.035 → 0.982 |
| `bedroom` bed cover | 35.4% → 3.1% | 1.012 → 1.009 | 0.632 → 0.713 |
| `bedroom` wooden floor | 88.4% → 21.4% | 0.955 → 0.961 | 0.956 → 0.888 |
| `bedroom` carpet | 45.4% → 18.8% | 0.936 → 0.922 | 1.026 → 1.015 |
| `bedroom` wood dresser | 52.3% → 18.9% | 0.914 → 0.909 | 1.033 → 1.095 |
| `bedroom` window | 7.9% → 7.7% | 0.983 → 0.983 | 1.024 → 1.024 |
| `bedroom` plain wall | 1.0% → 1.0% | 0.974 → 0.975 | no detail |

Over all pixels, the median of a pixel's deviation divided by its mean fell from 32.0% to 5.9% in `bathroom` and from 6.0% to 2.4% in `bedroom`. The 75th percentile fell from 83.3% to 15.2% and from 54.3% to 5.8%. The 90th percentile is 70.5% in `bathroom` and 102.6% in `bedroom`: mirrors, glass, the curtains and narrow specular lobes, which this denoiser does not average over nearby pixels.

- **Brightness of the whole image.** Realtime / reference changed by at most 0.010 in every survey scene: `bathroom` 0.970 → 0.960 and `bedroom` 0.974 → 0.975 after 400 settle frames.
- **`bathroom` floor.** Rendered six times with the denoiser and seven times without it, the centre rectangle is 0.943 and 0.963 of the reference (means; the standard deviation between runs is 0.014 and 0.013). The denoiser lowers it by 0.020. Without the denoiser, the earlier build measures 0.979 in three runs.
- **`bathroom` plain wall.** This rectangle lies next to the window. It is 0.99 of the reference after 30 settle frames and 1.24 to 1.73 after 400 settle frames, in 21 runs of both builds with and without the denoiser. The excess comes from the lighting passes, grows with the number of frames and differs from run to run. It is an open defect of the indirect lighting and not a part of this change.
- **`bedroom` wooden floor, carpet and dresser** keep a deviation of 19% to 21%. In the carpet rectangle the history averages 6.0 frames where it can average 16. The cause on the two glossy wood surfaces has not been measured.

### Lighting detail

Averaging over nearby pixels also averages real differences of light between them. The detail of a rectangle measures how much of the reference's differences the realtime image keeps. Both images are reduced to means of 4 × 4 pixels and divided by the rectangle's mean. *d* is the list of differences between horizontally and vertically adjacent means. The detail is the slope *k* of the least-squares fit *d*<sub>realtime</sub> = *k* · *d*<sub>reference</sub>. It is 1 when the realtime image holds the reference's differences, and below 1 when a filter averaged them away. Noise that is independent of the reference does not change it. It repeats within 0.005 between runs.

On the `bathroom` cabinet the image without the denoiser has a detail of 0.975 and the denoised image 0.788. The earlier build measures 0.972 and 0.973. Each drawer edge casts a shadow 4 to 6 pixels tall on the drawer front below it. The denoised image is brighter than the reference inside those shadows and darker in the middle of each drawer front. The diffuse part of the filter causes the loss: with the diffuse part switched off the detail is 0.966, and with the specular part switched off 0.797. See [Limits](#limits).

### Under a low board

A second test renders a board 8 cm above a floor under a uniform sky and compares bands of the floor with and without the denoiser, each as the mean of 120 frames.

| Band of the floor | No limit | Limit on the receiver's disc only | Current build |
| --- | ---: | ---: | ---: |
| 8 cm to 30 cm behind the board's front edge, denoised / not denoised | 2.63 | 1.06 | 1.06 to 1.08 |
| 15 cm to 45 cm in front of the edge, denoised / not denoised | 0.91 | 0.92 | 0.99 |

Without a limit the denoiser averages the dark floor under the board with the lit floor in front of it. Step 4 below describes the limit.

### Recorded video

The [bathroom showcase video](showcase.md#contemporary-bathroom) renders at 1920 × 1080 with Bevy's temporal antialiasing, a moving camera and lighting rays for every pixel.

**Sampling noise.** The recorder rendered the frame at 5 s twice with different random seeds (`--at 5 --seed 1` and `--seed 2`). The two stills differ only by sampling noise. The table gives the root-mean-square of their difference in 8-bit luma divided by √2, which is the noise of one still.

| Region of the frame at 5 s | Before | Now |
| --- | ---: | ---: |
| Wood cabinet front | 8.01 of 255 | 1.94 of 255 |
| Floor tiles | 9.20 | 2.75 |
| White wall | 0.84 | 0.99 |
| Wall seen in the mirror | 9.72 | 9.64 |
| Whole frame | 6.87 | 5.21 |

**Brightness under temporal antialiasing.** In the same two stills the mean luma of the cabinet front rose from 106 to 119 of 255 and the floor's from 45 to 55. Bevy's temporal antialiasing averages *c* / (1 + the largest channel of *c*) over frames, where *c* is the pixel's colour in one frame, and converts the average back. The first step weighs a dark frame more than a bright frame, so a pixel whose colour differs from frame to frame gets an average below its mean. The pass also moves the average of the previous frames to within one standard deviation of the current frame's 3 × 3 pixel neighbourhood. The survey measures the result with a still camera, 512 × 512 pixels and 400 settle frames. `SOLARIK_BENCHMARK_COVERAGE=taa` adds Bevy's temporal antialiasing. `SOLARIK_BENCHMARK_COVERAGE=grid` moves the sample position inside each pixel to four positions, one per frame, and runs no antialiasing pass; the mean of the 60 measured frames then averages the four positions in linear light. Brightness is the mean luminance divided by the reference's:

| Rectangle of `bathroom` | Before, `taa` | Now, `taa` | Now, `grid`, two runs | Now, one fixed position |
| --- | ---: | ---: | ---: | ---: |
| Wood cabinet | 0.760 | 1.023 | 0.987, 1.020 | 1.002 |
| Bathtub | 0.864 | 0.874 | 0.988, 1.020 | 1.005 |
| Tiled floor, centre | 0.356 | 0.508 | 0.926, 0.948 | 0.945 |
| Mirror | 0.447 | 0.449 | 0.980, 0.991 | 0.944 |
| Window with blinds | 0.444 | 0.427 | 0.937, 0.945 | 0.944 |

With `grid` every rectangle has 93% to 102% of the reference's brightness, so the lighting passes and the denoiser keep the light when the sample position moves. With `taa` the floor, the mirror and the window with blinds are 49% to 57% darker than the reference. Bevy's antialiasing pass removes that light. Which of its two steps removes how much has not been measured. The earlier build with `grid` has 0.946 to 0.986 in the five rectangles.

The three dark surfaces hold detail narrower than a pixel, so their pixels change when the sample position moves. With `grid` the deviation of luminance over the 60 frames is 77% on the floor, whose texture has joints narrower than a pixel and one mip level; 55% in the mirror, which reflects the window's blinds; and 31% on the blinds, whose slats repeat every 4 pixels in front of the emitting window. The cabinet's deviation with `grid` is 12% (89% in the earlier build), and the cabinet keeps its brightness with `taa` ([Limits](#limits)).

**Fixed pixels over frames.** The standard deviation of luma at fixed pixels over frames 300 to 307 of the video fell from 10.02 to 5.31 of 255 on the cabinet front and rose from 13.88 to 16.51 on the floor tiles. The camera turns during those frames. The image moves 1.0 pixel per frame on the cabinet and 1.1 on the floor, so a fixed pixel shows a different point of the wood grain or another tile in each frame. In the mean of the two stills, with the sampling noise subtracted, two pixels that lie 7 pixels apart differ by 10.2 of 255 before and 9.3 now on the cabinet front, and by 18.5 before and 31.6 now on the floor (root-mean-square divided by √2). This measure therefore records the camera's movement across the texture. It rose on the floor because the tile joints have more contrast now.

## Cost

Median frame time at the survey's image sizes. Both builds ran alternately in one session, two runs each:

| Scene | Size | Before | Now |
| --- | --- | ---: | ---: |
| `cornell-box` | 512 × 512 | 3.0 to 3.1 ms | 3.1 ms |
| `veach-mis` | 640 × 360 | 3.2 to 3.3 ms | 3.4 to 3.6 ms |
| `spaceship` | 640 × 360 | 6.5 to 6.7 ms | 6.9 to 7.2 ms |
| `house` | 640 × 360 | 7.2 to 7.5 ms | 7.3 to 7.6 ms |
| `lamp` | 512 × 512 | 7.5 to 7.8 ms | 8.0 to 8.5 ms |
| `car` | 640 × 360 | 8.6 to 8.7 ms | 9.3 to 9.6 ms |
| `bathroom` | 512 × 512 | 10.9 to 11.2 ms | 11.7 to 12.1 ms |
| `bedroom` | 640 × 360 | 27.8 to 28.0 ms | 28.6 to 28.9 ms |

The change adds 0.0 to 1.2 ms per frame at these sizes.

At these sizes `spaceship`, `car`, `bathroom` and `bedroom` use lighting cells of 1 pixel, so every pixel traces lighting rays and runs the filter. The other four scenes use cells of 2 × 2 pixels or more.

Median frame time of the first 120 frames of four [showcase videos](showcase.md) at 1920 × 1080, with both builds in alternating runs, two runs each. At the default lighting rate one pixel of each cell of 2 × 2 to 4 × 4 pixels traces lighting rays:

| Video | Default rate, before | Default rate, now | Every pixel, before | Every pixel, now |
| --- | ---: | ---: | ---: | ---: |
| Bathroom | 46.1 to 46.2 ms | 41.3 to 41.4 ms | 52.3 to 53.9 ms | 59.3 to 61.0 ms |
| Bedroom | 139.0 to 140.2 ms | 125.6 to 125.7 ms | 147.7 to 151.6 ms | 150.1 to 152.9 ms |
| Old vintage car | 37.0 to 37.2 ms | 38.4 to 38.6 ms | 46.4 to 47.4 ms | 52.7 to 53.9 ms |
| Victorian Style House | 31.8 to 31.9 ms | 32.0 ms | 34.9 to 35.0 ms | 36.8 to 36.9 ms |

- At the default rate the bathroom and the bedroom take 10% less time. The pixels of a textured surface now share the lighting rays of their cell; before, each of them traced its own. The car takes 1.3 to 1.6 ms more and the house 0.1 to 0.2 ms more.
- With lighting rays for every pixel, the bathroom takes 5.4 to 8.8 ms more, the car 5.3 to 7.5 ms more and the house 1.8 to 2.0 ms more. The two runs of the bedroom differ by 4 ms in the earlier build; its difference lies between −1.5 and +5.3 ms. In this mode every pixel runs the filter. Which part of the filter takes the added time has not been measured.

Memory per pixel rose from 48 bytes to 80 bytes: 99.5 MB to 165.9 MB at 1920 × 1080. The stored light of the current frame takes 16 bytes. Two alternating histories take 32 bytes each: 8 bytes of filtered diffuse light, 8 bytes of filtered specular light and 16 bytes of guides.

## How it works

1. **Store light without colour.** The direct, indirect and specular passes store two values per pixel. The diffuse light is the light that the diffuse lobe reflects towards the camera, divided by the diffuse factor: the base colour times (1 − metalness). The specular light is the light that the specular lobe reflects, divided by the specular factor: the fraction of evenly arriving light that the lobe reflects towards the camera, at least 0.001. Dividing a lighting estimate by the surface's colour is called demodulation. Two pixels of one surface whose base colours differ then hold estimates of the same two quantities. Each value is stored as three 16-bit floats.
2. **Keep samples of every colour.** The lighting passes choose which light sample a pixel keeps by the sample's brightness times the surface's colour. A black or saturated texel would keep no sample of the colours it absorbs, and its neighbours use its stored light. The passes therefore weigh each colour channel of the diffuse lobe by at least 0.04.
3. **Average the diffuse light over a disc.** The filter reads 32 pixels in a disc around the pixel. The disc's radius is 14 lighting cells, or 28 cells while the pixel has no settled history. A pixel counts when it lies in the receiver's plane, within 0.1% of the distance to the camera, and when both surfaces have lobes of the same kinds and weights. Its weight falls with its distance from the centre and with the difference between the two normals and between the two directions to the camera. Base colour and metalness are not compared. Where lighting cells are 2 or more pixels wide, one pixel of each cell runs this filter and the other pixels of the cell on the same surface show its result.
4. **Limit the disc by the occluder distance.** Light changes over a short distance where another surface is near: in a corner, under furniture. The indirect pass traces one ray per pixel and frame and stores the cosine-weighted reciprocal of its length. The filter averages these values over the same pixels and frames as the diffuse light. The reciprocal of that average is the occluder distance: the harmonic mean distance to the surfaces that the point sees. The disc reaches at most 0.5 times the occluder distance along the surface and is never smaller than 2 lighting cells. The same limit applies to each averaged pixel: it counts only when the receiver lies inside that pixel's own disc. A pixel of a lit floor therefore does not average pixels of the dark floor under a cabinet, and a pixel under the cabinet does not average pixels of the lit floor.
5. **Average the specular light over the part of the disc that the lobe covers.** The radius is at most 0.125 × (perceptual roughness)² × the image height × the vertical projection scale, in pixels, and 0.18 times those factors without a settled history. A pixel's weight also falls with the difference of the two roughness values and reaches zero at 15% of the receiver's roughness.
6. **Average with the previous frames.** The filter reads the previous frame's result at the pixel that the motion vector names. It uses that result when the previous pixel showed the same plane within the same tolerance, a normal and a direction to the camera inside the lobe's tolerance, and lobes of the same kinds. The new value is the weighted mean of this frame's average and up to 15 previous frames. The history counts fewer frames when the mean log luminance of the two differs by more than their standard deviations explain, and after a [measured change of the lighting](temporal-response.md#history-through-light-and-object-changes). The diffuse light and the specular light keep separate histories.
7. **Multiply the colours back.** A last pass writes the emission, plus the filtered diffuse light times the pixel's own diffuse factor, plus the filtered specular light times the pixel's own specular factor.

[Stored light](../src/realtime/surface_light.wesl) · [Filter](../src/realtime/opaque_filter.wesl) · [Last pass](../src/realtime/compose.wesl) · [Shared lighting rays](../src/realtime/opaque_sampling.wesl)

NVIDIA's REBLUR and RELAX denoisers and SVGF also filter demodulated diffuse and specular light. The irradiance cache of Ward, Rubinstein and Clear (1988) bounds the reuse of one irradiance value by the harmonic mean distance, and REBLUR shortens its blur radius with the ray length.

## Limits

- **Shadows of direct light from emitting surfaces.** The occluder distance is short only where a near surface covers a large part of the hemisphere above the pixel. A drawer edge, a window bar or a table leg covers a small part and still blocks the direction of a window or a lamp. Its shadow is averaged over the full disc. On the `bathroom` cabinet the image keeps 79% of the reference's detail at 4 × 4 pixels. Before this change the same loss affected surfaces of one colour only, because textured surfaces were not averaged.
- **Curved metal.** Specular light at a perceptual roughness of 0.15 or less is not averaged over nearby pixels: the chrome of `car` has 0.10. Above 0.15 a neighbouring pixel counts for the specular part only when twice the difference of the two normals is smaller than the square of the perceptual roughness. For the metal paint of `car`, at 0.32, that is a difference of 2.9°, which a curved panel exceeds within a few pixels. The tiles of the car body keep a deviation of 15% to 164%, and the median tile of `car` stays at 18.4%.
- **Start of a scene.** The indirect light of an interior needs about 300 frames to reach its final level: the `bedroom` image has 87% of the mean luminance of frame 300 in frame 1, 95% in frame 60 and 99% in frame 180 (each pixel's luminance limited to 1.5). In the survey with 30 settle frames, denoised surfaces are 3% to 7% dimmer than the same surfaces without the denoiser, because the average of 16 frames lags the rise.
- **Normal maps.** The plane and the normal that neighbouring pixels are compared with come from the shading normal. On a surface with a strong normal map fewer neighbouring pixels count.
- **Bright values.** A stored value of 65,000 scene units or more is shown as stored and is not averaged.
- **Temporal antialiasing.** The denoiser runs before Bevy's temporal antialiasing. With that antialiasing the `bathroom` floor has 51%, its mirror 45% and its window with blinds 43% of the reference's brightness. With the same kind of sample positions and no antialiasing pass the three have 93% to 99%, so the antialiasing pass removes the light ([Recorded video](#recorded-video)). Every showcase video uses Bevy's temporal antialiasing.
- **Memory.** 80 bytes per pixel, 165.9 MB at 1920 × 1080.

## Reproduce

```sh
cargo test --release -p solarik-reference --bins a_textured_surface_is_denoised -- --ignored --nocapture
cargo test --release -p solarik-reference --bins the_denoiser_keeps_the_floor -- --ignored --nocapture
```

The survey with 400 settle frames, and the rectangles of the tables above:

```sh
SOLARIK_BENCHMARK_ONLY=bathroom,bedroom,car,house SOLARIK_BENCHMARK_SETTLE=400 \
SOLARIK_BENCHMARK_CAPTURE=target/benchmark-captures \
  cargo test --release -p solarik-reference --bins survey -- --ignored --nocapture
uv run --with numpy --with OpenEXR python tools/reference-capture/validation/survey_regions.py \
  target/benchmark-captures bathroom cabinet:260:310:500:390 floor:190:425:330:500 \
  floor-left:20:460:180:505 floor-right:340:440:500:505 bathtub:20:390:150:450 \
  mirror:300:100:500:230 blinds:40:40:170:300 wall:200:20:280:130
uv run --with numpy --with OpenEXR python tools/reference-capture/validation/survey_regions.py \
  target/benchmark-captures bedroom wardrobe:170:130:210:260 bed-cover:260:245:420:290 \
  wooden-floor:440:300:620:350 carpet:30:315:250:355 dresser:50:232:150:285 \
  window:500:60:630:280 wall:20:50:160:130
```

Each rectangle is `name:x0:y0:x1:y1` in pixels from the top left. Add `SOLARIK_BENCHMARK_COVERAGE=taa` or `SOLARIK_BENCHMARK_COVERAGE=grid` to the survey command for the antialiasing table.
