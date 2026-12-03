# Follow a bulb through facing mirrors

Look at one mirror through the other. A bulb’s reflection should shrink into the distance. An earlier realtime build replaced deeper reflections with diffuse cached light, leaving grey patches where bright bulbs should have been.

## Reproduce

Capture the furnished dressing table in this checkout. Keep the view fixed when comparing the realtime image to its progressive reference.

```sh
cargo run --locked -p solarik-reference -- --scene vanity --mode both \
  --size 600x384 --gpu-ms 900 --out target/facing-mirrors
```

The scene has 74 ray instances. To build a more settled reference, use `--mode reference --samples 2048 --seeds 1019,2027,3121,4079` and a fresh output path. [Reading a capture](reference-capture.md#reading-a-capture).

**1. Find the deep bulbs in the original mirror.** This enlargement shows the mirror aperture from the older realtime build. Follow the bulb row toward the centre where it gives way to grey.

![Enlarged mirror crop with lost or greyed-out deeper bulb reflections](images/guides/mirror-old.png)

**2. Trace the sharp reflection farther.** With up to 24 sharp hits, the small lights continue farther down the row. Both enlargements use seed 17, the same exposure and 900 ms of base lighting time.

![The same enlarged mirror crop with a longer row of small reflected bulbs](images/guides/mirror-sharp.png)

## What the cache represents

The world cache stores diffuse irradiance. It can supply the diffuse part of a rough surface after several bounces. A sharp reflection needs a direction, so a separate ray keeps following that lobe.

A general glossy path can visit eight opaque surfaces. A chain of ideal reflections can reach 24. Up to 32 consecutive panes share the overall 99-query limit. The last permitted surface still receives direct light.

## Equal GPU time

These historical Apple M5 Max Metal runs each used 900 ms of base lighting time per seed. Errors are scene-linear RGB in the mirror aperture at `x = 289..398`, `y = 126..177`, ends exclusive.

| Estimate | Mean GPU ms per lighting pass | Completed passes per seed | Native RGB RMSE | RGB RMSE after 4 × 4 averaging | Mean luminance |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original realtime | 5.085 | 169–184 | 0.3754 | 0.21515 | 0.10432 |
| Realtime, up to 8 opaque hits | 5.666 | 156–163 | 0.2290 | 0.08816 | 0.08661 |
| Realtime, up to 24 sharp hits | 5.656 | 156–166 | 0.2294 | 0.06407 | 0.10124 |
| Realtime, up to 64 sharp hits | 6.003 | 141–158 | 0.2296 | 0.06366 | 0.10197 |
| Reference path tracer, same 900 ms | 2.430 | 364–379 | 0.0159 | 0.00419 | 0.10241 |
| Held-out reference, 8,192 paths/pixel | — | 2,048 | — | — | 0.10243 |

<details>
<summary>Open the full room and the reference comparison</summary>

![Original realtime, revised realtime and an independent path trace of the dressing mirrors, with enlarged views at a common exposure](images/glossy-cache-vanity.png)

</details>

Going from eight to 24 sharp hits helped the 4 × 4 area average and brought the mean closer to the independent reference. Going from 24 to 64 raised pass time with little change in error. At this fixed camera the progressive path tracer was also cheaper per pass and more accurate.

For aliasing that remains at individual pixels, compare the [spatial reflection sampler](reflection-antialiasing.md). The historical shader baseline was `057aadc`.
