# Pipeline compile time

The first time a GPU driver sees one of Solarik's ray tracing passes it compiles it, and on NVIDIA drivers that can take a minute or more for one pass. The driver keeps the result on disk, so the next start takes seconds. A change to a shader, a driver update or a cleared shader cache starts over.

## See what is compiling

A batch of pipelines that takes more than two seconds logs a line every five seconds, and a summary when it ends:

```text
Compiling pipelines for 32.2 s: 248 ready, 1 in progress (1 in the driver). Longest: solarik_primary_glass_rr 31.9 s (in the driver)
Compiled 104 pipelines in 117.0 s on 16 threads. Summed over pipelines: 0.0 s waiting for a thread, 0.0 s waiting for the shader cache, 1.9 s composing, 0.2 s creating shader modules, 114.9 s in the driver. Slowest: solarik_primary_glass 71.6 s (composing 0.1 s, in the driver 71.4 s); ...
```

A pipeline passes through five stages: waiting for a compile thread, waiting for the shader cache, composing its WESL into WGSL, creating its shader modules, and the driver. `PipelineCache::compile_progress()` returns the same information to code. A game that times or captures frames should wait until `PipelineCache::waiting_pipelines()` is empty: a camera is lit as soon as its lighting passes are ready, while the glass pass may compile for a minute longer, and until then the raster pass draws the panes.

| Variable | Effect |
| --- | --- |
| `BEVY_PIPELINE_PROGRESS` | Seconds between progress lines. `0` turns the report off. |
| `BEVY_PIPELINE_COMPILE_THREADS` | Number of compile threads. The default is half the logical processors, at most 16. One compile of a large pass held 2 to 10 GB of memory in these measurements. |
| `BEVY_SHADER_DUMP` | A folder that receives each pipeline's composed WGSL as `<label>.<stage>.wgsl`. |

Pipelines compile on their own threads, each shader module is parsed outside the lock the shader cache shares, and Solarik queues every lighting pipeline a scene can use before it checks which are ready. With `synchronous_pipeline_compilation` a frame still waits for the pipelines it started, but it starts them together.

## Why a pass is slow, and how to keep it fast

NVIDIA's SPIR-V compiler inlines every function, and its compile time grows with the amount of inlined code. NVIDIA tracks the problem as bug 6798693 ([forum thread](https://forums.developer.nvidia.com/t/pipeline-creation-is-6-5x-slower-with-opfunction-none-than-dontinline/381276)). Marking functions `DontInline` shortens the compile, but the same thread reports wrong results and lost devices from it, and naga does not emit the flag.

On an RTX 4090 the time in the driver followed about 35 s per megabyte squared of inlined WGSL:

| Pass | Inlined WGSL | Driver time |
| --- | --- | --- |
| `primary_glass`, before | 3.41 MB | 416 s |
| `specular_gi`, before | 1.91 MB | 109 s |
| `sample_gi`, before | 0.89 MB | 30 s |
| `gi_initial_and_temporal`, before | 0.70 MB | 18 s |
| `primary_glass`, now | 1.73 MB | 72 to 90 s |
| `specular_gi`, now | 0.56 MB | 8 to 15 s |

A loop's count does not matter: four samples and one sample compiled in the same time. What matters is how many call sites reach a large function, because each site is a copy. The passes were large because each level called the same estimator from two places: a light connection traced its shadow at two sites, the glossy path reached the surface estimator at two, and the glass pass lit two terminals and shaded two surfaces at two sites each. Each pair is now one call site, reached with the same values in the same order of random draws.

When a change adds a second call to a path tracer, a light sample or a shadow trace, merge the two calls into one site that both cases reach.

## Measure one pass

Dump the composed shaders, then time one of them on its own:

```sh
BEVY_SHADER_DUMP=dump solarik-reference --out out --scene kitchen-panes --mode realtime --size 1280x720 --samples 16 --seeds 17,811
cargo run --release --example pipeline_compile_time -- dump/solarik_primary_glass.compute.wgsl primary_glass 1
```

The last argument is a salt. The driver returns a shader it has compiled before in milliseconds; a new salt adds an unused constant so that it compiles again. The example prints the time to create the shader module and the time in the driver.
