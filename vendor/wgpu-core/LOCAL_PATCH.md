# Building a ray scene with repeated meshes

A forest may contain hundreds of thousands of tree instances backed by a much smaller number of distinct meshes. Encoding the top-level acceleration structure used to track the same bottom-level structure once for each tree.

## How a shared mesh is retained

During command encoding `src/command/ray_tracing.rs` resolves each complete generation-bearing BLAS ID once. It tracks each distinct backing structure for the TLAS, keeps it alive until submission and still writes an instance record for every transform and mask.

Device ownership is checked before tracker indices or addresses are consumed. A foreign TLAS or BLAS is rejected. The owned resource address supplies identity when device-local indices overlap. [Companion Vulkan byte writer](../wgpu-hal/LOCAL_PATCH.md).

## What the forest measured

These are CPU times from the original 789,000-instance sparse-update workload. The GPU build in the game took under 2 ms.

| Stage | Original | With both patches |
| --- | --- | --- |
| Encoding | 29–30 ms | 28.6–29.3 ms |
| Finishing | 48–53 ms | 23.8–24.9 ms |
| Submitting | 13–16 ms | 0.126–0.159 ms |

The combined CPU work fell by about 43% in that workload. These measurements were taken on the earlier 29.0.4 patch.

**1. Time the original forest workload.** In the recorded 789,000-instance run, finishing the command encoder took 48–53 ms of CPU time. The whiskers show the recorded ranges.

![CPU chart of original encode, finish and submit times, with finishing the longest stage](../../docs/images/guides/forest-original.png)

**2. Repeat with the core and HAL patches.** Finishing falls to 23.8–24.9 ms and submission drops below 0.16 ms. Both plots use the same horizontal scale and the historical 29.0.4 workload.

![CPU chart on the same scale showing shorter finish and submit stages](../../docs/images/guides/forest-patched.png)

## Run the controls

Run from the Solarik workspace root. These tests cover repeated instances, dropped caller handles, sparse movement, masks, invalid indices, rebuilt geometry and rejection of foreign resources.

```sh
cargo test --locked --test scene_tlas_scale --test scene_tlas --test scene_tlas_validation -- --include-ignored --test-threads=1
```

## Upstream basis

This fork uses wgpu-core 30.0.1 at `40f4a34ebaf56f9a046231f54125ad046239d3f3` under the original MIT and Apache licenses. The historical 29.0.4 source was `e99f5305ded96ff7006f0714d043a7f735bd45c2`. [wgpu issue 9946](https://github.com/gfx-rs/wgpu/issues/9946) · [wgpu issue 10450](https://github.com/gfx-rs/wgpu/issues/10450).
