# Solarik’s wgpu-core patch

This checkout uses wgpu-core 30.0.1, upstream revision `40f4a34ebaf56f9a046231f54125ad046239d3f3`, with its MIT and Apache licenses. The forest timings in this note come from the original patch against 29.0.4 at `e99f5305ded96ff7006f0714d043a7f735bd45c2`.

The TLAS change lives in `src/command/ray_tracing.rs`. Command encoding caches
BLAS resolution by the complete generation-bearing ID. TLAS encoding tracks and
retains each distinct BLAS once, rather than once per instance. Instance ordering,
transforms, masks, custom-index checks, serialization, barriers and build modes are
unchanged. Each unique dependency still undergoes submission and use validation.
The companion wgpu-hal patch appends native instance bytes without an allocation
per instance. Resource identity uses the owned Arc's address, which remains stable
through encoding even when device-local tracker indices overlap.
Before tracking or emitting HAL commands, each TLAS and unique BLAS must belong
to the command encoder's device. This rejects foreign resources before their
device-local tracker indices or GPU addresses can be consumed. Valid same-device
commands keep the original instance representation and trace format.

In the original test, the production forest's 789,000-instance sparse-update probe measured
29–30 ms encoding, 48–53 ms finishing, and 13–16 ms submitting with the original
crate. The corresponding GPU build in the game measured less than 2 ms.
The combined patch measured 28.6–29.3 ms encoding, 23.8–24.9 ms finishing, and
0.126–0.159 ms submitting with mixed shared geometries: about 43% less CPU work.
The release ray-hit controls passed sparse motion/restoration, pending/empty/reuse,
invalid custom indices, unbuilt distinct BLAS and BLAS rebuilt after their TLAS.
Upstream context: https://github.com/gfx-rs/wgpu/issues/9946 and
https://github.com/gfx-rs/wgpu/issues/10450 (reviewed 2026-10-10).

Controls live in ../../tests/scene_tlas_scale.rs, ../../tests/scene_tlas.rs and
../../tests/scene_tlas_validation.rs. They include caller-handle removal after
encoding, multiple TLAS packages, masked instances, and foreign BLAS/TLAS rejection.
This patch does not introduce the proposed GPU-instance-buffer API or unsafe HAL
access. Remove it when an upstream version provides equivalent behavior and passes
the same production-path controls.
