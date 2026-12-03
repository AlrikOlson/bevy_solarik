# How Vulkan writes a ray instance

In a large instanced scene, one allocation per tree becomes expensive even when all the trees share a mesh. `tlas_instance_to_bytes_into` lets Vulkan append a stack-built `RawTlasInstance` directly into the caller’s existing vector.

## Follow one instance

1. wgpu-core supplies the instance transform, mask and resolved structure reference.
2. The `Device` and dynamic `Device` interfaces expose the append operation. The default delegates to the backend’s existing writer.
3. Vulkan writes the same native bytes directly into the output vector. The instance layout, synchronization and build mode are preserved.

**1. Append the first instance.** A host-side probe of this checkout’s Vulkan writer supplies ID 7, mask 0xff and a sample BLAS address of 0x1000. Its first record occupies bytes 0–63.

![Readout of bytes 0–63 showing ID 7, mask ff and BLAS address 0x1000](../../docs/images/guides/instance-first.png)

**2. Append another instance of the same mesh.** The vector now holds two 64-byte records. The second ID and mask change while the BLAS address stays the same. The probe exercises byte packing on the CPU.

![Two consecutive byte records with different IDs and masks and the same example BLAS address](../../docs/images/guides/instance-second.png)

## Verify the change

Run the ordinary instance and lifetime controls from the Solarik root. The forest comparison reports end-to-end CPU stages for the coordinated core and HAL patches. [Measurements and controls](../wgpu-core/LOCAL_PATCH.md).

```sh
cargo test --locked --test scene_tlas_scale --test scene_tlas_validation -- --include-ignored --test-threads=1
```

## Source and license

The current fork uses wgpu-hal 30.0.1 at `40f4a34ebaf56f9a046231f54125ad046239d3f3` with its original licenses. The first measured version was 29.0.4 at `e99f5305ded96ff7006f0714d043a7f735bd45c2`. [Upstream discussion](https://github.com/gfx-rs/wgpu/issues/9946).
