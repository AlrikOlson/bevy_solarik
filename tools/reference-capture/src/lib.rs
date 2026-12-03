//! Scenes shared by the capture tool and the windowed playback example.
pub mod scene;

/// Read the current allocation on this renderer's device, in bytes.
#[cfg(any(feature = "playback", feature = "showcase"))]
pub fn device_allocation(gpu: &wgpu::Device) -> Option<(u64, &'static str)> {
    #[cfg(target_vendor = "apple")]
    {
        use objc2_metal::MTLDevice;
        // The HAL guard keeps the live Metal device valid during this read-only query.
        if let Some(metal) = unsafe { gpu.as_hal::<wgpu::hal::api::Metal>() } {
            return Some((
                metal.raw_device().currentAllocatedSize() as u64,
                "MTLDevice.currentAllocatedSize",
            ));
        }
    }
    gpu.generate_allocator_report()
        .map(|r| (r.total_allocated_bytes, "wgpu allocator live bytes"))
}

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
