//! Scenes shared by the capture tool and the windowed playback example.
pub mod scene;

/// Check the display before a native presentation measurement creates its event loop.
#[cfg(feature = "playback")]
pub fn require_isolated_display(confirmed: bool) -> std::result::Result<(), String> {
    if !confirmed {
        return Err("Native presentation needs a dedicated graphical session. Use the headless capture on a working desktop. Pass --isolated-display only inside the dedicated session.".into());
    }

    #[cfg(target_os = "macos")]
    {
        use std::{fs, os::unix::fs::MetadataExt, process::Command};

        // Restoring an AppKit window can make it key even when it started unfocused.
        // A flag cannot isolate a process running as the active console user.
        let console_user = fs::metadata("/dev/console")
            .map_err(|e| format!("Cannot identify the active macOS console user: {e}"))?
            .uid();
        let identity = Command::new("/usr/bin/id")
            .arg("-u")
            .output()
            .map_err(|e| format!("Cannot identify the measurement user: {e}"))?;
        let user = String::from_utf8_lossy(&identity.stdout)
            .trim()
            .parse::<u32>()
            .map_err(|e| format!("Cannot verify the measurement user: {e}"))?;
        if !identity.status.success() || user == 0 || console_user == 0 || user == console_user {
            return Err("Native presentation is disabled on the active macOS desktop. Use an offscreen image target or a separate graphical login.".into());
        }
    }
    Ok(())
}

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
