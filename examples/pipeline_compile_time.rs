//! Times how long the GPU driver takes to compile one composed shader.
//!
//! A ray tracing pass can spend minutes in the driver the first time it is
//! compiled. Run a capture with `BEVY_SHADER_DUMP=<folder>` to get each
//! pipeline's composed WGSL, then time one file here on its own:
//!
//! ```text
//! cargo run --release --example pipeline_compile_time -- <file.wgsl> <entry point> [salt]
//! ```
//!
//! The driver keeps compiled shaders on disk, so the same source compiles in
//! milliseconds the second time. A `salt` adds an unused constant to the
//! entry point, which makes the driver compile again.

#![expect(
    unsafe_code,
    reason = "trusted shader modules and experimental ray query features have unsafe constructors"
)]
#![expect(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a command line tool reports on the terminal"
)]

use std::time::Instant;

fn main() {
    let mut arguments = std::env::args().skip(1);
    let (Some(path), Some(entry)) = (arguments.next(), arguments.next()) else {
        eprintln!("usage: pipeline_compile_time <file.wgsl> <entry point> [salt]");
        std::process::exit(2);
    };
    let salt = arguments.next();
    let mut source = std::fs::read_to_string(&path).expect("readable WGSL file");
    if let Some(salt) = &salt {
        source = salted(&source, &entry, salt);
    }
    let device = futures_lite::future::block_on(device());
    let began = Instant::now();
    // SAFETY: the shader is Solarik's own; these are the checks Solarik's
    // renderer compiles it with.
    let module = unsafe {
        device.create_shader_module_trusted(
            wgpu::ShaderModuleDescriptor {
                label: Some(&path),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            },
            wgpu::ShaderRuntimeChecks {
                force_loop_bounding: true,
                ..wgpu::ShaderRuntimeChecks::unchecked()
            },
        )
    };
    let parsed = began.elapsed();
    let _pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(&entry),
        layout: None,
        module: &module,
        entry_point: Some(&entry),
        compilation_options: Default::default(),
        cache: None,
    });
    let total = began.elapsed();
    println!(
        "{entry} in {path}: module {:.2} s, driver {:.2} s",
        parsed.as_secs_f64(),
        (total - parsed).as_secs_f64()
    );
}

/// The source with an unused local of value `salt` at the start of `entry`.
fn salted(source: &str, entry: &str, salt: &str) -> String {
    let salt: u32 = salt.parse().expect("the salt is a u32");
    let start = source
        .find(&format!("fn {entry}("))
        .expect("the entry point is in the file");
    let body = start
        + source[start..]
            .find('{')
            .expect("the entry point has a body")
        + 1;
    format!(
        "{}\n    var compile_salt = {salt}u; compile_salt += 1u;\n{}",
        &source[..body],
        &source[body..]
    )
}

async fn device() -> wgpu::Device {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        })
        .await
        .expect("a GPU adapter");
    let (device, _queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("pipeline compile time"),
            required_features: adapter.features(),
            required_limits: adapter.limits(),
            // SAFETY: ray queries are an experimental wgpu feature that
            // Solarik's shaders need.
            experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
            ..Default::default()
        })
        .await
        .expect("a device with every adapter feature");
    device
}
