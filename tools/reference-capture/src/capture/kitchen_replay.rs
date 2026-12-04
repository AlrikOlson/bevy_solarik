use super::{CameraRun, Film, Mode, Renderer};
use crate::{Result, SamplingBudget, output};
use bevy::{mesh::VertexAttributeValues, prelude::*};
use serde_json::{Value, json};
use solarik_reference::{device_allocation, scene::kitchen};
use std::{fs, path::Path, time::Instant};

const FRAMES: u32 = 121;
const POSES: [(&str, u32); 4] = [("front", 0), ("slide", 31), ("return", 68), ("inside", 120)];

/// Export the frozen poses independently of GPU or camera pipeline readiness.
pub(crate) fn export_poses(size: UVec2, out: &Path) -> Result<()> {
    let mut world = World::new();
    world.init_resource::<Assets<Mesh>>();
    world.init_resource::<Assets<StandardMaterial>>();
    solarik_reference::scene::setup(&mut world, solarik_reference::scene::Subject::Kitchen)?;
    let mut trajectory = Vec::new();
    for frame in 0..FRAMES {
        let camera = apply_pose(&mut world, frame);
        let transforms: serde_json::Map<_, _> = world
            .query::<(&Name, &Transform)>()
            .iter(&world)
            .filter(|(name, _)| matches!(name.as_str(), "Tumbler" | "Water" | "Copper spoon"))
            .map(|(name, transform)| {
                (
                    name.to_string(),
                    json!(transform.to_matrix().to_cols_array_2d()),
                )
            })
            .collect();
        trajectory.push(
            json!({"frame":frame, "world_from_camera":camera.to_matrix().to_cols_array_2d(),
                               "world_from_local":transforms}),
        );
        if let Some(&(name, _)) = POSES.iter().find(|&&(_, pose)| pose == frame) {
            export_scene(
                &mut world,
                camera,
                size,
                frame,
                &out.join(format!("scene-{name}.json")),
            )?;
        }
    }
    fs::write(
        out.join("trajectory.json"),
        serde_json::to_vec(&trajectory)?,
    )?;
    Ok(())
}

fn apply_pose(world: &mut World, frame: u32) -> Transform {
    let phase = frame as f32 / (FRAMES - 1) as f32;
    let (eye, look, _) = kitchen::camera(phase);
    kitchen::set_pose(world, phase);
    Transform::from_translation(eye).looking_at(look, Vec3::Y)
}

impl Renderer {
    fn kitchen_pose(&mut self, camera: Entity, frame: u32) -> Transform {
        let world = self.app.world_mut();
        let transform = apply_pose(world, frame);
        world.entity_mut(camera).insert(transform);
        transform
    }

    fn kitchen_trajectory(
        &mut self,
        run: &CameraRun,
        seed: u32,
        spp: u32,
        suffix: &str,
        captures: &mut Vec<(String, Film)>,
    ) -> Result<Value> {
        let mut frames = Vec::new();
        let mut times = Vec::new();
        let mut peak_bytes = 0;
        let mut memory_source = None;
        let mut images = Vec::new();
        let mut previous = 0;
        self.app
            .world_mut()
            .entity_mut(run.camera)
            .insert(bevy_solarik::SolarikSamplingSeed(seed));
        for frame in 0..FRAMES {
            let start = Instant::now();
            self.kitchen_pose(run.camera, frame);
            if run.mode == Mode::Reference {
                self.app
                    .world_mut()
                    .get_mut::<bevy_solarik::pathtracer::Pathtracer>(run.camera)
                    .ok_or("missing reference camera")?
                    .reset = true;
            }
            if run.mode == Mode::Realtime {
                run.coverage
                    .prepare_frame(&mut self.app.world_mut().entity_mut(run.camera), frame);
            }
            self.frame()?;
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            let count = self
                .sample_count(run)
                .ok_or("camera stopped reporting completed work")?;
            if !self.primary_ready(run)
                || count == 0
                || (run.mode == Mode::Realtime && count != previous + 1)
                || (run.mode == Mode::Reference && count != spp)
            {
                return Err(format!(
                    "camera missed motion frame {frame}, completed {previous} then {count}"
                )
                .into());
            }
            previous = count;
            let bytes = device_allocation(self.device.wgpu_device()).map(|(bytes, source)| {
                memory_source = Some(source);
                peak_bytes = peak_bytes.max(bytes);
                bytes
            });
            let passes = if let Some(timer) = &self.timer {
                timer.pass_milliseconds(&self.device, &self.queue, run.mode == Mode::Realtime)?
            } else {
                [None; 2]
            };
            let optics = if run.mode == Mode::Realtime {
                let view = self
                    .render_entity(run.camera)
                    .ok_or("camera lost its render view")?;
                let render_world = self.app.sub_app(bevy::render::RenderApp).world();
                Some(
                    bevy_solarik::realtime::graphics_debug::optical_shading(render_world, view)
                        .ok_or("kitchen primary glass did not dispatch this frame")?,
                )
            } else {
                None
            };
            frames.push(json!({"frame":frame, "completed":count, "frame_ms":ms,
                "optical_shading_cell_width":optics.map(|v| v.0), "optical_separate_passes":optics.map(|v| v.1), "device_bytes":bytes, "lighting_gpu_ms":passes[0], "primary_gpu_ms":passes[1]}));
            times.push(ms);
            if let Some(&(name, _)) = POSES.iter().find(|(_, index)| *index == frame) {
                // Retain the actual frame after GPU completion. Files are written
                // only after both independent trajectories in this pair have finished.
                let film = Film {
                    pixels: self.linear_frame(run, count)?,
                    display_rgba: self.display_frame(run)?,
                    frame_ms: vec![ms],
                    lighting_gpu_ms: None,
                    last_realtime: None,
                };
                let stem = format!("kitchen-{name}-{}-motion{suffix}", run.mode.name());
                images.push(json!({"pose":name, "frame":frame, "image":format!("{stem}.exr")}));
                captures.push((stem, film));
            }
        }
        times.sort_by(f64::total_cmp);
        let quantile = |p: f64| times[(p * FRAMES as f64).ceil() as usize - 1];
        Ok(json!({
            "seed":seed, "samples_per_moving_frame":spp, "frames":frames, "motion_images":images,
            "frame_ms_p50":quantile(0.50), "frame_ms_p95":quantile(0.95), "frame_ms_p99":quantile(0.99),
            "peak_device_bytes":memory_source.map(|_|peak_bytes), "memory_source":memory_source,
        }))
    }

    pub(crate) fn kitchen_replay(
        &mut self,
        run: &CameraRun,
        size: UVec2,
        seeds: &[u32],
        budget: SamplingBudget,
        reference_spp: std::num::NonZeroU32,
        out: &Path,
    ) -> Result<()> {
        use bevy_solarik::pathtracer::PathtracerSamplesPerFrame;
        let spp = if run.mode == Mode::Reference {
            self.app
                .world_mut()
                .entity_mut(run.camera)
                .insert(PathtracerSamplesPerFrame(reference_spp));
            reference_spp.get()
        } else {
            1
        };
        let mut trajectories = Vec::new();
        // Complete the independent pair before image encoding. Long custom
        // seed lists can reuse the same eight-image working set.
        for pair in seeds.chunks(2) {
            let mut captures = Vec::new();
            for &seed in pair {
                let suffix = if trajectories.is_empty() {
                    String::new()
                } else {
                    format!("-{seed}")
                };
                trajectories.push(self.kitchen_trajectory(
                    run,
                    seed,
                    spp,
                    &suffix,
                    &mut captures,
                )?);
            }
            for (stem, film) in captures {
                output::save(out, &stem, size, &film)?;
            }
        }
        if run.mode == Mode::Reference {
            let mut world_camera = self.app.world_mut().entity_mut(run.camera);
            world_camera.remove::<PathtracerSamplesPerFrame>();
            world_camera
                .get_mut::<bevy_solarik::pathtracer::Pathtracer>()
                .ok_or("missing reference camera")?
                .reset = false;
        }
        let mut shots = Vec::new();
        for (name, frame) in POSES {
            let camera = self.kitchen_pose(run.camera, frame);
            for &seed in seeds {
                let film = self.measure(run, seed, budget)?;
                let stem = format!("kitchen-{name}-{}-{seed}", run.mode.name());
                output::save(out, &stem, size, &film)?;
                shots.push(json!({"pose": name, "motion_frame": frame, "seed": seed,
                    "image":format!("{stem}.exr"), "measurements":output::statistics(&film)}));
            }
            let scene = out.join(format!("scene-{name}.json"));
            if !scene.exists() {
                export_scene(self.app.world_mut(), camera, size, frame, &scene)?;
            }
        }
        let mut motion = trajectories[0].clone();
        motion["trajectories"] = json!(trajectories);
        motion["dimensions"] = json!(size.to_array());
        motion["renderer"] = json!(run.mode.name());
        motion["shots"] = json!(shots);
        motion["warmup_frame_ms"] = json!(run.warmup_frame_ms);
        motion["timing"] = json!(
            "One game pose, Bevy update and completed offscreen GPU frame. Timestamp and image readbacks are outside the timer."
        );
        motion["realtime_budget_ms"] = json!(match (run.mode, size.x, size.y) {
            (Mode::Realtime, 1280, 720) => Some(1000.0 / 30.0),
            (Mode::Realtime, 1920, 1080) => Some(1000.0 / 60.0),
            _ => None,
        });
        fs::write(
            out.join(format!("motion-{}.json", run.mode.name())),
            serde_json::to_vec_pretty(&motion)?,
        )?;
        Ok(())
    }
}

// Both renderers consume exactly the triangles, transforms and optical inputs
// the Bevy game used at this pose. No individually repositioned reference props.
fn export_scene(
    world: &mut World,
    camera: Transform,
    size: UVec2,
    frame: u32,
    path: &Path,
) -> Result<()> {
    let mut query = world.query::<(
        &Name,
        &Transform,
        &Mesh3d,
        &MeshMaterial3d<StandardMaterial>,
    )>();
    let meshes = world.resource::<Assets<Mesh>>();
    let materials = world.resource::<Assets<StandardMaterial>>();
    let mut objects = Vec::<Value>::new();
    for (name, transform, mesh, material) in query.iter(world) {
        let mesh = meshes.get(mesh.id()).ok_or("missing mesh")?;
        let attr = |id| match mesh.attribute(id) {
            Some(VertexAttributeValues::Float32x3(values)) => Ok(values),
            _ => Err("mesh needs Float32x3 positions and normals"),
        };
        let material = materials.get(material.id()).ok_or("missing material")?;
        let indices: Vec<_> = mesh.indices().ok_or("missing triangles")?.iter().collect();
        let (triangles, remainder) = indices.as_chunks::<3>();
        if !remainder.is_empty() {
            return Err(format!("incomplete triangle on {name}").into());
        }
        let color = |value: Color| LinearRgba::from(value).to_vec3().to_array();
        objects.push(json!({
            "name":name.as_str(), "world_from_local":transform.to_matrix().to_cols_array_2d(),
            "positions":attr(Mesh::ATTRIBUTE_POSITION)?, "normals":attr(Mesh::ATTRIBUTE_NORMAL)?,
            "triangles":triangles, "ior":material.ior,
            "transmission":material.specular_transmission, "thickness":material.thickness,
            "reflectance":material.reflectance, "roughness":material.perceptual_roughness,
            "metallic":material.metallic, "base":color(material.base_color), "emission":material.emissive.to_vec3().to_array(),
            "attenuation_color":color(material.attenuation_color), "attenuation_distance":material.attenuation_distance
        }));
    }
    fs::write(
        path,
        serde_json::to_vec(&json!({
            "frame":frame, "dimensions":size.to_array(),"vertical_fov":36.0,
            "world_from_camera":camera.to_matrix().to_cols_array_2d(),"objects":objects
        }))?,
    )?;
    Ok(())
}
