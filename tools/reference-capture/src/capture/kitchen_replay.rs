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

    pub(crate) fn kitchen_replay(
        &mut self,
        run: &CameraRun,
        size: UVec2,
        seeds: &[u32],
        budget: SamplingBudget,
        out: &Path,
    ) -> Result<()> {
        let mut frames = Vec::new();
        let mut times = Vec::new();
        let mut peak_bytes = 0;
        let mut memory_source = None;
        let mut moving = Vec::new();
        let mut previous = self
            .sample_count(run)
            .ok_or("missing warm camera receipt")?;
        for frame in 0..FRAMES {
            let start = Instant::now();
            self.kitchen_pose(run.camera, frame);
            if run.mode == Mode::Realtime {
                run.coverage
                    .prepare_frame(&mut self.app.world_mut().entity_mut(run.camera), frame);
            }
            self.frame()?;
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            let count = self
                .sample_count(run)
                .ok_or("camera stopped reporting completed work")?;
            if count == 0 || (run.mode == Mode::Realtime && count != previous + 1) {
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
            frames.push(
                json!({"frame":frame, "completed":count, "frame_ms":ms, "device_bytes":bytes}),
            );
            times.push(ms);
            if let Some(&(name, _)) = POSES.iter().find(|(_, index)| *index == frame) {
                // Read the actual moving frame after queue completion. Encoding
                // waits until the clock has stopped on the entire trajectory.
                let film = Film {
                    pixels: self.linear_frame(run, count)?,
                    display_rgba: self.display_frame(run)?,
                    frame_ms: vec![ms],
                    lighting_gpu_ms: None,
                    last_realtime: None,
                };
                moving.push((name, film));
            }
        }
        times.sort_by(f64::total_cmp);
        let quantile = |p: f64| times[(p * FRAMES as f64).ceil() as usize - 1];
        for (name, film) in moving {
            let stem = format!("kitchen-{name}-{}-motion", run.mode.name());
            output::save(out, &stem, size, &film)?;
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
        let motion = json!({
            "dimensions": size.to_array(), "frames":frames, "shots":shots,
            "warmup_frame_ms": run.warmup_frame_ms,
            "motion_images":POSES.map(|(name, frame)|json!({"frame":frame, "image":format!("kitchen-{name}-{}-motion.exr",run.mode.name())})),
            "timing":"Game transforms, Bevy update, rendering and GPU queue completion into an offscreen image. Memory queries and image readback are outside the timer.",
            "renderer":run.mode.name(), "frame_ms_p50":quantile(0.50), "frame_ms_p95":quantile(0.95), "frame_ms_p99":quantile(0.99),
            "peak_device_bytes": memory_source.map(|_|peak_bytes), "memory_source":memory_source,
            "realtime_budget_ms": match (run.mode, size.x, size.y) {
                (Mode::Realtime,1280,720) => Some(1000.0/30.0), (Mode::Realtime,1920,1080) => Some(1000.0/60.0), _ => None
            },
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
