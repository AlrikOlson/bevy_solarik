use super::{CameraRun, Film, Mode, Renderer};
use crate::{Result, SamplingBudget, output};
use bevy::{mesh::VertexAttributeValues, prelude::*};
use serde_json::{Value, json};
use solarik_reference::{
    device_allocation,
    scene::{Subject, actor, kitchen, mirrors, studio, sun_fence},
};
use std::{
    fs,
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};

const FRAMES: u32 = 121;
const KITCHEN_POSES: [(&str, u32); 4] =
    [("front", 0), ("slide", 31), ("return", 68), ("inside", 120)];

const ACTOR_POSES: [(&str, u32); 4] = [
    ("rest", 0),
    ("expression", 30),
    ("sleeve", 60),
    ("both", 90),
];
fn poses(subject: Subject) -> &'static [(&'static str, u32); 4] {
    if subject == Subject::Mirrors {
        &[
            ("rest", 0),
            ("parallel", 30),
            ("tilted", 60),
            ("return", 120),
        ]
    } else if subject == Subject::Kitchen {
        &KITCHEN_POSES
    } else if matches!(subject, Subject::Studio | Subject::StudioOpaque) {
        &studio::POSES
    } else if subject == Subject::SunFence {
        &sun_fence::POSES
    } else {
        &ACTOR_POSES
    }
}

/// Export the frozen poses independently of GPU or camera pipeline readiness.
pub(crate) fn export_poses(subject: Subject, size: UVec2, out: &Path) -> Result<()> {
    let mut world = World::new();
    world.init_resource::<Assets<Mesh>>();
    world.init_resource::<Assets<StandardMaterial>>();
    if subject == Subject::Arcade {
        use solarik_reference::scene::arcade;
        world.insert_resource(arcade::Detail::Exact);
        solarik_reference::scene::setup(&mut world, subject)?;
        let mut frames = Vec::new();
        for frame in 0..120 {
            let camera = arcade::camera(frame);
            arcade::move_shutter(&mut world, frame);
            let shutter = world
                .query_filtered::<&Transform, With<arcade::Shutter>>()
                .single(&world)?;
            frames.push(
                json!({"frame":frame, "world_from_camera":camera.to_matrix().to_cols_array_2d(),
                "world_from_local":{"Moving shutter":shutter.to_matrix().to_cols_array_2d()}}),
            );
            if frame == 0 {
                export_scene(
                    &mut world,
                    subject,
                    camera,
                    size,
                    frame,
                    &out.join("scene-exact.json"),
                )?;
            }
        }
        fs::write(out.join("trajectory.json"), serde_json::to_vec(&frames)?)?;
        return Ok(());
    }
    if subject != Subject::Kitchen {
        world.init_resource::<Assets<AnimationClip>>();
        world.init_resource::<Assets<AnimationGraph>>();
        world.init_resource::<Assets<bevy::mesh::skinning::SkinnedMeshInverseBindposes>>();
    }
    solarik_reference::scene::setup(&mut world, subject)?;
    let mut trajectory = Vec::new();
    let mut deformation = matches!(subject, Subject::Actor | Subject::ActorBaked)
        .then(|| fs::File::create(out.join("actor-vertices.f32le")).map(BufWriter::new))
        .transpose()?;
    for frame in 0..FRAMES {
        let camera = apply_pose(&mut world, subject, frame)?;
        if let Some(deformation) = &mut deformation {
            for mesh in actor::control(&world, actor::pose_time(frame))? {
                for attribute in [Mesh::ATTRIBUTE_POSITION, Mesh::ATTRIBUTE_NORMAL] {
                    let values = mesh
                        .attribute(attribute)
                        .and_then(VertexAttributeValues::as_float3)
                        .ok_or("actor control needs float3 positions and normals")?;
                    for value in values.iter().flatten() {
                        deformation.write_all(&value.to_le_bytes())?;
                    }
                }
            }
        }
        let transforms: serde_json::Map<_, _> = world
            .query::<(&Name, &Transform)>()
            .iter(&world)
            .filter(|(name, _)| {
                subject == Subject::Mirrors
                    || matches!(name.as_str(), "Tumbler" | "Water" | "Copper spoon")
            })
            .map(|(name, transform)| {
                (
                    name.to_string(),
                    json!(transform.to_matrix().to_cols_array_2d()),
                )
            })
            .collect();
        let mut record = json!({"frame":frame, "world_from_camera":camera.to_matrix().to_cols_array_2d(),
                               "world_from_local":transforms});
        if subject == Subject::Mirrors {
            let (eye, target, _) = mirrors::camera(frame, true);
            let other = Transform::from_translation(eye).looking_at(target, Vec3::Y);
            record["world_from_cameras"] = json!([
                camera.to_matrix().to_cols_array_2d(),
                other.to_matrix().to_cols_array_2d()
            ]);
        }
        trajectory.push(record);
        if let Some(&(name, _)) = poses(subject).iter().find(|&&(_, pose)| pose == frame) {
            export_scene(
                &mut world,
                subject,
                camera,
                size,
                frame,
                &out.join(format!("scene-{name}.json")),
            )?;
        }
    }
    if let Some(mut writer) = deformation {
        writer.flush()?;
    }
    fs::write(
        out.join("trajectory.json"),
        serde_json::to_vec(&trajectory)?,
    )?;
    Ok(())
}

fn apply_pose(world: &mut World, subject: Subject, frame: u32) -> Result<Transform> {
    if matches!(subject, Subject::Studio | Subject::StudioOpaque) {
        studio::animate(world, frame)?;
        let (eye, target, _) = studio::camera();
        return Ok(Transform::from_translation(eye).looking_at(target, Vec3::Y));
    }
    if subject == Subject::SunFence {
        sun_fence::animate(world, frame)?;
        let (eye, target, _) = sun_fence::camera();
        return Ok(Transform::from_translation(eye).looking_at(target, Vec3::Y));
    }
    if subject == Subject::Mirrors {
        mirrors::animate(world, frame);
        let (eye, target, _) = mirrors::camera(frame, false);
        return Ok(Transform::from_translation(eye).looking_at(target, Vec3::Y));
    }
    if subject != Subject::Kitchen {
        actor::seek(world, actor::pose_time(frame))?;
        return Ok(actor::camera_pose(frame));
    }
    let phase = frame as f32 / (FRAMES - 1) as f32;
    let (eye, look, _) = kitchen::camera(phase);
    kitchen::set_pose(world, phase);
    Ok(Transform::from_translation(eye).looking_at(look, Vec3::Y))
}

/// What one `--replay` run records.
#[derive(Clone, Copy)]
pub(crate) struct ReplayRequest<'a> {
    pub size: UVec2,
    pub seeds: &'a [u32],
    pub budget: SamplingBudget,
    pub reference_spp: std::num::NonZeroU32,
    /// Also encode the first trajectory as MP4 and WebM.
    pub video: bool,
    /// Also save every frame of the first trajectory as linear EXR.
    pub frames: bool,
}

/// One pass over the replay frames.
struct Trajectory<'a> {
    seed: u32,
    /// Reference samples per frame; 1 for the realtime renderer.
    spp: u32,
    /// Empty for the first trajectory, otherwise `-{seed}`.
    suffix: String,
    /// Directory for each frame's display image when encoding video.
    video_frames: Option<&'a Path>,
    /// Directory for each frame's linear image.
    linear_frames: Option<&'a Path>,
}

impl Renderer {
    fn replay_pose(&mut self, run: &CameraRun, frame: u32) -> Result<Transform> {
        let world = self.app.world_mut();
        let transform = apply_pose(world, run.subject, frame)?;
        world.entity_mut(run.camera).insert(transform);
        Ok(transform)
    }

    fn trajectory(
        &mut self,
        run: &CameraRun,
        pass: &Trajectory<'_>,
        out: &Path,
        captures: &mut Vec<(String, Film)>,
    ) -> Result<Value> {
        let (seed, spp, suffix, video_frames, linear_frames) = (
            pass.seed,
            pass.spp,
            pass.suffix.as_str(),
            pass.video_frames,
            pass.linear_frames,
        );
        let mut frames = Vec::new();
        let mut times = Vec::new();
        let mut peak_bytes = 0;
        let mut memory_source = None;
        let mut images = Vec::new();
        let mut previous = 0;
        let inspect_actor = self
            .app
            .world()
            .get::<Camera>(run.camera)
            .and_then(Camera::physical_target_size)
            == Some(UVec2::new(320, 180))
            && matches!(run.subject, Subject::Actor | Subject::ActorBaked);
        self.app
            .world_mut()
            .entity_mut(run.camera)
            .insert(bevy_solarik::SolarikSamplingSeed(seed));
        for frame in 0..FRAMES {
            let start = Instant::now();
            self.replay_pose(run, frame)?;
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
            let optics = if run.mode == Mode::Realtime && run.subject == Subject::Kitchen {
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
            let mut record = json!({"frame":frame, "completed":count, "frame_ms":ms,
                "optical_shading_cell_width":optics.map(|v| v.0), "optical_separate_passes":optics.map(|v| v.1), "device_bytes":bytes, "lighting_gpu_ms":passes[0], "primary_gpu_ms":passes[1]});
            if run.subject == Subject::Actor {
                let stats = self
                    .app
                    .sub_app(bevy::render::RenderApp)
                    .world()
                    .resource::<bevy_solarik::scene::graphics_debug::PoseBuildStats>();
                record["pose_builds"] = json!({"refits":stats.refits,"rebuilds":stats.rebuilds,"submissions":stats.submissions,"uploaded_bytes":stats.uploaded_bytes});
            }
            if inspect_actor
                && run.subject == Subject::Actor
                && matches!(frame, 0 | 30 | 51 | 52 | 53 | 60 | 71 | 72 | 73 | 90 | 120)
            {
                let exact = self.check_actor_vertices(frame)?;
                record["geometry"] = exact;
                if run.mode == Mode::Realtime && suffix.is_empty() {
                    self.save_actor_motion(run, &out.join(format!("depth-motion-{frame}.bin")))?;
                    for t in [frame.saturating_sub(1), frame] {
                        let path = out.join(format!("actor-control-{t}.json"));
                        if !path.exists() {
                            export_scene(
                                self.app.world_mut(),
                                run.subject,
                                actor::camera_pose(t),
                                UVec2::new(320, 180),
                                t,
                                &path,
                            )?;
                        }
                    }
                }
            }
            if let Some(directory) = video_frames {
                let size = self
                    .app
                    .world()
                    .get::<Camera>(run.camera)
                    .and_then(Camera::physical_target_size)
                    .ok_or("camera lost its target size")?;
                output::write_png(
                    &directory.join(solarik_reference::media::frame_file(frame)),
                    size,
                    png::ColorType::Rgba,
                    &self.display_frame(run)?,
                )?;
            }
            if let Some(directory) = linear_frames {
                let size = self
                    .app
                    .world()
                    .get::<Camera>(run.camera)
                    .and_then(Camera::physical_target_size)
                    .ok_or("camera lost its target size")?;
                output::write_linear(
                    &directory.join(format!("frame-{frame:03}.exr")),
                    size,
                    &self.linear_frame(run, count)?,
                )?;
            }
            frames.push(record);
            times.push(ms);
            if let Some(&(name, _)) = poses(run.subject).iter().find(|(_, index)| *index == frame) {
                // Retain the actual frame after GPU completion. Files are written
                // only after both independent trajectories in this pair have finished.
                if inspect_actor && suffix.is_empty() && run.mode == Mode::Realtime {
                    self.save_actor_visibility(run, &out.join(format!("visibility-{name}.bin")))?;
                }
                let film = Film {
                    pixels: self.linear_frame(run, count)?,
                    display_rgba: self.display_frame(run)?,
                    frame_ms: vec![ms],
                    lighting_gpu_ms: None,
                    last_realtime: None,
                };
                let stem = format!(
                    "{}-{name}-{}-motion{suffix}",
                    run.subject.name(),
                    run.mode.name()
                );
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

    pub(crate) fn replay(
        &mut self,
        run: &CameraRun,
        request: ReplayRequest<'_>,
        out: &Path,
    ) -> Result<()> {
        let ReplayRequest {
            size,
            seeds,
            budget,
            reference_spp,
            video,
            frames,
        } = request;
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
        let stem = format!("{}-{}", run.subject.name(), run.mode.name());
        let video_frames = out.join(format!("{stem}-video-frames"));
        if video {
            fs::create_dir(&video_frames)?;
        }
        let linear_frames = out.join(format!("{stem}-frames"));
        if frames {
            fs::create_dir(&linear_frames)?;
        }
        // Complete the independent pair before image encoding. Long custom
        // seed lists can reuse the same eight-image working set.
        for pair in seeds.chunks(2) {
            let mut captures = Vec::new();
            for &seed in pair {
                let first = trajectories.is_empty();
                let pass = Trajectory {
                    seed,
                    spp,
                    suffix: if first {
                        String::new()
                    } else {
                        format!("-{seed}")
                    },
                    video_frames: (video && first).then_some(video_frames.as_path()),
                    linear_frames: (frames && first).then_some(linear_frames.as_path()),
                };
                trajectories.push(self.trajectory(run, &pass, out, &mut captures)?);
            }
            for (stem, film) in captures {
                output::save(out, &stem, size, &film)?;
            }
        }
        if video {
            solarik_reference::media::encode_video(&video_frames, 60, &out.join(&stem))?;
            fs::remove_dir_all(&video_frames)?;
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
        for &(name, frame) in poses(run.subject) {
            let camera = self.replay_pose(run, frame)?;
            for &seed in seeds {
                let film = self.measure(run, seed, budget)?;
                let stem = format!("{}-{name}-{}-{seed}", run.subject.name(), run.mode.name());
                output::save(out, &stem, size, &film)?;
                shots.push(json!({"pose": name, "motion_frame": frame, "seed": seed,
                    "image":format!("{stem}.exr"), "measurements":output::statistics(&film)}));
            }
            let scene = out.join(format!("scene-{name}.json"));
            if !scene.exists() {
                export_scene(
                    self.app.world_mut(),
                    run.subject,
                    camera,
                    size,
                    frame,
                    &scene,
                )?;
            }
        }
        let mut motion = trajectories[0].clone();
        motion["trajectories"] = json!(trajectories);
        motion["dimensions"] = json!(size.to_array());
        motion["renderer"] = json!(run.mode.name());
        motion["shots"] = json!(shots);
        if run.subject == Subject::Actor
            && run.mode == Mode::Realtime
            && size == UVec2::new(320, 180)
        {
            motion["replacement"] = self.actor_lifetimes(run)?;
        }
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
pub(super) fn export_scene(
    world: &mut World,
    subject: Subject,
    camera: Transform,
    size: UVec2,
    frame: u32,
    path: &Path,
) -> Result<()> {
    let control = matches!(subject, Subject::Actor | Subject::ActorBaked)
        .then(|| actor::control(world, actor::pose_time(frame)))
        .transpose()?;
    let mut query = world.query::<(
        &Name,
        &Transform,
        &Mesh3d,
        Option<&MeshMaterial3d<StandardMaterial>>,
        Option<&bevy_solarik::scene::collimated::RaytracingMaterial3d>,
    )>();
    let meshes = world.resource::<Assets<Mesh>>();
    let materials = world.resource::<Assets<StandardMaterial>>();
    let mut objects = Vec::<Value>::new();
    for (name, transform, mesh, base, proxy) in query.iter(world) {
        let Some(id) = proxy.map(|p| p.0.id()).or_else(|| base.map(|m| m.id())) else {
            continue;
        };
        let mesh = match (name.as_str(), &control) {
            ("Face", Some(control)) => &control[0],
            ("Right sleeve", Some(control)) => &control[1],
            _ => meshes.get(mesh.id()).ok_or("missing mesh")?,
        };
        let attr = |id| match mesh.attribute(id) {
            Some(VertexAttributeValues::Float32x3(values)) => Ok(values),
            _ => Err("mesh needs Float32x3 positions and normals"),
        };
        let material = materials.get(id).ok_or("missing material")?;
        let indices: Vec<_> = mesh.indices().ok_or("missing triangles")?.iter().collect();
        let (triangles, remainder) = indices.as_chunks::<3>();
        if !remainder.is_empty() {
            return Err(format!("incomplete triangle on {name}").into());
        }
        let color = |value: Color| LinearRgba::from(value).to_vec3().to_array();
        objects.push(json!({
            "name":name.as_str(), "world_from_local":transform.to_matrix().to_cols_array_2d(),
            "positions":attr(Mesh::ATTRIBUTE_POSITION)?, "normals":attr(Mesh::ATTRIBUTE_NORMAL)?,
            "uv":if material.base_color_texture.is_some() || material.emissive_texture.is_some() {
                match mesh.attribute(Mesh::ATTRIBUTE_UV_0) { Some(VertexAttributeValues::Float32x2(uv))=>Some(uv), _=>None }
            } else { None }, "triangles":triangles, "colors":match mesh.attribute(Mesh::ATTRIBUTE_COLOR) {
                Some(VertexAttributeValues::Float32x4(c))=>Some(c),_=>None
            }, "ior":material.ior,
            "transmission":material.specular_transmission, "thickness":material.thickness,
            "reflectance":material.reflectance, "roughness":material.perceptual_roughness,
            "metallic":material.metallic, "base":color(material.base_color), "emission":material.emissive.to_vec3().to_array(),
            "attenuation_color":color(material.attenuation_color), "attenuation_distance":material.attenuation_distance
        }));
    }
    fs::write(
        path,
        serde_json::to_vec(&json!({
            "frame":frame, "dimensions":size.to_array(),"vertical_fov":subject.camera().2,
            "world_from_camera":camera.to_matrix().to_cols_array_2d(),"objects":objects
        }))?,
    )?;
    Ok(())
}
