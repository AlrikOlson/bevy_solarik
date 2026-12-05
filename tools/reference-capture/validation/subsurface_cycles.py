"""Render the subsurface comparison cases in background Blender Cycles.

Reads validation/subsurface_cases.json, the file the capture tool's
`--scene subsurface` cases read, and builds each case without Solarik data:

  Blender --background --factory-startup --python subsurface_cycles.py -- \
      subsurface_cases.json OUTPUT [--samples 4096] [--seeds 17,811]

Cases without a specular layer use the Subsurface Scattering node (Random Walk,
the case IOR, GGX alpha = perceptual roughness squared). Cases with a specular
layer use the Principled BSDF at full subsurface weight, Specular IOR Level 0.5,
whose dielectric F0 follows from the IOR. Both exit through a Lambertian lobe.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import bpy
from mathutils import Matrix, Vector

# Same corner and face order as the capture tool's scene/subsurface.rs.
FACES = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (3, 0, 4, 7), (1, 2, 6, 5)]


def body_corners(width, depth, left, right):
    x, z = width / 2, depth / 2
    return [(-x, 0, -z), (x, 0, -z), (x, 0, z), (-x, 0, z),
            (-x, -left, -z), (x, -right, -z), (x, -right, z), (-x, -left, z)]


def tilted(normal, towards, degrees):
    a = math.radians(degrees)
    return (Vector(normal) * math.cos(a) + Vector(towards) * math.sin(a)).normalized()


def mesh_object(name, vertices, faces, material):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    mesh.materials.append(material)
    return obj


def new_material(name, kind):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    shader = tree.nodes.new(kind)
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(shader.outputs[0], output.inputs["Surface"])
    return material, shader


def subsurface_material(spec, specular):
    m = spec["material"]
    alpha = m["perceptual_roughness"] ** 2
    if specular:
        material, node = new_material("Subsurface", "ShaderNodeBsdfPrincipled")
        node.subsurface_method = "RANDOM_WALK"
        node.inputs["Base Color"].default_value = (*m["base_color"], 1)
        # Principled squares this input to get the GGX alpha.
        node.inputs["Roughness"].default_value = m["perceptual_roughness"]
        # Random Walk takes the IOR input; Subsurface IOR applies only to Random Walk (Skin).
        node.inputs["IOR"].default_value = m["ior"]
        node.inputs["Specular IOR Level"].default_value = 0.5
        node.inputs["Subsurface Weight"].default_value = 1.0
        node.inputs["Subsurface Radius"].default_value = m["mean_free_path_m"]
        node.inputs["Subsurface Scale"].default_value = 1.0
        node.inputs["Subsurface Anisotropy"].default_value = m["anisotropy"]
    else:
        material, node = new_material("Subsurface", "ShaderNodeSubsurfaceScattering")
        node.falloff = "RANDOM_WALK"
        node.inputs["Color"].default_value = (*m["base_color"], 1)
        node.inputs["Scale"].default_value = 1.0
        node.inputs["Radius"].default_value = m["mean_free_path_m"]
        node.inputs["IOR"].default_value = m["ior"]
        # This node passes its roughness input through as the GGX alpha.
        node.inputs["Roughness"].default_value = alpha
        node.inputs["Anisotropy"].default_value = m["anisotropy"]
    return material


def camera_matrix(eye, target):
    """Bevy's Transform::looking_at(target, +Y): columns right, up, back, eye."""
    eye, target = Vector(eye), Vector(target)
    back = (eye - target).normalized()
    right = Vector((0, 1, 0)).cross(back).normalized()
    up = back.cross(right)
    matrix = Matrix((right, up, back)).transposed().to_4x4()
    matrix.translation = eye
    return matrix


def build(spec, case):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    body = spec[case["body"]]
    if case["body"] == "slab":
        corners = body_corners(body["width_m"], body["depth_m"], body["thickness_m"], body["thickness_m"])
        to_light = tilted((0, 1, 0), (-1, 0, 0), spec["edge_light"]["angle_from_normal_degrees"])
    else:
        corners = body_corners(body["width_m"], body["depth_m"], body["thin_end_m"], body["thick_end_m"])
        to_light = tilted((0, -1, 0), (0, 0, 1), spec["back_light"]["angle_from_normal_degrees"])
    mesh_object("Subsurface body", corners, FACES, subsurface_material(spec, case["specular"]))
    if case["body"] == "slab":
        light = spec["edge_light"]
        height = light["occluder_height_m"]
        edge = -height * math.tan(math.radians(light["angle_from_normal_degrees"]))
        half = (0.5, light["occluder_thickness_m"] / 2, 0.6)
        centre = (edge - 0.5, height, 0.0)
        plate = [(centre[0] + sx * half[0], centre[1] + sy * half[1], centre[2] + sz * half[2])
                 for sy in (1, -1) for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        black, node = new_material("Black", "ShaderNodeBsdfDiffuse")
        node.inputs["Color"].default_value = (0, 0, 0, 1)
        mesh_object("Shadow plate", plate, FACES, black)
    sun_data = bpy.data.lights.new("Sun", "SUN")
    sun_data.energy = spec["sun_illuminance_lux"]
    sun_data.angle = 0.0
    sun = bpy.data.objects.new("Sun", sun_data)
    bpy.context.collection.objects.link(sun)
    sun.rotation_euler = to_light.to_track_quat("Z", "Y").to_euler()
    data = bpy.data.cameras.new("Camera")
    camera = bpy.data.objects.new("Camera", data)
    scene.collection.objects.link(camera)
    sign = 1 if case["view"] == "above" else -1
    camera.matrix_world = camera_matrix((0, sign * spec["camera_distance_m"], 1e-4), (0, 0, 0))
    data.sensor_fit = "VERTICAL"
    data.lens = data.sensor_height / (2 * math.tan(math.radians(spec["vertical_fov_degrees"]) / 2))
    data.clip_start = 0.001
    scene.camera = camera
    return scene


def configure(scene, spec, samples, device):
    scene.render.engine = "CYCLES"
    devices = ["CPU"]
    if device == "METAL":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "METAL"
        prefs.refresh_devices()
        devices = []
        for dev in prefs.devices:
            dev.use = dev.type == "METAL"
            if dev.use:
                devices.append(dev.name)
        if not devices:
            raise RuntimeError("Cycles has no Metal compute device")
        scene.cycles.device = "GPU"
    scene.render.resolution_x, scene.render.resolution_y = spec["dimensions"]
    scene.render.resolution_percentage = 100
    scene.cycles.samples = samples
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.max_bounces = 32
    scene.cycles.diffuse_bounces = 32
    scene.cycles.glossy_bounces = 32
    scene.cycles.transmission_bounces = 32
    scene.cycles.sample_clamp_direct = 0
    scene.cycles.sample_clamp_indirect = 0
    scene.cycles.blur_glossy = 0
    scene.cycles.light_sampling_threshold = 0
    scene.cycles.pixel_filter_type = "BOX"
    scene.cycles.filter_width = 1.0
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "Standard"
    return devices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--seeds", default="17,811")
    parser.add_argument("--device", choices=["METAL", "CPU"], default="METAL")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if not bpy.app.background:
        raise RuntimeError("Launch Blender with --background")
    if args.output.exists():
        raise FileExistsError(args.output)
    spec = json.loads(args.spec.read_text())
    seeds = [int(s) for s in args.seeds.split(",")]
    args.output.mkdir(parents=True)
    images = []
    for case in spec["cases"]:
        for seed in seeds:
            scene = build(spec, case)
            devices = configure(scene, spec, args.samples, args.device)
            scene.cycles.seed = seed
            stem = f"{case['name']}-cycles-{seed}"
            scene.render.filepath = str((args.output / f"{stem}.exr").resolve())
            start = time.perf_counter()
            bpy.ops.render.render(write_still=True)
            images.append({"file": f"{stem}.exr", "scene": case["name"], "seed": seed,
                           "seconds_including_setup_and_write": time.perf_counter() - start})
            print(f"Rendered {stem}", flush=True)
    (args.output / "manifest.json").write_text(json.dumps({
        "renderer": "Blender Cycles", "version": bpy.app.version_string, "devices": devices,
        "samples": args.samples, "seeds": seeds, "dimensions": spec["dimensions"],
        "spec": spec, "images": images,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
