"""Render an exported Solarik scene pose in background Cycles, in linear RGB."""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import bpy
from mathutils import Matrix, Vector


def material(name, shader_kind, output="Surface"):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    shader = tree.nodes.new(shader_kind)
    end = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(shader.outputs[0], end.inputs[output])
    return mat, shader


def mesh_object(name, vertices, faces, mat):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    mesh.materials.append(mat)
    return obj


def diffuse_or_metal(item):
    if max(item["emission"]) > 0:
        mat, node = material(item["name"], "ShaderNodeEmission")
        node.inputs["Color"].default_value = (*item["emission"], 1)
    else:
        mat, node = material(item["name"], "ShaderNodeBsdfPrincipled")
        node.inputs["Base Color"].default_value = (*item["base"], 1)
        node.inputs["Roughness"].default_value = item["roughness"]
        node.inputs["Metallic"].default_value = item["metallic"]
        if item.get("colors"):
            tree = mat.node_tree
            colors = tree.nodes.new("ShaderNodeVertexColor")
            colors.layer_name = "Color"
            mixed = tree.nodes.new("ShaderNodeMixRGB")
            mixed.blend_type = "MULTIPLY"
            mixed.inputs[0].default_value = 1
            mixed.inputs[1].default_value = (*item["base"], 1)
            tree.links.new(colors.outputs["Color"], mixed.inputs[2])
            tree.links.new(mixed.outputs[0], node.inputs["Base Color"])
    return mat


def smooth(obj, normals):
    # Shade with the exported vertex normals, as the renderer bends light with them.
    for poly in obj.data.polygons:
        poly.use_smooth = True
    obj.data.normals_split_custom_set_from_vertices(normals)


def glass(name, ior):
    mat, node = material(name, "ShaderNodeBsdfGlass")
    node.inputs["Roughness"].default_value = 0
    node.inputs["IOR"].default_value = ior
    return mat, node


def volume(item, verts, faces, normals):
    # Let Cycles integrate its own homogeneous volume. Keep these null boundaries
    # 20 micrometres inside the optical mesh so the two intersections are distinct.
    sigma = [-math.log(c) / item["attenuation_distance"] for c in item["attenuation_color"]]
    density = max(sigma)
    if density == 0:
        return
    mat, shader = material(item["name"] + " absorption", "ShaderNodeVolumeAbsorption", "Volume")
    shader.inputs["Density"].default_value = density
    shader.inputs["Color"].default_value = (*(1 - s / density for s in sigma), 1)
    mesh_object(mat.name, [p - 0.000020 * n for p, n in zip(verts, normals)], faces, mat)


def build(data, no_media=False):
    water = next((it for it in data["objects"] if it["name"] == "Water"), None)
    mirrors = any(it["name"] == "Rear mirror" for it in data["objects"])
    if water:
        water_matrix = Matrix(water["world_from_local"]).transposed()
        top = max((water_matrix @ Vector(v)).y for v in water["positions"])
        radius = max(v[0] for v in water["positions"])
    for item in data["objects"]:
        if no_media and item["transmission"]:
            continue
        frame = Matrix(item["world_from_local"]).transposed()
        normal_matrix = frame.to_3x3().inverted().transposed()
        verts = [frame @ Vector(v) for v in item["positions"]]
        normals = [(normal_matrix @ Vector(n)).normalized() for n in item["normals"]]
        faces = item["triangles"]
        if not item["transmission"]:
            moving_part = mirrors or (item["name"] in ("Face", "Right sleeve", "Moving shutter") and water is None)
            if moving_part:
                verts, normals = item["positions"], item["normals"]
            obj = mesh_object(item["name"], verts, faces, diffuse_or_metal(item))
            if moving_part:
                obj.matrix_world = frame
            if item.get("colors"):
                layer = obj.data.color_attributes.new(name="Color", type="FLOAT_COLOR", domain="POINT")
                for entry, rgba in zip(layer.data, item["colors"]):
                    entry.color = rgba
            if not water or item["name"] == "Copper spoon":
                smooth(obj, normals)
            continue
        volume(item, verts, faces, normals)
        dry, _ = glass(item["name"], item["ior"])
        if item["name"] == "Water":
            # The wet inside wall of the cup supplies the glass/water contact.
            surface = [f for f in faces if all(abs(verts[i].y - top) < 1e-6 for i in f)]
            smooth(mesh_object("Water surface", verts, surface, dry), normals)
            continue
        obj = mesh_object("Tumbler interfaces", verts, faces, dry)
        smooth(obj, normals)
        wet, node = glass("Inside of tumbler", item["ior"] / water["ior"])
        obj.data.materials.append(wet)
        # This inner wall spans the waterline while the level rises. Position is
        # evaluated at the actual intersection, independently of the triangle split.
        tree = wet.node_tree
        geom = tree.nodes.new("ShaderNodeNewGeometry")
        xyz = tree.nodes.new("ShaderNodeSeparateXYZ")
        tree.links.new(geom.outputs["Position"], xyz.inputs[0])
        above = tree.nodes.new("ShaderNodeMath")
        above.operation = "GREATER_THAN"
        tree.links.new(xyz.outputs["Y"], above.inputs[0])
        above.inputs[1].default_value = top
        ratio = tree.nodes.new("ShaderNodeMath")
        ratio.operation = "MULTIPLY_ADD"
        tree.links.new(above.outputs[0], ratio.inputs[0])
        ratio.inputs[1].default_value = item["ior"] * (1 - 1 / water["ior"])
        ratio.inputs[2].default_value = item["ior"] / water["ior"]
        tree.links.new(ratio.outputs[0], node.inputs["IOR"])
        for polygon, face in zip(obj.data.polygons, faces):
            local = [item["positions"][i] for i in face]
            if all(v[1] >= 0.0059 and math.hypot(v[0], v[2]) <= radius + 1e-6 for v in local):
                polygon.material_index = 1


def painted_prop(data, pose, omit_leaf=False, leaf_guide=False):
    # Consume the game UVs and the authored level-zero texels. Cycles integrates the coverage independently.
    suffix = pose.stem.split("-")[-1]
    for name, asset in (("Face", "paint"), ("Cutout leaf", "leaf")):
        item = next(item for item in data["objects"] if item["name"] == name)
        obj = bpy.data.objects[name]
        uv = obj.data.uv_layers.new(name="Game UV")
        for loop in obj.data.loops:
            u, v = item["uv"][loop.vertex_index]
            uv.data[loop.index].uv = (u, 1 - v)
        mat, shader = material(name + " texture", "ShaderNodeBsdfPrincipled")
        tree = mat.node_tree
        tex = tree.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(pose.with_name(f"{asset}-{suffix}.png")))
        tex.image.alpha_mode = "CHANNEL_PACKED"
        tex.extension = "EXTEND"
        tex.interpolation = "Linear"
        tree.links.new(tex.outputs["Color"], shader.inputs["Base Color"])
        shader.inputs["Roughness"].default_value = item["roughness"]
        if name == "Face":
            tree.links.new(tex.outputs["Color"], shader.inputs["Emission Color"])
            shader.inputs["Emission Strength"].default_value = item["emission"][0]
        else:
            cutoff = tree.nodes.new("ShaderNodeMath")
            cutoff.operation = "GREATER_THAN"
            tree.links.new(tex.outputs["Alpha"], cutoff.inputs[0])
            cutoff.inputs[1].default_value = 0.5
            mix = tree.nodes.new("ShaderNodeMixShader")
            tree.links.new(cutoff.outputs[0], mix.inputs[0])
            tree.links.new(tree.nodes.new("ShaderNodeBsdfTransparent").outputs[0], mix.inputs[1])
            leaf_surface = shader
            if leaf_guide:
                leaf_surface = tree.nodes.new("ShaderNodeEmission")
                leaf_surface.inputs["Color"].default_value = (0, 0, 1, 1)
                leaf_surface.inputs["Strength"].default_value = 4
            tree.links.new(leaf_surface.outputs[0], mix.inputs[2])
            end = next(n for n in tree.nodes if n.type == "OUTPUT_MATERIAL")
            tree.links.new(mix.outputs[0], end.inputs["Surface"])
            obj.hide_render = omit_leaf
        obj.data.materials[0] = mat


def material_replay(args, scene, data, devices):
    import numpy as np

    # Keep the unused library in the authoring scene, just as the game holds its assets.
    def load_library(first, count, source):
        for index in range(first, first + count):
            name = f"Library paint {index}"
            image = bpy.data.images.new(name, width=64, height=64, alpha=True)
            source[0:2] = (index & 255, index >> 8)
            image.pixels.foreach_set(source.astype(np.float32) / 255.0)
            mat = bpy.data.materials.new(name)
            mat.use_nodes = True
            tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
            tex.image = image
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            mat.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
            mat.use_fake_user = True

    poses = {f: json.loads(args.pose.with_name(f"pose-{f:03}.json").read_text()) for f in (23, 180)}
    far = Matrix(poses[23]["world_from_camera"]).transposed()
    near = Matrix(poses[180]["world_from_camera"]).transposed()
    far_target, near_target = Vector((0.01, 1.00, -0.02)), Vector((-0.025, 1.24, 0.0))
    paint = bpy.data.materials["Face texture"].node_tree.nodes.get("Image Texture")
    images = {f: bpy.data.images.load(str(args.pose.with_name(f"paint-{f:03}.png")), check_existing=True)
              for f in (23, 55)}
    y, x = np.indices((64, 64))
    pattern = (x // 3 + y // 7) % 2 == 0
    source = np.where(pattern[..., None], [236, 106, 31, 255], [135, 44, 17, 255]).astype(np.uint8).ravel()
    scene.render.use_persistent_data = True
    cameras = [scene.camera]
    frames = []
    library = 0
    allocation = metal_allocation(args.device)
    bpy.ops.render.render()
    for f in range(242):
        start = time.perf_counter()
        if 16 <= f < 56:
            count = min(128, 5001 - library)
            load_library(library, count, source)
            library += count
        if f == 121:
            second = cameras[0].copy()
            scene.collection.objects.link(second)
            cameras.append(second)
        t = 0 if f < 24 else (f - 24) / 32 if f < 56 else 1 if f < 95 else (121 - f) / 26 if f < 121 else min((f - 121) / 32, 1)
        eye = far.translation.lerp(near.translation, t)
        target = far_target.lerp(near_target, t)
        back = (eye - target).normalized()
        right = Vector((0, 1, 0)).cross(back).normalized()
        matrix = Matrix((right, back.cross(right), back)).transposed().to_4x4()
        matrix.translation = eye
        if f in (24, 121):
            paint.image = images[55 if f == 24 else 23]
        scene.cycles.seed = args.seed + f
        for camera in cameras:
            camera.matrix_world = matrix
            scene.camera = camera
            bpy.ops.render.render()
        frames.append({"frame": f, "views": len(cameras), "library": library,
                       "ms": 1000 * (time.perf_counter() - start), "gpu_bytes": allocation()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "renderer": "Blender Cycles", "version": bpy.app.version_string, "seed": args.seed,
        "dimensions": [scene.render.resolution_x, scene.render.resolution_y],
        "samples": args.samples, "devices": devices, "frames": frames,
    }))


def metal_allocation(device):
    """MTLDevice.currentAllocatedSize for this Blender process on the matched single-GPU Mac."""
    if device != "METAL" or sys.platform != "darwin":
        return lambda: None
    import ctypes as ct
    import ctypes.util
    metal = ct.CDLL(ct.util.find_library("Metal"))
    objc = ct.CDLL(ct.util.find_library("objc"))
    metal.MTLCreateSystemDefaultDevice.restype = ct.c_void_p
    gpu = metal.MTLCreateSystemDefaultDevice()
    objc.sel_registerName.argtypes = [ct.c_char_p]
    objc.sel_registerName.restype = ct.c_void_p
    selector = objc.sel_registerName(b"currentAllocatedSize")
    objc.objc_msgSend.argtypes = [ct.c_void_p, ct.c_void_p]
    objc.objc_msgSend.restype = ct.c_uint64
    return lambda: objc.objc_msgSend(gpu, selector)


def actor_motion(trajectory, frame_count):
    import numpy as np

    parts = [bpy.data.objects[name].data for name in ("Face", "Right sleeve")]
    floats_per_frame = 6 * sum(len(mesh.vertices) for mesh in parts)
    vertices = np.fromfile(trajectory.with_name("actor-vertices.f32le"), dtype="<f4")
    vertices = vertices.reshape(frame_count, floats_per_frame)

    def apply(record):
        data = vertices[record["frame"]]
        offset = 0
        for mesh in parts:
            n = 3 * len(mesh.vertices)
            mesh.vertices.foreach_set("co", data[offset:offset+n])
            mesh.normals_split_custom_set_from_vertices(data[offset+n:offset+2*n].reshape(-1, 3))
            mesh.update()
            offset += 2 * n
    return apply


def kitchen_motion(water, frames):
    top = max(v[1] for v in water["positions"])
    wet_tree = bpy.data.materials["Inside of tumbler"].node_tree
    level = next(n for n in wet_tree.nodes if n.type == "MATH" and n.operation == "GREATER_THAN")
    objects = {
        "Tumbler": ["Tumbler interfaces", "Tumbler absorption"],
        "Water": ["Water surface", "Water absorption"],
        "Copper spoon": ["Copper spoon"],
    }
    front_inverse = {name: Matrix(frame).transposed().inverted()
                     for name, frame in frames[0]["world_from_local"].items()}
    def apply(record):
        for name, transform in record["world_from_local"].items():
            current = Matrix(transform).transposed()
            move = current @ front_inverse[name]
            for part in objects[name]:
                bpy.data.objects[part].matrix_world = move
            if name == "Water":
                level.inputs[1].default_value = (current @ Vector((0, top, 0))).y
    return apply


def render_motion(args, data, scene, devices):
    frames = json.loads(args.trajectory.read_text())
    arcade = any(i["name"] == "Moving shutter" for i in data["objects"])
    expected = 120 if arcade else 121
    if [f["frame"] for f in frames] != list(range(expected)):
        raise ValueError(f"expected all {expected} authored game poses")
    mirror_room = "world_from_cameras" in frames[0]
    cameras = [scene.camera]
    if mirror_room:
        other = scene.camera.copy()
        scene.collection.objects.link(other)
        cameras.append(other)
        objects = {obj["name"]: bpy.data.objects[obj["name"]] for obj in data["objects"]}
        def apply(record):
            for name, obj in objects.items():
                obj.matrix_world = Matrix(record["world_from_local"][name]).transposed()
        samples = ()
    elif arcade:
        shutter = bpy.data.objects["Moving shutter"]
        def apply(record):
            shutter.matrix_world = Matrix(record["world_from_local"]["Moving shutter"]).transposed()
        samples = (0, 42, 55, 75, 101, 119)
    else:
        water = next((i for i in data["objects"] if i["name"] == "Water"), None)
        apply = kitchen_motion(water, frames) if water else actor_motion(args.trajectory, len(frames))
        samples = (0, 31, 68, 120) if water else (0, 30, 60, 90)
    scene.render.use_persistent_data = True
    args.output.mkdir(parents=True)
    allocated = metal_allocation(args.device)
    start = time.perf_counter()
    for camera in cameras:
        scene.camera = camera
        bpy.ops.render.render(write_still=False)
    warm_ms = 1000 * (time.perf_counter() - start)
    measured = []
    for record in frames:
        start = time.perf_counter()
        frame = record["frame"]
        apply(record)
        scene.cycles.seed = args.seed + frame
        poses = record.get("world_from_cameras", [record["world_from_camera"]])
        for camera, pose in zip(cameras, poses, strict=True):
            camera.matrix_world = Matrix(pose).transposed()
            scene.camera = camera
            bpy.ops.render.render(write_still=False)
        elapsed = (time.perf_counter() - start) * 1000
        measured.append({"frame": frame, "frame_ms": elapsed, "device_bytes": allocated()})
        if frame in samples:
            bpy.data.images["Render Result"].save_render(str((args.output / f"frame-{frame}.exr").resolve()))
    times = sorted(f["frame_ms"] for f in measured)
    memory = [f["device_bytes"] for f in measured if f["device_bytes"] is not None]
    (args.output / "motion-cycles.json").write_text(json.dumps({
        "renderer": "Blender Cycles", "version": bpy.app.version_string, "devices": devices,
        "samples_per_frame": args.samples, "seed": args.seed,
        "dimensions": [scene.render.resolution_x, scene.render.resolution_y],
        "views": len(cameras), "warmup_frame_ms": warm_ms, "frames": measured, "peak_device_bytes": max(memory, default=None),
        "frame_ms_p50": times[math.ceil(len(times)*.50)-1], "frame_ms_p95": times[math.ceil(len(times)*.95)-1],
        "frame_ms_p99": times[math.ceil(len(times)*.99)-1],
        "timing": "Pose edit, dependency graph update, scene synchronization, and completed Cycles image. Persistent data on. Memory queries and EXR writes excluded.",
    }, indent=2) + "\n")


def render_live_edits(args, data, scene, devices):
    """Replay the game edits and render every active camera to completion."""
    objects = bpy.data.objects
    key = objects["Key light"]
    initial_key = next(obj for obj in data["objects"] if obj["name"] == "Key light")
    far_offset = Vector((-60, 40, 35)) - Vector(initial_key["world_from_local"][3][:3])
    paints = []
    for name in ("Face", "Nose"):
        nodes = objects[name].active_material.node_tree.nodes
        mix = next((node for node in nodes if node.type == "MIX_RGB"), None)
        pin = mix.inputs[1] if mix else next(n for n in nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"]
        paints.append((pin, tuple(pin.default_value)))
    scene.render.use_persistent_data = True
    args.output.mkdir(parents=True)
    allocated = metal_allocation(args.device)
    cameras = [scene.camera]
    start = time.perf_counter()
    bpy.ops.render.render(write_still=False)
    warm_ms = 1000 * (time.perf_counter() - start)
    measured = []
    for frame in range(242):
        start = time.perf_counter()
        if frame == 121:
            camera = cameras[0].copy()
            scene.collection.objects.link(camera)
            cameras.append(camera)
        if frame in (24, 121, 110, 228):
            for pin, original in paints:
                pin.default_value = (0.015, 0.05, 0.95, 1) if frame in (24, 121) else original
        if frame in (48, 64, 146, 170):
            objects["Face"].hide_render = frame in (48, 146)
        if frame in (80, 96, 192, 211):
            key.location = far_offset if frame in (80, 192) else (0, 0, 0)
        scene.cycles.seed = args.seed + frame
        for camera in cameras:
            scene.camera = camera
            bpy.ops.render.render(write_still=False)
        ms = 1000 * (time.perf_counter() - start)
        measured.append({"frame": frame, "views": len(cameras), "ms": ms, "bytes": allocated()})
    (args.output / "frames.json").write_text(json.dumps({
        "renderer": "Blender Cycles", "version": bpy.app.version_string, "devices": devices,
        "dimensions": data["dimensions"], "samples": args.samples, "seed": args.seed,
        "warmup_ms": warm_ms, "frames": measured,
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pose", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--sun", type=Path, help="Finite-sun settings exported by the focused-light replay")
    parser.add_argument("--budget-trials", type=int, default=0, help="Time completed, warmed stills without file I/O")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--trajectory", type=Path, help="Replay the exported game transforms and time each completed image")
    parser.add_argument("--live-edits", action="store_true", help="Time the two-camera fitting-room edit replay")
    parser.add_argument("--actor-edit", choices=["rest", "blue", "hidden", "far-light"],
                        help="Compare the fitting-room live edit with its shadow-only sleeve")
    parser.add_argument("--no-media", action="store_true", help="Omit both dielectric bodies for the counter control")
    parser.add_argument("--painted-prop", action="store_true", help="Use the exported paint and cutout textures")
    parser.add_argument("--leaf-guide", action="store_true", help="Measure cutout silhouettes with constant blue radiance")
    parser.add_argument("--omit-leaf", action="store_true", help="Render the matching leaf-free lighting control")
    parser.add_argument("--material-replay", action="store_true", help="Time the two-camera material approach")
    parser.add_argument("--width", type=int, help="Measure the same image-target aspect at another width")
    parser.add_argument("--device", choices=["METAL", "CPU"], default="METAL")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if not bpy.app.background:
        raise RuntimeError("Launch Blender with --background")
    if args.output.exists():
        raise FileExistsError(args.output)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    data = json.loads(args.pose.read_text())
    if args.actor_edit:
        for obj in data["objects"]:
            if obj["name"] in ("Face", "Nose") and args.actor_edit != "rest":
                obj["base"] = [0.015, 0.05, 0.95]
            if obj["name"] == "Key light" and args.actor_edit == "far-light":
                obj["world_from_local"][3] = [-60.0, 40.0, 35.0, 1.0]
        if args.actor_edit == "hidden":
            data["objects"] = [obj for obj in data["objects"] if obj["name"] != "Face"]
    build(data, args.no_media)
    if args.sun:
        settings = json.loads(args.sun.read_text())
        light = bpy.data.lights.new("Kitchen sun", "SUN")
        light.energy = settings["illuminance"]
        light.color = settings.get("color_rgb", [1., 1., 1.])
        light.angle = settings["angular_diameter"]
        light.cycles.is_caustics_light = True
        sun = bpy.data.objects.new("Kitchen sun", light)
        bpy.context.collection.objects.link(sun)
        sun.rotation_euler = Vector(settings["direction_to_light"]).to_track_quat("Z", "Y").to_euler()
        for obj in bpy.context.scene.objects:
            obj.cycles.is_caustics_caster = obj.name in ("Tumbler interfaces", "Water surface")
            obj.cycles.is_caustics_receiver = obj.name == "Stone counter"
    if args.painted_prop or args.material_replay:
        painted_prop(data, args.pose, args.omit_leaf, args.leaf_guide)
    if args.actor_edit:
        sleeve = bpy.data.objects["Right sleeve"]
        sleeve.visible_camera = sleeve.visible_glossy = sleeve.visible_diffuse = False
        sleeve.visible_transmission = sleeve.visible_volume_scatter = False
        sleeve.visible_shadow = True
    scene = bpy.context.scene
    cam = bpy.data.cameras.new("Matched camera")
    camera = bpy.data.objects.new("Matched camera", cam)
    scene.collection.objects.link(camera)
    camera.matrix_world = Matrix(data["world_from_camera"]).transposed()
    scene.camera = camera
    cam.sensor_fit = "VERTICAL"
    cam.lens = cam.sensor_height / (2 * math.tan(math.radians(data["vertical_fov"]) / 2))
    cam.clip_start = 0.001
    scene.render.engine = "CYCLES"
    devices = ["CPU"]
    if args.device == "METAL":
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
    scene.render.resolution_x, scene.render.resolution_y = data["dimensions"]
    if args.width:
        scene.render.resolution_x, scene.render.resolution_y = args.width, args.width * 9 // 16
    scene.render.resolution_percentage = 100
    scene.cycles.samples = args.samples
    scene.cycles.seed = args.seed
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.max_bounces = 32
    scene.cycles.transmission_bounces = 32
    scene.cycles.glossy_bounces = 24
    scene.cycles.transparent_max_bounces = 64
    scene.cycles.pixel_filter_type = "BOX"
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "Standard"
    if args.budget_trials:
        scene.render.use_persistent_data = True
        bpy.ops.render.render(write_still=False)
        times = []
        for index in range(args.budget_trials):
            scene.cycles.seed = args.seed + index
            start = time.perf_counter()
            bpy.ops.render.render(write_still=False)
            times.append(1000 * (time.perf_counter() - start))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        bpy.data.images["Render Result"].save_render(str(args.output.resolve()))
        args.output.with_suffix(".json").write_text(json.dumps({
            "renderer": "Blender Cycles", "version": bpy.app.version_string, "devices": devices,
            "samples": args.samples, "dimensions": [scene.render.resolution_x, scene.render.resolution_y],
            "frame_ms": times, "timing": "Complete warm image with persistent data. EXR writing excluded."
        }, indent=2))
        return
    if args.material_replay:
        material_replay(args, scene, data, devices)
        return
    if args.live_edits:
        render_live_edits(args, data, scene, devices)
        return
    if args.trajectory:
        if args.no_media:
            raise ValueError("motion profiling needs both optical bodies")
        render_motion(args, data, scene, devices)
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(args.output.resolve())
    start = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    args.output.with_suffix(".json").write_text(json.dumps({
        "renderer": "Blender Cycles", "version": bpy.app.version_string, "devices": devices,
        "samples": args.samples, "seed": args.seed, "wall_seconds_including_setup_and_write": time.perf_counter() - start,
        "pose": args.pose.name, "no_media": args.no_media, "volume_inset_m": 0.000020,
        "dimensions": [scene.render.resolution_x, scene.render.resolution_y]
    }, indent=2))


if __name__ == "__main__":
    main()
