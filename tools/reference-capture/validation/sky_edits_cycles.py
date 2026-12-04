"""Render the diffuse card used by the two-camera environment regression in background Cycles."""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kitchen_cycles import material, mesh_object, metal_allocation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--playback", metavar="WIDTHxHEIGHT", help="Time both 121-frame camera counts on Metal at one path per pixel")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if not bpy.app.background:
        raise RuntimeError("Run Blender with --background")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 512
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.render.use_persistent_data = True
    scene.render.resolution_x, scene.render.resolution_y = 320, 180
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    mat, diffuse = material("50 percent Lambertian", "ShaderNodeBsdfDiffuse")
    diffuse.inputs["Color"].default_value = (0.5, 0.5, 0.5, 1)
    diffuse.inputs["Roughness"].default_value = 0
    mesh_object("Calibration card", [(-.85,-.55,0), (.85,-.55,0), (.85,.55,0), (-.85,.55,0)],
                [(0,1,2,3)], mat)
    camera = bpy.data.cameras.new("45 degree vertical field")
    camera.sensor_fit = "VERTICAL"
    camera.lens = camera.sensor_height / (2 * math.tan(math.pi / 8))
    eye = bpy.data.objects.new("Eye", camera)
    scene.collection.objects.link(eye)
    eye.location = (0, 0, 3)
    scene.camera = eye

    world = bpy.data.worlds.new("Cubical source")
    scene.world = world
    world.use_nodes = True
    nodes, link = world.node_tree.nodes, world.node_tree.links.new
    normal = nodes.new("ShaderNodeTexCoord").outputs["Generated"]
    components = nodes.new("ShaderNodeSeparateXYZ")
    link(normal, components.inputs[0])

    def operation(name, *inputs):
        node = nodes.new("ShaderNodeMath")
        node.operation = name
        for i, socket in enumerate(inputs):
            link(socket, node.inputs[i])
        return node.outputs[0]

    x, y, z = [components.outputs[c] for c in "XYZ"]
    absolute = [operation("ABSOLUTE", c) for c in (x, y, z)]
    front = operation("GREATER_THAN", z, operation("MAXIMUM", *absolute[:2]))
    overhead = operation("GREATER_THAN", y, operation("MAXIMUM", absolute[0], absolute[2]))
    mix = nodes.new("ShaderNodeMixRGB")
    link(mix.outputs[0], nodes["Background"].inputs["Color"])
    dim = np.full(3, 12 / 255)
    front_weight = 4 / (math.pi * math.sqrt(2)) * math.atan(1 / math.sqrt(2))
    side_weight = (1 - front_weight) / 4
    cases = [
        ("dark", front, front_weight, (0, 0, 0)), ("warm", front, front_weight, (200, 58, 18)),
        ("overhead", overhead, side_weight, (18, 78, 200)), ("front", front, front_weight, (18, 78, 200))
    ]

    def set_light(name, mask, weight, hot):
        base = np.zeros(3) if name == "dark" else dim
        light = np.array(hot) / 255
        mix.inputs[1].default_value = (*base, 1)
        mix.inputs[2].default_value = (*light, 1)
        link(mask, mix.inputs[0])
        return 0.5 * (base + weight * (light - base))

    if args.playback:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "METAL"
        prefs.refresh_devices()
        for device in prefs.devices:
            device.use = device.type == "METAL"
        devices = [d.name for d in prefs.devices if d.use]
        if not devices:
            raise RuntimeError("Cycles needs a Metal device for the matched playback")
        scene.cycles.device = "GPU"
        scene.cycles.samples = 1
        scene.render.resolution_x, scene.render.resolution_y = map(int, args.playback.split("x"))
        second = eye.copy()
        scene.collection.objects.link(second)
        edits = {0:0, 24:1, 49:2, 74:3, 97:0, 121:1, 147:2, 171:3, 195:0, 211:3, 227:0}
        timings = []
        allocated = metal_allocation("METAL")
        for seed in (17, 811):
            scene.camera = eye
            set_light(*cases[0])
            bpy.ops.render.render()
            for frame in range(242):
                start = time.perf_counter()
                if frame in edits:
                    set_light(*cases[edits[frame]])
                scene.cycles.seed = seed + frame
                cameras = [eye] if frame < 121 else ([eye, second] if seed == 17 else [second, eye])
                for camera in cameras:
                    scene.camera = camera
                    bpy.ops.render.render()
                elapsed_ms = 1000 * (time.perf_counter() - start)
                timings.append(dict(seed=seed, frame=frame, views=len(cameras), ms=elapsed_ms,
                                    device_bytes=allocated()))
        (out / "playback.json").write_text(json.dumps(dict(version=bpy.app.version_string, device=devices,
            size=args.playback, samples=1, frames=timings,
            peak_device_bytes=max(row["device_bytes"] for row in timings))))
        return

    rows = {}
    for name, mask, weight, hot in cases:
        analytic = set_light(name, mask, weight, hot)
        file = out / f"{name}.exr"
        scene.render.filepath = str(file)
        start = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        elapsed = time.perf_counter() - start
        image = bpy.data.images.load(str(file), check_existing=False)
        pixels = np.array(image.pixels[:]).reshape(180, 320, 4)
        patch = pixels[75:105, 145:175, :3].mean(axis=(0, 1))
        bpy.data.images.remove(image)
        rows[name] = dict(cycles=patch.tolist(), analytic=analytic.tolist(), seconds=elapsed)
    (out / "reference.json").write_text(json.dumps(dict(version=bpy.app.version_string,
        samples=scene.cycles.samples, device=scene.cycles.device, cases=rows), indent=2))
    for name, row in rows.items():
        if not np.allclose(row["cycles"], row["analytic"], rtol=.02, atol=.002):
            raise ValueError(f"{name}: {row}")


if __name__ == "__main__":
    main()
