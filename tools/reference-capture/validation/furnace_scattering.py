"""Trace a game-exported furnace frame in background Cycles with independent scattering depths."""
import argparse
import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kitchen_cycles import material


def blender_xyz(v):
    return (v[0], -v[2], v[1])


def box(name, position, size, mat):
    bpy.ops.mesh.primitive_cube_add(size=1, location=blender_xyz(position))
    obj = bpy.context.object
    obj.name = name
    obj.rotation_euler.x = math.pi / 2
    obj.scale = size
    obj.data.materials.append(mat)


def visible_panel(rgb):
    # The game authors these surfaces as unlit. They emit toward the primary ray
    # and absorb other paths. The explicit lamps supply the smoke's illumination.
    mat, emit = material("Unlit furnace surface", "ShaderNodeEmission")
    emit.inputs["Color"].default_value = (*rgb, 1)
    path = mat.node_tree.nodes.new("ShaderNodeLightPath")
    mat.node_tree.links.new(path.outputs["Is Camera Ray"], emit.inputs["Strength"])
    return mat


def medium(scene, data, raw):
    n = round(len(raw) ** (1 / 3))
    voxels = np.frombuffer(raw, np.uint8).reshape(n, n, n).astype(np.float32) / 255
    # Z slices lie side by side. Clamp XY to texel centres to prevent interpolation
    # across two slices; then independently interpolate their red channels in Z.
    rgba = np.ones((n, n * n, 4), np.float32)
    rgba[:, :, :3] = voxels.transpose(1, 0, 2).reshape(n, n * n, 1)
    atlas = bpy.data.images.new("Authored R8 density", width=n*n, height=n, float_buffer=True)
    atlas.colorspace_settings.name = "Non-Color"
    atlas.pixels.foreach_set(rgba.ravel())
    mat, volume = material("Workshop smoke", "ShaderNodeAddShader", "Volume")
    nodes, links = mat.node_tree.nodes, mat.node_tree.links

    def assign(socket, value):
        if isinstance(value, (int, float)):
            socket.default_value = value
        else:
            links.new(value, socket)

    def calc(operation, a, b):
        node = nodes.new("ShaderNodeMath")
        node.operation = operation
        assign(node.inputs[0], a)
        assign(node.inputs[1], b)
        return node.outputs[0]

    texcoord = nodes.new("ShaderNodeTexCoord")
    axes = nodes.new("ShaderNodeSeparateXYZ")
    links.new(texcoord.outputs["Generated"], axes.inputs[0])
    coords = []
    for i, offset in enumerate(data["offset"]):
        q = calc("MULTIPLY", calc("ADD", axes.outputs[i], offset), n)
        coords.append(calc("MINIMUM", calc("MAXIMUM", q, 0.5), n - 0.5))
    x, y, z = coords
    z = calc("SUBTRACT", z, 0.5)
    low = calc("FLOOR", z, 0)
    high = calc("MINIMUM", calc("ADD", low, 1), n - 1)
    blend = calc("SUBTRACT", z, low)

    def layer(index):
        vec = nodes.new("ShaderNodeCombineXYZ")
        assign(vec.inputs[0], calc("DIVIDE", calc("ADD", x, calc("MULTIPLY", index, n)), n*n))
        assign(vec.inputs[1], calc("DIVIDE", y, n))
        image = nodes.new("ShaderNodeTexImage")
        image.image = atlas
        image.interpolation = "Linear"
        image.extension = "EXTEND"
        links.new(vec.outputs[0], image.inputs["Vector"])
        return image.outputs["Color"]

    lo, hi = layer(low), layer(high)
    red = calc("ADD", lo, calc("MULTIPLY", blend, calc("SUBTRACT", hi, lo)))
    factor = calc("MULTIPLY", red, data["density_factor"])
    for i, (kind, key, color) in enumerate([
        ("ShaderNodeVolumeScatter", "scattering", (1, 1, 1, 1)),
        ("ShaderNodeVolumeAbsorption", "absorption", (0, 0, 0, 1)),
    ]):
        shader = nodes.new(kind)
        shader.inputs["Color"].default_value = color
        assign(shader.inputs["Density"], calc("MULTIPLY", factor, data[key]))
        links.new(shader.outputs[0], volume.inputs[i])
    box("32 cubed smoke", (0, 0, 0), data["volume_size"], mat)


def setup(data, raw, clear):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 16
    scene.cycles.volume_step_rate = 0.25
    scene.render.resolution_x, scene.render.resolution_y = data["size"]
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.render.image_settings.color_mode = "RGB"
    # Match the unjittered single-sample camera used by the game capture.
    scene.cycles.filter_width = 0.01
    for item in data["blocks"]:
        box("Workshop", item["position"], item["size"], visible_panel(item["color"]))
    if not clear:
        medium(scene, data, raw)
    lamp = data["lamp"]
    bpy.ops.object.light_add(type="POINT", location=blender_xyz(lamp["position"]))
    light = bpy.context.object.data
    # Compare the linear camera buffer. Bevy pre-exposes physical lamps while the
    # authored unlit color above is already an output radiance.
    light.energy = lamp["power"] * data["exposure"]
    light.color = lamp["color"]
    light.shadow_soft_size = lamp["radius"]
    for fill in data["fills"]:
        bpy.ops.object.light_add(type="SUN")
        sun = bpy.context.object
        sun.rotation_euler = (-Vector(blender_xyz(fill["to_light"]))).to_track_quat("-Z", "Y").to_euler()
        sun.data.energy = fill["illuminance"] * data["exposure"]
        sun.data.color = fill["color"]
        sun.data.angle = 0.0
    bpy.ops.object.camera_add(location=blender_xyz(data["eye"]))
    camera = bpy.context.object
    camera.rotation_euler.x = math.pi / 2
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = data["eye_height"] * data["size"][0] / data["size"][1]
    camera.data.clip_start = 0.001
    camera.data.clip_end = 20
    scene.camera = camera
    return scene


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--shots", nargs="+", default=["shut", "ajar", "open"])
    p.add_argument("--depths", nargs="+", type=int, default=[-1, 0, 1, 8])
    p.add_argument("--seeds", nargs="+", type=int, default=[17, 811])
    p.add_argument("--samples", type=int, default=2048)
    args = p.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if not bpy.app.background:
        raise RuntimeError("This fixture requires background Blender.")
    args.output.mkdir(exist_ok=True, parents=True)
    raw = (args.scene / "density.r8").read_bytes()
    for shot in args.shots:
        data = json.loads((args.scene / f"scene-{shot}.json").read_text())
        for depth in args.depths:
            scene = setup(data, raw, clear=depth < 0)
            scene.cycles.samples = args.samples if depth >= 0 else 64
            scene.cycles.volume_bounces = max(depth, 0)
            for seed in args.seeds if depth >= 0 else [0]:
                scene.cycles.seed = seed
                out = args.output / f"{shot}-b{depth}-s{seed}-{scene.cycles.samples}.exr"
                scene.render.filepath = str(out.resolve())
                bpy.ops.render.render(write_still=True)
    (args.output / "renderer.json").write_text(json.dumps({
        "renderer": "Blender Cycles", "version": bpy.app.version_string,
        "build": bpy.app.build_hash.decode(), "device": "CPU",
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
