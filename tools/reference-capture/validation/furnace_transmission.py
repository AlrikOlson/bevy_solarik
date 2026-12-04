"""Measure finite volume transmission along four paths in background Blender Cycles."""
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


# Each lane is one metre wide. The last field has the same column depth as
# the uniform 1/m field, but almost all its extinction lies near the top.
DENSITIES = (0.0, 0.25, 1.0, 2.0, 4.0, 8.0, "4z^3")
PATHS = ("outside", "inside", "mirror", "shadow")
WIDTH = 32 * len(DENSITIES)
HEIGHT = 32


def absorption(coefficient):
    mat, shader = material(str(coefficient), "ShaderNodeVolumeAbsorption", "Volume")
    shader.inputs["Color"].default_value = (0, 0, 0, 1)
    if coefficient != "4z^3":
        shader.inputs["Density"].default_value = coefficient
        return mat
    nodes = mat.node_tree.nodes
    link = mat.node_tree.links.new
    coord = nodes.new("ShaderNodeTexCoord")
    separate = nodes.new("ShaderNodeSeparateXYZ")
    link(coord.outputs["Generated"], separate.inputs[0])
    power = nodes.new("ShaderNodeMath")
    power.operation = "POWER"
    power.inputs[1].default_value = 3
    link(separate.outputs["Z"], power.inputs[0])
    scale = nodes.new("ShaderNodeMath")
    scale.operation = "MULTIPLY"
    scale.inputs[1].default_value = 4
    link(power.outputs[0], scale.inputs[0])
    link(scale.outputs[0], shader.inputs["Density"])
    return mat


def build(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.render.resolution_x = WIDTH
    scene.render.resolution_y = HEIGHT
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.render.image_settings.color_mode = "RGB"

    for index, coefficient in enumerate(DENSITIES):
        x = index - (len(DENSITIES) - 1) / 2
        # In the shadow control the camera sees the receiver in clear air.
        # Sunlight enters the offset medium at 45 degrees.
        y = 1.5 if path == "shadow" else 0
        bpy.ops.mesh.primitive_cube_add(size=1, location=(x, y, 0.5))
        slab = bpy.context.object
        slab.scale = (0.99, 1.6, 1)
        slab.data.materials.append(absorption(coefficient))

    bpy.ops.mesh.primitive_plane_add(size=20, location=(0, 0, -1))
    panel = bpy.context.object
    if path == "shadow":
        surface, shader = material("Receiver", "ShaderNodeBsdfDiffuse")
        bpy.ops.object.light_add(type="SUN", location=(0, 0, 3))
        sun = bpy.context.object
        sun.data.angle = 0
        sun.data.energy = 2
        sun.rotation_euler = Vector((0, -1, -1)).to_track_quat("-Z", "Y").to_euler()
    else:
        surface, shader = material("Backlight", "ShaderNodeEmission")
    shader.inputs["Color"].default_value = (1, 1, 1, 1)
    panel.data.materials.append(surface)

    if path == "mirror":
        bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 0, 3))
        mirror = bpy.context.object
        mirror.scale = (8, 2, 1)
        mirror.rotation_euler.x = -math.pi / 4
        surface, glossy = material("Flat mirror", "ShaderNodeBsdfGlossy")
        glossy.inputs["Roughness"].default_value = 0
        glossy.inputs["Color"].default_value = (1, 1, 1, 1)
        mirror.data.materials.append(surface)

    eye = (0, -4, 3) if path == "mirror" else (0, 0, 0.5 if path == "inside" else 3)
    bpy.ops.object.camera_add(location=eye)
    camera = bpy.context.object
    if path == "mirror":
        camera.rotation_euler.x = math.pi / 2
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = len(DENSITIES)
    camera.data.clip_start = 0.0001
    scene.camera = camera
    return scene


def expected(coefficient, path):
    length_z = 0.5 if path == "inside" else 1
    column = length_z**4 if coefficient == "4z^3" else coefficient * length_z
    return math.exp(-column * (math.sqrt(2) if path == "shadow" else 1))


def measure(scene, path, samples, seed, output):
    scene.cycles.samples = samples
    scene.cycles.seed = seed
    frame = output / f"{path}-{samples}-{seed}.exr"
    scene.render.filepath = str(frame)
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(str(frame))
    pixels = np.empty(WIDTH * HEIGHT * 4, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    bpy.data.images.remove(image)
    linear = pixels.reshape(HEIGHT, WIDTH, 4)[:, :, :3]
    # Stay away from every medium boundary, including the oblique shadow edges.
    values = [float(linear[12:20, x + 12:x + 20].mean()) for x in range(0, WIDTH, 32)]
    if not math.isfinite(values[0]) or values[0] <= 0:
        raise ValueError(f"{path} has no measurable clear control")
    return [value / values[0] for value in values]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if not bpy.app.background:
        raise RuntimeError("Run Blender with --background")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {"blender": bpy.app.version_string, "build": bpy.app.build_hash.decode(),
              "device": "CPU", "samples_and_seeds": [[256, 17], [1024, 811]],
              "densities_per_m": DENSITIES, "paths": {}}
    passed = True
    for path in PATHS:
        scene = build(path)
        ideal = np.array([expected(c, path) for c in DENSITIES])
        runs = np.array([measure(scene, path, spp, seed, output)
                         for spp, seed in report["samples_and_seeds"]])
        errors = np.abs(runs - ideal)
        absolute = float(errors.max())
        measurable = ideal >= 0.01
        relative = float((errors[:, measurable] / ideal[measurable]).max())
        spread = float(np.abs(runs[0] - runs[1]).max())
        ok = absolute <= 0.012 and relative <= 0.05 and spread <= 0.012
        passed &= ok
        report["paths"][path] = {"analytic": ideal.tolist(), "measured": runs.tolist(),
                                 "max_absolute_error": absolute, "max_relative_above_0.01": relative,
                                 "max_difference_between_runs": spread, "passed": ok}
    report["passed"] = passed
    (output / "transmission.json").write_text(json.dumps(report, indent=2) + "\n")
    if not passed:
        raise RuntimeError(f"Transmission control failed. Inspect {output / 'transmission.json'}")


if __name__ == "__main__":
    main()
