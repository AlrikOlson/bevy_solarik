"""Compare the production sphere sampler's irradiance to two independent Cycles seeds.

Run in background Blender with -- --gpu followed by the analytic_lights_gpu capture
and --output followed by a new directory. Cycles sees a white diffuse receiver.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import bpy
import numpy as np


def surface(obj, node_type, color):
    mat = bpy.data.materials.new(obj.name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    shader = nodes.new(node_type)
    shader.inputs["Color"].default_value = (*color, 1.0)
    mat.node_tree.links.new(shader.outputs[0], nodes.get("Material Output").inputs["Surface"])
    obj.data.materials.append(mat)
    return shader


def setup(row):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 2048
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 2
    scene.render.resolution_x = scene.render.resolution_y = 16
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.world = bpy.data.worlds.new("Black world")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes.get("Background").inputs["Strength"].default_value = 0.0
    bpy.ops.mesh.primitive_plane_add(size=4)
    receiver = bpy.context.object
    receiver.name = "White diffuse receiver"
    surface(receiver, "ShaderNodeBsdfDiffuse", (1, 1, 1))
    d, r = row["distance"], row["radius"]
    bpy.ops.mesh.primitive_uv_sphere_add(segments=256, ring_count=128, radius=r, location=(0, 0, d))
    sphere = bpy.context.object
    sphere.name = "Radiance sphere"
    surface(sphere, "ShaderNodeEmission", (1, 1, 1)).inputs["Strength"].default_value = row["radiance"]
    # The black disk covers one quarter of the emitter's projected area.
    z = 0.15 * d
    sine = 0.5 * r / d
    bpy.ops.mesh.primitive_circle_add(vertices=256, radius=z * sine / math.sqrt(1 - sine*sine),
                                      fill_type="NGON", location=(0, 0, z))
    blocker = bpy.context.object
    blocker.name = "Central occluder"
    surface(blocker, "ShaderNodeBsdfDiffuse", (0, 0, 0))
    bpy.ops.object.camera_add(location=(0, 0, 0.05 * d))
    scene.camera = bpy.context.object
    scene.camera.data.type = "ORTHO"
    scene.camera.data.ortho_scale = 0.001 * d
    scene.camera.data.clip_start = 0.001 * d
    return scene, blocker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if not bpy.app.background:
        raise RuntimeError("This comparison requires background Blender")
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for row in json.loads(args.gpu.read_text()):
        scene, blocker = setup(row)
        for state in ("open", "blocked"):
            blocker.hide_render = state == "open"
            # A Lambertian unit-albedo surface returns irradiance divided by π.
            gpu = row[f"{state}_irradiance"] / math.pi
            means = []
            for seed in (17, 811):
                scene.cycles.seed = seed
                path = args.output / f"r{row['radius']}-{state}-{seed}.exr"
                scene.render.filepath = str(path.resolve())
                bpy.ops.render.render(write_still=True)
                frame = bpy.data.images.load(str(path.resolve()))
                rgba = np.empty(len(frame.pixels), dtype=np.float32)
                frame.pixels.foreach_get(rgba)
                means.append(float(rgba.reshape(-1, 4)[:, :3].mean()))
                bpy.data.images.remove(frame)
            results.append(dict(radius=row["radius"], state=state, gpu_radiance=gpu,
                                cycles_radiance=means, relative_error=abs(gpu / np.mean(means) - 1)))
    (args.output / "comparison.json").write_text(json.dumps(dict(
        renderer=f"Blender Cycles {bpy.app.version_string}", samples=2048, seeds=[17, 811],
        results=results), indent=2) + "\n")
    assert all(r["relative_error"] < 0.01 for r in results), results


if __name__ == "__main__":
    main()
