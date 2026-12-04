"""Measure opaque dielectric energy under a unit-radiance sky in background Cycles."""
import argparse
import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kitchen_cycles import material, mesh_object


def ggx_albedo(cosine, roughness, f0):
    """Integrate the projected GGX normal distribution with correlated Smith masking."""
    alpha2 = roughness**4
    u = (np.arange(384)[:, None] + 0.5) / 384
    phi = (np.arange(512) + 0.5) * (2 * math.pi / 512)
    nh = np.sqrt((1 - u) / (1 + (alpha2 - 1) * u))
    vh = cosine * nh + math.sqrt(1 - cosine**2) * np.sqrt(1 - nh**2) * np.cos(phi)
    nl = np.maximum(2 * vh * nh - cosine, 0)
    gv = math.sqrt(alpha2 + (1 - alpha2) * cosine**2)
    gl = np.sqrt(alpha2 + (1 - alpha2) * nl**2)
    weight = 2 * nl * np.maximum(vh, 0) / ((nl * gv + cosine * gl) * nh)
    c = np.clip(vh, 0, 1)
    ior = (1 + math.sqrt(f0)) / (1 - math.sqrt(f0))
    ct = np.sqrt(1 - (1 - c*c) / ior**2)
    rs = (c - ior*ct) / (c + ior*ct)
    rp = (ior*c - ct) / (ior*c + ct)
    schlick = f0 + (1 - f0) * (1 - c)**5
    compensation = 1 + f0 * (1 / float(np.mean(weight)) - 1)
    single = float(np.mean(weight * schlick))
    exact = float(np.mean(weight * (rs**2 + rp**2) / 2))
    return single, single * compensation, exact * compensation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pose", type=Path, help="Exported scene containing the counter in scene-linear RGB")
    parser.add_argument("output", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if not bpy.app.background:
        raise RuntimeError("Use Blender --background")
    stone = next(item["base"] for item in json.loads(args.pose.read_text())["objects"]
                 if item["name"] == "Stone counter")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 512
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.render.use_persistent_data = True
    scene.render.resolution_x = scene.render.resolution_y = 24
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "32"
    world = bpy.data.worlds.new("Unit radiance")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (1, 1, 1, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 1
    scene.world = world
    cam = bpy.data.cameras.new("Orthographic sensor")
    cam.type = "ORTHO"
    cam.ortho_scale = 0.5
    eye = bpy.data.objects.new("Eye", cam)
    scene.collection.objects.link(eye)
    scene.camera = eye
    lambert, diffuse = material("Lambert calibration", "ShaderNodeBsdfDiffuse")
    plane = mesh_object("Plane", [(-8,-8,0), (8,-8,0), (8,8,0), (-8,8,0)], [(0,1,2,3)], lambert)
    principled, shader = material("Dielectric coating", "ShaderNodeBsdfPrincipled")
    ior = shader.inputs["IOR"].default_value
    f0 = ((ior - 1) / (ior + 1))**2
    rows = []
    cosines, weights = np.polynomial.legendre.leggauss(24)
    for roughness in (0.05, 0.55, 0.85):
        means = sum(w * (x+1) / 2 * np.array(ggx_albedo((x+1)/2, roughness, f0))
                    for x, w in zip(cosines, weights))
        for cosine in (0.25, 0.65, 0.95):
            eye.location = (math.sqrt(1-cosine**2)*3, 0, cosine*3)
            eye.rotation_euler = (-Vector(eye.location)).to_track_quat("-Z", "Y").to_euler()
            single, multiple, exact = ggx_albedo(cosine, roughness, f0)
            for name, rgb in (("white", (1,1,1)), ("stone", stone),
                              ("black", (0,0,0)), ("lambert", stone)):
                if name == "lambert" and roughness != 0.55:
                    continue
                plane.data.materials[0] = lambert if name == "lambert" else principled
                diffuse.inputs["Color"].default_value = (*rgb, 1)
                shader.inputs["Roughness"].default_value = roughness
                shader.inputs["Base Color"].default_value = (*rgb, 1)
                file = out / f"{name}-r{roughness}-v{cosine}.exr"
                scene.render.filepath = str(file)
                bpy.ops.render.render(write_still=True)
                image = bpy.data.images.load(str(file), check_existing=False)
                pixels = np.array(image.pixels[:]).reshape(-1,4)[:, :3]
                bpy.data.images.remove(image)
                row = {"material": name, "roughness": roughness, "view_cosine": cosine,
                       "base": rgb, "cycles": pixels.mean(axis=0).tolist()}
                rows.append(row)
                if name == "lambert":
                    row["lambert_unit_sky"] = rgb
                    continue
                row.update({
                    "ggx_single_scatter": single, "ggx_compensated": multiple,
                    "uncoupled": (multiple + np.array(rgb) * (1-single) * (1-means[0])).tolist(),
                    "coupled": (multiple + np.array(rgb) * (1-multiple)).tolist(),
                    "exact_fresnel_coupled": (exact + np.array(rgb) * (1-exact)).tolist(),
                })
    (out / "furnace.json").write_text(json.dumps({
        "source_pose": str(args.pose), "renderer": "Cycles", "version": bpy.app.version_string, "samples": scene.cycles.samples,
        "device": "CPU", "sky": [1,1,1], "ior": ior,
        "ior_level": shader.inputs["Specular IOR Level"].default_value, "rows": rows,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
