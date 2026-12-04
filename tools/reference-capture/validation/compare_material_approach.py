"""Compare material publication, visibility and frame cost on the same offscreen camera path."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from compare_kitchen import LUMA, display, rgb


def region(pose, world_points):
    width, height = pose["dimensions"]
    view = np.linalg.inv(np.array(pose["world_from_camera"]).T)
    camera = np.c_[world_points, np.ones(len(world_points))] @ view.T
    focal = height / (2 * np.tan(np.deg2rad(pose["vertical_fov"]) / 2))
    screen = camera[:, :2] / -camera[:, 2, None] * [focal, -focal] + [width / 2, height / 2]
    mask = Image.new("L", (width, height))
    ImageDraw.Draw(mask).polygon(list(map(tuple, screen)), fill=1)
    return np.asarray(mask, dtype=bool)


def leaf_regions(pose):
    parts = {o["name"]: o for o in pose["objects"]}
    leaf = parts["Cutout leaf"]
    world = np.c_[leaf["positions"], np.ones(4)] @ np.array(leaf["world_from_local"])
    corners = world[:, :3]
    mirror = np.array(parts["Mirror"]["world_from_local"])
    normal = mirror[2, :3] / np.linalg.norm(mirror[2, :3])
    surface = mirror[3, :3] + mirror[2, :3] * 0.5
    reflected = corners - 2 * ((corners - surface) @ normal)[:, None] * normal
    visible_mirror = (np.array([[x, y, .5, 1] for x, y in
                                [(-.5, -.5), (-.5, .5), (.5, .5), (.5, -.5)]]) @ mirror)[:, :3]
    direct = region(pose, corners)
    reflection = region(pose, reflected) & region(pose, visible_mirror)
    light = np.array(parts["Key light"]["world_from_local"])[3, :3]
    floor = np.array(parts["Studio floor"]["world_from_local"])
    floor_y = floor[3, 1] + floor[1, 1] * 0.5
    factor = (floor_y - light[1]) / (corners[:, 1] - light[1])
    shadow = region(pose, light + factor[:, None] * (corners - light))
    return {"direct": direct, "mirror": reflection, "floor_shadow": shadow & ~direct & ~region(pose, visible_mirror)}


def coverage(on, off, region_mask):
    # A green leaf replaces the underlying surface. The paired clear render removes green backgrounds.
    def green(a):
        r, g, b = np.moveaxis(a, -1, 0)
        return (g > 1.35 * r) & (g > 1.35 * b)
    visible = green(on) & ~green(off) & region_mask
    return int(visible.sum()), visible


def image_checks(root):
    observations, leaves = [], []
    for seed in (17, 811):
        streamed = root / f"final-stream-320-{seed}"
        full = root / f"final-full-320-{seed}"
        for path in sorted(streamed.glob("frame-*.exr")):
            _, frame, view = path.stem.split("-")
            actual, expected = rgb(path), rgb(full / path.name)
            difference = np.abs(actual - expected)
            masks = np.fromfile(streamed / f"mask-{frame}.rgba", "u1").reshape(180, 320, 4)
            control_masks = np.fromfile(full / f"mask-{frame}.rgba", "u1").reshape(masks.shape)
            row = {"seed": seed, "frame": int(frame), "view": int(view),
                   "mae": float(difference.mean()), "mask_differences": int(np.sum(masks != control_masks))}
            if frame in ("023", "055", "180"):
                independent = rgb(root / "cycles" / f"{frame}.exr")
                row["cycles_mae"] = float(np.abs(actual - independent).mean())
            for lane, label in enumerate(("direct", "mirror")):
                for part, name in [(1, "paint"), (2, "cloth")]:
                    mask = masks[..., lane] == part
                    assert mask.any(), (frame, label, name)
                    item = {"pixels": int(mask.sum()), "mae": float(difference[mask].mean()),
                            "rgb": actual[mask].mean(axis=0).tolist()}
                    if frame in ("023", "055", "180"):
                        item["cycles_rgb"] = independent[mask].mean(axis=0).tolist()
                    row[f"{label}_{name}"] = item
                if frame in ("024", "121"):
                    r, _, b = row[f"{label}_paint"]["rgb"]
                    changed = b > 2 * r if frame == "024" else r > 2 * b
                    assert changed, row
            observations.append(row)
    clear = root / "final-clear-320-17"
    full = root / "final-full-320-17"
    for frame in ("023", "055"):
        pose = json.loads((full / f"pose-{frame}.json").read_text())
        regions = leaf_regions(pose)
        game, blank = (rgb(p / f"frame-{frame}-0.exr") for p in (full, clear))
        reference, ref_clear = (rgb(root / "cycles" / f"{frame}{suffix}.exr") for suffix in ("", "-clear"))
        guide = rgb(root / "guide-320-17" / f"frame-{frame}-0.exr")
        ref_guide = rgb(root / "cycles" / f"{frame}-guide.exr")
        for label, mask in regions.items():
            row = {"pose": int(frame), "region": label, "pixels": int(mask.sum())}
            if not mask.any():
                row["in_frame"] = False
            elif label == "floor_shadow":
                row["attenuation"] = float(((blank - game) @ LUMA)[mask].mean())
                row["cycles_attenuation"] = float(((ref_clear - reference) @ LUMA)[mask].mean())
            else:
                # Half of the authored blue radiance measures the actual intersection independently of noise.
                a, b = [(image[..., 2] > 2.0) & mask for image in (guide, ref_guide)]
                actual, _ = coverage(game, blank, mask)
                expected, _ = coverage(reference, ref_clear, mask)
                row.update(guide_pixels=int(a.sum()), cycles_guide_pixels=int(b.sum()),
                           intersection_over_union=float((a & b).sum() / (a | b).sum()),
                           ordinary_green_pixels=actual, cycles_green_pixels=expected,
                           mean_luminance=float((game[b] @ LUMA).mean()),
                           cycles_mean_luminance=float((reference[b] @ LUMA).mean()))
                assert row["intersection_over_union"] > 0.90, row
            if label == "floor_shadow" and mask.any():
                assert row["attenuation"] > 0 and row["cycles_attenuation"] > 0, row
            leaves.append(row)
    assert len(observations) == 28
    assert max(row["mae"] for row in observations) < 0.012, observations
    return observations, leaves


def profile(path, streaming=False):
    data = json.loads(path.read_text())
    frames = data["frames"]
    assert [f["frame"] for f in frames] == list(range(242))
    assert [f["views"] for f in frames] == [1] * 121 + [2] * 121 and frames[-1]["library"] == 5001
    result = {"peak_mib": max(f["gpu_bytes"] for f in frames) / 2**20, "second_camera_ms": frames[121]["ms"]}
    for views in (1, 2):
        times = sorted(f["ms"] for f in frames if f["views"] == views)
        result[f"p99_{views}_ms"] = times[math.ceil(.99 * len(times)) - 1]
    if "uploaded" in frames[0]:
        result["uploaded_bytes"] = sum(f["uploaded"] for f in frames)
        result["max_streamed_bytes"] = max(f["streamed"] for f in frames)
        if streaming:
            assert result["max_streamed_bytes"] <= 65536
            for edit in (24, 121):
                assert frames[edit]["paint_width"] == 16
                result[f"detail_after_edit_{edit}"] = next(f["frame"] - edit for f in frames[edit:] if f["paint_width"] == 512)
    return result


def comparison_panel(root):
    panel = Image.new("RGB", (960, 602), "#232629")
    draw = ImageDraw.Draw(panel)
    for y, (f, label) in enumerate([("023", "Before the edit"), ("055", "Approach after the blue edit"),
                                    ("180", "Close view after the orange edit")]):
        paths = [root / f"final-{mode}-320-17" / f"frame-{f}-0.exr" for mode in ("stream", "full")]
        paths.append(root / "cycles" / f"{f}.exr")
        for x, (path, title) in enumerate(zip(paths, ("Solarik streamed", "Solarik full resident", "Cycles, 512 spp"))):
            draw.text((x * 320 + 4, y * 201 + 2), f"{title} / {label}", fill="white")
            panel.paste(display(rgb(path)), (x * 320, y * 201 + 20))
    panel.save(root / "material-approach.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    observations, leaf = image_checks(args.root)
    timings = {}
    for width in (1280, 1920):
        for seed in (17, 811):
            for mode in ("stream", "full"):
                name = f"final-{mode}-{width}-{seed}"
                timings[name] = profile(args.root / name / "frames.json", mode == "stream")
        timings[f"cycles-{width}"] = profile(args.root / "cycles" / f"replay-{width}.json")
    comparison_panel(args.root)
    result = {"timing": timings, "images": observations, "leaf": leaf}
    (args.root / "qualified.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"timing": timings, "leaf": leaf,
                      "maximum_streaming_mae": max(o["mae"] for o in observations)}, indent=2))


if __name__ == "__main__":
    main()
