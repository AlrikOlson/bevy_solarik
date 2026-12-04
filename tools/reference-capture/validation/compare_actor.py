"""Compare the fitted actor's resident GPU geometry, visibility, and screen motion."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, distance_transform_edt
from compare_kitchen import display, rgb

WIDTH, HEIGHT = 320, 180
POSES = ("rest", "expression", "sleeve", "both")
PARTS = ("Face", "Right sleeve")


def project(positions, item, scene):
    world = np.array(item["world_from_local"]).T
    view = np.linalg.inv(np.array(scene["world_from_camera"]).T)
    vertices = np.c_[positions, np.ones(len(positions))] @ (view @ world).T
    depth = -vertices[:, 2]
    focal = HEIGHT / (2 * np.tan(np.deg2rad(scene["vertical_fov"]) / 2))
    pixels = vertices[:, :2] / depth[:, None] * [focal, -focal] + [
        WIDTH / 2,
        HEIGHT / 2,
    ]
    return pixels, depth


def motion(directory, frame):
    load = lambda t: json.loads((directory / f"actor-control-{t}.json").read_text())
    field = lambda t: np.fromfile(directory / f"depth-motion-{t}.bin", "<f4").reshape(
        HEIGHT, WIDTH, 4
    )
    scene, previous = load(frame), load(frame - 1)
    now = field(frame)
    prev = (
        field(frame - 1)
        if (directory / f"depth-motion-{frame - 1}.bin").exists()
        else None
    )
    actor_errors, exposed_errors = [], []
    for name in PARTS:
        item = next(i for i in scene["objects"] if i["name"] == name)
        prior = next(i for i in previous["objects"] if i["name"] == name)
        xy, depth = project(item["positions"], item, scene)
        last_xy, last_depth = project(prior["positions"], prior, previous)
        for tri in np.array(item["triangles"]):
            a, b, c = xy[tri]
            lo = np.maximum(np.ceil(np.min(xy[tri], axis=0) - 0.5).astype(int), 0)
            hi = np.minimum(
                np.floor(np.max(xy[tri], axis=0) - 0.5).astype(int),
                [WIDTH - 1, HEIGHT - 1],
            )
            if np.any(hi < lo):
                continue
            sy, sx = np.mgrid[lo[1] : hi[1] + 1, lo[0] : hi[0] + 1]
            pixels = np.c_[sx.ravel(), sy.ravel()] + 0.5
            v, u = b - a, c - a
            det = v[0] * u[1] - u[0] * v[1]
            if abs(det) < 1.0e-8:
                continue
            delta = pixels - a
            y = (delta[:, 0] * u[1] - delta[:, 1] * u[0]) / det
            z = (v[0] * delta[:, 1] - v[1] * delta[:, 0]) / det
            screen = np.c_[1 - y - z, y, z]
            # Use interior covered pixels whose independent depth agrees with the
            # prepass. This removes occluded triangles and subpixel edge ambiguity.
            weight = screen / depth[tri]
            inv_depth = weight.sum(axis=1)
            cols, rows = pixels.astype(int).T
            inside = (screen.min(axis=1) > 0.035) & (
                abs(now[rows, cols, 2] - 0.1 * inv_depth) < 2.0e-6
            )
            if not inside.any():
                continue
            weight = weight[inside] / inv_depth[inside, None]
            last_z = weight @ last_depth[tri]
            last = weight @ (last_xy[tri] * last_depth[tri, None]) / last_z[:, None]
            expected = pixels[inside] - last
            measured = now[rows[inside], cols[inside], :2] * [WIDTH, HEIGHT]
            errors = np.linalg.norm(measured - expected, axis=1)
            actor_errors.extend(errors.tolist())
            if prev is not None:
                points = np.floor(last).astype(int)
                valid = (points >= 0).all(axis=1) & (points < [WIDTH, HEIGHT]).all(
                    axis=1
                )
                px, py = points.clip([0, 0], [WIDTH - 1, HEIGHT - 1]).T
                newly_visible = ~valid | (prev[py, px, 2] > 0.1 / last_z + 0.00015)
                exposed_errors.extend(errors[newly_visible].tolist())
    if not actor_errors:
        raise ValueError(f"no visible actor samples at {frame}")
    return {
        "frame": frame,
        "tracked_pixels": len(actor_errors),
        "max_error_px": max(actor_errors),
        "newly_exposed_samples": len(exposed_errors),
        "newly_exposed_max_px": max(exposed_errors, default=None),
    }


def visibility(animated, baked):
    decode = lambda p: np.fromfile(p, "<u4").reshape(HEIGHT, WIDTH)
    records = {}
    for pose in POSES:
        a, b = (
            decode(folder / f"visibility-{pose}.bin") for folder in (animated, baked)
        )
        paths = {}
        for index, name in enumerate(("direct", "mirror", "cast_shadow")):
            x, y = (np.bitwise_and(v >> (index * 8), 255) for v in (a, b))
            rows = {}
            for code, part in enumerate(PARTS, 1):
                left, right = x == code, y == code
                count = int(left.sum())
                if left.any() != right.any():
                    raise ValueError(
                        f"{pose} {name} {part} vanished from only one render"
                    )
                distance = None
                if count:
                    ex = left ^ binary_erosion(left)
                    ey = right ^ binary_erosion(right)
                    distance = max(
                        float(distance_transform_edt(~ex)[ey].max()),
                        float(distance_transform_edt(~ey)[ex].max()),
                    )
                rows[part] = {
                    "pixels": count,
                    "different_pixels": int(np.sum(left != right)),
                    "edge_max_px": distance,
                }
            paths[name] = rows
        records[pose] = paths
    return records


def frame_profiles(folders):
    limits = {(1280, 720): 1000 / 30, (1920, 1080): 1000 / 60}
    profiles = {}
    for folder in folders:
        data = json.loads((folder / "motion-realtime.json").read_text())
        dims = tuple(data["dimensions"])
        limit = limits[dims]
        rows = []
        for run in data["trajectories"]:
            frames = run["frames"]
            if [f["frame"] for f in frames] != list(range(121)):
                raise ValueError(f"incomplete actor trajectory at {dims}")
            builds = [f["pose_builds"] for f in frames]
            if not sum(b["rebuilds"] + b["refits"] for b in builds):
                raise ValueError(f"no acceleration updates measured at {dims}")
            if (
                builds[52]["refits"]
                or builds[52]["rebuilds"]
                or not builds[52]["uploaded_bytes"]
            ):
                raise ValueError(
                    f"held pose should clear velocity without an acceleration update at {dims}"
                )
            if any(
                b["submissions"] != int(bool(b["refits"] + b["rebuilds"]))
                for b in builds
            ):
                raise ValueError(
                    f"expected one submission for each changed pose frame at {dims}"
                )
            rows.append(
                {
                    "seed": run["seed"],
                    "p95_ms": run["frame_ms_p95"],
                    "p99_ms": run["frame_ms_p99"],
                    "worst_ms": max(f["frame_ms"] for f in frames),
                    "misses": sum(f["frame_ms"] > limit for f in frames),
                    "peak_device_bytes": run["peak_device_bytes"],
                    "submissions": sum(b["submissions"] for b in builds),
                    "refits": sum(b["refits"] for b in builds),
                    "rebuilds": sum(b["rebuilds"] for b in builds),
                }
            )
        if len({row["seed"] for row in rows}) < 2:
            raise ValueError(f"need two independent seeds at {dims}")
        profiles[f"{dims[0]}x{dims[1]}"] = {"limit_ms": limit, "runs": rows}
    if folders and len(profiles) != len(limits):
        raise ValueError("supply a 720p and a 1080p profile")
    return profiles


def image_error(a, b):
    return float(np.abs(np.asarray(a, float) - np.asarray(b, float)).mean() / 255)


def game_display(values, exposure):
    x = np.clip(values * exposure, 0, 1)
    srgb = np.where(x < 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
    return Image.fromarray(np.rint(255 * srgb).astype(np.uint8))


def compare_images(args):
    exposure = json.loads((args.animated / "manifest.json").read_text())["exposure"]
    panel = Image.new("RGB", (WIDTH * 3, 24 + HEIGHT * len(POSES)))
    labels = ImageDraw.Draw(panel)
    for i, title in enumerate(
        ("Animated / game frame", "CPU-baked / game frame", "Blender Cycles / 512 spp")
    ):
        labels.text((WIDTH * i + 6, 5), title)
    results = {}
    for row, pose in enumerate(POSES):
        by_seed = {}
        for seed in (17, 811):
            cycles = rgb(args.cycles / f"{pose}-{seed}.exr")
            reference = rgb(args.animated / f"actor-{pose}-reference-{seed}.exr")
            realtime = rgb(args.animated / f"actor-{pose}-realtime-{seed}.exr")
            rigid = rgb(args.baked / f"actor-baked-{pose}-reference-{seed}.exr")
            suffix = "" if seed == 17 else f"-{seed}"
            filename = f"{pose}-realtime-motion{suffix}-display.png"
            with Image.open(args.animated / f"actor-{filename}") as image:
                camera = image.convert("RGB")
            with Image.open(args.baked / f"actor-baked-{filename}") as image:
                baked_camera = image.convert("RGB")
            matched = game_display(cycles, exposure)
            by_seed[seed] = {
                "moving_camera_vs_cycles_mae": image_error(camera, matched),
                "moving_camera_vs_baked_camera_mae": image_error(camera, baked_camera),
                "settled_realtime_vs_cycles_mae": image_error(
                    display(realtime), display(cycles)
                ),
                "settled_reference_vs_cycles_mae": image_error(
                    display(reference), display(cycles)
                ),
                "settled_animated_vs_baked_reference_mae": image_error(
                    display(reference), display(rigid)
                ),
            }
            if seed == 17:
                for col, img in enumerate((camera, baked_camera, matched)):
                    panel.paste(img, (WIDTH * col, 24 + HEIGHT * row))
        results[pose] = by_seed
    return panel, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("animated", "baked", "cycles", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--profiles", nargs=2, type=Path, metavar=("720P", "1080P"))
    args = parser.parse_args()
    panel, images = compare_images(args)
    result = {
        "motion": [
            motion(args.animated, frame)
            for frame in (30, 51, 52, 53, 60, 71, 72, 73, 90, 120)
        ],
        "visibility": visibility(args.animated, args.baked),
        "display": images,
        "profiles": frame_profiles(args.profiles or []),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    panel.save(args.output / "comparison.png")
    if any(row["max_error_px"] > 0.5 for row in result["motion"]):
        raise ValueError("motion exceeds the half-pixel limit")
    if not sum(row["newly_exposed_samples"] for row in result["motion"]):
        raise ValueError("no disoccluded actor surface was measured")
    for name in ("direct", "mirror", "cast_shadow"):
        regions = [
            region
            for pose in result["visibility"].values()
            for region in pose[name].values()
            if region["pixels"]
        ]
        if not regions or max(region["edge_max_px"] for region in regions) > 1:
            raise ValueError(
                f"{name} exceeds the one-pixel limit or lacks visible samples"
            )
    for size, profile in result["profiles"].items():
        for row in profile["runs"]:
            if max(row["p95_ms"], row["p99_ms"]) > profile["limit_ms"]:
                raise ValueError(f"{size} seed {row['seed']} exceeds its frame budget")
            if row["peak_device_bytes"] is None or row["peak_device_bytes"] >= 2**31:
                raise ValueError(
                    f"{size} seed {row['seed']} has no measurement within two GiB"
                )


if __name__ == "__main__":
    main()
