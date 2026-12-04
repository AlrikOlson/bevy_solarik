"""Compare linear kitchen captures, preserving submerged results in each renderer's units."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import OpenEXR
from PIL import Image, ImageDraw

POSES = ("front", "slide", "return", "inside")
MODES = ("reference", "realtime")
LUMA = np.array([0.2126, 0.7152, 0.0722])


def rgb(path):
    values = OpenEXR.File(str(path)).channels()["RGB"].pixels.astype(np.float64)
    if values.shape != (180, 320, 3) or not np.isfinite(values).all():
        raise ValueError(f"expected finite 320 by 180 linear RGB in {path}")
    return values


def display(values):
    x = np.maximum(values, 0)
    x /= 1 + x
    srgb = np.where(x < 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
    return Image.fromarray(np.rint(255 * srgb).astype(np.uint8))


def waterline(scene):
    parts = {item["name"]: item for item in scene["objects"]}
    water = parts["Water"]
    transform = np.array(water["world_from_local"]).T
    level = max((transform @ [*v, 1])[1] for v in water["positions"])
    spoon = np.array(parts["Copper spoon"]["world_from_local"]).T
    stem = spoon @ [0, (level - spoon[1, 3]) / spoon[1, 1], 0, 1]
    view = np.linalg.inv(np.array(scene["world_from_camera"]).T)
    focal = 90 / np.tan(np.deg2rad(scene["vertical_fov"]) / 2)

    def project(point):
        x, y, z, _ = view @ point
        return np.array([160 - focal * x / z, 90 + focal * y / z])

    center = project(stem)
    tangent = project(stem + 0.01 * spoon[:, 1]) - center
    return center, tangent[0] / tangent[1]


def handle_edges(image, x, y, slope=None):
    # Measure a half-contrast crossing on each side of the dark handle. The
    # 25-pixel search window follows the independently projected metal stem.
    start = int(round(x)) - 12
    if slope is None:
        row = image[y, start:start + 25] @ LUMA
    else:
        # An isolated dark Fresnel sample in the window has no metal silhouette.
        # Align five adjacent scanlines along the physically projected handle.
        # Keep reporting the original unfiltered 1-D measurement alongside this fit.
        positions = np.arange(start, start + 25)
        rows = [np.interp(positions + dy * slope, np.arange(320), image[y + dy] @ LUMA)
                for dy in range(-2, 3)]
        row = np.median(rows, axis=0)
    surroundings = np.median(np.r_[row[:3], row[-3:]])
    threshold = (surroundings + np.median(np.sort(row)[0:3])) / 2
    dark = np.flatnonzero(row < threshold)
    if len(dark) < 2 or dark[0] == 0 or dark[-1] == 24:
        raise ValueError(f"ambiguous handle at x={x}, y={y}")

    def crossing(i, j):
        return start + i + 0.5 + (j - i) * (threshold - row[i]) / (row[j] - row[i])

    return [crossing(dark[0] - 1, dark[0]), crossing(dark[-1], dark[-1] + 1)]


def flats(pose, level):
    # Five fixed patches. Sample the same rays in each renderer. The submerged
    # view has no visible waterline, so use its transmitted window and counter.
    if pose == "inside":
        return {"submerged_window": (275, 17), "submerged_counter": (242, 150)}
    return {"window": (275, 17), "dry_wall": (142, round(level) - 13),
            "wet_wall": (143, round(level) + 13), "left_counter": (65, 150),
            "right_counter": (249, 150)}


def measure(image, reference, patches, lines):
    delta = image - reference
    sites = {}
    for label, (x, y) in patches.items():
        region = np.s_[y - 4:y + 5, x - 4:x + 5]
        observed = image[region].mean(axis=(0, 1))
        expected = reference[region].mean(axis=(0, 1))
        sites[label] = {"center_xy": [x, y], "linear_rgb": observed.tolist(),
                        "reference_rgb": expected.tolist(),
                        "mean_rgb_relative_error": float(np.abs(observed - expected).sum() / expected.sum())}
    scans = []
    for x, y, slope in lines:
        expected = np.array(handle_edges(reference, x, y, slope))
        try:
            raw = np.abs(np.array(handle_edges(image, x, y)) - handle_edges(reference, x, y)).tolist()
        except ValueError as exc:
            raw = str(exc)
        try:
            actual = np.array(handle_edges(image, x, y, slope))
        except ValueError as exc:
            scans.append({"row": y, "reference_x": expected.tolist(), "failed": str(exc), "raw_scanline_error_px": raw})
            continue
        scans.append({"row": y, "raw_scanline_error_px": raw, "edge_x": actual.tolist(), "reference_x": expected.tolist(),
                      "midpoint_from_unrefracted_axis_px": float(actual.mean() - x),
                      "reference_midpoint_from_axis_px": float(expected.mean() - x),
                      "edge_error_px": np.abs(actual - expected).tolist()})
    return {"full_rgb_rmse": float(np.sqrt(np.mean(delta * delta))),
            "flat_9x9": sites, "spoon_edges": scans}


def profile_seed(motion, dimensions, hz):
    frames = motion["frames"]
    if [f["frame"] for f in frames] != list(range(121)):
        raise ValueError("expected every frame of the trajectory")
    start = frames[0]["completed"]
    if start <= 0 or any(f["completed"] != start + f["frame"] for f in frames):
        raise ValueError("missing completed camera frames")
    times = sorted(f["frame_ms"] for f in frames)
    if not all(math.isfinite(ms) and ms > 0 for ms in times):
        raise ValueError("invalid frame times")
    allocations = [f["device_bytes"] for f in frames]
    if any(not isinstance(size, int) or size <= 0 for size in allocations):
        raise ValueError("missing physical device allocation")
    p95, p99 = [times[math.ceil(p * len(times)) - 1] for p in (0.95, 0.99)]
    peak_bytes = max(allocations)
    results = {"dimensions": dimensions, "hz": hz, "limit_ms": 1000 / hz,
               "p95_ms": p95, "p99_ms": p99, "peak_bytes": peak_bytes,
               "limit_bytes": 2 * 1024 ** 3, "warmup_frame_ms": motion.get("warmup_frame_ms"),
               "memory_source": motion["memory_source"]}
    failures = [f"{dimensions[0]}x{dimensions[1]} {label} {ms:.2f} ms > {1000 / hz:.2f} ms"
                for label, ms in (("p95", p95), ("p99", p99)) if ms > 1000 / hz]
    if peak_bytes > results["limit_bytes"]:
        failures.append(f"{dimensions[0]}x{dimensions[1]} peak allocation {peak_bytes} > 2 GiB")
    return results, failures


def validate_trajectory(run, mode):
    poses = {"front": 0, "slide": 31, "return": 68, "inside": 120}
    if [f["frame"] for f in run["frames"]] != list(range(121)):
        raise ValueError(f"incomplete {mode} trajectory for seed {run['seed']}")
    if len(run["motion_images"]) != len(poses) or {p.get("pose"): p.get("frame") for p in run["motion_images"]} != poses:
        raise ValueError(f"expected the four frozen {mode} poses for seed {run['seed']}")
    if mode == "reference":
        spp = run["samples_per_moving_frame"]
        if spp <= 0 or any(f["completed"] != spp for f in run["frames"]):
            raise ValueError("moving reference reused a different pose or missed a sample")
    else:
        start = run["frames"][0]["completed"]
        if start <= 0 or any(f["completed"] != start + f["frame"] for f in run["frames"]):
            raise ValueError("missing completed realtime camera frames")


def native_motion_images(directory, run, dimensions, references):
    # A correct small film can hide a broken native dispatch. Compare the real
    # timed image over the same angular footprint as each frozen reference pixel.
    width, height = dimensions
    factor = width // 320
    if (320 * factor, 180 * factor) != tuple(dimensions):
        raise ValueError(f"native dimensions cannot be integrated onto the reference film: {dimensions}")
    measured, failures = {}, []
    for capture in run["motion_images"]:
        pose = capture["pose"]
        path = directory / capture["image"]
        pixels = OpenEXR.File(str(path)).channels()["RGB"].pixels
        if pixels.shape != (height, width, 3) or not np.isfinite(pixels).all():
            raise ValueError(f"invalid native moving frame: {path}")
        image = pixels.reshape(180, factor, 320, factor, 3).mean(axis=(1, 3), dtype=np.float64)
        truth, patches, lines = references[pose]
        values = measure(image, truth, patches, lines)
        measured[pose] = values
        failures.extend(check_pose(values, f"{width}x{height}/{pose}/moving/{run['seed']}"))
    return measured, failures


def frame_profile(directory, dimensions, hz, expected_adapter, required_seeds=None, references=None):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["adapter"] != expected_adapter or not manifest["replay"]:
        raise ValueError(f"expected a replay on the matched adapter in {directory}")
    motion = json.loads((directory / "motion-realtime.json").read_text())
    if motion["dimensions"] != list(dimensions) or motion["renderer"] != "realtime":
        raise ValueError(f"unexpected camera or dimensions in {directory}")
    trajectories = motion.get("trajectories", [])
    if required_seeds is not None and sorted(t["seed"] for t in trajectories) != required_seeds:
        raise ValueError(f"expected a completed native trajectory for each reference seed in {directory}")
    if required_seeds is not None:
        for run in trajectories:
            validate_trajectory(run, "realtime")
    result, failures = profile_seed(motion, dimensions, hz)
    if "trajectories" in motion:
        result["per_seed"] = {}
        failures = []
        for trajectory in motion["trajectories"]:
            seed = trajectory["seed"]
            profile, missed = profile_seed(trajectory, dimensions, hz)
            if references is not None:
                native_images, image_failures = native_motion_images(directory, trajectory, dimensions, references)
                profile["moving_images_at_reference_footprint"] = native_images
                failures.extend(image_failures)
            result["per_seed"][seed] = profile
            failures.extend(f"seed {seed} {failure}" for failure in missed)
    return result, failures


def compare_pose(image, reference, scale, patches, lines):
    values = measure(image, reference, patches, lines)
    if scale != 1:
        values["radiance_mode"] = measure(image, reference * scale, patches, lines)
    return values


def check_pose(values, label):
    comparable = values.get("radiance_mode", values)
    errors = []
    for patch, entry in comparable["flat_9x9"].items():
        error = entry["mean_rgb_relative_error"]
        if error > 0.05:
            errors.append(f"{label}/{patch}: {100*error:.2f}%")
    for scan in comparable["spoon_edges"]:
        if "failed" in scan or max(scan["edge_error_px"]) > 2:
            errors.append(f"{label}/row {scan['row']}: {scan.get('failed', scan.get('edge_error_px'))}")
    return errors


def comparison_sheet(labels):
    sheet = Image.new("RGB", (len(labels) * 320, len(POSES) * 204 + 24), "#181818")
    draw = ImageDraw.Draw(sheet)
    for i, label in enumerate(labels):
        draw.text((4 + 320 * i, 5), label, fill="white")
    return sheet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solarik", type=Path)
    parser.add_argument("cycles", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--profiles", type=Path, nargs=2, metavar=("720P", "1080P"))
    parser.add_argument("--require-visual-targets", action="store_true",
                        help="validate each moving and settled pose for every reference seed")
    parser.add_argument("--require-targets", action="store_true",
                        help="require the visual targets and both native frame budgets")
    args = parser.parse_args()
    require_visual = args.require_targets or args.require_visual_targets
    args.out.mkdir(parents=True, exist_ok=False)
    comparison = comparison_sheet(["Cycles (raw)", "Solarik progressive", "Solarik realtime temporal mean"])
    motion = comparison_sheet(["Cycles converged (radiance)", "Solarik progressive / moving frame",
                               "Solarik realtime / moving frame"])
    report = {}
    references = {}
    failures = []
    required_seeds = sorted(int(f.stem.split("-")[-1]) for f in args.cycles.glob("front-*.exr"))
    replays = {mode: json.loads((args.solarik / f"motion-{mode}.json").read_text()) for mode in MODES}
    if require_visual:
        for mode, replay in replays.items():
            if replay.get("dimensions") != [320, 180] or replay.get("renderer") != mode:
                raise ValueError(f"unexpected visual capture for {mode}")
            runs = replay.get("trajectories", [])
            if sorted(t["seed"] for t in runs) != required_seeds:
                raise ValueError(f"expected one complete {mode} trajectory per reference seed")
            for run in runs:
                validate_trajectory(run, mode)
    for pi, pose in enumerate(POSES):
        scene = json.loads((args.solarik / f"scene-{pose}.json").read_text())
        center, slope = waterline(scene)
        patches = flats(pose, center[1])
        lines = []
        if pose != "inside":
            for offset in (-14, -7, 7, 14):
                y = int(round(center[1])) + offset
                lines.append((center[0] + (y + 0.5 - center[1]) * slope, y, slope))
        seeds = sorted(int(f.stem.split("-")[-1]) for f in args.cycles.glob(f"{pose}-*.exr"))
        if require_visual and seeds != required_seeds:
            raise ValueError(f"inconsistent independent reference seeds for {pose}")
        if len(seeds) < 2:
            raise ValueError("need at least two independent seeds")
        truth = [rgb(args.cycles / f"{pose}-{s}.exr") for s in seeds]
        reference = np.mean(truth, axis=0)
        row = 24 + pi * 204
        for sheet in (comparison, motion):
            ImageDraw.Draw(sheet).text((4, row + 2), f"{pose} / frame {scene['frame']}", fill="white")
        comparison.paste(display(reference), (0, row + 20))
        # With all emitters in air, successive squared refractive-index ratios
        # cancel except at the eye. A unit-emitter control verifies both
        # transport conventions separately before comparing submerged radiance.
        water = next(o for o in scene["objects"] if o["name"] == "Water")
        scale = water["ior"] ** 2 if pose == "inside" else 1.0
        references[pose] = (reference * scale, patches, lines)
        motion.paste(display(reference * scale), (0, row + 20))
        record = {"cycles_to_radiance_factor": scale, "cycles_seed_rms_standard_error": float(np.sqrt(np.var(truth, axis=0, ddof=1).mean() / len(seeds))),
                  "seeds": seeds}
        for col, mode in enumerate(MODES, 1):
            stack = [rgb(args.solarik / f"kitchen-{pose}-{mode}-{s}.exr") for s in seeds]
            result = np.mean(stack, axis=0)
            measured = compare_pose(result, reference, scale, patches, lines)
            measured["seed_rms_standard_error"] = float(np.sqrt(np.var(stack, axis=0, ddof=1).mean() / len(seeds)))
            replay = replays[mode]
            moving = {run["seed"]: next(f["image"] for f in run["motion_images"] if f["pose"] == pose)
                      for run in replay.get("trajectories", [])}
            if require_visual and not moving:
                raise ValueError(f"missing independent moving {mode} trajectories")
            if moving:
                if set(moving) != set(seeds):
                    raise ValueError(f"motion seeds differ from the reference seeds for {mode}")
                measured["per_seed"] = {}
                for seed, settled in zip(seeds, stack):
                    single = {"moving": compare_pose(rgb(args.solarik / moving[seed]), reference, scale, patches, lines),
                              "settled": compare_pose(settled, reference, scale, patches, lines)}
                    measured["per_seed"][seed] = single
                    for state, values in single.items():
                        failures.extend(check_pose(values, f"{pose}/{mode}/{state}/{seed}"))
                frame = rgb(args.solarik / moving[seeds[0]])
                measured["moving_frame"] = measured["per_seed"][seeds[0]]["moving"]
            else:
                frame = rgb(args.solarik / f"kitchen-{pose}-{mode}-motion.exr")
                measured["moving_frame"] = compare_pose(frame, reference, scale, patches, lines)
                failures.extend(check_pose(measured["moving_frame"], f"{pose}/{mode}/moving"))
                failures.extend(check_pose(measured, f"{pose}/{mode}/settled"))
            motion.paste(display(frame), (col * 320, row + 20))
            record[mode] = measured
            comparison.paste(display(result), (col * 320, row + 20))
        report[pose] = record
    comparison.save(args.out / "kitchen-comparison.png")
    motion.save(args.out / "kitchen-motion.png")
    (args.out / "visual-targets.json").write_text(json.dumps({
        "edge_limit_px": 2, "flat_relative_limit": 0.05, "failures": failures,
    }, indent=2) + "\n")
    (args.out / "measurements.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.require_targets and not args.profiles:
        raise ValueError("strict qualification requires both native frame profiles")
    if args.profiles:
        adapter = json.loads((args.solarik / "manifest.json").read_text())["adapter"]
        profiles = []
        timing_failures = []
        for directory, size, hz in zip(args.profiles, [(1280, 720), (1920, 1080)], [30, 60]):
            result, missed = frame_profile(directory, size, hz, adapter, required_seeds if args.require_targets else None, references)
            profiles.append(result)
            timing_failures.extend(missed)
        (args.out / "frame-targets.json").write_text(json.dumps({
            "adapter": adapter, "profiles": profiles, "failures": timing_failures,
        }, indent=2) + "\n")
        failures.extend(timing_failures)
    if require_visual and failures:
        raise SystemExit(f"{len(failures)} targets missed; see {args.out}")


if __name__ == "__main__":
    main()
