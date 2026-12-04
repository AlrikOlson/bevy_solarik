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


def frame_profile(directory, dimensions, hz, expected_adapter):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["adapter"] != expected_adapter or not manifest["replay"]:
        raise ValueError(f"expected a replay on the matched adapter in {directory}")
    motion = json.loads((directory / "motion-realtime.json").read_text())
    frames = motion["frames"]
    if (motion["dimensions"] != list(dimensions) or motion["renderer"] != "realtime"
            or [f["frame"] for f in frames] != list(range(121))):
        raise ValueError(f"expected all 121 native {dimensions} frames in {directory}")
    start = frames[0]["completed"]
    if start <= 0 or any(f["completed"] != start + f["frame"] for f in frames):
        raise ValueError(f"missing completed camera frames in {directory}")
    times = sorted(f["frame_ms"] for f in frames)
    if not all(math.isfinite(ms) and ms > 0 for ms in times):
        raise ValueError(f"invalid frame times in {directory}")
    allocations = [f["device_bytes"] for f in frames]
    if any(not isinstance(size, int) or size <= 0 for size in allocations):
        raise ValueError(f"missing physical device allocation in {directory}")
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
    parser.add_argument("--require-targets", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    comparison = comparison_sheet(["Cycles (raw)", "Solarik progressive", "Solarik realtime temporal mean"])
    motion = comparison_sheet(["Cycles converged (radiance)", "Solarik progressive / moving frame",
                               "Solarik realtime / moving frame"])
    report = {}
    failures = []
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
        motion.paste(display(reference * scale), (0, row + 20))
        record = {"cycles_to_radiance_factor": scale, "cycles_seed_rms_standard_error": float(np.sqrt(np.var(truth, axis=0, ddof=1).mean() / len(seeds))),
                  "seeds": seeds}
        for col, mode in enumerate(MODES, 1):
            stack = [rgb(args.solarik / f"kitchen-{pose}-{mode}-{s}.exr") for s in seeds]
            result = np.mean(stack, axis=0)
            measured = measure(result, reference, patches, lines)
            if scale != 1:
                measured["radiance_mode"] = measure(result, reference * scale, patches, lines)
            measured["seed_rms_standard_error"] = float(np.sqrt(np.var(stack, axis=0, ddof=1).mean() / len(seeds)))
            frame = rgb(args.solarik / f"kitchen-{pose}-{mode}-motion.exr")
            motion.paste(display(frame), (col * 320, row + 20))
            measured["moving_frame"] = measure(frame, reference, patches, lines)
            if scale != 1:
                measured["moving_frame"]["radiance_mode"] = measure(frame, reference * scale, patches, lines)
            for state, values in [("settled", measured), ("moving", measured["moving_frame"])]:
                comparable = values.get("radiance_mode", values)
                for patch, entry in comparable["flat_9x9"].items():
                    error = entry["mean_rgb_relative_error"]
                    if error > 0.05:
                        failures.append(f"{pose}/{mode}/{state}/{patch}: {100 * error:.2f}%")
                for scan in comparable["spoon_edges"]:
                    if "failed" in scan or max(scan["edge_error_px"]) > 2:
                        failures.append(f"{pose}/{mode}/{state}/row {scan['row']}: {scan.get('failed', scan.get('edge_error_px'))}")
            record[mode] = measured
            comparison.paste(display(result), (col * 320, row + 20))
        report[pose] = record
    comparison.save(args.out / "kitchen-comparison.png")
    motion.save(args.out / "kitchen-motion.png")
    (args.out / "visual-targets.json").write_text(json.dumps({
        "edge_limit_px": 2, "flat_relative_limit": 0.05, "failures": failures,
    }, indent=2) + "\n")
    (args.out / "measurements.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.profiles:
        adapter = json.loads((args.solarik / "manifest.json").read_text())["adapter"]
        profiles = []
        timing_failures = []
        for directory, size, hz in zip(args.profiles, [(1280, 720), (1920, 1080)], [30, 60]):
            result, missed = frame_profile(directory, size, hz, adapter)
            profiles.append(result)
            timing_failures.extend(missed)
        (args.out / "frame-targets.json").write_text(json.dumps({
            "adapter": adapter, "profiles": profiles, "failures": timing_failures,
        }, indent=2) + "\n")
        failures.extend(timing_failures)
    if args.require_targets and failures:
        raise SystemExit(f"{len(failures)} targets missed; see {args.out}")


if __name__ == "__main__":
    main()
