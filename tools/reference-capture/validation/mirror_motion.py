"""Check actual mirror-history readbacks against independently unfolded badge geometry."""
import argparse
import json
from pathlib import Path

import numpy as np
import OpenEXR


def rgb(path):
    channels = OpenEXR.File(str(path)).channels()
    return next(value.pixels[..., :3] for value in channels.values() if value.pixels.ndim == 3)


def reflection(plane):
    point, normal = np.asarray(plane)
    normal = normal / np.linalg.norm(normal)
    h = np.eye(4)
    h[:3, :3] -= 2 * np.outer(normal, normal)
    h[:3, 3] = 2 * normal * (normal @ point)
    return h


def transform(m, points):
    p = points @ m.T
    return p / p[..., 3:]


def read_guides(directory, frame, view, size):
    w, h = size
    stem = directory / f"frame-{frame:03}-{view}"
    g = np.fromfile(stem.with_suffix(".guides"), "<u4").reshape(h, w, 4)
    count = np.fromfile(stem.with_suffix(".specular"), "<f2").reshape(h, w, 4)[..., 3]
    return g, count


def image_error(source, reference, mask):
    diff = np.log1p(np.maximum(rgb(source)[mask], 0)) - np.log1p(np.maximum(reference[mask], 0))
    return float(np.mean(np.square(diff)))


def budget_quality(directories, capture, cycles):
    reference = rgb(cycles / "frame-000-0.exr")
    height, width = reference.shape[:2]
    guides, _ = read_guides(capture, 0, 0, (width, height))
    mask = guides[..., 0] >> 31 != 0
    by_mode = {}
    budgets, seed_sets = set(), set()
    for directory in directories:
        manifest = json.loads((directory / "manifest.json").read_text())
        budget = manifest["budget"]["completed_frame_ms_per_seed"]
        budgets.add(budget)
        seed_sets.add(tuple(image["seed"] for image in manifest["images"]))
        measured, last, means = [], [], []
        for image in manifest["images"]:
            frames = image["measurements"]["frame_ms"]
            assert sum(frames[:-1]) < budget <= sum(frames)
            measured.append(round(sum(frames), 3))
            last.append(image_error(directory / image["last_realtime_frame"], reference, mask))
            means.append(image_error(directory / image["file"], reference, mask))
        by_mode[manifest["realtime_denoising"]] = {
            "measured_ms": measured, "last_rmse": float(np.sqrt(np.mean(last))),
            "mean_rmse": float(np.sqrt(np.mean(means))),
        }
    assert len(budgets) == len(seed_sets) == 1
    assert by_mode["spatiotemporal"]["last_rmse"] < by_mode["raw"]["last_rmse"]
    return by_mode


def verify(directory, cycles, raw=None, before=None, budget=None, full_resolution=None):
    log = json.loads((directory / "frames.json").read_text())
    size = np.array(log["size"])
    y, x = np.indices(tuple(size[::-1]))
    one = np.ones_like(x)
    ndc = np.stack(((x + .5) / size[0] * 2 - 1, 1 - (y + .5) / size[1] * 2, one, one), -1)
    results, disocclusions, accepted_wrong, accepted = [], 0, 0, 0
    errors, raw_errors, base_errors = [], [], []
    for frame in [30, 60, 90]:
        now, old = log["frames"][frame], log["frames"][frame-1]
        for view in range(2):
            label = f"frame-{frame:03}-{view}.exr"
            image = rgb(cycles / label)
            badge_pixels = (image[..., 0] > 2.5 * image[..., 1]) & (image[..., 0] > .004)
            g, count = read_guides(directory, frame, view, size)
            prior, _ = read_guides(directory, frame-1, view, size)
            tagged = (g[..., 0] >> 31) != 0
            motion = np.where(tagged, g[..., 2], np.uint32(0)).view("<f2").reshape(*x.shape, 2).astype(float) * size
            q = np.floor(np.stack((x, y), -1) - motion + .5).astype(int)
            inside = np.all((q >= 0) & (q < size), -1)
            q = np.clip(q, 0, size-1)
            prev = prior[q[..., 1], q[..., 0]]
            previous_depth = (prev[..., 0] & 0x7fffffff).view("<f4")
            expected_depth = (g[..., 3] & 0x3ffffffc).view("<f4")
            disoccluded = tagged & (~inside | ((prev[..., 0] >> 31) == 0) | (prev[..., 1] != g[..., 1])
                                    | (np.abs(previous_depth - expected_depth) > .00251 * expected_depth))
            history = (count > 1) | ((g[..., 3] >> 31) != 0)
            disocclusions += int(disoccluded.sum())
            accepted_wrong += int((history & disoccluded).sum())
            accepted += int((tagged & history).sum())
            if raw and before:
                errors.append(image_error(directory / label, image, tagged))
                raw_errors.append(image_error(raw / label, image, tagged))
                base_errors.append(image_error(before / label, image, tagged))
            clip = np.array(now["clip_from_world"][view]).T
            old_clip = np.array(old["clip_from_world"][view]).T
            eye_h = np.linalg.inv(clip) @ [0, 0, 1, 0]
            eye = eye_h / eye_h[3]
            near = transform(np.linalg.inv(clip), ndc)
            a, b = np.eye(4), np.eye(4)
            for depth in (1, 2):
                a = a @ reflection(now["mirror_planes"][depth-1])
                b = b @ reflection(old["mirror_planes"][depth-1])
                # Intersect the camera ray with the actual front or back of the thin cuboid.
                origin = np.linalg.inv(a) @ eye
                direction = transform(np.linalg.inv(a), near) - origin
                center = np.array(now["badge"])
                face = center[2] + np.copysign(.004, origin[2] - center[2])
                points = origin + direction * ((face-origin[2]) / direction[..., 2])[..., None]
                interior = (np.abs(points[..., 0]-center[0]) < .068) & (np.abs(points[..., 1]-center[1]) < .042)
                visible = interior & badge_pixels
                if not np.any(visible):
                    continue
                current_clip = transform(clip @ a, points)
                previous_points = points.copy()
                previous_points[..., :3] += np.array(old["badge"]) - center
                previous_clip = transform(old_clip @ b, previous_points)
                expected = (current_clip[..., :2] - previous_clip[..., :2]) * [.5, -.5] * size
                depth_error = np.abs((g[..., 0] & 0x7fffffff).view("<f4") - current_clip[..., 2])
                matched = visible & tagged & (depth_error < .001 * current_clip[..., 2])
                if not np.any(matched):
                    continue
                e = np.linalg.norm((motion - expected)[matched], axis=-1)
                results.append(dict(frame=frame, view=view, reflections=depth, pixels=len(e),
                                    visible=int(visible.sum()), max_px=float(e.max()), p99_px=float(np.quantile(e, .99))))
    record = dict(samples=results, disocclusions=disocclusions, accepted_wrong=accepted_wrong, accepted=accepted)
    if errors:
        record["log_rgb_rmse"] = {k: float(np.sqrt(np.mean(v))) for k, v in
                                  [("native", errors), ("raw", raw_errors), ("before", base_errors)]}
        assert record["log_rgb_rmse"]["native"] < min(record["log_rgb_rmse"][k] for k in ("raw", "before"))
    if budget:
        record["equal_completed_frame_budget"] = budget_quality(budget, directory, cycles)
    if full_resolution:
        raw_dir, native_dir, image_path = full_resolution
        reference = rgb(image_path)
        height, width = reference.shape[:2]
        guides, _ = read_guides(native_dir, 60, 0, (width, height))
        mask = guides[..., 0] >> 31 != 0
        label = "frame-060-0.exr"
        full = {name: float(np.sqrt(image_error(source / label, reference, mask)))
                for name, source in (("raw", raw_dir), ("native", native_dir))}
        assert full["native"] < full["raw"]
        record["full_resolution_reflected_rmse"] = full
    print(json.dumps(record, indent=2))
    # The rear camera sees the badge directly at 30 and 60. These eight reflected
    # silhouettes are independently visible in Cycles, including both depths at 90.
    expected = {(frame, 0, depth) for frame in (30, 60, 90) for depth in (1, 2)}
    expected.update((90, 1, depth) for depth in (1, 2))
    assert {(s["frame"], s["view"], s["reflections"]) for s in results} == expected
    assert all(s["pixels"] == s["visible"] for s in results)
    assert max(s["max_px"] for s in results) <= 1.0
    assert accepted > 0 and disocclusions > 0 and accepted_wrong == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("cycles", type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--before", type=Path)
    parser.add_argument("--budget", nargs=2, type=Path, metavar=("RAW", "NATIVE"))
    parser.add_argument("--full-resolution", nargs=3, type=Path, metavar=("RAW", "NATIVE", "CYCLES_EXR"))
    args = parser.parse_args()
    verify(args.capture, args.cycles, args.raw, args.before, args.budget, args.full_resolution)
