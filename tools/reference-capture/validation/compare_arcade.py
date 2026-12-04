"""Measure column and mirror edge displacements in the offscreen arcade traversal."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, find_objects


def image(path):
    with Image.open(path) as source:
        return np.array(source)


def edges(reference, candidate):
    # Each label is a distinct physical column. Never match pixels to its neighbour.
    a = np.where((reference > 0) & (reference <= 72), reference, 0)
    b = np.where((candidate > 0) & (candidate <= 72), candidate, 0)
    bounds_a, bounds_b = find_objects(a, max_label=72), find_objects(b, max_label=72)
    errors, lost, extra = [], [], []
    for label, (ra, rb) in enumerate(zip(bounds_a, bounds_b), 1):
        if ra is None and rb is None:
            continue
        if rb is None or ra is None:
            missing = np.count_nonzero((a if rb is None else b) == label)
            (lost if rb is None else extra).append([label, int(missing)])
            continue
        region = tuple(slice(min(x.start, y.start), max(x.stop, y.stop)) for x, y in zip(ra, rb))
        first, second = a[region] == label, b[region] == label
        for src, dst in ((first, second), (second, first)):
            difference = src & ~dst
            if difference.any():
                errors.extend(distance_transform_edt(~dst)[difference])
    distances = np.array(errors)
    return {
        "reference_pixels": int(np.count_nonzero(a)),
        "changed_label_pixels": int(np.count_nonzero(a != b)),
        "beyond_one_pixel": int(np.count_nonzero(distances > 1.0)),
        "max_distance_px": float(max(errors, default=0.0)),
        "disappeared": lost, "appeared": extra,
    }


def compare(reference, candidate):
    output = []
    for path in sorted(reference.glob("surfaces-*.png")):
        frame = int(path.stem.split("-")[1])
        first, second = image(path), image(candidate / path.name)
        depth_name = f"depth-{frame:03}.png"
        depth_ref, depth = image(reference / depth_name), image(candidate / depth_name)
        output.append({
            "frame": frame,
            "direct": edges(first[:, :, 0], second[:, :, 0]),
            "mirror": edges(first[:, :, 1], second[:, :, 1]),
            "raster_coverage": edges((depth_ref != 0).astype(np.uint8), (depth != 0).astype(np.uint8)),
            "raster_missing_to_clear": int(np.count_nonzero((depth_ref != 0) & (depth == 0))),
            "raster_added_to_clear": int(np.count_nonzero((depth_ref == 0) & (depth != 0))),
            "raster_depth_changes_over_10cm": int(np.count_nonzero(
                np.abs(depth_ref.astype(np.int32) - depth.astype(np.int32)) > 100)),
        })
    if [s["frame"] for s in output] != [0, 42, 55, 75, 101, 119]:
        raise ValueError("missing a recorded camera pose")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exact", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-one-pixel", action="store_true",
                        help="fail for lost surfaces or a silhouette displaced over one pixel")
    opts = parser.parse_args()
    result = compare(opts.exact, opts.candidate)
    opts.output.write_text(json.dumps(result, indent=2) + "\n")
    if opts.require_one_pixel:
        for frame in result:
            for kind in ("direct", "mirror", "raster_coverage"):
                edge = frame[kind]
                if edge["beyond_one_pixel"] or edge["disappeared"] or edge["appeared"]:
                    raise SystemExit(f"Frame {frame['frame']} {kind} exceeded the one-pixel silhouette budget")
