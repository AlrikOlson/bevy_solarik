"""Check both cameras on the frame their live paint reaches full resolution."""
import argparse
import json
from pathlib import Path

import numpy as np

from compare_furnace_scattering import read
from compare_kitchen import LUMA


def compare(baseline, candidate, cycles):
    frame = 143
    runs = [json.loads((root / "frames.json").read_text()) for root in (baseline, candidate)]
    if runs[0]["seed"] != runs[1]["seed"]:
        raise ValueError("The lighting seeds must match")
    for run in runs:
        rows = run["frames"]
        if (rows[frame]["views"], rows[frame - 1]["paint_width"], rows[frame]["paint_width"]) != (2, 16, 512):
            raise ValueError("The replay must include both cameras and the 16-to-512 paint transition")
    for name in ("pose-143.json", "paint-143.png", "leaf-143.png"):
        if (baseline / name).read_bytes() != (candidate / name).read_bytes():
            raise ValueError(f"Different scene inputs in {name}")

    reference = read(cycles)
    height, width = reference.shape[:2]
    if any(run["size"] != [width, height] for run in runs):
        raise ValueError("The reference and game dimensions must match")
    mask = np.fromfile(baseline / "mask-143.rgba", np.uint8).reshape(height, width, 4)
    regions = {"whole": np.ones((height, width), dtype=bool)}
    for lane, path in enumerate(("direct", "reflected")):
        for value, material in ((1, "paint"), (2, "cloth")):
            region = mask[..., lane] == value
            if not region.any():
                raise ValueError(f"No {path} {material} pixels")
            regions[f"{path}_{material}"] = region
    paint = regions["reflected_paint"]
    luma = reference @ LUMA
    regions["dim_reflected_paint"] = paint & (luma <= np.quantile(luma[paint], 0.25))

    report = []
    for view in (0, 1):
        for label, root in (("baseline", baseline), ("candidate", candidate)):
            image = read(root / f"frame-143-{view}.exr")
            if image.shape != reference.shape:
                raise ValueError(f"Different image dimensions in {root}, view {view}")
            delta = image - reference
            for name, pixels in regions.items():
                errors = delta[pixels]
                report.append(dict(view=view, build=label, region=name, pixels=int(pixels.sum()),
                                   mae=float(np.abs(errors).mean()), rmse=float(np.sqrt(np.square(errors).mean()))))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("baseline", "candidate", "cycles", "report"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    args = parser.parse_args()
    results = compare(args.baseline, args.candidate, args.cycles)
    args.report.write_text(json.dumps(results, indent=2) + "\n")
    for metric in ("whole", "dim_reflected_paint"):
        for view in (0, 1):
            before, after = [r for r in results if r["region"] == metric and r["view"] == view]
            if after["rmse"] > before["rmse"]:
                raise SystemExit(f"{metric} RMSE increased in view {view}")
