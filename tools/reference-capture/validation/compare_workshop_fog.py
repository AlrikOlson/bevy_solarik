"""Compare two matched workshop replays, including the scene-linear GPU readbacks."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import OpenEXR


def percentiles(times):
    ordered = sorted(times)
    return {f"p{p}": ordered[math.ceil(len(ordered) * p / 100) - 1] for p in (50, 95, 99)}


def compare(before, after):
    runs = [json.loads((directory / "frames.json").read_text()) for directory in (before, after)]
    for key in ("adapter", "size", "directional_lights", "point_lights", "steps", "field", "frames"):
        if runs[0][key] != runs[1][key]:
            raise ValueError(f"Mismatched {key}")
    images = {}
    for name in ("clear", "start", "end"):
        a, b = [OpenEXR.File(str(directory / f"{name}.exr")).channels()["RGB"].pixels
                for directory in (before, after)]
        width, height = runs[0]["size"]
        if a.shape != (height, width, 3) or b.shape != a.shape:
            raise ValueError(f"Mismatched {name} image dimensions")
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError(f"Non-finite HDR in {name}")
        images[name] = int(np.any(a != b, axis=2).sum())
    readings = [{"clear_ms": percentiles(r["clear_frame_ms"]), "fog_ms": percentiles(r["fog_frame_ms"]),
                 "peak_device_bytes": r["peak_device_bytes"]} for r in runs]
    return {"before": readings[0], "after": readings[1], "changed_hdr_pixels": images}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    result = compare(args.before, args.after)
    print(json.dumps(result, indent=2))
    if any(result["changed_hdr_pixels"].values()):
        raise SystemExit("The HDR controls differ")
