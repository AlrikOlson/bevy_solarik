"""Compare native-resolution ray-lit furnace playbacks with identical frames and exposure."""
import argparse
import json
from pathlib import Path

import numpy as np

from compare_furnace_scattering import error, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path, help="Contains the outside and inside captures")
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    results = {}
    failures = []
    for eye in ("outside", "inside"):
        shots = {}
        for pose in ("shut", "ajar", "open"):
            manifest = f"scene-{pose}.json"
            matched = [(root / eye / manifest).read_bytes() for root in (args.baseline, args.candidate)]
            if matched[0] != matched[1]:
                raise ValueError(f"{eye} {pose} has different scene inputs")
            for phase in ("clear", "edited"):
                name = f"{phase}-{pose}.exr"
                baseline = read(args.baseline / eye / name)
                candidate = read(args.candidate / eye / name)
                if candidate.shape != baseline.shape or baseline.shape[:2] != (1080, 1920):
                    raise ValueError(f"{eye} {name} needs matching full-resolution images")
                luminance = baseline @ np.array([0.2126, 0.7152, 0.0722])
                dx = np.diff(luminance, axis=1, prepend=luminance[:, :1])
                dy = np.diff(luminance, axis=0, prepend=luminance[:1])
                masks = {"whole": np.ones(luminance.shape, dtype=bool),
                         "strong_edges": np.maximum(np.abs(dx), np.abs(dy)) >= 0.025,
                         "hot_strip": baseline[:, :, 0] >= 0.85}
                metrics = {}
                for region, mask in masks.items():
                    if not mask.any():
                        raise ValueError(f"{eye} {name} has no pixels in {region}")
                    metrics[region] = dict(pixels=int(mask.sum()), **error(candidate[mask], baseline[mask]))
                if (metrics["whole"]["relative_l1"] > 0.02 or
                        metrics["strong_edges"]["relative_l1"] > 0.03 or
                        metrics["hot_strip"]["relative_l1"] > 0.01):
                    failures.append(f"{eye} {name}")
                shots[name] = metrics
        results[eye] = shots
    args.report.write_text(json.dumps(results, indent=2) + "\n")
    if failures:
        raise ValueError(f"Furnace image tolerances exceeded in {', '.join(failures)}")


if __name__ == "__main__":
    main()
