"""Compare live Solarik transmission to both independent Cycles runs."""
import argparse
import json
import math
from pathlib import Path


def compare(solarik, cycles):
    results = {}
    for mode in ("realtime", "reference"):
        for path in ("outside", "inside", "mirror", "shadow"):
            key = f"{mode}-{path}"
            values = solarik[key]
            seeds = cycles["paths"][path]["measured"]
            if len(values) != 7 or len(seeds) != 2 or any(len(row) != len(values) for row in seeds):
                raise ValueError(f"{key} needs seven fields and both reference seeds")
            absolute = []
            relative = []
            for row in seeds:
                for value, target in zip(values, row):
                    if not (math.isfinite(value) and math.isfinite(target) and target >= 0):
                        raise ValueError(f"{key} contains invalid transmission")
                    absolute.append(abs(value - target))
                    if target >= 0.01:
                        relative.append(abs(value / target - 1))
            results[key] = {
                "comparisons": len(absolute),
                "max_absolute": max(absolute),
                "max_relative_above_0.01": max(relative),
                "passed": max(absolute) <= 0.012 and max(relative) <= 0.05,
            }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solarik", type=Path)
    parser.add_argument("cycles", type=Path)
    args = parser.parse_args()
    results = compare(json.loads(args.solarik.read_text()), json.loads(args.cycles.read_text()))
    print(json.dumps(results, indent=2))
    return 0 if all(row["passed"] for row in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
