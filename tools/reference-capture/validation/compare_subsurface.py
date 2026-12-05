"""Compare Solarik reference renders of the subsurface cases with Blender Cycles.

  uv run --no-project --with numpy --with openexr --with pillow python \
    compare_subsurface.py subsurface_cases.json SOLARIK_DIR CYCLES_DIR OUTPUT_DIR

SOLARIK_DIR comes from `solarik-reference --scene subsurface --mode reference`
(or `--mode realtime` with `--renderer realtime`) and CYCLES_DIR from
subsurface_cycles.py. Both renders must use the case file's
dimensions and at least two seeds.

Each image is averaged over rows into a radiance profile across x, the world
axis that runs across the shadow edge (slab) or along the thickness (wedge).
Slab measurements, per colour channel:
  lit radiance        mean radiance 20 to 45 mm into the lit half
  carried light       integral of radiance over the shadowed half, 0 to 45 mm
                      from the edge, in radiance x mm: the light that crossed the
                      edge under the surface
  mean distance       radiance-weighted mean distance from the edge of the light
                      in the shadowed half, in mm: the profile width
  worst column        largest column difference divided by the Cycles lit radiance
Wedge measurements: mean radiance in eight 9.5 mm bands along the wedge, each
with its mean thickness. Bands where Cycles is below 1% of that channel's
brightest band are reported but not tested.

A measurement passes when the difference is within its limit, or within four
combined standard errors of the seed means when noise is larger than the limit.
--cases selects a comma-separated subset of the case names; all cases run by default.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import OpenEXR
from PIL import Image, ImageDraw

LIMITS = {"lit": 0.03, "carried": 0.05, "distance": 0.05, "worst_column": 0.05, "wedge": 0.03}
CHANNELS = ("red", "green", "blue")


def rgb(path, dimensions):
    values = OpenEXR.File(str(path)).channels()["RGB"].pixels.astype(np.float64)
    width, height = dimensions
    if values.shape != (height, width, 3) or not np.isfinite(values).all():
        raise ValueError(f"expected finite {width} by {height} linear RGB in {path}")
    return values


def seeds_of(directory, renderer, case):
    manifest = json.loads((directory / "manifest.json").read_text())
    files = [image["file"] for image in manifest["images"] if image["scene"] == case
             and image.get("renderer", "cycles") in (renderer, "cycles")]
    if len(files) < 2:
        raise ValueError(f"{directory} needs at least two seeds of {case}")
    return manifest, [directory / f for f in files]


def coordinates(spec, case):
    """World x of each column centre and world z of each row centre, in metres."""
    width, height = spec["dimensions"]
    distance = spec["camera_distance_m"]
    if case["view"] == "below" and case["body"] == "slab":
        distance -= spec["slab"]["thickness_m"]
    metres_per_pixel = 2 * distance * math.tan(math.radians(spec["vertical_fov_degrees"]) / 2) / height
    x = (np.arange(width) + 0.5 - width / 2) * metres_per_pixel
    z = (np.arange(height) + 0.5 - height / 2) * metres_per_pixel
    return x, z, metres_per_pixel


def profiles(images, rows):
    stack = np.stack([image[rows].mean(axis=0) for image in images])
    mean = stack.mean(axis=0)
    error = stack.std(axis=0, ddof=1) / math.sqrt(len(images))
    return mean, error, stack


def slab_measures(x, mpp, per_seed):
    lit = (x > 0.020) & (x < 0.045)
    shadow = (x < 0) & (x > -0.045)
    out = []
    for profile in per_seed:
        carried = profile[shadow].sum(axis=0) * mpp * 1000
        distance = (np.abs(x[shadow])[:, None] * profile[shadow]).sum(axis=0) / profile[shadow].sum(axis=0) * 1000
        out.append({"lit": profile[lit].mean(axis=0), "carried": carried, "distance": distance})
    return {key: (np.mean([o[key] for o in out], axis=0),
                  np.std([o[key] for o in out], axis=0, ddof=1) / math.sqrt(len(out)))
            for key in out[0]}


def verdict(ours, theirs, our_error, their_error, limit, scale=None):
    scale = np.abs(theirs) if scale is None else scale
    difference = ours - theirs
    noise = 4 * np.hypot(our_error, their_error)
    allowed = np.maximum(limit * scale, noise)
    return difference, allowed, bool(np.all(np.abs(difference) <= allowed))


def display(values):
    x = np.maximum(values, 0)
    x = x / (1 + x)
    srgb = np.where(x < 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
    return Image.fromarray(np.rint(255 * np.clip(srgb, 0, 1)).astype(np.uint8))


def plot(x, ours, theirs, title, path):
    width, height, margin = 768, 320, 28
    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    top = max(ours.max(), theirs.max()) * 1.05
    px = lambda i: margin + (width - 2 * margin) * i / (len(x) - 1)
    py = lambda v: height - margin - (height - 2 * margin) * v / top
    colours = ((200, 30, 30), (30, 150, 30), (30, 60, 220))
    for c, colour in enumerate(colours):
        draw.line([(px(i), py(v)) for i, v in enumerate(theirs[:, c])], fill=colour, width=3)
        draw.line([(px(i), py(v)) for i, v in enumerate(ours[:, c])], fill=(0, 0, 0), width=1)
    draw.text((margin, 6), f"{title}: Cycles thick colour lines, Solarik thin black lines; "
              f"x {x[0]*1000:.0f} to {x[-1]*1000:.0f} mm", fill=(0, 0, 0))
    image.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("solarik", type=Path)
    parser.add_argument("cycles", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--renderer", choices=("reference", "realtime"), default="reference",
                        help="Solarik renderer whose images are compared")
    parser.add_argument("--cases", help="comma-separated case names to compare (default: all)")
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    if args.cases:
        selected = args.cases.split(",")
        unknown = sorted(set(selected) - {case["name"] for case in spec["cases"]})
        if unknown:
            raise SystemExit(f"unknown cases: {', '.join(unknown)}")
        spec["cases"] = [case for case in spec["cases"] if case["name"] in selected]
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"limits": LIMITS, "cases": []}
    passed = True
    for case in spec["cases"]:
        name = case["name"]
        solarik_manifest, solarik_files = seeds_of(args.solarik, args.renderer, name)
        _, cycles_files = seeds_of(args.cycles, "cycles", name)
        ours_images = [rgb(f, spec["dimensions"]) for f in solarik_files]
        theirs_images = [rgb(f, spec["dimensions"]) for f in cycles_files]
        x, z, mpp = coordinates(spec, case)
        rows = np.abs(z) < (0.015 if case["body"] == "wedge" else 1.0)
        ours, ours_error, ours_seeds = profiles(ours_images, rows)
        theirs, theirs_error, theirs_seeds = profiles(theirs_images, rows)
        entry = {"case": name, "solarik_samples": [i["samples"] for i in solarik_manifest["images"] if i["scene"] == name],
                 "solarik_files": [f.name for f in solarik_files], "cycles_files": [f.name for f in cycles_files]}
        if case["body"] == "slab":
            a = slab_measures(x, mpp, ours_seeds)
            b = slab_measures(x, mpp, theirs_seeds)
            for key in ("lit", "carried", "distance"):
                difference, allowed, ok = verdict(a[key][0], b[key][0], a[key][1], b[key][1], LIMITS[key])
                entry[key] = {"solarik": a[key][0].tolist(), "cycles": b[key][0].tolist(),
                              "relative_difference": (difference / b[key][0]).tolist(),
                              "allowed_relative": (allowed / np.abs(b[key][0])).tolist(), "pass": ok}
                passed &= ok
            span = np.abs(x) < 0.045
            lit = b["lit"][0]
            column = (ours[span] - theirs[span]) / lit
            noise = 4 * np.hypot(ours_error[span], theirs_error[span]) / lit
            worst = np.abs(column).max(axis=0)
            ok = bool(np.all(np.abs(column) <= np.maximum(LIMITS["worst_column"], noise)))
            entry["worst_column"] = {"relative_to_lit": worst.tolist(),
                                     "at_mm": (x[span][np.abs(column).argmax(axis=0)] * 1000).tolist(), "pass": ok}
            passed &= ok
        else:
            w = spec["wedge"]
            half = w["width_m"] / 2
            edges = np.linspace(-half + 0.002, half - 0.002, 9)
            bands = []
            band_pass = True
            peak = None
            means = []
            for lo, hi in zip(edges[:-1], edges[1:]):
                cols = (x >= lo) & (x < hi)
                o = np.array([s[cols].mean(axis=0) for s in ours_seeds])
                t = np.array([s[cols].mean(axis=0) for s in theirs_seeds])
                means.append((lo, hi, o, t))
            peak = np.max([t.mean(axis=0) for *_, t in means], axis=0)
            for lo, hi, o, t in means:
                om, te = o.mean(axis=0), t.mean(axis=0)
                oe = o.std(axis=0, ddof=1) / math.sqrt(len(o))
                tee = t.std(axis=0, ddof=1) / math.sqrt(len(t))
                difference, allowed, _ = verdict(om, te, oe, tee, LIMITS["wedge"])
                tested = te >= 0.01 * peak
                ok = bool(np.all((np.abs(difference) <= allowed) | ~tested))
                band_pass &= ok
                mid = (lo + hi) / 2
                thickness = w["thin_end_m"] + (mid + half) / w["width_m"] * (w["thick_end_m"] - w["thin_end_m"])
                bands.append({"x_mm": [lo * 1000, hi * 1000], "mean_thickness_mm": thickness * 1000,
                              "solarik": om.tolist(), "cycles": te.tolist(),
                              "relative_difference": (difference / te).tolist(),
                              "tested": tested.tolist(), "pass": ok})
            entry["bands"] = bands
            entry["pass"] = band_pass
            passed &= band_pass
        plot(x, ours, theirs, name, args.output / f"{name}-profile.png")
        pair = Image.new("RGB", (2 * spec["dimensions"][0], spec["dimensions"][1]))
        pair.paste(display(np.mean(ours_images, axis=0)), (0, 0))
        pair.paste(display(np.mean(theirs_images, axis=0)), (spec["dimensions"][0], 0))
        pair.save(args.output / f"{name}-solarik-left-cycles-right.png")
        report["cases"].append(entry)
    report["pass"] = passed
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    for entry in report["cases"]:
        print(entry["case"])
        for key in ("lit", "carried", "distance"):
            if key in entry:
                e = entry[key]
                print(f"  {key:9} " + "  ".join(
                    f"{c} {s:.4f}/{t:.4f} ({100*d:+.2f}%)" for c, s, t, d in
                    zip(CHANNELS, e["solarik"], e["cycles"], e["relative_difference"])) + f"  pass={e['pass']}")
        if "worst_column" in entry:
            e = entry["worst_column"]
            print("  worst column " + "  ".join(f"{c} {100*v:.2f}% at {mm:+.1f} mm" for c, v, mm in
                                                zip(CHANNELS, e["relative_to_lit"], e["at_mm"])) + f"  pass={e['pass']}")
        for band in entry.get("bands", []):
            print(f"  {band['mean_thickness_mm']:5.2f} mm " + "  ".join(
                f"{c} {s:.4f}/{t:.4f} ({100*d:+.2f}%{'' if k else ', untested'})" for c, s, t, d, k in
                zip(CHANNELS, band["solarik"], band["cycles"], band["relative_difference"], band["tested"]))
                  + f"  pass={band['pass']}")
    print("PASS" if passed else "FAIL")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
