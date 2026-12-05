"""Measure noise and lag of a realtime replay against a per-frame reference replay.

  uv run --no-project --with numpy --with openexr --with pillow python \
    motion_noise.py SCENE REALTIME_FRAMES REFERENCE_FRAMES OUTPUT.json [--plot OUTPUT.png]

REALTIME_FRAMES and REFERENCE_FRAMES are the `*-frames` directories written by
`solarik-reference --replay --frames` with `--mode realtime` and with
`--mode reference --motion-reference-spp N`. SCENE is studio or sun-fence; it
selects the regions and the frame windows. The camera does not move in either
scene, so the same pixels show the same surfaces in every frame.

Each pixel's linear luminance Y = 0.2126 R + 0.7152 G + 0.0722 B is mapped to
the display value v = eY / (1 + eY), with e = 1 / 1.2 the exposure of EV100 0,
so that single very bright pixels count as much as the viewer sees them. For
each region, with d = realtime v - reference v per pixel and frame:
  error      root mean square of d over the region and the moving window,
             divided by the mean reference luminance there
  noise      temporal standard deviation of d at each pixel over the moving
             window, root-mean-square over the region, divided by the mean
             reference luminance
  flicker    the same as noise, after removing a linear trend between
             neighbouring frames from d: the change of d from one frame to the
             next. A shadow edge that is blurred and moves changes d slowly and
             adds to noise but not to flicker
  bias       mean over the region of |mean of d over the window|, divided by
             the mean reference luminance: light that lags or is missing
  reference noise
             temporal standard deviation of the reference after removing a
             linear trend between neighbouring frames, divided by its mean:
             the noise floor of the measurement
For each abrupt event (sun-fence only), the mean absolute region error of each
of the 8 frames after the event, divided by the region's lit level: the larger
mean reference luminance of the frame before the event and the eighth frame
after it. The steady error is the median of the 10 frames before the next
event (or before the end of the replay): the error the renderer reaches under
the lighting that follows the event. `frames_to_settle` is the first frame
after which every error is at most 1.5 times the steady error plus 0.01. After
the sun switches off, `residual` is the realtime region's linear luminance
divided by its value in the last lit frame.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import OpenEXR
from PIL import Image, ImageDraw

# Regions as (left, top, right, bottom) fractions of the image, at the scene camera.
SCENES = {
    "studio": {
        "window": (10, 80),
        "regions": {
            "face": (0.14, 0.11, 0.30, 0.44),
            "candle": (0.495, 0.55, 0.56, 0.80),
            "marble": (0.69, 0.63, 0.82, 0.77),
            "floor": (0.60, 0.84, 0.95, 0.97),
        },
        "events": {},
    },
    "sun-fence": {
        "window": (10, 60),
        "regions": {
            "floor": (0.19, 0.64, 0.81, 0.94),
            "fence": (0.34, 0.17, 0.66, 0.48),
            "matte sphere": (0.595, 0.515, 0.685, 0.68),
            "polished sphere": (0.315, 0.515, 0.405, 0.68),
        },
        "events": {"jump": 60, "off": 90, "on": 105},
    },
}
AFTER = 8
BEFORE = 10
EXPOSURE = 1 / 1.2


def luminance(path):
    rgb = OpenEXR.File(str(path)).channels()["RGB"].pixels.astype(np.float64)
    if not np.isfinite(rgb).all():
        raise ValueError(f"non-finite pixels in {path}")
    return rgb @ np.array([0.2126, 0.7152, 0.0722])


def frames(directory):
    files = sorted(Path(directory).glob("frame-*.exr"))
    if not files:
        raise SystemExit(f"no frame-*.exr in {directory}")
    return np.stack([luminance(f) for f in files])


def display(y):
    x = EXPOSURE * np.maximum(y, 0)
    return x / (1 + x)


def masks(shape, regions):
    height, width = shape
    out = {}
    for name, (x0, y0, x1, y1) in regions.items():
        mask = np.zeros(shape, bool)
        mask[round(y0 * height):round(y1 * height), round(x0 * width):round(x1 * width)] = True
        out[name] = mask
    return out


def window_measures(ours, theirs, mask, window):
    a, b = window
    d = ours[a:b][:, mask] - theirs[a:b][:, mask]
    mean = theirs[a:b][:, mask].mean()
    ref = theirs[a:b][:, mask]
    # Remove the linear trend of neighbouring frames: for white noise of
    # variance s², x[t] - (x[t-1] + x[t+1]) / 2 has variance 1.5 s².
    detrended = ref[1:-1] - 0.5 * (ref[:-2] + ref[2:])
    d_detrended = d[1:-1] - 0.5 * (d[:-2] + d[2:])
    return {
        "mean_reference": float(mean),
        "error": float(np.sqrt((d ** 2).mean()) / mean),
        "noise": float(np.sqrt(d.var(axis=0, ddof=1).mean()) / mean),
        "flicker": float(np.sqrt(d_detrended.var(axis=0, ddof=1).mean() / 1.5) / mean),
        "bias": float(np.abs(d.mean(axis=0)).mean() / mean),
        "reference_noise": float(np.sqrt(detrended.var(axis=0, ddof=1).mean() / 1.5) / mean),
    }


def event_measures(ours, theirs, mask, frame, linear, settled_end, light_off):
    level = max(theirs[frame - 1][mask].mean(), theirs[frame + AFTER - 1][mask].mean())
    if level <= 0:
        raise ValueError("region is dark before and after the event")
    region_error = lambda t: np.abs(ours[t][mask] - theirs[t][mask]).mean() / level
    error = [float(region_error(t)) for t in range(frame, frame + AFTER)]
    steady = float(np.median([region_error(t) for t in range(settled_end - BEFORE, settled_end)]))
    settled = next((k for k in range(AFTER) if all(e <= 1.5 * steady + 0.01 for e in error[k:])), None)
    entry = {"error_after": error, "steady_error": steady, "frames_to_settle": settled}
    last_lit = linear[frame - 1][mask].mean()
    if light_off and last_lit > 0:
        entry["residual"] = [float(linear[t][mask].mean() / last_lit) for t in range(frame, frame + AFTER)]
    return entry


def plot(curves, events, path):
    width, height, margin = 960, 360, 36
    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    count = len(next(iter(curves.values()))[0])
    top = max(max(max(o), max(t)) for o, t in curves.values()) * 1.05
    px = lambda i: margin + (width - 2 * margin) * i / (count - 1)
    py = lambda v: height - margin - (height - 2 * margin) * v / top
    colours = [(200, 30, 30), (30, 140, 30), (30, 60, 220), (160, 90, 0)]
    for frame in events.values():
        draw.line([(px(frame), margin), (px(frame), height - margin)], fill=(180, 180, 180))
    for colour, (name, (ours, theirs)) in zip(colours, curves.items()):
        draw.line([(px(i), py(v)) for i, v in enumerate(theirs)], fill=colour, width=3)
        draw.line([(px(i), py(v)) for i, v in enumerate(ours)], fill=(0, 0, 0), width=1)
        draw.text((px(2), py(theirs[2]) - 12), name, fill=colour)
    draw.text((margin, 8), "Mean region luminance per frame: reference in thick coloured lines, "
              "realtime in thin black lines; grey lines mark events", fill=(0, 0, 0))
    image.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", choices=sorted(SCENES))
    parser.add_argument("realtime", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    spec = SCENES[args.scene]
    linear, theirs_linear = frames(args.realtime), frames(args.reference)
    if linear.shape != theirs_linear.shape:
        raise SystemExit(f"realtime {linear.shape} and reference {theirs_linear.shape} frames differ")
    ours, theirs = display(linear), display(theirs_linear)
    report = {"scene": args.scene, "frames": ours.shape[0], "window": spec["window"], "regions": {}}
    curves = {}
    for name, mask in masks(ours.shape[1:], spec["regions"]).items():
        entry = window_measures(ours, theirs, mask, spec["window"])
        starts = sorted(spec["events"].values()) + [ours.shape[0]]
        entry["events"] = {event: event_measures(ours, theirs, mask, frame, linear,
                                                 starts[starts.index(frame) + 1], event == "off")
                           for event, frame in spec["events"].items()}
        report["regions"][name] = entry
        curves[name] = (ours[:, mask].mean(axis=1), theirs[:, mask].mean(axis=1))
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.plot:
        plot(curves, spec["events"], args.plot)
    for name, e in report["regions"].items():
        print(f"{name:16} error {100*e['error']:6.1f}%  noise {100*e['noise']:6.1f}%  flicker {100*e['flicker']:5.1f}%  bias {100*e['bias']:5.1f}%"
              f"  (reference noise {100*e['reference_noise']:4.1f}%)")
        for event, v in e["events"].items():
            after = " ".join(f"{100*x:5.1f}" for x in v["error_after"])
            line = f"    {event:5} error % after: {after}  steady {100*v['steady_error']:.1f}%  settles after {v['frames_to_settle']}"
            if "residual" in v:
                line += "  residual % " + " ".join(f"{100*x:.1f}" for x in v["residual"][:5])
            print(line)


if __name__ == "__main__":
    main()
