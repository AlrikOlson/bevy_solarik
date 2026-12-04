"""Compare the actual game output across a cubemap edit with a matched Cycles film."""
import argparse
import json
from pathlib import Path

import numpy as np
import OpenEXR
from PIL import Image, ImageDraw


def load_frames(directory):
    return {entry["frame"]: entry for entry in
            json.loads((directory / "trajectory.json").read_text())["samples"]}


def display(directory, frame, view=0):
    return Image.open(directory / f"frame-{frame:03}-view-{view}-display.png").convert("RGB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "cycles", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    before, after = map(load_frames, (args.before, args.after))
    reference = json.loads((args.cycles / "reference.json").read_text())["cases"]
    unchanged = []
    errors = []
    crop = np.s_[75:105, 145:175]
    for frame, observation in sorted(after.items()):
        light = ("dark" if frame < 24 or 97 <= frame < 121 or 195 <= frame < 211 or frame >= 227
                 else "warm" if frame < 49 or 121 <= frame < 147
                 else "overhead" if frame < 74 or 147 <= frame < 171 else "front")
        for view, sample in enumerate(observation["views"]):
            film = np.array(sample["mean"])
            error = np.abs(film - reference[light]["cycles"])
            errors.append(error.tolist())
            if np.any(error > .01 + .05 * np.array(reference[light]["cycles"])):
                raise ValueError(f"Frame {frame}, camera {view}, light {light}, absolute error {error}")
            if frame not in before or 74 <= frame < 97 or 171 <= frame < 195:
                continue
            old, new = (np.asarray(display(path, frame, view), dtype=np.int16)[crop]
                        for path in (args.before, args.after))
            unchanged.append(int(np.abs(old - new).max()))
    if max(unchanged) > 1:
        raise ValueError(f"Unchanged source differed by {max(unchanged)} display codes")
    channels = OpenEXR.File(str(args.cycles / "front.exr")).channels()
    raw = channels["RGBA" if "RGBA" in channels else "RGB"].pixels[:, :, :3]
    x = np.maximum(raw, 0) / 1.2  # The game camera uses EV100 zero.
    srgb = np.where(x <= .0031308, 12.92*x, 1.055*x**(1/2.4)-.055)
    truth = Image.fromarray(np.rint(255*np.clip(srgb, 0, 1)).astype(np.uint8))
    # The game clears its background to black. Cycles shows the environment
    # behind the isolated card, so use the same interior crop for each panel.
    panels = [("Before the light moves", display(args.after, 73)),
              ("Previous renderer, edit frame", display(args.before, 74)),
              ("Updated renderer, edit frame", display(args.after, 74)),
              ("Cycles, 512 samples", truth)]
    canvas = Image.new("RGB", (4*144, 118), (28, 30, 33))
    draw = ImageDraw.Draw(canvas)
    for i, (label, image) in enumerate(panels):
        canvas.paste(image.crop((88, 43, 232, 137)), (144*i, 24))
        draw.text((144*i+5, 6), label, fill=(246, 244, 240))
    canvas.save(args.output / "sky-edit.png")
    report = dict(stable_comparisons=len(unchanged), maximum_stable_display_codes=max(unchanged),
                  maximum_Cycles_channel_error=np.max(errors, axis=0).tolist())
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
