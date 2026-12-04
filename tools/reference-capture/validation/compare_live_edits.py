"""Compare the GPU-complete game frame of each live edit with a matched Cycles image."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from compare_actor import game_display
from compare_kitchen import rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="Directory containing images/, cycles/ and visual.json")
    parser.add_argument("--exposure", type=float, required=True, help="Linear multiplier from the game camera")
    args = parser.parse_args()
    evidence = args.capture
    states = {"blue": "blue", "hide": "hidden", "show": "blue", "move light": "far-light",
              "restore light": "blue", "restore paint": "rest"}
    controls = {state: game_display(rgb(evidence / "cycles" / f"{state}.exr"), args.exposure)
                for state in set(states.values())}
    frames = json.loads((evidence / "visual.json").read_text())["samples"]
    cameras = {}
    measures = []
    for sample in frames:
        camera = cameras.setdefault(sample["camera"], len(cameras))
        frame = sample["frame"]
        if sample["event"] == "hold" and frame != 23:
            continue
        state = states.get(sample["event"], "rest")
        stem = evidence / "images" / f"frame-{frame:03}-view-{camera}"
        with Image.open(f"{stem}-display.png") as image:
            actual = np.asarray(image.convert("RGB"), dtype=float)
        target = np.asarray(controls[state], dtype=float)
        error = np.abs(actual - target).mean(axis=2) / 255
        visibility = np.fromfile(f"{stem}-visibility.rgba", dtype="u1").reshape(*error.shape, 4)
        result = {"frame": frame, "view": camera, "state": state, "mae": float(error.mean())}
        for lane, label in enumerate(("face", "mirror")):
            region = error[visibility[:, :, lane] == 1]
            result[label] = float(region.mean()) if region.size else None
        measures.append(result)
    (evidence / "visual-error.json").write_text(json.dumps(measures, indent=2) + "\n")
    rows = [(23, "rest"), (24, "blue"), (48, "hidden"), (80, "far-light")]
    panel = Image.new("RGB", (640, len(rows) * 202), "#252525")
    draw = ImageDraw.Draw(panel)
    for i, (frame, state) in enumerate(rows):
        y = i * 202
        draw.text((6, y + 4), f"Solarik  /  {state}  /  frame {frame}")
        draw.text((326, y + 4), "Cycles  /  512 samples")
        with Image.open(evidence / "images" / f"frame-{frame:03}-view-0-display.png") as image:
            panel.paste(image.convert("RGB"), (0, y + 22))
        panel.paste(controls[state], (320, y + 22))
    panel.save(evidence / "edits-and-cycles.png")
    assert len(measures) == 19 and max(r["mae"] for r in measures) < 0.05, measures


if __name__ == "__main__":
    main()
