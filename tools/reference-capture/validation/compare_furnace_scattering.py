"""Compare scene-linear furnace images, independent reference seeds and scattering orders."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import OpenEXR
from PIL import Image, ImageDraw


def read(path):
    channels = OpenEXR.File(str(path)).channels()
    image = channels["RGB" if "RGB" in channels else "RGBA"].pixels[:, :, :3].astype(np.float64)
    if not np.isfinite(image).all():
        raise ValueError(f"Non-finite light in {path}")
    return image


def error(image, ref):
    delta = image - ref
    return {"mean_absolute": float(np.abs(delta).mean()),
            "relative_l1": float(np.abs(delta).sum() / np.abs(ref).sum()),
            "relative_bias": float(delta.sum() / ref.sum()),
            "p99_abs": float(np.percentile(np.abs(delta), 99))}


def tile(image):
    rgb = np.clip(image, 0, 1)
    srgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * np.power(rgb, 1/2.4) - 0.055)
    return Image.fromarray(np.rint(srgb * 255).astype(np.uint8)).resize((240, 135), Image.Resampling.NEAREST)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game", type=Path, required=True, help="Contains outside-single, inside-second and the other modes")
    p.add_argument("--cycles", type=Path, required=True, help="Contains outside and inside reference runs")
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--gallery", type=Path)
    args = p.parse_args()
    shots = ("shut", "ajar", "open")
    report = {"samples_per_seed": 2048, "seeds": [17, 811], "eyes": {}}
    gallery = Image.new("RGB", (4*240, 4*158 + 28), "#191c20")
    draw = ImageDraw.Draw(gallery)
    for i, title in enumerate(["Clear air", "Single scattering", "Two scattering events", "Cycles, eight volume bounces"]):
        draw.text((i * 240 + 7, 8), title, fill="#f2ede2")
    row = 0
    for eye in ("outside", "inside"):
        engine_dirs = {m: args.game / f"{eye}-{m}" for m in ("fresh","single","second")}
        reference_dir = args.cycles / eye
        metadata = json.loads((reference_dir / "renderer.json").read_text())
        metrics = {}
        for shot in shots:
            manifest = json.loads((engine_dirs["single"] / f"scene-{shot}.json").read_text())
            w, h = manifest["size"]
            plume_w, plume_h, _ = manifest["volume_size"]
            y, x = np.indices((h, w))
            scale = manifest["eye_height"] / h
            mask = (np.abs((x + .5 - w/2) * scale) <= plume_w/2) & (np.abs((y + .5 - h/2) * scale) <= plume_h/2)
            clear = read(engine_dirs["single"] / f"clear-{shot}.exr")
            clear_reference = read(reference_dir / f"{shot}-b-1-s0-64.exr")
            game = {m: read(directory / f"edited-{shot}.exr") for m, directory in engine_dirs.items()}
            references = {}
            seed_error = {}
            for depth in (0, 1, 8):
                seeds = [read(reference_dir / f"{shot}-b{depth}-s{seed}-2048.exr") for seed in (17,811)]
                references[depth] = np.mean(seeds, axis=0)
                seed_error[depth] = error(seeds[0][mask], seeds[1][mask])
            comparisons = {}
            for name, a, b in [
                ("clear", clear, clear_reference),
                ("fresh_to_single_reference", game["fresh"], references[0]),
                ("grid_to_single_reference", game["single"], references[0]),
                ("grid_to_fresh", game["single"], game["fresh"]),
                ("second_to_two_event_reference", game["second"], references[1]),
                ("single_to_eight_bounce_reference", game["single"], references[8]),
                ("second_to_eight_bounce_reference", game["second"], references[8]),
            ]:
                comparisons[name] = {"whole_image": error(a, b), "projected_volume": error(a[mask], b[mask])}
            # Keep the actual increment. Comparing two nearly identical total images can hide a
            # missing second collision in a shot dominated by the orange back panel.
            added = (game["second"] - game["single"])[mask]
            target = (references[1] - references[0])[mask]
            stats = {"game_mean": float(added.mean()), "cycles_mean": float(target.mean()),
                     "full_cycles_added_mean": float((references[8] - references[0])[mask].mean())}
            metrics[shot] = {"pixels_inside_volume_footprint": int(mask.sum()),
                             "seed_agreement": seed_error, "comparisons": comparisons, "second_event": stats}
            for name in ["grid_to_single_reference", "second_to_two_event_reference"]:
                if comparisons[name]["projected_volume"]["relative_l1"] > 0.025:
                    raise ValueError(f"{eye} {shot} {name} exceeds 2.5% L1")
            if comparisons["grid_to_fresh"]["projected_volume"]["relative_l1"] > 0.01:
                raise ValueError(f"{eye} {shot} direct-light grid lost the raymarched source")
            if shot != "shut" and (stats["game_mean"] <= 0 or
                    comparisons["second_to_eight_bounce_reference"]["projected_volume"]["relative_l1"] >=
                    comparisons["single_to_eight_bounce_reference"]["projected_volume"]["relative_l1"]):
                raise ValueError(f"{eye} {shot} second event failed to recover scattered light")
            if eye == "outside" or shot == "open":
                y0 = 28 + row*158
                draw.text((7,y0+2), f"Camera {eye}   /   Door {shot}", fill="#d7c293")
                for i, image in enumerate((clear, game["single"], game["second"], references[8])):
                    gallery.paste(tile(image), (i*240, y0+19))
                row += 1
        inputs = [*reference_dir.glob("*.exr"), *engine_dirs["single"].glob("scene-*.json"),
                  engine_dirs["single"] / "density.r8"]
        for directory in engine_dirs.values():
            inputs.extend(directory.glob("*.exr"))
        hashes = {f"{f.parent.name}/{f.name}": hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs}
        edits = {m: json.loads((d / "frames.json").read_text())["edit_response"] for m,d in engine_dirs.items()}
        report["eyes"][eye] = {"reference":metadata, "shots": metrics, "edit_response":edits, "sha256":hashes}
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    if args.gallery:
        gallery.save(args.gallery)


if __name__ == "__main__":
    main()
