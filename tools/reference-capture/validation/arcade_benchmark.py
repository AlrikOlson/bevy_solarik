"""Replay the architectural walkthrough offscreen with matched warmups and ownership."""
import argparse
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
MODES = ("exact", "paged", "resident-meshlet", "paged-meshlet")
TEST = [
    "cargo", "test", "--locked", "--offline", "--release", "-p", "solarik-reference",
    "--features", "meshlet-capture", "--bin", "solarik-reference",
    "capture::arcade_tests::arcade_walkthrough", "--", "--exact", "--ignored", "--nocapture",
]


def run(mode, width, out, probes=False):
    folder = out / mode
    env = {k: v for k, v in os.environ.items() if not k.startswith("SOLARIK_ARCADE_")}
    env.update(SOLARIK_ARCADE_WIDTH=str(width), SOLARIK_ARCADE_MODE=mode, SOLARIK_ARCADE_OUT=str(folder))
    if probes:
        env["SOLARIK_ARCADE_PROBES"] = "1"
    subprocess.run(TEST, env=env, cwd=ROOT, check=True)
    return json.loads((folder / "walk.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--probes", action="store_true", help="save separate 1080p images and geometry readbacks")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    dest = args.out.resolve()
    if args.probes:
        for mode in (*MODES, "exact-meshlet"):
            run(mode, 1920, dest, probes=True)
        return
    results = []
    for repetition in range(args.rounds):
        for width in (1920, 1280):
            order = MODES if repetition % 2 == 0 else MODES[::-1]
            for mode in order:
                row = run(mode, width, dest / str(repetition + 1) / str(width))
                pages = row["page_frames"]
                results.append({
                    "round": repetition + 1, "width": width, "mode": mode,
                    "first_ms": row["first_detail_frame_ms"], "p50_ms": row["p50_ms"],
                    "p95_ms": row["p95_ms"], "p99_ms": row["p99_ms"], "max_ms": max(row["frame_ms"]),
                    "peak_device_bytes": row["physical_device_peak_bytes"],
                    "peak_page_bytes": max((f["bytes"] for f in pages), default=None),
                    "peak_upload_bytes": max((f["upload"] for f in pages), default=None),
                })
    (dest / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
