"""Time the same furnace playback across camera positions, lighting modes and output tiers."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path, help="Release solarik-reference test binary")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--ray-lighting", action="store_true")
    parser.add_argument("--stage-trace", action="store_true",
                        help="Time every opaque lighting and fog stage on each measured ray-lit frame")
    parser.add_argument("--activation", choices=("camera", "density", "frustum"),
                        help="Record startup and first use with the normal game pipeline policy")
    parser.add_argument("--trials", type=int, default=2)
    args = parser.parse_args()
    if args.stage_trace and not args.ray_lighting:
        parser.error("--stage-trace requires --ray-lighting")
    binary = args.binary.resolve()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    jobs = list(itertools.product((1920, 1280), (1, 3), ("outside", "inside"),
                                  ("fresh", "single", "second")))
    report = {"binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
              "ray_lighting": args.ray_lighting, "stage_trace": args.stage_trace,
              "activation": args.activation, "runs": {}}
    for repeat in range(args.trials):
        for width, lights, eye, mode in (jobs if repeat % 2 == 0 else reversed(jobs)):
            name = f"{repeat+1}-{width}-{lights}-{eye}-{mode}"
            dest = root / name
            env = {k: v for k, v in os.environ.items() if not k.startswith("SOLARIK_FURNACE_")}
            env.update(SOLARIK_FURNACE_OUTPUT=str(dest), SOLARIK_FURNACE_FRAMES="121",
                       SOLARIK_FURNACE_PROFILE="1", SOLARIK_FURNACE_WIDTH=str(width),
                       SOLARIK_FURNACE_EYE=eye, SOLARIK_FURNACE_LIGHTS=str(lights),
                       SOLARIK_FURNACE_MODE=mode)
            if args.activation:
                env["SOLARIK_FURNACE_ADMISSION"] = args.activation
            if args.ray_lighting:
                env["SOLARIK_FURNACE_RAY_LIGHTING"] = "1"
            if args.stage_trace:
                env["SOLARIK_FURNACE_STAGE_TRACE"] = "1"
            with (root / f"{name}.log").open("w") as log:
                subprocess.run([binary, "furnace_smoke_playback", "--ignored", "--nocapture",
                                "--test-threads=1"], env=env, stdout=log, stderr=log, check=True)
            run = json.loads((dest / "frames.json").read_text())
            if (run["ray_lighting"] != args.ray_lighting or run["frames"] != 121 or
                    any(len(times) != 121 for times in run["whole_frame_ms"].values()) or
                    len(run["profile_gpu_ms"]) != 17 or not run["peak_device_bytes"]):
                raise ValueError(f"Incomplete furnace measurement in {dest}")
            report["runs"][name] = run
            (root / "timings.json").write_text(json.dumps(report, separators=(",", ":")) + "\n")
            print(name, flush=True)


if __name__ == "__main__":
    main()
