#!/usr/bin/env python3
"""Download a showcase video's assets, check each file's SHA-256, and record the video.

    python3 tools/reference-capture/showcase/record.py marble-bust

Reads tools/reference-capture/showcase/<name>.json, stores the assets in
target/showcase/assets/<asset id>/, unpacks a named benchmark scene into
target/benchmark-scenes/<id>/ and writes <name>.mp4, <name>.vtt, <name>.json
and <name>-still.png to target/showcase/. Files that are already present with
the right checksum are not downloaded again. The recorder renders offscreen and
opens no window.

Options after the name are passed to the recorder, for example
`--width 960 --frames 120` for a quick preview.
"""
import hashlib
import json
import pathlib
import subprocess
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[3]
DESCRIPTIONS = ROOT / "tools" / "reference-capture" / "showcase"
ASSETS = ROOT / "target" / "showcase" / "assets"
OUTPUT = ROOT / "target" / "showcase"


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(asset: dict) -> None:
    directory = (ASSETS / asset["id"]).resolve()
    for entry in asset["files"]:
        target = (directory / entry["path"]).resolve()
        if directory not in target.parents:
            raise SystemExit(f"{entry['path']} leaves the asset directory")
        if target.exists() and sha256(target) == entry["sha256"]:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {entry['url']}", file=sys.stderr)
        request = urllib.request.Request(entry["url"], headers={"User-Agent": "solarik-showcase"})
        partial = target.with_name(target.name + ".part")
        with urllib.request.urlopen(request) as response, partial.open("wb") as file:
            while block := response.read(1 << 20):
                file.write(block)
        actual = sha256(partial)
        if actual != entry["sha256"]:
            partial.unlink()
            raise SystemExit(
                f"{entry['url']} has SHA-256 {actual}, expected {entry['sha256']}"
            )
        partial.replace(target)


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    name = sys.argv[1]
    description_path = DESCRIPTIONS / f"{name}.json"
    description = json.loads(description_path.read_text())
    if "benchmark" in description:
        fetch_scene = ROOT / "tools" / "reference-capture" / "benchmark" / "fetch.py"
        subprocess.run(
            [sys.executable, str(fetch_scene), description["benchmark"]["id"]],
            cwd=ROOT, check=True,
        )
    for asset in description.get("assets", []):
        fetch(asset)
    command = [
        "cargo", "run", "--release", "--locked", "-p", "solarik-reference",
        "--features", "showcase", "--example", "showcase", "--",
        str(description_path), str(ASSETS), str(OUTPUT), *sys.argv[2:],
    ]
    subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
