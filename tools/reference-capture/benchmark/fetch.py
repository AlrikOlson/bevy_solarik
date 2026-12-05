#!/usr/bin/env python3
"""Download the CC0 benchmark scenes listed in scenes.json and unpack them.

    python3 tools/reference-capture/benchmark/fetch.py              # every scene
    python3 tools/reference-capture/benchmark/fetch.py glass-of-water cornell-box

Each archive is checked against its SHA-256 and unpacked into
target/benchmark-scenes/<id>/. An archive that is already unpacked with the
right checksum is not downloaded again. Archive members that would land
outside their scene directory are refused.
"""
import hashlib
import json
import pathlib
import shutil
import sys
import urllib.request
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[3]
MANIFEST = pathlib.Path(__file__).resolve().with_name("scenes.json")
SCENES = ROOT / "target" / "benchmark-scenes"


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(scene: dict) -> None:
    directory = (SCENES / scene["id"]).resolve()
    stamp = directory / ".sha256"
    if stamp.exists() and stamp.read_text().strip() == scene["sha256"]:
        return
    SCENES.mkdir(parents=True, exist_ok=True)
    archive = SCENES / f"{scene['id']}.zip"
    if not archive.exists() or sha256(archive) != scene["sha256"]:
        print(f"Downloading {scene['url']}", file=sys.stderr)
        request = urllib.request.Request(scene["url"], headers={"User-Agent": "solarik-benchmark"})
        partial = archive.with_name(archive.name + ".part")
        with urllib.request.urlopen(request) as response, partial.open("wb") as file:
            while block := response.read(1 << 20):
                file.write(block)
        actual = sha256(partial)
        if actual != scene["sha256"]:
            partial.unlink()
            raise SystemExit(f"{scene['url']} has SHA-256 {actual}, expected {scene['sha256']}")
        partial.replace(archive)
    if directory.exists():
        shutil.rmtree(directory)
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            target = (directory / member.filename).resolve()
            if directory != target and directory not in target.parents:
                raise SystemExit(f"{member.filename} leaves {directory}")
        bundle.extractall(directory)
    stamp.write_text(scene["sha256"] + "\n")
    archive.unlink()


def main() -> None:
    scenes = json.loads(MANIFEST.read_text())["scenes"]
    wanted = set(sys.argv[1:])
    unknown = wanted - {scene["id"] for scene in scenes}
    if unknown:
        raise SystemExit(f"unknown scenes: {', '.join(sorted(unknown))}")
    for scene in scenes:
        if not wanted or scene["id"] in wanted:
            fetch(scene)
            print(SCENES / scene["id"] / scene["scene"])


if __name__ == "__main__":
    main()
