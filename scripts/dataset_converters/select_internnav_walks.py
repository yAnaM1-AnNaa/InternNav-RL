"""Sample forward-facing RGB from the two office routes in InternNav's release archive."""
import argparse
import hashlib
import io
import json
import re
import tarfile
import tempfile
from pathlib import Path

from PIL import Image


FRAME = re.compile(r"realworld_sample_data([12])/debug_raw_(\d+)\.jpg")
DATASET = "internnav-realworld-office"
SOURCE_PATH = "assets/realworld_sample_data.tar.gz"


def select_evenly(items, limit):
    if len(items) <= limit:
        return items
    if limit == 1:
        return [items[len(items) // 2]]
    return [items[round(i * (len(items) - 1) / (limit - 1))] for i in range(limit)]


def prepare(archive_path, limit, target):
    archive_hash = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    frames = {"1": {}, "2": {}}
    seen_images = set()
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive:
            match = FRAME.fullmatch(member.name)
            if not (member.isfile() and match):
                continue
            route, number = match.groups()
            number = int(number)
            if number in frames[route]:
                raise ValueError(f"Duplicate frame number in route {route}: {number}")
            with archive.extractfile(member) as file:
                jpeg = file.read()
            digest = hashlib.sha256(jpeg).hexdigest()
            if digest in seen_images:
                continue
            seen_images.add(digest)
            frames[route][number] = (member.name, jpeg, digest)
    (target / "rgb").mkdir()
    with (target / "manifest.jsonl").open("w", encoding="utf-8") as out:
        for route, images in frames.items():
            if not images:
                raise ValueError(f"No forward-facing frames for office route {route}")
            for number in select_evenly(sorted(images), limit):
                member, jpeg, digest = images[number]
                with Image.open(io.BytesIO(jpeg)) as image:
                    image.verify()
                frame_id = f"internnav-office-r{route}-{number:04d}"
                relative = f"rgb/{frame_id}.jpg"
                (target / relative).write_bytes(jpeg)
                row = dict(id=frame_id, dataset=DATASET, domain="indoor",
                           group="internnav-office-site", split="train", rgb=relative,
                           source=dict(archive=SOURCE_PATH, archive_sha256=archive_hash,
                                       member=member, sha256=digest, route=route, frame_number=number,
                                       split_policy="both release office routes grouped into one training site"))
                out.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--per-route", type=int, default=24)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.per_route <= 0:
        parser.error("--per-route must be positive")
    target = args.output.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        parser.error(f"{target} already exists; reuse its manifest or select a new output path")
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        staged = Path(temp) / "office"
        staged.mkdir()
        prepare(args.archive, args.per_route, staged)
        staged.rename(target)
    manifest = target / "manifest.jsonl"
    with manifest.open() as rows:
        print(f"{sum(1 for _ in rows)} indoor frames: {manifest}")


if __name__ == "__main__":
    main()
