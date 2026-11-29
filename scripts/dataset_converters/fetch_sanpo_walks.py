"""Prepare a pinned, size-bounded SANPO-Real walking subset. Only --download uses the network."""
import argparse
import base64
import hashlib
import http.client
import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen


PLAN = Path(__file__).with_name("sanpo_walks_v0.json")
MATERIAL_BASE = "https://storage.googleapis.com/gresearch/"
GCS_PREFIX = "sanpo_dataset/v0/sanpo-real/"


def chosen_frames(sessions, per_route):
    """Select across the duration of each session; keep its official split."""
    result = []
    for session in sessions:
        frames = session["frames"]
        for i in range(per_route):
            index = (2 * i + 1) * len(frames) // (2 * per_route)
            result.append((session, frames[index]))
    return result


def receive(url, frame):
    with urlopen(url, timeout=45) as response:
        generation = response.headers.get("x-goog-generation")
        if generation != frame["generation"]:
            raise ValueError("Missing or mismatched pinned GCS generation")
        data = response.read(frame["bytes"] + 1)
    check_png(data, frame)
    return data


def check_png(data, frame):
    checksum = base64.b64encode(hashlib.md5(data).digest()).decode("ascii")
    if (len(data) != frame["bytes"] or checksum != frame["md5_base64"]
            or not data.startswith(b"\x89PNG\r\n\x1a\n")):
        raise ValueError(f"Invalid SANPO PNG size, MD5, or signature for frame {frame['frame']}")


def materialize(target, plan, item, download, mirror_base=None):
    session, frame = item
    session_id = session["id"]
    number = frame["frame"]
    key = f"{GCS_PREFIX}{session_id}/{plan['view']}/{number:06d}.png"
    relative = Path("rgb") / session_id / f"{number:06d}.png"
    path = target / relative
    exists = path.is_file()
    if exists:
        if path.stat().st_size != frame["bytes"]:
            raise ValueError(f"Cached PNG size mismatch: {path}")
        data = path.read_bytes()
        check_png(data, frame)
    else:
        if not download:
            raise FileNotFoundError(f"Missing {path}; --download explicitly fetches this subset")
        resource = f"{key}?generation={frame['generation']}"
        if mirror_base:
            try:
                data = receive(f"{mirror_base.rstrip('/')}/{resource}", frame)
            except (OSError, http.client.HTTPException, ValueError) as exc:
                print(f"Mirror could not verify {relative} ({exc}); trying official GCS", file=sys.stderr)
                data = receive(MATERIAL_BASE + resource, frame)
        else:
            data = receive(MATERIAL_BASE + resource, frame)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as temp:
            staged = Path(temp) / path.name
            staged.write_bytes(data)
            staged.replace(path)
    return dict(
        id=f"sanpo-{session_id}-{number:06d}",
        dataset="sanpo-real", domain="outdoor", group=session_id, split=session["split"],
        rgb=relative.as_posix(),
        source=dict(
            uri=f"gs://gresearch/{key}", generation=frame["generation"], bytes=frame["bytes"],
            md5_base64=frame["md5_base64"], sha256=hashlib.sha256(data).hexdigest(), view=plan["view"],
            frame_number=number, route=session_id, motion=session["motion"],
            camera=session["camera"],
            environment=session["environment"], description_generation=session["description_generation"],
            official_split=session["split"], split_list_generation=plan["upstream_splits"][session["split"]],
            attribution=plan["attribution"], license=plan["license"], license_url=plan["license_url"],
            project_url=plan["project_url"],
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Print selected count and bytes without network or writes")
    mode.add_argument("--download", action="store_true", help="Fetch only missing pinned images after approval")
    parser.add_argument("--output", type=Path, help="Prepared dataset directory containing manifest.jsonl")
    parser.add_argument("--mirror-base", help="HTTPS base corresponding to the gresearch bucket root; requires x-goog-generation and matching original MD5")
    parser.add_argument("--per-route", type=int, choices=range(1, 13), default=12)
    parser.add_argument("--expanded", action="store_true", help="Select eight pinned sessions (six official train, two official test)")
    parser.add_argument("--max-bytes", type=int, help="Optional tighter cap on selected source PNG bytes")
    args = parser.parse_args()
    if args.mirror_base:
        location = urlsplit(args.mirror_base)
        if location.scheme != "https" or not location.hostname or location.query or location.fragment or location.username or location.password:
            parser.error("--mirror-base requires an HTTPS origin and optional path, without userinfo, query, or fragment")
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    sessions = list(plan["sessions"])
    preset_cap = plan["total_bytes"]
    if args.expanded:
        sessions.extend(plan["additional_sessions"])
        preset_cap = plan["expanded_total_bytes"]
    selected = chosen_frames(sessions, args.per_route)
    total = sum(frame["bytes"] for _, frame in selected)
    if total > preset_cap or (args.max_bytes is not None and total > args.max_bytes):
        parser.error(f"Selected {total:,} bytes exceed the requested byte cap")
    print(f"SANPO-Real: {len(selected)} PNGs, {total:,} bytes across {len(sessions)} walking sessions")
    if args.plan:
        return
    if args.output is None:
        parser.error("--output is required to materialize the dataset")
    target = args.output.resolve()
    manifest = target / "manifest.jsonl"
    if manifest.exists():
        existing = [json.loads(line)["id"] for line in manifest.read_text(encoding="utf-8").splitlines()]
        existing_ids = set(existing)
        expected = [f"sanpo-{s['id']}-{f['frame']:06d}" for s, f in selected]
        if existing != [key for key in expected if key in existing_ids]:
            parser.error(f"{manifest} already describes a different selection; choose a fresh output directory")
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(lambda item: materialize(target, plan, item, args.download, args.mirror_base), selected))
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    with tempfile.TemporaryDirectory(dir=target) as temp:
        staged = Path(temp) / manifest.name
        staged.write_text(payload, encoding="utf-8")
        staged.replace(manifest)
    print(manifest)


if __name__ == "__main__":
    main()
