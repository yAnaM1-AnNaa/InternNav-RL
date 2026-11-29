"""Export multimodal batch requests and import geometry-aligned pseudo-labels offline."""

import argparse
import base64
import fcntl
import hashlib
import http.client
import ipaddress
import filecmp
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

RISKS = ("low", "medium", "high", "unknown")


def unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON field {key!r}")
        obj[key] = value
    return obj


def decode_object(text):
    obj = json.loads(text, object_pairs_hook=unique_keys)
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")
    return obj


def nonempty_string(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing or empty string: {name}")
    return value


def jsonl_line(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"


def asset(root, value):
    path = Path(nonempty_string(value, "asset path"))
    resolved = (root / path).resolve(strict=True)
    if path.is_absolute() or root not in resolved.parents or not resolved.is_file():
        raise ValueError(f"Invalid dataset asset: {path}")
    return resolved


def read_pending(path):
    rows = {}
    root = path.resolve().parent
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                row = decode_object(line)
                key = nonempty_string(row["custom_id"], "custom_id")
                if key in rows:
                    raise ValueError(f"Duplicate pending ID {key}")
                for field in ("frame_id", "dataset", "domain", "group", "split", "robot", "model", "prompt"):
                    nonempty_string(row[field], field)
                for field in ("rgb", "marked", "masks"):
                    asset(root, row[field])
                regions = row["regions"]
                if not isinstance(regions, list) or not regions:
                    raise ValueError("Pending request has no regions")
                uids = set()
                for index, region in enumerate(regions, 1):
                    region_id = region["region_id"]
                    uid = nonempty_string(region["mask_uid"], "mask_uid")
                    if type(region_id) is not int or region_id != index or uid in uids:
                        raise ValueError("Invalid region numbering or duplicate geometry ID")
                    uids.add(uid)
                rows[key] = row
            except (ValueError, TypeError, KeyError, OSError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    return rows


@contextmanager
def new_file(path, replace=False):
    """Publish only complete files. Equal outputs can be generated again."""
    if replace and path.exists():
        try:
            known_report = decode_object(path.read_text(encoding="utf-8")).get("schema") == "sam-risk-import-report-v1"
        except (ValueError, OSError):
            known_report = False
        if not known_report:
            raise ValueError(f"Report path belongs to another file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with tmp:
            yield tmp
        if replace:
            os.replace(tmp.name, path)
        else:
            try:
                os.link(tmp.name, path)
            except FileExistsError:
                if not filecmp.cmp(tmp.name, path, shallow=False):
                    raise ValueError(f"Different output already exists: {path}. Choose a fresh path.")
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def export_requests(args):
    rows = read_pending(args.pending)
    root = args.pending.resolve().parent
    with new_file(args.output) as stream:
        for key, row in rows.items():
            blob = asset(root, row["marked"]).read_bytes()
            if not blob.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError(f"{key}: expected a PNG overlay")
            uri = "data:image/png;base64," + base64.b64encode(blob).decode("ascii")
            message = {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": uri}},
                {"type": "text", "text": row["prompt"]},
            ]}
            body = {
                "model": args.model or row["model"], "messages": [message],
                "temperature": 0, "max_tokens": 2048, "response_format": {"type": "json_object"},
            }
            stream.write(jsonl_line({"custom_id": key, "method": "POST", "url": "/v1/chat/completions", "body": body}))
    print(f"Exported {len(rows)} requests to {args.output}")


def read_answer(response, frame):
    if response.get("error") is not None:
        raise ValueError("Batch entry returned an error")
    envelope = response["response"]
    if envelope["status_code"] != 200:
        raise ValueError(f"HTTP status {envelope['status_code']}")
    body = envelope["body"]
    model = nonempty_string(body["model"], "response model")
    choices = body["choices"]
    if not isinstance(choices, list) or len(choices) != 1 or choices[0]["finish_reason"] != "stop":
        raise ValueError("Expected one completed assistant answer")
    content = choices[0]["message"]["content"]
    predictions = decode_object(content)["regions"]
    if not isinstance(predictions, list):
        raise ValueError("Expected a list of regions")
    expected = {region["region_id"] for region in frame["regions"]}
    risks = {}
    for pred in predictions:
        rid, risk = pred["region_id"], pred["risk"]
        if type(rid) is not int or rid not in expected or rid in risks:
            raise ValueError(f"Unexpected or duplicate region ID {rid!r}")
        if risk not in RISKS:
            raise ValueError(f"Invalid risk for region {rid}")
        risks[rid] = risk
    if set(risks) != expected:
        raise ValueError(f"Missing region IDs: {sorted(expected - set(risks))}")
    return model, [dict(region, risk=risks[region["region_id"]]) for region in frame["regions"]]


def read_frames(path):
    frames = {}
    rgb_paths = set()
    custom_ids = set()
    root = path.resolve().parent
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                frame = decode_object(line)
                fid = nonempty_string(frame["frame_id"], "frame_id")
                if fid in frames:
                    raise ValueError("Repeated frame_id")
                for field in ("filename", "dataset", "domain", "group", "split"):
                    nonempty_string(frame[field], field)
                for field in ("rgb", "marked", "masks", "region_map"):
                    asset(root, frame[field])
                rgb = asset(root, frame["rgb"])
                if rgb in rgb_paths:
                    raise ValueError("Repeated packaged RGB path")
                rgb_paths.add(rgb)
                jobs = frame["custom_ids"]
                if not isinstance(jobs, list) or not all(isinstance(k, str) and k for k in jobs):
                    raise ValueError("Invalid custom_ids")
                if len(set(jobs)) != len(jobs) or custom_ids.intersection(jobs):
                    raise ValueError("Repeated custom_id")
                custom_ids.update(jobs)
                uids = set()
                for index, region in enumerate(frame["regions"], 1):
                    rid = region["frame_region_id"]
                    uid = nonempty_string(region["mask_uid"], "mask_uid")
                    if type(rid) is not int or rid != index or uid in uids:
                        raise ValueError("Invalid full-frame region IDs")
                    uids.add(uid)
                if bool(frame["regions"]) != bool(jobs):
                    raise ValueError("Regions and request list disagree")
                frames[fid] = frame
            except (ValueError, TypeError, KeyError, OSError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
    return frames


def validate_frame_jobs(frames, jobs):
    expected_jobs = {key for frame in frames.values() for key in frame["custom_ids"]}
    if expected_jobs != jobs.keys():
        raise ValueError("frames.jsonl and pending.jsonl disagree on expected batch IDs")
    for frame in frames.values():
        geometry = {r["frame_region_id"]: r["mask_uid"] for r in frame["regions"]}
        seen = set()
        for key in frame["custom_ids"]:
            job = jobs[key]
            for field in ("frame_id", "domain", "dataset", "group", "split", "masks", "rgb", "region_map"):
                if job[field] != frame[field]:
                    raise ValueError(f"{key}: inconsistent {field}")
            for region in job["regions"]:
                gid = region["frame_region_id"]
                if type(gid) is not int or gid in seen or geometry.get(gid) != region["mask_uid"]:
                    raise ValueError(f"{key}: inconsistent frame geometry")
                seen.add(gid)
        if seen != geometry.keys():
            raise ValueError(f"{frame['frame_id']}: request groups do not cover all frame regions")


def write_simple(path, frames, grades=None):
    status = "unlabeled_template" if grades is None else "pseudo_labeled"
    with new_file(path) as stream:
        stream.write('{"dataset_name":"WalkRisk-RGB v1","release":"walkrisk-rgb-v1","status":')
        stream.write(json.dumps(status) + ',"frames":[')
        first = True
        for fid, frame in frames.items():
            if grades is not None and fid not in grades:
                continue
            labels = {"0": "unknown"}
            for region in frame["regions"]:
                gid = region["frame_region_id"]
                labels[str(gid)] = None if grades is None else grades[fid][gid]
            sample = {"frame_id": fid, "filename": frame["rgb"], "source_filename": frame["filename"],
                      "source_dataset": frame["dataset"], "custom_ids": frame["custom_ids"], "regions": labels}
            stream.write(("" if first else ",") + "\n" + json.dumps(sample, ensure_ascii=False))
            first = False
        stream.write("\n]}\n")


def import_responses(args):
    jobs = read_pending(args.pending)
    frames = read_frames(args.frames)
    validate_frame_jobs(frames, jobs)
    accepted, seen, issues = {}, set(), []
    with args.responses.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            key = None
            try:
                response = decode_object(line)
                key = nonempty_string(response["custom_id"], "custom_id")
                if key not in jobs:
                    raise ValueError("Unrecognized custom_id")
                if key in seen:
                    accepted.pop(key, None)
                    raise ValueError("Duplicate custom_id")
                seen.add(key)
                accepted[key] = read_answer(response, jobs[key])
            except (ValueError, TypeError, KeyError, IndexError) as exc:
                issues.append({"line": line_number, "custom_id": key, "error": str(exc)})
    ready, unavailable = {}, []
    for fid, frame in frames.items():
        keys = frame["custom_ids"]
        if any(k not in accepted for k in keys):
            unavailable.append(fid)
            continue
        models = {accepted[k][0] for k in keys}
        robots = {jobs[k]["robot"] for k in keys}
        if len(models) > 1 or len(robots) > 1:
            issues.append({"frame_id": fid, "error": "Model or robot differs between groups"})
            unavailable.append(fid)
            continue
        ready[fid] = {r["frame_region_id"]: r["risk"] for k in keys for r in accepted[k][1]}
    missing = sorted(jobs.keys() - seen)
    complete = not issues and not unavailable and not missing
    publish = complete or (args.allow_partial and bool(ready))
    if publish:
        root = args.frames.resolve().parent
        with new_file(args.output) as stream:
            for fid, grades in ready.items():
                frame = frames[fid]
                sample = {k: frame[k] for k in ("frame_id", "filename", "dataset", "domain", "group", "split", "custom_ids")}
                for field in ("rgb", "marked", "masks", "region_map"):
                    sample[field] = os.path.relpath(asset(root, frame[field]), args.output.resolve().parent)
                keys = frame["custom_ids"]
                sample["robot"] = jobs[keys[0]]["robot"] if keys else frame.get("robot")
                sample["response_model"] = accepted[keys[0]][0] if keys else None
                sample["label_source"] = "qwen_pseudo_label" if keys else "no_sam_regions"
                sample["regions"] = [
                    dict(r, region_id=r["frame_region_id"], risk=grades[r["frame_region_id"]]) for r in frame["regions"]
                ]
                stream.write(jsonl_line(sample))
        write_simple(args.simple, frames, ready)
    report = {
        "schema": "sam-risk-import-report-v1", "expected": len(jobs), "accepted": len(accepted),
        "expected_frames": len(frames), "complete": complete, "published_frames": len(ready) if publish else 0,
        "missing": missing, "unavailable_frames": unavailable, "errors": issues,
    }
    with new_file(args.report, replace=True) as stream:
        stream.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"{len(accepted)}/{len(jobs)} jobs validated; {len(ready)}/{len(frames)} frames complete. Report: {args.report}")
    if not publish:
        raise ValueError("Import incomplete. No new labels published.")


def local_endpoint(url):
    endpoint = urlsplit(url)
    host = endpoint.hostname
    if endpoint.scheme not in ("http", "https") or endpoint.path.rstrip("/") != "/v1":
        raise ValueError("Use a local HTTP(S) endpoint with path /v1")
    if not host or endpoint.username is not None or endpoint.password is not None or endpoint.query or endpoint.fragment:
        raise ValueError("Invalid local endpoint")
    if host == "localhost":
        host = "127.0.0.1"
    if not ipaddress.ip_address(host).is_loopback:
        raise ValueError("Only localhost or a loopback IP is supported")
    return endpoint.scheme, host, endpoint.port


def check_request(item):
    key = nonempty_string(item["custom_id"], "custom_id")
    if item.get("method") != "POST" or item.get("url") != "/v1/chat/completions":
        raise ValueError(f"{key}: expected a Chat Completions request")
    body = item["body"]
    if not isinstance(body, dict) or body.get("stream"):
        raise ValueError(f"{key}: expected a non-streaming JSON request")
    for message in body["messages"]:
        parts = message["content"]
        if not isinstance(parts, list):
            raise ValueError(f"{key}: expected multimodal content")
        for part in parts:
            if part["type"] == "text":
                continue
            if part["type"] != "image_url" or not part["image_url"]["url"].startswith("data:image/png;base64,"):
                raise ValueError(f"{key}: expected embedded PNG data")
    return key


def submit_local(args):
    scheme, host, port = local_endpoint(args.base_url)
    headers = {"Content-Type": "application/json"}
    if args.api_key_env:
        token = nonempty_string(os.environ.get(args.api_key_env), args.api_key_env)
        headers["Authorization"] = "Bearer " + token
    connection = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    args.responses.parent.mkdir(parents=True, exist_ok=True)
    with args.responses.open("a+", encoding="utf-8") as output, args.requests.open(encoding="utf-8") as requests:
        fcntl.flock(output.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        output.seek(0)
        done = {}
        for line in output:
            row = decode_object(line)
            key = nonempty_string(row["custom_id"], "custom_id")
            if key in done or not isinstance(row.get("request_sha256"), str) or row.get("endpoint") != args.base_url:
                raise ValueError("Existing response file has a duplicate ID, different endpoint or unknown provenance")
            done[key] = row["request_sha256"]
        seen = {}
        for line in requests:
            job = decode_object(line)
            key = check_request(job)
            digest = hashlib.sha256(line.encode()).hexdigest()
            if key in seen or key in done and digest != done[key]:
                raise ValueError(f"Changed or duplicate request: {key}")
            seen[key] = digest
        if not done.keys() <= seen.keys():
            raise ValueError("The output contains a different request set")
        requests.seek(0)
        for line in requests:
            job = decode_object(line)
            key = job["custom_id"]
            if key in done:
                continue
            client = connection(host, port, timeout=args.timeout)
            try:
                client.request("POST", "/v1/chat/completions", json.dumps(job["body"]).encode(), headers)
                reply = client.getresponse()
                data = reply.read()
                if reply.status != 200:
                    raise ValueError(f"{key}: HTTP {reply.status}. Completed jobs retained; rerun after fixing the service.")
                body = decode_object(data)
            finally:
                client.close()
            out = {"custom_id": key, "endpoint": args.base_url, "request_sha256": seen[key],
                   "response": {"status_code": 200, "body": body}, "error": None}
            output.write(jsonl_line(out))
            output.flush()
            os.fsync(output.fileno())
    print(f"{len(seen)} responses saved in {args.responses} ({len(done)} previously completed)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export", help="Write portable local batch requests")
    export.add_argument("--model", help="Override the served model ID")
    ingest = sub.add_parser("import", help="Join completed batch results to full-frame regions")
    ingest.add_argument("--responses", required=True, type=Path)
    ingest.add_argument("--frames", type=Path, help="Defaults to frames.jsonl beside pending.jsonl")
    ingest.add_argument("--simple", type=Path, help="Filename/region to risk JSON (default <output stem>.json)")
    ingest.add_argument("--report", type=Path, help="Validation report (default <output>.report.json)")
    ingest.add_argument("--allow-partial", action="store_true", help="Publish only complete frames")
    for cmd in (export, ingest):
        cmd.add_argument("--pending", required=True, type=Path)
        cmd.add_argument("--output", required=True, type=Path)
    template = sub.add_parser("template", help="Create an explicit unlabeled filename/region template")
    template.add_argument("--frames", required=True, type=Path)
    template.add_argument("--output", required=True, type=Path)
    submit = sub.add_parser("submit-local", help="Explicitly submit requests to an existing loopback vLLM server")
    submit.add_argument("--requests", required=True, type=Path)
    submit.add_argument("--responses", required=True, type=Path)
    submit.add_argument("--base-url", required=True, help="Loopback service URL, such as http://127.0.0.1:8000/v1")
    submit.add_argument("--api-key-env", help="Optional environment variable containing the local service API key")
    submit.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args()
    if args.command == "import":
        args.report = args.report or args.output.with_name(args.output.name + ".report.json")
        args.simple = args.simple or args.output.with_suffix(".json")
        args.frames = args.frames or args.pending.resolve().with_name("frames.jsonl")
    paths = [value.resolve() for value in vars(args).values() if isinstance(value, Path)]
    if len(paths) != len(set(paths)):
        parser.error("Choose distinct paths for all inputs and outputs")
    try:
        if args.command == "export":
            export_requests(args)
        elif args.command == "import":
            import_responses(args)
        elif args.command == "template":
            write_simple(args.output, read_frames(args.frames))
        else:
            submit_local(args)
    except (ValueError, TypeError, KeyError, OSError, http.client.HTTPException) as exc:
        parser.exit(1, str(exc) + "\n")


if __name__ == "__main__":
    main()
