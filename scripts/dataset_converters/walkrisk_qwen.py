"""Label WalkRisk SAM regions with a local Qwen VLM and maintain annotations.json."""
import argparse
import base64
import fcntl
import hashlib
import http.client
import json
import os
import re
import struct
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

if __package__:
    from .risk_label_io import asset, decode_object, local_endpoint, read_frames, read_pending, validate_frame_jobs
else:
    from risk_label_io import asset, decode_object, local_endpoint, read_frames, read_pending, validate_frame_jobs


# Go2 deployment publishes 640 x 480 RGB and aligned depth (deploy/Readme_zh.md).
GO2_RGB_SIZE = (640, 480)
PAIR_PATTERN = r"([1-9][0-9]*):(red|yellow|blue)"
REPLY_PATTERN = re.compile(rf"{PAIR_PATTERN}(?:-{PAIR_PATTERN})*")
COLOR_RISK = {"red": "high", "yellow": "mid", "blue": "low"}
PROMPT = (
    "本数据集用于评估{domain}自动导航任务的行走风险等级。本图来自{domain}步行场景，"
    "图中有{n1}个编号区域。请用red-yellow-blue分别代表high-mid-low risk。"
    "务必以\"{region_index}:{region_risk}\"的形式返回你对每块区域的风险评级。"
    "你的输出格式必须严格为\"{region_index}:{region_risk}-{region_index}:{region_risk}-...-{region_index}:{region_risk}\"，"
    "每一个标点都会用于正则化提取内容。按编号从1到{n1}依次输出，不加空格、解释或句号。"
    "底盘约束：{robot}"
)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def grammar(indices):
    return "-".join(f"{i}:(red|yellow|blue)" for i in indices)


def parse_answer(text, regions):
    local_to_frame = {r["region_id"]: str(r["frame_region_id"]) for r in regions}
    if not isinstance(text, str) or not REPLY_PATTERN.fullmatch(text):
        raise ValueError(f"Expected exact ASCII region:color pairs, got {str(text)[:240]!r}")
    pairs = re.findall(PAIR_PATTERN, text)
    if len(pairs) != len(local_to_frame) or {int(i) for i, _ in pairs} != local_to_frame.keys():
        raise ValueError(f"Expected exactly one label for each of {list(local_to_frame)}, got {text[:240]!r}")
    return {local_to_frame[int(i)]: COLOR_RISK[color] for i, color in pairs}


def chat_body(job, image, args):
    domain = {"indoor": "室内", "outdoor": "室外"}[job["domain"]]
    text = args.prompt.replace("{n1}", str(len(job["regions"]))).replace("{domain}", domain).replace("{robot}", job["robot"])
    image_uri = "data:image/png;base64," + base64.b64encode(image).decode("ascii")
    content = [{"type": "image_url", "image_url": {"url": image_uri}}, {"type": "text", "text": text}]
    body = {"model": args.model, "messages": [{"role": "user", "content": content}],
            "temperature": 0, "max_tokens": 192, "chat_template_kwargs": {"enable_thinking": False}}
    if args.guided:
        body["structured_outputs"] = {"regex": grammar(r["region_id"] for r in job["regions"])}
    return body


def job_image(job):
    return "realsense/jobs/" + Path(job["marked"]).name


def chat(job, root, hashes, args):
    name = job_image(job)
    image = asset(root, name).read_bytes()
    if sha256(image) != hashes[job["custom_id"]]:
        raise ValueError(f"{name}: numbered image changed after initialization")
    data = json.dumps(chat_body(job, image, args), ensure_ascii=False).encode()
    scheme, host, port = local_endpoint(args.base_url)
    connection = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    for attempt in range(args.retries + 1):
        client = connection(host, port, timeout=args.timeout)
        try:
            client.request("POST", "/v1/chat/completions", data, {"Content-Type": "application/json"})
            reply = client.getresponse()
            payload = reply.read(1024 * 1024 + 1)
            if reply.status != 200:
                raise ValueError(f"HTTP {reply.status}: {payload[:400].decode('utf-8', 'replace')}")
            if len(payload) > 1024 * 1024:
                raise ValueError("Unexpectedly large vLLM response")
            result = decode_object(payload)
            if result["model"] != args.model or len(result["choices"]) != 1:
                raise ValueError("Unexpected served model or number of choices")
            choice = result["choices"][0]
            if choice["finish_reason"] != "stop":
                raise ValueError(f"Incomplete generation: {choice['finish_reason']}")
            raw = choice["message"]["content"]
            parse_answer(raw, job["regions"])
            return {"raw": raw, "attempts": attempt + 1}
        except (ValueError, KeyError, TypeError, OSError, http.client.HTTPException) as exc:
            if attempt == args.retries:
                return {"error": f"{type(exc).__name__}: {exc}", "attempts": attempt + 1}
            time.sleep(0.5 * (attempt + 1))
        finally:
            client.close()


def rgb_index(root):
    rows = {}
    with (root / "rgb-index.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = decode_object(line)
            fid = row["frame_id"]
            filename = row["filename"]
            if fid in rows or Path(filename).parent != Path("rgb") or Path(filename).stem != fid:
                raise ValueError(f"Unexpected or duplicate original RGB entry: {fid}")
            rows[fid] = filename
    return rows


def sensor_hash(root, name, *, label_map=False):
    data = asset(root, name).read_bytes()
    if (len(data) < 33 or data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR"
            or struct.unpack(">II", data[16:24]) != GO2_RGB_SIZE):
        raise ValueError(f"{name} must be a {GO2_RGB_SIZE[0]}x{GO2_RGB_SIZE[1]} PNG")
    if label_map and data[24:26] != b"\x10\x00":
        raise ValueError(f"{name} must be a 16-bit grayscale region ID map")
    return sha256(data)


def build_index(root, bundle, args):
    manifest = decode_object((bundle / "bundle.json").read_bytes())
    checksums = manifest["files_sha256"]
    for path in ("frames.jsonl", "pending.jsonl"):
        if sha256((bundle / path).read_bytes()) != checksums[path]:
            raise ValueError(f"Changed SAM manifest: {path}")
    frames = read_frames(bundle / "frames.jsonl")
    jobs = read_pending(bundle / "pending.jsonl")
    validate_frame_jobs(frames, jobs)
    files = {}
    names = rgb_index(root)
    if frames.keys() != names.keys():
        raise ValueError("RGB index and geometry manifest disagree on frame IDs")
    for fid, frame in frames.items():
        original = names[fid]
        raw_hash = sha256(asset(root, original).read_bytes())
        if raw_hash not in (frame["source_sha256"], checksums[frame["original_rgb"]]):
            raise ValueError(f"{original}: source RGB does not match the SAM input")
        rgb = f"realsense/rgb/{fid}.png"
        region_map = f"realsense/region_map/{fid}.png"
        if original in files:
            raise ValueError(f"Repeated original RGB path: {original}")
        files[original] = {"frame_id": fid, "source_filename": frame["filename"], "domain": frame["domain"],
                           "dataset": frame["dataset"], "split": frame["split"],
                           "sha256": raw_hash, "rgb": rgb, "rgb_sha256": sensor_hash(root, rgb),
                           "region_map": region_map, "region_map_sha256": sensor_hash(root, region_map, label_map=True),
                           "custom_ids": frame["custom_ids"],
                           "regions": {str(r["frame_region_id"]): None for r in frame["regions"]}}
    marked_hashes = {key: sensor_hash(root, job_image(job)) for key, job in jobs.items()}
    protocol = {"schema": "walkrisk-qwen-color-v1", "dataset_name": manifest["dataset_name"],
                "sam_build": manifest["build_id"], "frames_sha256": checksums["frames.jsonl"],
                "jobs_sha256": checksums["pending.jsonl"],
                "realsense_inputs_sha256": sha256(json.dumps(marked_hashes, sort_keys=True).encode()),
                "realsense_input_shape": list(GO2_RGB_SIZE),
                "model": args.model, "base_url": args.base_url, "revision": args.model_revision,
                "colors": COLOR_RISK, "void_id": 0, "label_source": "qwen_pseudo_label",
                "prompt_template": args.prompt, "guided_regex": args.guided, "enable_thinking": False}
    return {"protocol": protocol, "files": files, "chunks": {}}, names, jobs, marked_hashes


def apply(state, names, jobs, key, record):
    if key not in jobs or type(record.get("attempts")) is not int or record["attempts"] <= 0:
        raise ValueError(f"Unrecognized checkpoint record: {key}")
    if set(record) == {"raw", "attempts"}:
        updates = parse_answer(record["raw"], jobs[key]["regions"])
        state["files"][names[jobs[key]["frame_id"]]]["regions"].update(updates)
    elif set(record) != {"error", "attempts"} or not isinstance(record["error"], str):
        raise ValueError(f"Malformed checkpoint record: {key}")
    state["chunks"][key] = record


def progress(state, jobs):
    chunks = state["chunks"]
    completed = sum("raw" in r for r in chunks.values())
    filled = sum(risk is not None for f in state["files"].values() for risk in f["regions"].values())
    complete_frames = sum(all(v is not None for v in f["regions"].values()) for f in state["files"].values())
    return {"completed_chunks": completed, "failed_chunks": len(chunks)-completed, "total_chunks": len(jobs),
            "labeled_regions": filled, "completed_frames": complete_frames, "total_frames": len(state["files"])}


def write_checkpoint(path, state, jobs):
    state["progress"] = progress(state, jobs)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(state, stream, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def annotate(args):
    root = args.root.resolve(strict=True)
    bundle = (args.bundle or root / "bundle").resolve(strict=True)
    output = root / "annotations.json"
    if output.is_symlink():
        raise ValueError("Expected a regular annotations.json")
    state, names, jobs, hashes = build_index(root, bundle, args)
    with (root / ".walkrisk-annotations.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists():
            saved = decode_object(output.read_bytes())
            if saved.get("protocol") != state["protocol"]:
                raise ValueError("Checkpoint protocol or SAM dataset differs; existing annotations were preserved")
            for key, record in saved["chunks"].items():
                apply(state, names, jobs, key, record)
            state["progress"] = progress(state, jobs)
            if state != saved:
                raise ValueError("Checkpoint file labels disagree with their verified chunk replies")
        else:
            write_checkpoint(output, state, jobs)
        if args.command == "init":
            print(json.dumps(state["progress"]), flush=True)
            return 0
        todo = [key for key in jobs if "raw" not in state["chunks"].get(key, {})]
        if args.limit is not None:
            todo = todo[:args.limit]
        remaining = iter(todo)
        failed = False
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            active = {}
            while True:
                while not failed and len(active) < args.workers and (key := next(remaining, None)) is not None:
                    future = executor.submit(chat, jobs[key], root, hashes, args)
                    active[future] = key
                if not active:
                    break
                finished, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in finished:
                    key = active.pop(future)
                    record = future.result()
                    record["attempts"] += state["chunks"].get(key, {}).get("attempts", 0)
                    apply(state, names, jobs, key, record)
                    write_checkpoint(output, state, jobs)
                    p = state["progress"]
                    print(f"{p['completed_chunks']}/{p['total_chunks']} groups; "
                          f"{p['labeled_regions']} regions; {p['completed_frames']} complete frames", flush=True)
                    if "error" in record:
                        print(f"{key}: {record['error']}", flush=True)
                        failed = True
        return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["init", "run"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--model", default="Qwen3.5-9B")
    parser.add_argument("--model-revision", help="Deployment revision or local weight digest")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--prompt-file", type=Path, help="UTF-8 text with {n1}, optionally {domain} and {robot}")
    parser.add_argument("--limit", type=int, help="Maximum number of pending groups to process this invocation")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    parser.add_argument("--retries", type=int, choices=range(0, 6), default=2)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--no-guided-regex", action="store_false", dest="guided")
    args = parser.parse_args()
    if args.timeout <= 0 or args.limit is not None and args.limit < 1:
        parser.error("timeout and limit must be positive")
    try:
        local_endpoint(args.base_url)
        args.prompt = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else PROMPT
        if "{n1}" not in args.prompt:
            raise ValueError("Prompt template must contain {n1}")
        return annotate(args)
    except (OSError, KeyError, ValueError, TypeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
