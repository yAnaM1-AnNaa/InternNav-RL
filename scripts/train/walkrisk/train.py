"""Train or time the three offline WalkRisk heads on the same cached frames."""

import argparse
import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path

from .data import CachedFrames, cache_signature, exclusive_writer, read_index


VARIANTS = ("baseline", "depth", "geometry")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA FP16 autocast")
    parser.add_argument("--resume", action="store_true", help="Continue from the last completed epoch")
    parser.add_argument("--benchmark-steps", type=int, default=0, help="Time each variant without saving weights")
    parser.add_argument("--warmup-steps", type=int, default=10, help="Untimed batches before the throughput test")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or min(args.workers, args.warmup_steps, args.benchmark_steps) < 0:
        parser.error("epochs and batch size must be positive; other counts must be nonnegative")
    if args.lr <= 0 or not math.isfinite(args.lr) or len(args.variants) != len(set(args.variants)):
        parser.error("expected a positive learning rate and distinct variants")
    return args


def write_atomic(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        name = temp.name
    try:
        write(Path(name))
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def save_json(path, value):
    write_atomic(path, lambda temp: temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8"))


def make_loader(rows, args, epoch=None):
    import torch

    generator = torch.Generator().manual_seed(args.seed + (epoch or 0))
    return torch.utils.data.DataLoader(
        CachedFrames(rows), batch_size=args.batch_size, shuffle=epoch is not None,
        generator=generator, num_workers=args.workers, pin_memory=args.device.startswith("cuda"),
    )


def on_device(batch, device):
    return {key: value.to(device, non_blocking=True) for key, value in batch.items() if key not in ("group", "id")}


def validate(model, loader, device, amp):
    """All variants select their checkpoint by the same verified ordinal target."""
    import torch

    model.eval()
    totals = torch.zeros(2, device=device, dtype=torch.float64)
    with torch.inference_mode():
        for batch in loader:
            batch = on_device(batch, device)
            with torch.autocast(device.type, enabled=amp, dtype=torch.float16):
                score = model(batch["features"], batch["valid"])["risk"]
            labels = batch["risk_grade"].float()
            mask = batch["valid"] & (labels > 0)
            errors = (score.float() - 0.5 * (labels - 1)).square()
            totals[0] += errors.masked_select(mask).sum(dtype=torch.float64)
            totals[1] += mask.sum()
    error, count = totals.tolist()
    if not count or not math.isfinite(error):
        raise ValueError("validation needs finite predictions and independently verified risk_grade labels")
    return error / count


def train_epoch(model, loader, device, optimizer, scaler, amp, args):
    import torch

    from internnav.model.walkrisk_offline import offline_loss

    model.train()
    start = time.perf_counter()
    frames = steps = supervised_batches = 0
    sums = {}
    benchmark = args.benchmark_steps > 0
    if benchmark and len(loader) < args.warmup_steps + args.benchmark_steps:
        raise ValueError("too few train batches for this benchmark; lower --benchmark-steps or --warmup-steps")
    for i, batch in enumerate(loader):
        if benchmark and i == args.warmup_steps:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
        batch = on_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=amp, dtype=torch.float16):
            pred = model(batch["features"], batch["valid"])
            loss, diag = offline_loss(pred, batch, model.variant)
        supervised = sum(value for key, value in diag.items() if key.endswith("_patches")).item() > 0
        if supervised:
            # An empty batch with a zero gradient would still update AdamW momentum and weight decay.
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        if not benchmark or i >= args.warmup_steps:
            supervised_batches += int(supervised)
            for key, value in {**diag, "loss": loss.detach()}.items():
                if key not in sums:
                    sums[key] = value.detach().to(torch.float64).clone()
                else:
                    sums[key] += value.detach()
            frames += len(batch["features"])
            steps += 1
        if benchmark and steps == args.benchmark_steps:
            break
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    stats = {key: t.item() if key.endswith("_patches") else t.item() / steps for key, t in sums.items()}
    if not math.isfinite(stats["loss"]):
        raise ValueError(f"{model.variant}: nonfinite loss; inspect features, targets and AMP")
    if not supervised_batches:
        raise ValueError(f"{model.variant}: no supervised batch in this run")
    if not benchmark:
        if not sum(stats[k] for k in ("teacher_patches", "weak_patches", "verified_patches", "geometry_patches")):
            raise ValueError(f"{model.variant}: no usable training risk supervision")
        if model.variant != "baseline" and not stats["depth_patches"]:
            raise ValueError("no valid metric depth targets for the depth comparison")
        if model.variant == "geometry" and not stats["geometry_patches"]:
            raise ValueError("no geometry-supervised patches after verified labels take precedence")
    stats.update(frames=frames, supervised_batches=supervised_batches, seconds=elapsed, frames_per_second=frames / elapsed)
    if device.type == "cuda":
        stats["peak_allocated_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
    return stats


def run_variant(variant, args, train, val, feature_dim, signature):
    import torch

    from internnav.model.walkrisk_offline import WalkRiskOfflineHead

    device = torch.device(args.device)
    amp = device.type == "cuda" and not args.no_amp
    torch.manual_seed(args.seed)
    model = WalkRiskOfflineHead(variant, feature_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    if args.benchmark_steps:
        return train_epoch(model, make_loader(train, args, epoch=1), device, optimizer, scaler, amp, args)

    dest = args.output / variant
    last, best = dest / "last.pt", dest / "best.pt"
    start, history, best_score, best_epoch, best_weights = 1, [], math.inf, 0, None

    def publish_best():
        snapshot = dict(variant=variant, feature_dim=feature_dim, epoch=best_epoch,
                        model=best_weights, signature=signature)
        write_atomic(best, lambda path: torch.save(snapshot, path))

    if last.exists() and args.resume:
        saved = torch.load(last, map_location="cpu", weights_only=True)
        if saved["signature"] != signature or saved["variant"] != variant:
            raise ValueError(f"{last}: resume requires the same cache, settings and variant")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        history, best_score, start = saved["history"], saved["best_score"], saved["epoch"] + 1
        best_epoch, best_weights = saved["best_epoch"], saved["best_weights"]
        if start > args.epochs + 1:
            raise ValueError("checkpoint already has more epochs than requested")
        publish_best()
        save_json(dest / "history.json", history)
    elif last.exists() or best.exists():
        raise FileExistsError(f"checkpoints in {dest}; use --resume or a new --output")
    valid_loader = make_loader(val, args)
    for epoch in range(start, args.epochs + 1):
        stats = train_epoch(model, make_loader(train, args, epoch), device, optimizer, scaler, amp, args)
        score = validate(model, valid_loader, device, amp)
        history.append(dict(epoch=epoch, val_score_mse=score, **stats))
        state = dict(variant=variant, feature_dim=feature_dim, model=model.state_dict(),
                     epoch=epoch, signature=signature)
        improved = score < best_score
        if improved:
            best_score = score
            best_epoch = epoch
            best_weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        state.update(optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), history=history,
                     best_score=best_score, best_epoch=best_epoch, best_weights=best_weights)
        # Commit a recoverable epoch before updating its derived best weights and history.
        write_atomic(last, lambda path: torch.save(state, path))
        if improved:
            publish_best()
        save_json(dest / "history.json", history)
        print(f"{variant} {epoch}/{args.epochs}: val MSE={score:.5f}, {stats['frames_per_second']:.1f} train frames/s", flush=True)
    return history[-1]


def main():
    args = arguments()
    import torch
    from internnav.model import walkrisk_offline

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment")
    rows = read_index(args.index)
    train = [row for row in rows if row["split"] == "train"]
    val = [row for row in rows if row["split"] == "val"]
    if not train or (not val and not args.benchmark_steps):
        raise ValueError("the cache needs train rows and a separate validation group for full training")
    feature_dim = CachedFrames(train)[0]["features"].shape[-1]
    design = hashlib.sha256(Path(walkrisk_offline.__file__).read_bytes() + Path(__file__).read_bytes()).hexdigest()
    signature = dict(**cache_signature(args.index), training_code_sha256=design, seed=args.seed, batch_size=args.batch_size,
                     lr=args.lr, amp=args.device.startswith("cuda") and not args.no_amp)
    results = {}
    args.output.mkdir(parents=True, exist_ok=True)
    with exclusive_writer(args.output, ".train.lock"):
        for variant in args.variants:
            results[variant] = run_variant(variant, args, train, val, feature_dim, signature)
    if args.benchmark_steps:
        hours = sum(len(train) * args.epochs / result["frames_per_second"] / 3600 for result in results.values())
        report = dict(train_frames=len(train), epochs=args.epochs, variants=results,
                      projected_training_hours_only=hours, signature=signature)
        save_json(args.output / "benchmark.json", report)
        print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
