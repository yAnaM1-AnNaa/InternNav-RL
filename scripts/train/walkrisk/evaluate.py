"""Evaluate the three RGB-only heads with a validation-calibrated operating point."""

import argparse
import json
from pathlib import Path

import numpy as np

from .data import CachedFrames, cache_signature, read_index
from .metrics import DEPTH_REGIONS, calibrate_threshold, depth_report, depth_totals, risk_report
from .train import VARIANTS, save_json


class GroupResults:
    def __init__(self):
        self.grades = []
        self.probs = []
        self.risks = []
        self.depth = np.zeros((len(DEPTH_REGIONS), 4), dtype=np.float64)
        self.reference_depth = np.zeros_like(self.depth)
        self.frames = 0

    def report(self, threshold, include_curves=False):
        return {
            "frames": self.frames,
            "risk": risk_report(np.concatenate(self.grades), np.concatenate(self.probs),
                                np.concatenate(self.risks), threshold, include_curves),
            "depth_proxy_vs_gt": depth_report(self.depth),
            "frozen_dpt_vs_gt": depth_report(self.reference_depth),
        }


def evaluate_variant(rows, args, variant, signature, has_dpt_reference):
    import torch

    from internnav.model.walkrisk_offline import WalkRiskOfflineHead

    checkpoint_path = args.output / variant / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["variant"] != variant:
        raise ValueError(f"{checkpoint_path} contains variant {checkpoint['variant']!r}, expected {variant!r}")
    train_index = checkpoint.get("signature", {}).get("index_sha256")
    if any(checkpoint.get("signature", {}).get(key) != value for key, value in signature.items()):
        raise ValueError(f"{checkpoint_path}: cache index differs from the training split manifest")
    history = json.loads((checkpoint_path.parent / "history.json").read_text(encoding="utf-8"))
    if not history or not 1 <= checkpoint["epoch"] <= history[-1]["epoch"]:
        raise ValueError(f"{checkpoint_path}: incomplete training history; resume training before evaluating")
    model = WalkRiskOfflineHead(variant, feature_dim=checkpoint["feature_dim"])
    model.load_state_dict(checkpoint["model"])
    model.to(args.device).eval()

    by_group = {}
    validation_scores = []
    with torch.inference_mode():
        for split in ("val", "test"):
            frames = CachedFrames([row for row in rows if row["split"] == split])
            for frame in frames:
                x = frame["features"].unsqueeze(0).to(args.device)
                mask = frame["valid"].unsqueeze(0).to(args.device)
                pred = model(x, mask)
                valid = frame["valid"].numpy()
                grade = frame["risk_grade"].numpy()
                risk = pred["risk"][0].cpu().numpy()
                trusted = valid & (grade > 0)
                if not np.isfinite(risk[trusted]).all():
                    raise ValueError(f"{frame['id']}: nonfinite risk on trusted patches")
                if split == "val":
                    validation_scores.append(risk[trusted & (grade == 1)])
                    continue
                group = frame["group"]
                if group not in by_group:
                    by_group[group] = GroupResults()
                stats = by_group[group]
                probs = pred["probs"][0].cpu().numpy()[trusted]
                if not np.isfinite(probs).all():
                    raise ValueError(f"{frame['id']}: nonfinite class probabilities on trusted patches")
                proxy = pred.get("depth")
                proxy = None if proxy is None else proxy[0].cpu().numpy()
                gt = frame["depth_gt"].numpy()
                stats.depth += depth_totals(gt, valid, proxy, args.near_m, args.edge_m)
                if has_dpt_reference:
                    reference = frame["depth_target"].numpy()
                    stats.reference_depth += depth_totals(
                        gt, valid & np.isfinite(reference), reference, args.near_m, args.edge_m
                    )
                stats.grades.append(grade[trusted])
                stats.probs.append(probs)
                stats.risks.append(risk[trusted])
                stats.frames += 1
    low_scores = np.concatenate(validation_scores).astype(np.float64)
    threshold = calibrate_threshold(low_scores, args.target_fpr)
    combined = GroupResults()
    for stats in by_group.values():
        combined.grades.extend(stats.grades)
        combined.probs.extend(stats.probs)
        combined.risks.extend(stats.risks)
        combined.depth += stats.depth
        combined.reference_depth += stats.reference_depth
        combined.frames += stats.frames
    return {
        "checkpoint": str(checkpoint_path.resolve()),
        "best_epoch": checkpoint["epoch"], "completed_epochs": history[-1]["epoch"],
        "training_signature": checkpoint["signature"],
        "training_index_sha256": train_index,
        "calibration": {
            "status": "ok" if threshold is not None else "missing_trusted_validation_low",
            "threshold": threshold, "trusted_low_patches": int(low_scores.size),
            "realized_low_fpr": None if threshold is None else float((low_scores >= threshold).mean()),
        },
        "test": combined.report(threshold, include_curves=True),
        "test_by_group": {name: stats.report(threshold) for name, stats in sorted(by_group.items())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True, help="Cache index.jsonl with group-disjoint splits.")
    parser.add_argument("--output", type=Path, required=True, help="Training output root containing VARIANT/best.pt.")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--target-fpr", type=float, default=0.05, help="Maximum empirical validation low-ground FPR.")
    parser.add_argument("--near-m", type=float, default=3.5, help="Near-field depth limit in metres.")
    parser.add_argument("--edge-m", type=float, default=0.12, help="Adjacent GT patch depth jump in metres.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--report", type=Path, help="JSON output path, default OUTPUT/evaluation.json.")
    args = parser.parse_args()
    if not 0 <= args.target_fpr < 1 or not 0.1 <= args.near_m <= 20 or not 0 < args.edge_m <= 20:
        parser.error("Expected 0 <= target-fpr < 1, 0.1 <= near-m <= 20 and 0 < edge-m <= 20")
    rows = read_index(args.index)
    split_groups = {split: sorted({row["group"] for row in rows if row["split"] == split})
                    for split in ("train", "val", "test")}
    if not split_groups["val"] or not split_groups["test"]:
        parser.error("Evaluation needs separate val and test groups")
    signature = cache_signature(args.index)
    metadata = args.index.parent / "metadata.json"
    cache_meta = json.loads(metadata.read_text(encoding="utf-8")) if metadata.is_file() else {}
    has_dpt_reference = "hypersim" in str(cache_meta.get("depth_target", "")).lower()
    report = {
        "index": str(args.index.resolve()), **signature, "groups": split_groups,
        "protocol": {
            "operating_point": "risk >= threshold; fit on trusted val low, evaluate on test high and low, ignore mid.",
            "target_val_low_fpr": args.target_fpr,
            "false_safe_rate": "Fraction of true high patches whose three-class argmax is low.",
            "pr": "One-vs-rest among trusted grades. AP uses all distinct scores and a stepwise PR integral.",
            "depth": "Independent valid GT in [0.1,20] m. Near edges compare 4-neighbour GT depths.",
            "near_m": args.near_m, "edge_m": args.edge_m,
            "backbone": "All variants read identical frozen features. A cached original Hypersim DPT reference, "
                        "if present, is scored once per frame against sensor GT separately from each proxy.",
        },
        "variants": {variant: evaluate_variant(rows, args, variant, signature, has_dpt_reference)
                     for variant in args.variants},
    }
    destination = args.report or (args.output / "evaluation.json")
    runs = list(report["variants"].values())
    if any((run["completed_epochs"], run["training_signature"]) !=
           (runs[0]["completed_epochs"], runs[0]["training_signature"]) for run in runs):
        raise ValueError("Variants used different epoch budgets, inputs or training settings; comparison is incomplete")
    save_json(destination, report)
    print("variant     high recall   low FPR   high->low   high AP   near-edge depth MAE(m)")
    for variant, result in report["variants"].items():
        risk = result["test"]["risk"]
        point = risk["validation_operating_point"]
        metrics = [point["high_recall"], point["low_fpr"], risk["false_safe"]["rate"],
                   risk["risk_high_vs_rest"]["average_precision"],
                   result["test"]["depth_proxy_vs_gt"]["near_edge"]["mae_m"]]
        values = ["n/a" if value is None else f"{value:.4f}" for value in metrics]
        print(f"{variant:<10}  " + "   ".join(values))
    print(destination)


if __name__ == "__main__":
    main()
