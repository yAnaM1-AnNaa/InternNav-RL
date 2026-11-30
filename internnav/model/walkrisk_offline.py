"""RGB-only risk heads trained on cached, frozen ViT patch features."""

import math

import torch
from torch import nn
from torch.nn import functional as F


VARIANTS = ("baseline", "depth", "geometry")
MIN_DEPTH_M = 0.1
MAX_DEPTH_M = 20.0


def _depth_cues(depth, valid):
    """Inverse depth and central differences in metres per patch on a valid stencil."""
    padded = F.pad(depth, (1, 1, 1, 1))
    mask = F.pad(valid, (1, 1, 1, 1), value=False)
    left, right = padded[:, 1:-1, :-2], padded[:, 1:-1, 2:]
    above, below = padded[:, :-2, 1:-1], padded[:, 2:, 1:-1]
    valid_x = valid & mask[:, 1:-1, :-2] & mask[:, 1:-1, 2:]
    valid_y = valid & mask[:, :-2, 1:-1] & mask[:, 2:, 1:-1]
    grad_x = torch.where(valid_x, 0.5 * (right - left), 0.0)
    grad_y = torch.where(valid_y, 0.5 * (below - above), 0.0)
    laplacian = torch.where(valid_x & valid_y, left + right + above + below - 4 * depth, 0.0)
    return torch.stack(((depth + 0.1).reciprocal(), grad_x, grad_y, laplacian), dim=-1)


class WalkRiskOfflineHead(nn.Module):
    """The three variants have identical trainable parameter counts.

    Baseline learns five appearance cues. Depth interprets one as log metric depth
    and adds inverse depth and local differences to the other four. Geometry uses
    the exact depth architecture and additionally learns from geometry labels.
    """

    def __init__(self, variant: str, feature_dim: int = 384):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}, expected one of {VARIANTS}")
        self.variant = variant
        self.norm = nn.LayerNorm(feature_dim)
        self.encoder = nn.Sequential(
            nn.Linear(feature_dim, 128), nn.GELU(), nn.Linear(128, 64), nn.GELU()
        )
        self.cue_head = nn.Linear(64, 5)
        self.risk_head = nn.Sequential(nn.Linear(69, 64), nn.GELU(), nn.Linear(64, 2))

    def forward(self, features, valid):
        if features.ndim != 4 or valid.shape != features.shape[:-1]:
            raise ValueError("Expected features [B,H,W,C] and valid [B,H,W] on the same patch grid")
        valid = valid.bool()
        features = features.detach().to(self.norm.weight.dtype)
        # A nonfinite value in a padded cell must not contaminate parameter gradients.
        features = torch.where(valid.unsqueeze(-1), features, 0.0)
        encoded = self.encoder(self.norm(features))
        cues = self.cue_head(encoded)
        depth = None
        if self.variant != "baseline":
            depth_fraction = cues[..., 0].float().sigmoid()
            log_depth = math.log(MIN_DEPTH_M) + math.log(MAX_DEPTH_M / MIN_DEPTH_M) * depth_fraction
            depth = log_depth.exp()
            geometry = _depth_cues(depth, valid)
            cues = torch.cat((log_depth.unsqueeze(-1), cues[..., 1:].float() + geometry), dim=-1).to(encoded.dtype)
            depth = torch.where(valid, depth, 0.0)

        center, gap_raw = self.risk_head(torch.cat((encoded, cues), dim=-1)).float().unbind(-1)
        half_gap = 0.5 * F.softplus(gap_raw)
        # p(medium or high) >= p(high) by construction.
        ordinal_logits = torch.stack((center + half_gap, center - half_gap), dim=-1)
        at_least_mid, high = ordinal_logits.sigmoid().unbind(-1)
        probs = torch.stack((1.0 - at_least_mid, at_least_mid - high, high), dim=-1)
        probs = torch.where(valid.unsqueeze(-1), probs, 0.0)
        risk = 0.5 * probs[..., 1] + probs[..., 2]
        return {"ordinal_logits": ordinal_logits, "risk": risk, "probs": probs, "depth": depth}


def _masked_mean(values, mask):
    return torch.where(mask, values, 0.0).sum() / mask.sum().clamp_min(1)


def offline_loss(outputs, batch, variant):
    """Use the strongest available risk label per valid patch; unknowns have no target.

    Losses are averaged within each available source, so dense pseudo-labels do
    not drown out sparse human/geometry labels. The teacher supervises the same
    expected grade used at inference. Depth targets must be in camera metres.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}, expected one of {VARIANTS}")
    valid = batch["valid"].bool()
    grade = batch["risk_grade"]
    geom = batch["geom_grade"]
    weak = batch.get("weak_grade")
    if weak is None:
        weak = torch.zeros_like(grade)
    teacher = batch["teacher_risk"].float()
    verified_mask = valid & (grade >= 1) & (grade <= 3)
    geom_mask = valid & ~verified_mask & ((geom == 1) | (geom == 3)) & (variant == "geometry")
    weak_mask = valid & ~verified_mask & ~geom_mask & (weak >= 1) & (weak <= 3)
    teacher_mask = valid & ~verified_mask & ~geom_mask & ~weak_mask & (teacher >= 0) & (teacher <= 1)

    target_grade = torch.where(verified_mask, grade, torch.where(geom_mask, geom, weak))
    logits = outputs["ordinal_logits"].float()
    ordinal_target = torch.stack((target_grade >= 2, target_grade >= 3), dim=-1).to(logits.dtype)
    grade_loss = F.binary_cross_entropy_with_logits(logits, ordinal_target, reduction="none").mean(dim=-1)
    verified_loss = _masked_mean(grade_loss, verified_mask)
    geom_loss = _masked_mean(grade_loss, geom_mask)
    weak_loss = _masked_mean(grade_loss, weak_mask)
    teacher_target = torch.where(teacher_mask, teacher, 0.0)
    score_loss = F.smooth_l1_loss(outputs["risk"], teacher_target, beta=0.1, reduction="none")
    teacher_loss = _masked_mean(score_loss, teacher_mask)

    depth_mask = torch.zeros_like(valid)
    depth_loss = logits.new_zeros(())
    if variant != "baseline":
        target = batch["depth_target"].float()
        if "depth_gt" in batch:
            measured = batch["depth_gt"].float()
            has_measurement = (measured >= MIN_DEPTH_M) & (measured <= MAX_DEPTH_M)
            target = torch.where(has_measurement, measured, target)
        depth_mask = valid & (target >= MIN_DEPTH_M) & (target <= MAX_DEPTH_M)
        safe_target = torch.where(depth_mask, target, 1.0)
        predicted = outputs["depth"].float().clamp_min(MIN_DEPTH_M)
        log_error = F.smooth_l1_loss(predicted.log(), safe_target.log(), reduction="none", beta=0.1)
        depth_loss = _masked_mean(log_error, depth_mask)

    loss = verified_loss + geom_loss + 0.25 * weak_loss + 0.5 * teacher_loss + depth_loss
    diagnostics = {
        "verified_loss": verified_loss.detach(),
        "geometry_loss": geom_loss.detach(),
        "weak_loss": weak_loss.detach(),
        "teacher_loss": teacher_loss.detach(),
        "depth_loss": depth_loss.detach(),
        "verified_patches": verified_mask.sum(),
        "geometry_patches": geom_mask.sum(),
        "weak_patches": weak_mask.sum(),
        "teacher_patches": teacher_mask.sum(),
        "depth_patches": depth_mask.sum(),
    }
    return loss, diagnostics
