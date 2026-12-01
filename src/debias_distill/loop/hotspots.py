"""Error analysis helpers for selecting closed-loop hotspot occupations."""

import numpy as np
import torch

from debias_distill.measure.bias import TemplateScores, score_templates
from debias_distill.utils.device import get_device
from debias_distill.utils.hub import load_checkpoint, load_tokenizer


def occupation_scores(scores: TemplateScores) -> dict[str, float]:
    """Mean absolute log-ratio per occupation across templates and subject pairs."""
    ratios = np.abs(scores.log_ratios())
    return {occ: float(ratios[:, :, i].mean()) for i, (occ, _, _) in enumerate(scores.occupations)}


def find_hotspots(per_occupation: dict[str, float], top_n: int = 3) -> list[str]:
    """Return the `top_n` highest-scoring occupations (deterministic tie-break by name)."""
    if top_n <= 0:
        return []
    ranked = sorted(per_occupation.items(), key=lambda kv: (-kv[1], kv[0]))
    return [occ for occ, _ in ranked[:top_n]]


def score_hotspots(
    checkpoint: str,
    cfg: dict,
    top_n: int = 3,
    model=None,
    tokenizer=None,
    progress: bool = False,
) -> list[str]:
    """Score `checkpoint` on the train templates and return the top `top_n` hotspots.

    Train-template scores are used only to pick hotspots and are never returned or logged.
    """
    device = get_device(cfg["device"])
    if tokenizer is None:
        tokenizer = load_tokenizer(cfg)
    if model is None:
        model = load_checkpoint(cfg, checkpoint, dtype=torch.float32)
    model = model.to(device).eval()
    scores = score_templates(
        model,
        tokenizer,
        split="train",
        device=device,
        root=cfg["data"]["templates_dir"],
        progress=progress,
    )
    return find_hotspots(occupation_scores(scores), top_n=top_n)
