"""Overfit one batch: a check that each arm's loss can be driven down before a long run.

Takes the first micro-batch an arm would train on and repeats it with a fixed rate
and no schedule. A loss that does not fall far points to a broken target, mask or
optimizer set-up. Nothing is saved.

Usage:
  python -m debias_distill.distill.overfit --config configs/arms/e.yaml
  python -m debias_distill.distill.overfit --config configs/base.yaml configs/arms/b.yaml ...
"""

import argparse
import json

import numpy as np
import torch

from debias_distill.distill.train import Batches, batch_order, build_examples, loss_for
from debias_distill.teacher.cache_targets import finished_cache
from debias_distill.utils.config import load_config
from debias_distill.utils.device import get_device
from debias_distill.utils.hub import load_model
from debias_distill.utils.seed import set_seed

PASS_RATIO = 0.1  # final loss at most this share of the first


def overfit_one_batch(cfg: dict, steps: int = 100, lr: float = 1e-4, model=None) -> dict:
    """Train on one fixed micro-batch for `steps` steps; return the first and last losses."""
    settings = cfg["distill"]
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    batches = Batches(cfg, finished_cache(cfg), device)
    examples = build_examples(
        settings["data"],
        settings["target"],
        len(batches.tokens[0]),
        batches.cf_index,
        batches.dropped,
    )
    index = batch_order(len(examples), settings["batch_size"], 0, cfg["seed"])
    batch = batches.load(examples[np.sort(index)])
    if model is None:
        model = load_model(cfg, "student", dtype=torch.float32)
    model = model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)

    losses = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_for(model, batch, batches.watch_ids, settings)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    first, last = losses[0], losses[-1]
    return {
        "arm": settings["arm"],
        "copies_in_batch": int(examples[index, 0].sum()),
        "rows": len(index),
        "first_loss": first,
        "last_loss": last,
        "ratio": last / first,
        "passed": bool(np.isfinite(losses).all() and last <= PASS_RATIO * first),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", nargs="+", default=["configs/base.yaml"])
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-4)
    args = ap.parse_args()
    results = [
        overfit_one_batch(load_config(path), steps=args.steps, lr=args.lr) for path in args.config
    ]
    for result in results:
        print(json.dumps(result))
    if not all(r["passed"] for r in results):
        raise SystemExit("some arms did not overfit their batch")


if __name__ == "__main__":
    main()
