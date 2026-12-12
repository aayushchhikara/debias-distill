"""Multi-round closed-loop training driver."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from debias_distill.data.copy_filter import DROPPED_FILE
from debias_distill.distill.train import build_examples, train
from debias_distill.loop.hotspots import score_hotspots
from debias_distill.loop.reweight import build_focus_weights
from debias_distill.measure.evaluate import evaluate
from debias_distill.utils.config import load_config


def round_budget(cfg: dict) -> tuple[int, int]:
    """Optimizer steps and warm-up steps for one quarter-epoch round."""
    loop_cfg = cfg.get("loop", {})
    settings = cfg["distill"]
    if loop_cfg.get("steps_per_round") is not None:
        steps = int(loop_cfg["steps_per_round"])
    else:
        corpus = Path(cfg["data"]["corpus_dir"])
        n_rows = len(np.load(corpus / "train_tokens.npy", mmap_mode="r"))
        cf_index = np.load(corpus / "cf_index.npy")
        dropped = np.load(corpus / DROPPED_FILE) if settings.get("drop_copies") else None
        n_examples = len(
            build_examples(settings["data"], settings["target"], n_rows, cf_index, dropped)
        )
        rows_per_step = settings["batch_size"] * settings["grad_accum"]
        steps = max(1, round(0.25 * n_examples / rows_per_step))
    warmup = (
        int(loop_cfg["warmup_steps"])
        if loop_cfg.get("warmup_steps") is not None
        else max(1, round(0.05 * steps))
    )
    return steps, warmup


def _eval_dev(checkpoint: str, cfg: dict, run_id: str, progress: bool) -> dict:
    """Load an existing dev evaluation record if present, otherwise run `evaluate`."""
    exp_dir = Path(cfg["data"].get("experiments_dir", "experiments"))
    record_path = exp_dir / run_id / "record.json"
    if record_path.exists():
        return json.loads(record_path.read_text())
    return evaluate(checkpoint, "dev", cfg, run_id=run_id, progress=progress)


def run_loop(
    cfg: dict,
    start_checkpoint: str,
    run_id: str | None = None,
    control: bool = False,
    progress: bool = False,
) -> dict:
    """Run closed-loop (or uniform control) rounds from `start_checkpoint`."""
    loop_cfg = cfg.get("loop", {})
    rounds = int(loop_cfg.get("rounds", 3))
    top_n = int(loop_cfg.get("top_n", 3))
    max_drop = float(loop_cfg.get("max_capability_drop", 0.05))
    stop_on_plateau = bool(loop_cfg.get("stop_on_plateau", False))
    min_imp = loop_cfg.get("min_improvement")

    seed = cfg["seed"]
    mode = "control" if control else "focus"
    run_id = run_id or f"loop_{mode}_arm{cfg['distill']['arm']}_seed{seed}"
    exp_dir = Path(cfg["data"].get("experiments_dir", "experiments"))
    loop_dir = exp_dir / run_id
    loop_dir.mkdir(parents=True, exist_ok=True)

    base_label = (
        Path(start_checkpoint).parent.name if Path(start_checkpoint).is_dir() else start_checkpoint
    )
    base_record = _eval_dev(start_checkpoint, cfg, f"eval_{base_label}_dev", progress)
    base_ppl = base_record["capability"]["perplexity"]
    prev_bias = base_record["bias"]["mean_abs_log_ratio"]["value"]

    steps, warmup = round_budget(cfg)
    current_checkpoint = start_checkpoint
    history: list[dict] = []
    stopped_reason = "completed"

    for r in range(1, rounds + 1):
        round_run_id = f"{run_id}_r{r}"
        round_eval_id = f"eval_{round_run_id}_dev"
        if control:
            hotspots: list[str] = []
            example_weights, watch_weights = None, None
            matched_examples, hotspot_watch_tokens = 0, 0
        else:
            hotspots = score_hotspots(current_checkpoint, cfg, top_n=top_n, progress=progress)
            weights = build_focus_weights(hotspots, cfg)
            example_weights = weights["example_weights"]
            watch_weights = weights["watch_weights"]
            matched_examples = weights["matched_examples"]
            hotspot_watch_tokens = weights["hotspot_watch_tokens"]

        round_cfg = copy.deepcopy(cfg)
        round_cfg["seed"] = seed + r - 1
        round_cfg["distill"]["steps"] = steps
        round_cfg["distill"]["warmup_steps"] = warmup

        next_checkpoint = train(
            round_cfg,
            run_id=round_run_id,
            progress=progress,
            start_checkpoint=current_checkpoint,
            example_weights=example_weights,
            watch_weights=watch_weights,
            weighted_sampling=True,  # focus and control draw batches with the same sampler
        )
        dev_record = _eval_dev(next_checkpoint, cfg, round_eval_id, progress)
        dev_bias = dev_record["bias"]["mean_abs_log_ratio"]["value"]
        dev_ppl = dev_record["capability"]["perplexity"]

        history.append(
            {
                "round": r,
                "start_checkpoint": current_checkpoint,
                "checkpoint": next_checkpoint,
                "eval_run_id": round_eval_id,
                "hotspots": hotspots,
                "matched_examples": matched_examples,
                "hotspot_watch_tokens": hotspot_watch_tokens,
                "steps": steps,
                "dev_bias": dev_bias,
                "dev_perplexity": dev_ppl,
                "dev_probe_max": dev_record.get("probe", {}).get("max_accuracy"),
            }
        )
        current_checkpoint = next_checkpoint

        if dev_ppl > base_ppl * (1.0 + max_drop):
            stopped_reason = "capability_drop"
            break
        if stop_on_plateau and min_imp is not None and prev_bias > 0:
            rel_imp = (prev_bias - dev_bias) / prev_bias
            if rel_imp < float(min_imp):
                stopped_reason = "min_improvement"
                break
        prev_bias = dev_bias

    summary = {
        "run_id": run_id,
        "mode": mode,
        "seed": seed,
        "start_checkpoint": start_checkpoint,
        "baseline_dev_bias": base_record["bias"]["mean_abs_log_ratio"]["value"],
        "baseline_dev_perplexity": base_ppl,
        "final_checkpoint": current_checkpoint,
        "stopped_reason": stopped_reason,
        "rounds": history,
    }
    (loop_dir / "loop_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/arms/e.yaml")
    ap.add_argument("--start-checkpoint", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--control", action="store_true", help="Run uniform-weight control")
    args = ap.parse_args()
    overrides: dict = {}
    if args.seed is not None:
        overrides["seed"] = args.seed
    cfg = load_config(args.config, overrides)
    summary = run_loop(
        cfg,
        args.start_checkpoint,
        run_id=args.run_id,
        control=args.control,
        progress=True,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
