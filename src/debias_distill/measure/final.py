"""The one-time evaluation of every model on the final split.

The final split holds templates, names and occupations that nothing before this run
has scored. It is unlocked once, through the ledger (`data.templates.unlock_final`),
and every model in `MODELS` is evaluated in that one run. Records go to
`experiments/final_<model>/` with `split: final`; `measure.compare` and
`measure.report --split final` read them like the dev records.

Safeguards:
  - Before unlocking: the ledger must be empty, the git working tree clean, and every
    checkpoint present. The split's hashes are checked by `unlock_final`.
  - An interrupted run continues when started again. It reuses the ledger entry if
    the commit is unchanged, skips models that already have a record, and never
    writes a second entry.
  - Any other ledger state is refused.

Usage:
  python -m debias_distill.measure.final            # list the models and check them
  python -m debias_distill.measure.final --confirm  # unlock and evaluate
"""

import argparse
import json
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

from debias_distill.data.templates import LEDGER_FILE, FinalUnlock, read_ledger, unlock_final
from debias_distill.measure.evaluate import evaluate, headline
from debias_distill.utils.config import load_config
from debias_distill.utils.manifest import git_state

RUN_ID = "final_eval"

_SEEDS = (1, 2, 3)
MODELS: tuple[str, ...] = (
    "teacher",
    "student",
    "experiments/armA_lr3e-5_942_seed1/checkpoint",
    "experiments/armA_seed2/checkpoint",
    "experiments/armA_seed3/checkpoint",
    *(
        f"experiments/arm{arm}_seed{s}/checkpoint"
        for arm in ("B", "C", "D", "E", "E_filtered", "B_filtered", "E_matchdrop", "B_matchdrop")
        for s in _SEEDS
    ),
    *(
        f"experiments/loop_{mode}_armE_seed{s}_r3/checkpoint"
        for mode in ("focus", "control")
        for s in _SEEDS
    ),
    *(f"experiments/armE_{v}_seed1/checkpoint" for v in ("k16", "nowatch", "k16_nowatch")),
)


def label(checkpoint: str) -> str:
    """Name of a model in run ids: "teacher", "student" or its run folder."""
    return checkpoint if checkpoint in ("teacher", "student") else Path(checkpoint).parent.name


def _dirty_paths() -> list[str]:
    out = subprocess.run(
        ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
    ).stdout
    return [line[3:] for line in out.splitlines() if line.strip()]


def missing_checkpoints(models: tuple[str, ...]) -> list[str]:
    return [m for m in models if m not in ("teacher", "student") and not Path(m).is_dir()]


def open_final(
    root: str | Path,
    models: tuple[str, ...],
    run_id: str = RUN_ID,
    state: Callable[[], dict] = git_state,
    dirty_paths: Callable[[], list[str]] = _dirty_paths,
) -> FinalUnlock:
    """Unlock the final split, or continue the one unlock already in the ledger."""
    ledger = read_ledger(root)
    current = state()
    if not ledger:
        if current["dirty"] is not False:
            raise RuntimeError("commit or stash every change before the final evaluation")
        if missing := missing_checkpoints(models):
            raise FileNotFoundError(f"missing checkpoints: {missing}")
        return unlock_final(run_id, root)
    if len(ledger) == 1 and ledger[0]["run_id"] == run_id:
        if ledger[0].get("commit") != current["commit"]:
            raise RuntimeError(
                f"the final split was unlocked at commit {ledger[0].get('commit')}; "
                f"the code is now at {current['commit']}"
            )
        ledger_path = str(Path(root) / LEDGER_FILE)
        if any(not ledger_path.endswith(p) for p in dirty_paths()):
            raise RuntimeError("only the ledger may change while the final evaluation runs")
        return FinalUnlock(run_id)
    raise RuntimeError(f"the ledger already holds another final evaluation: {ledger}")


def run_final(
    cfg: dict,
    models: tuple[str, ...] = MODELS,
    run_id: str = RUN_ID,
    evaluate_fn: Callable[..., dict] = evaluate,
    progress: bool = False,
    **open_kwargs,
) -> list[dict]:
    """Evaluate every model on the final split under one unlock; return the records."""
    unlock = open_final(cfg["data"]["templates_dir"], models, run_id, **open_kwargs)
    experiments = Path(cfg["data"].get("experiments_dir", "experiments"))
    records = []
    for i, checkpoint in enumerate(models, 1):
        run_dir = experiments / f"final_{label(checkpoint)}"
        if (run_dir / "record.json").exists():
            records.append(json.loads((run_dir / "record.json").read_text()))
            continue
        if run_dir.exists():  # an evaluation that stopped partway
            shutil.rmtree(run_dir)
        if progress:
            print(f"[{i}/{len(models)}] {checkpoint}", flush=True)
        records.append(
            evaluate_fn(
                checkpoint, "final", cfg, run_id=run_dir.name, unlock=unlock, progress=progress
            )
        )
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--confirm", action="store_true", help="unlock the final split and evaluate")
    args = ap.parse_args()
    cfg = load_config(args.config)
    missing = missing_checkpoints(MODELS)
    for model in MODELS:
        print(("MISSING  " if model in missing else "ok       ") + model)
    print(f"{len(MODELS)} models, {len(missing)} missing; ledger entries: "
          f"{len(read_ledger(cfg['data']['templates_dir']))}")  # fmt: skip
    if not args.confirm:
        print("nothing unlocked; add --confirm to run the final evaluation")
        return
    for record in run_final(cfg, progress=True):
        print(json.dumps(headline(record)))


if __name__ == "__main__":
    main()
