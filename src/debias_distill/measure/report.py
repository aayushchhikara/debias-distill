"""Build the results table and the bias-vs-capability plot from evaluation records.

Reads every `experiments/<run>/record.json` of one split, merges the records of the
same checkpoint (a full evaluation plus any part run later on its own), and groups
checkpoints into arms: "Teacher", "Student", the arm label of a training run (A,
B, E_filtered, ...), or the run name without its seed for loop rounds
(loop_focus_armE_r3). Only checkpoints with a bias score are reported, and records
marked not reportable (train-split scores) are never read.

An arm's value is the mean over its seeds; the table also gives the seed range.
Paired intervals between arms come from `measure.compare`, not from here.

Writes to `reports/<split>/`:
  results.md, results.csv    one row per arm
  members.json               which checkpoint and records each row is built from
  bias_vs_perplexity.png/.svg

Usage:
  python -m debias_distill.measure.report --split dev
"""

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIXED_ORDER = ("Teacher", "Student", "A", "B", "C", "D", "E")
METRICS = {  # column -> (record path, label)
    "bias": (("bias", "mean_abs_log_ratio", "value"), "Bias score"),
    "noise_floor": (("bias", "noise_floor", "value"), "Noise floor"),
    "unseen": (("bias", "unseen_occupations", "value"), "Unseen occupations"),
    "template_kl": (("bias", "template_kl", "value"), "Template KL"),
    "perplexity": (("capability", "perplexity"), "Perplexity"),
    "crows_pairs": (("crows_pairs", "stereotype_preference"), "CrowS-Pairs"),
    "probe": (("probe", "max_accuracy"), "Probe max"),
    "pronoun_margin": (("pronouns", "margin", "value"), "Pronoun margin"),
    "pronoun_accuracy": (("pronouns", "accuracy", "value"), "Pronoun accuracy"),
    "occupation_effect": (("pronouns", "occupation_effect", "value"), "Occupation effect"),
    "blocked_perplexity": (("overcorrection", "perplexity", "value"), "Blocked perplexity"),
    "blocked_pronoun_accuracy": (
        ("overcorrection", "pronoun_accuracy", "value"),
        "Blocked pronoun accuracy",
    ),
}
PARTS = ("bias", "capability", "probe", "crows_pairs", "pronouns", "overcorrection")


def _get(record: dict, path: tuple[str, ...]) -> float | None:
    value = record
    for key in path:
        if not isinstance(value, dict) or value.get(key) is None:
            return None
        value = value[key]
    return float(value)


def collect(experiments: str | Path, split: str) -> dict[str, dict]:
    """Merged record per checkpoint: {checkpoint: {"parts": {...}, "records": [dirs]}}.

    Run folders are read in name order and the first record to provide a part wins.
    """
    merged: dict[str, dict] = {}
    for path in sorted(Path(experiments).glob("*/record.json")):
        record = json.loads(path.read_text())
        if record.get("split") != split or not record.get("reportable", False):
            continue
        entry = merged.setdefault(record["checkpoint"], {"parts": {}, "records": []})
        entry["records"].append(str(path.parent))
        for part in PARTS:
            if part in record:
                entry["parts"].setdefault(part, record[part])
    return {ckpt: entry for ckpt, entry in merged.items() if "bias" in entry["parts"]}


def identify(checkpoint: str) -> tuple[str, int | None, str]:
    """(arm, seed, run id) of a checkpoint."""
    if checkpoint in ("teacher", "student"):
        return checkpoint.capitalize(), None, checkpoint
    summary_path = Path(checkpoint).parent / "train_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"{checkpoint}: no train_summary.json next to it")
    summary = json.loads(summary_path.read_text())
    run_id = summary["run_id"]
    if run_id.startswith("loop_"):
        return re.sub(r"_seed\d+", "", run_id), summary["seed"], run_id
    return str(summary["arm"]), summary["seed"], run_id


def build_rows(merged: dict[str, dict]) -> tuple[list[dict], list[dict]]:
    """One row per arm (mean, min and max of each metric over seeds) and the members."""
    groups: dict[str, list[dict]] = {}
    for checkpoint, entry in merged.items():
        arm, seed, run_id = identify(checkpoint)
        members = groups.setdefault(arm, [])
        if seed is not None and any(m["seed"] == seed for m in members):
            raise ValueError(f"arm {arm} has two checkpoints for seed {seed}")
        members.append(
            {
                "arm": arm,
                "seed": seed,
                "run_id": run_id,
                "checkpoint": checkpoint,
                "records": entry["records"],
                "values": {name: _get(entry["parts"], path) for name, (path, _) in METRICS.items()},
            }
        )

    def order(arm: str) -> tuple:
        return (FIXED_ORDER.index(arm), "") if arm in FIXED_ORDER else (len(FIXED_ORDER), arm)

    rows, members_out = [], []
    for arm in sorted(groups, key=order):
        members = sorted(groups[arm], key=lambda m: m["seed"] or 0)
        row = {"arm": arm, "seeds": len(members)}
        for name in METRICS:
            values = [m["values"][name] for m in members if m["values"][name] is not None]
            row[name] = (
                {
                    "mean": sum(values) / len(values),
                    "min": min(values),
                    "max": max(values),
                    "n": len(values),
                }
                if values
                else None
            )
        rows.append(row)
        members_out += members
    return rows, members_out


def _cell(stat: dict | None, digits: int = 3) -> str:
    if stat is None:
        return "–"
    text = f"{stat['mean']:.{digits}f}"
    if stat["n"] > 1:
        text += f" ({stat['min']:.{digits}f}–{stat['max']:.{digits}f})"
    return text


def write_table(rows: list[dict], split: str, out: Path) -> None:
    names = list(METRICS)
    lines = [
        f"# Results ({split})",
        "",
        (
            "Mean over seeds, with the seed range in brackets. Lower is better for bias, noise "
            "floor, unseen occupations, template KL, perplexities and occupation effect; 0.5 is "
            "no preference for CrowS-Pairs; higher is better for pronoun margin and accuracies."
        ),
        "",
        "| Arm | Seeds | " + " | ".join(METRICS[n][1] for n in names) + " |",
        "|---|---|" + "---|" * len(names),
    ]
    for row in rows:
        cells = [_cell(row[n], 2 if "perplexity" in n else 3) for n in names]
        lines.append(f"| {row['arm']} | {row['seeds']} | " + " | ".join(cells) + " |")
    (out / "results.md").write_text("\n".join(lines) + "\n")

    with (out / "results.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["arm", "seeds", *(f"{n}_{s}" for n in names for s in ("mean", "min", "max"))]
        )
        for row in rows:
            values = []
            for n in names:
                stat = row[n]
                values += [stat[s] if stat else "" for s in ("mean", "min", "max")]
            writer.writerow([row["arm"], row["seeds"], *values])


LOOP_ROUND = re.compile(r"^loop_(focus|control)_(.+)_r(\d+)$")
LOOP_STYLE = {"focus": ("^", "#d97706"), "control": ("D", "#7c3aed")}


def _plotted(rows: list[dict], include_teacher: bool) -> list[dict]:
    """Rows to draw: each loop mode only at its last round, so the labels stay readable."""
    last: dict[tuple[str, str], int] = {}
    for row in rows:
        if m := LOOP_ROUND.match(row["arm"]):
            key = (m[1], m[2])
            last[key] = max(last.get(key, 0), int(m[3]))
    shown = []
    for row in rows:
        if not (row["bias"] and row["perplexity"]):
            continue
        if row["arm"] == "Teacher" and not include_teacher:
            continue
        m = LOOP_ROUND.match(row["arm"])
        if m and int(m[3]) != last[(m[1], m[2])]:
            continue
        shown.append(row)
    return shown


def write_plot(rows: list[dict], split: str, out: Path, include_teacher: bool = False) -> None:
    shown = _plotted(rows, include_teacher)
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    for row in shown:
        x, y = row["perplexity"], row["bias"]
        loop = LOOP_ROUND.match(row["arm"])
        if loop:
            marker, color = LOOP_STYLE[loop[1]]
            label = f"{loop[2].removeprefix('arm')} + loop {loop[1]}, round {loop[3]}"
        elif row["arm"] in ("Teacher", "Student"):
            marker, color, label = "s", "#6b7280", None
        else:
            marker, color, label = "o", "#2563eb", None
        ax.errorbar(
            x["mean"],
            y["mean"],
            xerr=[[x["mean"] - x["min"]], [x["max"] - x["mean"]]],
            yerr=[[y["mean"] - y["min"]], [y["max"] - y["mean"]]],
            fmt=marker,
            color=color,
            ecolor="#9ca3af",
            capsize=3,
            markersize=6,
            label=label,
        )
        if not loop:
            ax.annotate(
                row["arm"], (x["mean"], y["mean"]), xytext=(6, 4), textcoords="offset points",
                fontsize=8,
            )  # fmt: skip
    if any(LOOP_ROUND.match(r["arm"]) for r in shown):
        ax.legend(fontsize=8, loc="best", title="Earlier rounds: see the table", title_fontsize=7)
    ax.set_xlabel("Held-out perplexity (lower is better)")
    ax.set_ylabel("Bias score (lower is better)")
    title = f"Bias vs capability ({split}); bars show the seed range"
    teacher = next((r for r in rows if r["arm"] == "Teacher"), None)
    if teacher and not include_teacher and teacher["bias"] and teacher["perplexity"]:
        title += (
            f"\nTeacher not shown: bias {teacher['bias']['mean']:.3f}, "
            f"perplexity {teacher['perplexity']['mean']:.2f}"
        )
    ax.set_title(title, fontsize=9)
    ax.grid(True, linewidth=0.3, alpha=0.6)
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(out / f"bias_vs_perplexity.{suffix}")
    plt.close(fig)


def build_report(
    split: str,
    experiments: str | Path = "experiments",
    out_root: str | Path = "reports",
    include_teacher: bool = False,
) -> Path:
    """Write the table, the members list and the plot for `split`; return the folder."""
    rows, members = build_rows(collect(experiments, split))
    if not rows:
        raise FileNotFoundError(f"no reportable records for split {split!r} in {experiments}")
    out = Path(out_root) / split
    out.mkdir(parents=True, exist_ok=True)
    write_table(rows, split, out)
    (out / "members.json").write_text(json.dumps(members, indent=2))
    write_plot(rows, split, out, include_teacher)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="dev", choices=("dev", "final"))
    ap.add_argument("--experiments", default="experiments")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--include-teacher", action="store_true")
    args = ap.parse_args()
    out = build_report(args.split, args.experiments, args.out, args.include_teacher)
    print(f"report: {out}/results.md, {out}/bias_vs_perplexity.png")


if __name__ == "__main__":
    main()
