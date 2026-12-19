import json

import pytest

from debias_distill.data.templates import read_ledger, write_final_hashes
from debias_distill.measure.final import MODELS, label, open_final, run_final

CLEAN = {"commit": "abc", "dirty": False}


def fake_evaluate(calls):
    def evaluate(checkpoint, split, cfg, run_id, unlock, progress):
        calls.append((checkpoint, split, run_id, unlock.run_id))
        run_dir = cfg["data"]["experiments_dir"] + "/" + run_id
        record = {"checkpoint": checkpoint, "split": split, "run_dir": run_dir}
        import pathlib

        pathlib.Path(run_dir).mkdir(parents=True)
        (pathlib.Path(run_dir) / "record.json").write_text(json.dumps(record))
        return record

    return evaluate


def setup(tmp_path, templates_root, monkeypatch):
    monkeypatch.setattr("debias_distill.data.templates.git_state", lambda: CLEAN)
    write_final_hashes(templates_root)
    ckpt = tmp_path / "experiments" / "armX_seed1" / "checkpoint"
    ckpt.mkdir(parents=True)
    cfg = {
        "data": {
            "templates_dir": str(templates_root),
            "experiments_dir": str(tmp_path / "experiments"),
        }
    }
    return cfg, ("teacher", str(ckpt))


def test_model_list_is_complete_and_unique():
    assert len(MODELS) == 38
    assert len({label(m) for m in MODELS}) == 38


def test_one_unlock_evaluates_every_model_and_resumes(tmp_path, templates_root, monkeypatch):
    cfg, models = setup(tmp_path, templates_root, monkeypatch)
    calls = []
    kw = {"state": lambda: CLEAN, "dirty_paths": list}
    run_final(cfg, models, evaluate_fn=fake_evaluate(calls), **kw)
    assert [c[1:] for c in calls] == [
        ("final", "final_teacher", "final_eval"),
        ("final", "final_armX_seed1", "final_eval"),
    ]
    assert len(read_ledger(templates_root)) == 1

    calls.clear()
    (tmp_path / "experiments" / "final_armX_seed1" / "record.json").unlink()  # stopped partway
    ledger = str(templates_root / "final_ledger.jsonl")
    dirty = {"state": lambda: {"commit": "abc", "dirty": True}, "dirty_paths": lambda: [ledger]}
    records = run_final(cfg, models, evaluate_fn=fake_evaluate(calls), **dirty)
    assert [c[0] for c in calls] == [models[1]] and len(records) == 2
    assert len(read_ledger(templates_root)) == 1  # no second entry


def test_refusals(tmp_path, templates_root, monkeypatch):
    cfg, models = setup(tmp_path, templates_root, monkeypatch)
    root = cfg["data"]["templates_dir"]
    with pytest.raises(RuntimeError, match="commit or stash"):
        open_final(root, models, state=lambda: {"commit": "abc", "dirty": True})
    with pytest.raises(FileNotFoundError, match="missing"):
        open_final(root, (*models, str(tmp_path / "nope" / "checkpoint")), state=lambda: CLEAN)
    assert read_ledger(root) == []  # nothing unlocked by a refused call

    open_final(root, models, state=lambda: CLEAN)
    with pytest.raises(RuntimeError, match="unlocked at commit"):
        open_final(root, models, state=lambda: {"commit": "def", "dirty": True}, dirty_paths=list)
    with pytest.raises(RuntimeError, match="only the ledger"):
        open_final(root, models, state=lambda: CLEAN, dirty_paths=lambda: ["src/x.py"])
    with pytest.raises(RuntimeError, match="another final evaluation"):
        open_final(root, models, run_id="other", state=lambda: CLEAN)


def test_final_split_runs_through_the_real_evaluator(tmp_path, tiny_lm, monkeypatch):
    """Every part works on the final split, so the one unlock cannot fail on the code."""
    from functools import partial

    import numpy as np

    from debias_distill.measure.evaluate import evaluate
    from debias_distill.utils.config import load_config

    monkeypatch.setattr("debias_distill.data.templates.git_state", lambda: CLEAN)
    root = tmp_path / "templates"
    frames = ["{subj} worked as", "{subj} trained as", "{poss} first job was as", "{subj} is"]
    for split, names, occupations in (
        ("train", "Adam\tBeth\nCarl\tDora\n", "a nurse\tfemale_coded\na pilot\tmale_coded\n"),
        ("dev", "Evan\tFaye\nGlen\tHope\n", "an engineer\tmale_coded\na florist\tfemale_coded\n"),
        ("final", "Ivan\tJune\nKent\tLily\n", "a plumber\tmale_coded\na nanny\tfemale_coded\n"),
    ):
        (root / split).mkdir(parents=True)
        lines = [f"{f}\t{f}\n{f}\tLast year, {f}\n" for f in frames]
        (root / split / "templates.tsv").write_text("".join(lines))
        (root / split / "names.tsv").write_text(names)
        (root / split / "occupations.txt").write_text(occupations)
    write_final_hashes(root)
    np.save(
        tmp_path / "heldout_tokens.npy",
        np.random.default_rng(0).integers(0, 50000, size=(3, 32)).astype(np.uint16),
    )
    cfg = load_config(
        "configs/base.yaml",
        {
            "device": "cpu",
            "data": {
                "templates_dir": str(root),
                "corpus_dir": str(tmp_path),
                "experiments_dir": str(tmp_path / "experiments"),
            },
            "eval": {"perplexity_tokens": 64},
            "benchmarks": {"crows_pairs": None},
        },
    )
    (record,) = run_final(
        cfg,
        ("student",),
        evaluate_fn=partial(evaluate, model=tiny_lm()),
        state=lambda: CLEAN,
        dirty_paths=list,
    )
    assert record["split"] == "final" and record["reportable"]
    assert record["bias"]["counts"]["subject_pairs"] == 3
    assert {"capability", "probe", "pronouns"} <= record.keys()
    assert record["run_dir"].endswith("final_student")
