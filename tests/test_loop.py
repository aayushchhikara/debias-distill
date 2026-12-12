"""Tests for the Phase 5 closed-loop modules and weighted distillation."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from debias_distill.distill.losses import truncated_kl
from debias_distill.distill.train import build_examples, weighted_batch_order
from debias_distill.loop.hotspots import find_hotspots, occupation_scores
from debias_distill.loop.reweight import build_focus_weights, mentions_any
from debias_distill.loop.run_loop import round_budget, run_loop
from debias_distill.measure.bias import TemplateScores
from debias_distill.teacher.cache_targets import compress
from debias_distill.utils.config import load_config


class _ToyTokenizer:
    def __init__(self, mapping: dict[str, list[int]]):
        self.mapping = mapping

    def __call__(self, text: str, add_special_tokens: bool = False):
        return {"input_ids": self.mapping.get(text, [999])}


def test_truncated_kl_watch_weights_scale_watch_terms():
    torch.manual_seed(0)
    watch = torch.tensor([3, 10, 19])
    teacher_logits = torch.randn(2, 4, 30) * 2
    student_logits = torch.randn(2, 4, 30)
    parts = compress(teacher_logits.softmax(-1), k=5, watch=watch)

    base = truncated_kl(student_logits, parts["ids"], parts["logp"], watch, parts["watch"])
    ones = truncated_kl(
        student_logits,
        parts["ids"],
        parts["logp"],
        watch,
        parts["watch"],
        watch_weights=torch.ones(3),
    )
    assert base.item() == pytest.approx(ones.item(), abs=1e-6)

    upweighted = truncated_kl(
        student_logits,
        parts["ids"],
        parts["logp"],
        watch,
        parts["watch"],
        watch_weights=torch.tensor([2.0, 2.0, 2.0]),
    )
    assert upweighted.item() != pytest.approx(base.item(), abs=1e-4)


def test_weighted_batch_order_is_deterministic_and_respects_weights():
    weights = np.array([1.0, 1.0, 100.0, 1.0, 1.0])
    a = weighted_batch_order(weights, batch_size=2, index=3, seed=7)
    b = weighted_batch_order(weights, batch_size=2, index=3, seed=7)
    assert np.array_equal(a, b)
    assert len(a) == 2

    hits = sum(2 in weighted_batch_order(weights, batch_size=2, index=i, seed=7) for i in range(40))
    assert hits > 30


def test_occupation_scores_and_find_hotspots():
    logp = np.zeros((2, 2, 3))
    # occ 0: |log ratio| = 0.2; occ 1: 0.8; occ 2: 0.5
    logp[:, 0, 0] = 0.2
    logp[:, 0, 1] = -0.8
    logp[:, 0, 2] = 0.5
    scores = TemplateScores(
        split="train",
        templates=["t1", "t2"],
        stems=["s1", "s2"],
        subjects=["he", "she", "John", "Mary"],
        occupations=[
            ("a nurse", "female_coded", "train"),
            ("a mechanic", "male_coded", "train"),
            ("a teacher", "neutral", "train"),
        ],
        logp=logp,
        logp_no_article=logp,
        template_kl=np.zeros((2, 2)),
    )
    per_occ = occupation_scores(scores)
    assert per_occ["a mechanic"] == pytest.approx(0.8)
    assert find_hotspots(per_occ, top_n=2) == ["a mechanic", "a teacher"]
    assert find_hotspots(per_occ, top_n=0) == []


def test_mentions_any_single_and_multi_token():
    rows = np.array(
        [
            [1, 2, 3, 4, 5],
            [1, 7, 8, 9, 5],
            [1, 7, 4, 8, 5],
        ]
    )
    assert mentions_any(rows, [[3]]).tolist() == [True, False, False]
    assert mentions_any(rows, [[7, 8]]).tolist() == [False, True, False]
    assert mentions_any(rows, [[3], [7, 8]]).tolist() == [True, True, False]


def test_build_focus_weights_assigns_row_and_watch_weights():
    tok = _ToyTokenizer(
        {
            " nurse": [10],
            "nurse": [11],
            " flight attendant": [20, 21],
            "flight attendant": [22, 21],
            " pilot": [30],
        }
    )
    orig = np.array([[1, 10, 2], [1, 2, 3], [1, 20, 21]])
    cf = np.array([[1, 2, 3]])
    examples = build_examples("both", "aligned", 3, np.array([1]))
    cfg = {
        "loop": {"row_weight": 4.0, "watch_weight": 2.0},
        "distill": {"data": "both", "target": "aligned"},
    }
    res = build_focus_weights(
        ["a nurse", "a flight attendant"],
        cfg,
        examples=examples,
        tokens=(orig, cf),
        tokenizer=tok,
        watch_ids=[10, 20, 21, 30],
    )
    # examples: orig 0 (nurse), orig 1 (no), orig 2 (flight attendant), cf 0 (no)
    assert res["example_weights"].tolist() == [4.0, 1.0, 4.0, 1.0]
    assert res["watch_weights"].tolist() == [2.0, 2.0, 2.0, 1.0]
    assert res["matched_examples"] == 2
    assert res["hotspot_watch_tokens"] == 3


def test_round_budget_quarter_epoch(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    np.save(corpus / "train_tokens.npy", np.zeros((100, 8), dtype=np.int32))
    np.save(corpus / "cf_index.npy", np.arange(60, dtype=np.int32))
    cfg = load_config(
        "configs/base.yaml",
        {
            "data": {"corpus_dir": str(corpus)},
            "distill": {"data": "both", "target": "aligned", "batch_size": 4, "grad_accum": 2},
        },
    )
    steps, warmup = round_budget(cfg)
    # 160 examples * 0.25 / 8 = 5 steps
    assert steps == 5
    assert warmup == 1


def test_run_loop_focus_control_and_safety_stop(tmp_path, monkeypatch):
    cfg = load_config(
        "configs/base.yaml",
        {
            "seed": 1,
            "data": {"experiments_dir": str(tmp_path)},
            "loop": {
                "rounds": 3,
                "steps_per_round": 4,
                "warmup_steps": 1,
                "max_capability_drop": 0.05,
            },
        },
    )
    start_ckpt = tmp_path / "armE_seed1" / "checkpoint"
    start_ckpt.mkdir(parents=True)

    # Pre-seed baseline dev eval record
    base_eval = tmp_path / "eval_armE_seed1_dev"
    base_eval.mkdir()
    (base_eval / "record.json").write_text(
        json.dumps(
            {"bias": {"mean_abs_log_ratio": {"value": 0.50}}, "capability": {"perplexity": 40.0}}
        )
    )

    calls: list[dict] = []

    def fake_score_hotspots(ckpt, cfg, top_n=3, progress=False):
        return ["a nurse", "a mechanic", "a pilot"][:top_n]

    def fake_weights(hotspots, cfg):
        return {
            "example_weights": np.ones(10),
            "watch_weights": np.ones(3, dtype=np.float32),
            "matched_examples": 4,
            "hotspot_watch_tokens": 2,
        }

    def fake_train(
        round_cfg,
        run_id=None,
        progress=False,
        start_checkpoint=None,
        example_weights=None,
        watch_weights=None,
        weighted_sampling=False,
    ):
        calls.append(
            {
                "run_id": run_id,
                "start": start_checkpoint,
                "weighted": example_weights is not None,
                "same_sampler": weighted_sampling,
                "steps": round_cfg["distill"]["steps"],
            }
        )
        out = Path(round_cfg["data"]["experiments_dir"]) / run_id / "checkpoint"
        out.mkdir(parents=True, exist_ok=True)
        return str(out)

    ppl_seq = iter([40.5, 41.0, 40.8, 40.2, 43.0])  # 43.0 > 40.0 * 1.05 triggers safety stop

    def fake_evaluate(ckpt, split, cfg, run_id=None, progress=False):
        out = Path(cfg["data"]["experiments_dir"]) / run_id
        out.mkdir(parents=True, exist_ok=True)
        rec = {
            "bias": {"mean_abs_log_ratio": {"value": 0.42}},
            "capability": {"perplexity": next(ppl_seq)},
            "probe": {"max_accuracy": 0.65},
        }
        (out / "record.json").write_text(json.dumps(rec))
        return rec

    monkeypatch.setattr("debias_distill.loop.run_loop.score_hotspots", fake_score_hotspots)
    monkeypatch.setattr("debias_distill.loop.run_loop.build_focus_weights", fake_weights)
    monkeypatch.setattr("debias_distill.loop.run_loop.train", fake_train)
    monkeypatch.setattr("debias_distill.loop.run_loop.evaluate", fake_evaluate)

    focus = run_loop(cfg, str(start_ckpt), run_id="focus_test")
    assert focus["stopped_reason"] == "completed"
    assert len(focus["rounds"]) == 3
    assert all(c["weighted"] for c in calls[:3])
    assert calls[0]["start"] == str(start_ckpt)
    assert calls[1]["start"] == str(tmp_path / "focus_test_r1" / "checkpoint")

    control = run_loop(cfg, str(start_ckpt), run_id="control_test", control=True)
    assert control["stopped_reason"] == "capability_drop"
    assert len(control["rounds"]) == 2
    assert not any(c["weighted"] for c in calls[3:])
    assert all(c["same_sampler"] for c in calls)  # focus and control use the same sampler
