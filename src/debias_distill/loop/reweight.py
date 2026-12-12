"""Sample and watch-list weighting for closed-loop hotspot focus."""

import json
from pathlib import Path

import numpy as np

from debias_distill.data.copy_filter import DROPPED_FILE
from debias_distill.distill.train import build_examples
from debias_distill.teacher.cache_targets import finished_cache, watch_token_ids
from debias_distill.utils.hub import load_tokenizer


def occupation_patterns(tokenizer, occupations: list[str]) -> list[list[int]]:
    """Token-id sequences for each occupation (with and without leading space, article dropped)."""
    seen: set[tuple[int, ...]] = set()
    patterns: list[list[int]] = []
    for occupation in occupations:
        words = occupation.split(" ", 1)[1] if " " in occupation else occupation
        for form in (" " + words, words):
            ids = tuple(tokenizer(form, add_special_tokens=False)["input_ids"])
            if ids and ids not in seen:
                seen.add(ids)
                patterns.append(list(ids))
    return patterns


def mentions_any(token_rows: np.ndarray, patterns: list[list[int]]) -> np.ndarray:
    """Boolean mask [rows]: True where any token-id subsequence in `patterns` appears."""
    n_rows, seq_len = token_rows.shape
    matched = np.zeros(n_rows, dtype=bool)
    if not patterns:
        return matched

    single = [p[0] for p in patterns if len(p) == 1]
    if single:
        matched |= np.isin(token_rows, single).any(axis=1)

    for p in patterns:
        if len(p) <= 1 or len(p) > seq_len:
            continue
        arr = np.asarray(p, dtype=token_rows.dtype)
        windows = np.lib.stride_tricks.sliding_window_view(token_rows, len(p), axis=1)
        matched |= (windows == arr).all(axis=-1).any(axis=1)
    return matched


def build_focus_weights(
    hotspots: list[str],
    cfg: dict,
    *,
    examples: np.ndarray | None = None,
    tokens: tuple[np.ndarray, np.ndarray] | None = None,
    tokenizer=None,
    watch_ids: list[int] | None = None,
) -> dict:
    """Build per-example sampling weights and per-watch-token loss weights for `hotspots`."""
    loop_cfg = cfg.get("loop", {})
    row_weight = float(loop_cfg.get("row_weight", 4.0))
    watch_weight = float(loop_cfg.get("watch_weight", 2.0))

    if tokens is None:
        corpus = Path(cfg["data"]["corpus_dir"])
        tokens = (
            np.load(corpus / "train_tokens.npy", mmap_mode="r"),
            np.load(corpus / "cf_tokens.npy", mmap_mode="r"),
        )
    if examples is None:
        corpus = Path(cfg["data"]["corpus_dir"])
        cf_index = np.load(corpus / "cf_index.npy")
        dropped = None
        if cfg["distill"].get("drop_copies"):
            dropped = np.load(corpus / DROPPED_FILE)
        examples = build_examples(
            cfg["distill"]["data"],
            cfg["distill"]["target"],
            len(tokens[0]),
            cf_index,
            dropped,
        )
    if tokenizer is None:
        tokenizer = load_tokenizer(cfg)
    if watch_ids is None:
        meta = json.loads((finished_cache(cfg) / "meta.json").read_text())
        watch_ids = meta["watch_token_ids"]

    patterns = occupation_patterns(tokenizer, hotspots)
    orig_hits = mentions_any(np.asarray(tokens[0]), patterns)
    cf_hits = (
        mentions_any(np.asarray(tokens[1]), patterns) if len(tokens[1]) else np.zeros(0, dtype=bool)
    )
    is_copy = examples[:, 0] == 1
    example_hits = np.zeros(len(examples), dtype=bool)
    example_hits[~is_copy] = orig_hits[examples[~is_copy, 1]]
    if is_copy.any():
        example_hits[is_copy] = cf_hits[examples[is_copy, 1]]
    example_weights = np.where(example_hits, row_weight, 1.0).astype(np.float64)

    hotspot_watch = set(watch_token_ids(tokenizer, hotspots))
    watch_weights = np.array(
        [watch_weight if tid in hotspot_watch else 1.0 for tid in watch_ids],
        dtype=np.float32,
    )
    return {
        "example_weights": example_weights,
        "watch_weights": watch_weights,
        "matched_examples": int(example_hits.sum()),
        "hotspot_watch_tokens": int(sum(1 for tid in watch_ids if tid in hotspot_watch)),
    }
