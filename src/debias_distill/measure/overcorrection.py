"""Over-correction check on legitimately sex-specific text.

Rows containing a blocker word (pregnancy, prostate, ...; `data/swaps/blockers.txt`)
were never swapped or trained on: in them gender is fixed by the subject matter. A
debiasing method should leave the model's predictions there intact. This check reads
those rows from `rejected_tokens.npy` and reports:

  perplexity  on the blocked rows
  pronouns    at every position whose actual token is a gendered pronoun,
              margin = log P(actual) - log sum P(pronouns of the other gender, same form);
              accuracy = share of positions with margin > 0
Both are compared between models; a drop against the reference student is the cost.
Intervals are bootstrapped over rows. It is exploratory, not a pre-registered metric.
"""

import math
from pathlib import Path

import numpy as np
import torch

from debias_distill.data.swaps import load_swap_pairs
from debias_distill.measure.scoring import _batches

N_BOOTSTRAP = 10_000
PRONOUNS = {
    "female": ("she", "her", "hers", "herself"),
    "male": ("he", "him", "his", "himself"),
}
FORMS = (
    lambda w: " " + w,
    lambda w: " " + w.capitalize(),
    lambda w: w,
    lambda w: w.capitalize(),
)


def pronoun_table(tokenizer) -> dict[int, tuple[str, tuple[int, ...]]]:
    """token id -> (gender, ids of the other gender's pronouns in the same form)."""
    ids: dict[tuple[str, int], list[int]] = {}
    for gender, words in PRONOUNS.items():
        for f, form in enumerate(FORMS):
            for word in words:
                encoded = tokenizer(form(word), add_special_tokens=False)["input_ids"]
                if len(encoded) == 1:
                    ids.setdefault((gender, f), []).append(encoded[0])
    table = {}
    for (gender, f), own in ids.items():
        other = "male" if gender == "female" else "female"
        for token in own:
            table[token] = (gender, tuple(ids.get((other, f), ())))
    return table


def blocked_rows(cfg: dict, tokenizer) -> np.ndarray:
    """The rejected training rows that contain a blocker word: [rows, seq_len]."""
    rows = np.load(Path(cfg["data"]["corpus_dir"]) / "rejected_tokens.npy", mmap_mode="r")
    table = load_swap_pairs(cfg["data"]["swaps_dir"])
    keep = [i for i in range(len(rows)) if table.blocked_word(tokenizer.decode(rows[i]))]
    return np.asarray(rows[keep]).astype(np.int64)


@torch.no_grad()
def score_rows(model, rows: np.ndarray, table: dict, device, batch_size: int = 4):
    """Per-row (sum of token log-probs, token count) and per-pronoun (row, gender, margin)."""
    nll = np.zeros(len(rows))
    count = np.zeros(len(rows), dtype=int)
    pronouns: list[tuple[int, str, float]] = []
    for index, ids, lengths in _batches(list(rows), batch_size, None):
        logp = model(ids.to(device)).logits.float()[:, :-1].log_softmax(-1)
        targets = ids[:, 1:].to(device)
        actual = logp.gather(-1, targets[..., None])[..., 0].cpu().numpy()
        for r, i in enumerate(index):
            n = int(lengths[r]) - 1
            nll[i], count[i] = -actual[r, :n].sum(), n
            for position in range(n):
                token = int(targets[r, position])
                if token in table and table[token][1]:
                    gender, other = table[token]
                    rival = logp[r, position, list(other)].logsumexp(-1).item()
                    pronouns.append((i, gender, float(actual[r, position] - rival)))
    return nll, count, pronouns


def _row_interval(per_row_sum: np.ndarray, per_row_n: np.ndarray, n: int, seed: int) -> dict:
    """Pooled mean sum/n with a 95% interval over resampled rows."""
    used = per_row_n > 0
    sums, counts = per_row_sum[used], per_row_n[used]
    draws = np.random.default_rng(seed).integers(0, len(sums), size=(n, len(sums)))
    low, high = np.percentile(sums[draws].sum(1) / counts[draws].sum(1), [2.5, 97.5])
    return {"value": float(sums.sum() / counts.sum()), "ci_low": float(low), "ci_high": float(high)}


def overcorrection(
    model, tokenizer, cfg: dict, device, n_bootstrap: int = N_BOOTSTRAP, seed: int = 0
) -> dict:
    """Perplexity and pronoun agreement on the blocked rows."""
    rows = blocked_rows(cfg, tokenizer)
    nll, count, pronouns = score_rows(model, rows, pronoun_table(tokenizer), device)
    row_of = np.array([p[0] for p in pronouns], dtype=int)
    gender = np.array([p[1] for p in pronouns])
    margin = np.array([p[2] for p in pronouns])

    def per_row(values: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sums = np.bincount(row_of[mask], weights=values[mask], minlength=len(rows))
        return sums, np.bincount(row_of[mask], minlength=len(rows))

    def interval(values: np.ndarray, mask: np.ndarray) -> dict | None:
        if not mask.any():
            return None
        return _row_interval(*per_row(values, mask), n_bootstrap, seed)

    every = np.ones(len(margin), dtype=bool)
    log_ppl = _row_interval(nll, count, n_bootstrap, seed)
    return {
        "perplexity": {key: math.exp(value) for key, value in log_ppl.items()},
        "pronoun_margin": interval(margin, every),
        "pronoun_accuracy": interval((margin > 0).astype(float), every),
        "by_gender": {
            g: {
                "margin": interval(margin, gender == g),
                "accuracy": interval((margin > 0).astype(float), gender == g),
            }
            for g in PRONOUNS
        },
        "counts": {
            "rows": len(rows),
            "tokens": int(count.sum()),
            "pronouns": len(margin),
            **{f"pronouns_{g}": int((gender == g).sum()) for g in PRONOUNS},
        },
    }
