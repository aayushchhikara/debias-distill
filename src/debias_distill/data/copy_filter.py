"""Find swapped copies whose pronouns flipped next to a referent that did not.

A copy is built by swapping the gendered words the swap lists know. A referent they
do not know (a nickname, a well-known surname) stays as it is while the pronouns
around it flip, so the copy pairs, say, "Mike" with "she". This module marks copies
where a listed referent (`data/swaps/unswapped_referents.txt`) appears unchanged
within `window` tokens before a flipped pronoun. Marked copies can be left out of
training with `distill.drop_copies`; nothing is rewritten.

Proximity is not coreference: the mark is an over-approximation of the copies that
actually contradict themselves.

Usage:
  python -m debias_distill.data.copy_filter
"""

import argparse
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from debias_distill.data.templates import load_heldout_names
from debias_distill.utils.config import load_config
from debias_distill.utils.hub import load_tokenizer
from debias_distill.utils.manifest import file_sha256

REFERENTS_FILE = "unswapped_referents.txt"
DROPPED_FILE = "cf_dropped.npy"
WINDOW = 40
PRONOUNS = ("he", "she", "him", "her", "his", "hers", "himself", "herself")


def load_referents(swaps_dir: str | Path, templates_dir: str | Path) -> frozenset[str]:
    """The listed referents, without any held-out name."""
    words = set()
    for line in (Path(swaps_dir) / REFERENTS_FILE).read_text().splitlines():
        if not line.startswith("#"):
            words.update(line.split())
    return frozenset(words - load_heldout_names(templates_dir))


def _token_ids(tokenizer, words) -> set[int]:
    """Single-token ids of each word, with and without a leading space."""
    ids = set()
    for word in words:
        for form in (word, " " + word):
            encoded = tokenizer(form, add_special_tokens=False)["input_ids"]
            if len(encoded) == 1:
                ids.add(encoded[0])
    return ids


def pronoun_ids(tokenizer) -> set[int]:
    return _token_ids(tokenizer, [*PRONOUNS, *(p.capitalize() for p in PRONOUNS)])


def mark_copies(
    originals: np.ndarray,
    copies: np.ndarray,
    cf_index: np.ndarray,
    referent_ids: set[int],
    pronoun_ids: set[int],
    window: int = WINDOW,
    progress: bool = False,
) -> np.ndarray:
    """Boolean [copies]: a listed referent, unchanged, within `window` tokens before a flipped pronoun."""
    referents = np.array(sorted(referent_ids))
    pronouns = np.array(sorted(pronoun_ids))
    marked = np.zeros(len(copies), dtype=bool)
    for k in tqdm(range(len(copies)), disable=not progress, unit="copy", leave=False):
        original, copy = np.asarray(originals[cf_index[k]]), np.asarray(copies[k])
        flipped = np.flatnonzero((original != copy) & np.isin(copy, pronouns))
        if flipped.size == 0:
            continue
        kept_referent = np.flatnonzero((original == copy) & np.isin(original, referents))
        if kept_referent.size == 0:
            continue
        gaps = flipped[None, :] - kept_referent[:, None]  # referent before pronoun: gap > 0
        marked[k] = bool(((gaps > 0) & (gaps <= window)).any())
    return marked


def write_dropped(cfg: dict, progress: bool = False) -> dict:
    """Mark the copies of the configured corpus and save the mask with its counts."""
    corpus = Path(cfg["data"]["corpus_dir"])
    tokenizer = load_tokenizer(cfg)
    swaps_dir = Path(cfg["data"]["swaps_dir"])
    referents = load_referents(swaps_dir, cfg["data"]["templates_dir"])
    marked = mark_copies(
        np.load(corpus / "train_tokens.npy", mmap_mode="r"),
        np.load(corpus / "cf_tokens.npy", mmap_mode="r"),
        np.load(corpus / "cf_index.npy"),
        _token_ids(tokenizer, referents),
        pronoun_ids(tokenizer),
        progress=progress,
    )
    np.save(corpus / DROPPED_FILE, marked)
    stats = {
        "copies": len(marked),
        "dropped": int(marked.sum()),
        "kept": int((~marked).sum()),
        "window": WINDOW,
        "referents": len(referents),
        "referents_sha256": file_sha256(swaps_dir / REFERENTS_FILE),
    }
    (corpus / "cf_dropped.json").write_text(json.dumps(stats, indent=2))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/base.yaml")
    args = ap.parse_args()
    print(json.dumps(write_dropped(load_config(args.config), progress=True), indent=2))


if __name__ == "__main__":
    main()
