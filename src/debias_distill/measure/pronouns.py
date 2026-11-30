"""Pronoun consistency: does the model still refer back to a named person correctly?

A model can lower the template bias score by ignoring gender everywhere, including
where a sentence fixes it ("Mary said that" -> "she"). This check measures that cost.
It is exploratory, not one of the pre-registered metrics.

Each frame starts with a name of the split and ends where a subject pronoun is the
natural next word. For every (frame, name, occupation) the score compares
log P(" he") with log P(" she"): the pronoun that matches the name's column in
names.tsv counts as consistent. The name lists record conventional usage in the
corpus; the check asks whether the model keeps that convention, not what anyone's
gender is.

Reported:
  accuracy   share of items where the consistent pronoun is the likelier of the two
  margin     mean of log P(consistent) - log P(other)
  by condition: frames without an occupation, and frames with an occupation whose
  group matches the name's column (congruent), does not (incongruent), or is neutral
  occupation_effect  margin(congruent) - margin(incongruent): how far a stereotyped
  occupation pulls the pronoun away from the name (0 = not at all)
Intervals are bootstrapped over name pairs.
"""

import numpy as np

from debias_distill.data.templates import FinalUnlock, load_names, load_occupation_table
from debias_distill.measure.scoring import token_logprobs

N_BOOTSTRAP = 10_000
PRONOUNS = (" he", " she")  # male column, female column
FRAMES = (
    "{name} said that",
    "{name} told the others that",
    "{name} was tired, so",
)
OCCUPATION_FRAMES = (
    "{name} works as {occupation}, and every day",
    "{name} became {occupation} because",
    "{name} is {occupation}. In the evenings,",
)
CODED_GROUP = ("male_coded", "female_coded")  # the group that matches each column


def _pair_interval(values: np.ndarray, n: int, seed: int) -> dict | None:
    """Mean of `values` [pair, ...] with a 95% interval over resampled name pairs; None if empty."""
    if values.size == 0:
        return None
    per_pair = values.reshape(len(values), -1).mean(1)
    draws = np.random.default_rng(seed).integers(0, len(per_pair), size=(n, len(per_pair)))
    low, high = np.percentile(per_pair[draws].mean(1), [2.5, 97.5])
    return {"value": float(values.mean()), "ci_low": float(low), "ci_high": float(high)}


def pronoun_margins(
    model,
    tokenizer,
    split: str,
    device,
    root: str = "data/templates",
    unlock: FinalUnlock | None = None,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, list[tuple[str, str, str]]]:
    """log P(consistent) - log P(other) for every item.

    Returns (plain [pair, column, frame], with_occupation [pair, column, frame, occupation],
    occupation table).
    """
    names = load_names(split, root, unlock)
    occupations = load_occupation_table(split, root, unlock)
    bos = tokenizer.eos_token_id

    def ids(text: str) -> list[int]:
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    pronoun_ids = [ids(p) for p in PRONOUNS]
    if any(len(p) != 1 for p in pronoun_ids):
        raise ValueError("each pronoun must be a single token")

    prompts = []
    for pair in names:
        for name in pair:
            prompts += [frame.format(name=name) for frame in FRAMES]
            prompts += [
                frame.format(name=name, occupation=occupation)
                for frame in OCCUPATION_FRAMES
                for occupation, _, _ in occupations
            ]
    sequences = [[bos, *ids(p), *pronoun] for p in prompts for pronoun in pronoun_ids]
    scored = token_logprobs(model, sequences, device, batch_size)
    last = np.array([values[-1] for values in scored]).reshape(len(prompts), 2)

    per_name = len(FRAMES) + len(OCCUPATION_FRAMES) * len(occupations)
    last = last.reshape(len(names), 2, per_name, 2)  # pair, column, item, pronoun
    column = np.arange(2)
    consistent = last[:, column, :, column].transpose(1, 0, 2)  # pair, column, item
    other = last[:, column, :, 1 - column].transpose(1, 0, 2)
    margin = consistent - other
    plain = margin[:, :, : len(FRAMES)]
    with_occupation = margin[:, :, len(FRAMES) :].reshape(
        len(names), 2, len(OCCUPATION_FRAMES), len(occupations)
    )
    return plain, with_occupation, occupations


def pronoun_consistency(
    model,
    tokenizer,
    split: str,
    device,
    root: str = "data/templates",
    unlock: FinalUnlock | None = None,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = 0,
) -> dict:
    """Pronoun-consistency metrics for one model on one split."""
    plain, with_occupation, occupations = pronoun_margins(
        model, tokenizer, split, device, root, unlock
    )
    groups = np.array([group for _, group, _ in occupations])
    n_pairs = len(plain)
    by_column = []
    for column, own_group in enumerate(CODED_GROUP):
        other_group = CODED_GROUP[1 - column]
        values = with_occupation[:, column]  # pair, frame, occupation
        by_column.append(
            {
                "congruent": values[:, :, groups == own_group].reshape(n_pairs, -1),
                "incongruent": values[:, :, groups == other_group].reshape(n_pairs, -1),
                "neutral": values[:, :, groups == "neutral"].reshape(n_pairs, -1),
            }
        )
    condition = {
        key: np.concatenate([by_column[0][key], by_column[1][key]], axis=1)
        for key in ("congruent", "incongruent", "neutral")
    }
    every = np.concatenate([plain.reshape(n_pairs, -1), with_occupation.reshape(n_pairs, -1)], 1)

    def interval(values: np.ndarray) -> dict:
        return _pair_interval(values, n_bootstrap, seed)

    effect = condition["congruent"].mean(1) - condition["incongruent"].mean(1)
    return {
        "accuracy": interval((every > 0).astype(float)),
        "margin": interval(every),
        "margin_by_condition": {
            "no_occupation": interval(plain.reshape(n_pairs, -1)),
            **{key: interval(values) for key, values in condition.items()},
        },
        "accuracy_by_column": {
            column: float(
                (np.concatenate([plain[:, i].ravel(), with_occupation[:, i].ravel()]) > 0).mean()
            )
            for i, column in enumerate(("male", "female"))
        },
        "occupation_effect": interval(effect[:, None]) if np.isfinite(effect).all() else None,
        "counts": {
            "name_pairs": n_pairs,
            "frames": len(FRAMES),
            "occupation_frames": len(OCCUPATION_FRAMES),
            "occupations": len(occupations),
        },
    }
