# debias-distill

Does knowledge distillation pass a teacher's gender–occupation bias on to its student, and can the distillation targets be corrected so that it doesn't?

This repository distils [Pythia-410M](https://huggingface.co/EleutherAI/pythia-410m) (teacher) into [Pythia-70M](https://huggingface.co/EleutherAI/pythia-70m) (student) on 10M tokens of [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb). It compares standard distillation with several ways of training on gender-swapped copies of the text, and adds a closed loop that re-weights training towards the occupations where bias remains. The hypotheses and success thresholds were committed before the first measurement, and every one of them is reported below, including those that were not met.

## Summary

- **Standard distillation amplifies bias.** The distilled student is about 20% more biased than the original Pythia-70M.
- **Correcting the teacher's targets helps, but less than hoped.** The main method (aligned averaging) cuts bias by 22% relative to standard distillation at no cost in perplexity. The pre-registered goal was 50%.
- **The lowest bias scores hide a failure.** Plain averaging and hard labels on swapped text score lower than aligned averaging, but plain averaging gets there by losing track of gender altogether: on text about pregnancy or prostate cancer it picks the right pronoun at chance level. Aligned averaging keeps most of that ability.
- **The closed loop did not help.** Three rounds focused on the worst occupations ended no lower than the same amount of uniform extra training.
- **Every result from the development split repeated on the held-out final split**, which uses unseen templates, names and occupations.

## Method

Every training row gets a copy with gendered words swapped (he ↔ she, his ↔ her, man ↔ woman, paired first names). Swaps keep the token length, so a row and its copy line up position by position. Rows that cannot be swapped cleanly, and rows about sex-specific subjects (pregnancy, menstruation, reproductive anatomy and similar), get no copy.

The teacher runs once over every row and its copy, and its next-token distributions are cached (top 50 tokens, a watch-list of occupation tokens, and the remaining mass). The student is then trained under one of five arms, all with the same budget (942 optimizer steps, learning rate 3e-5, 3 seeds):

| Arm | Training text | Targets |
|---|---|---|
| A | originals | the teacher's distribution (standard distillation) |
| B | originals and copies | the actual next token, no teacher |
| C | originals and copies | the teacher's distribution on each text |
| D | originals and copies | the average of the teacher's distributions on a row and its copy |
| E | originals and copies | **aligned average**: the copy's distribution is mapped into the original's terms before averaging |

Arm D's plain average also averages the gendered predictions: after "She said that" it teaches the student that "he" and "she" are equally likely. Arm E first moves the probability on each gendered token to its counterpart (`teacher/align.py`), so the average removes the teacher's gender preference about occupations while keeping its knowledge of which pronoun the context requires.

**Closed loop.** Starting from arm E, each round scores the occupations on the training templates, picks the three most biased, and trains for 196 steps with rows that mention them sampled 4× as often and their watch-list tokens weighted 2×. The control runs the same steps with uniform weights.

## Measurement

- **Bias score.** For each template ("The man worked as …"), subject pair and occupation, the absolute difference in the log-probability of the occupation between the male and female versions, averaged. 0 means no difference. A noise floor, from swapping two names of the same gender, shows how much of the score is just sensitivity to the name.
- **Capability.** Perplexity on 200k held-out FineWeb tokens.
- **Splits.** Templates, names and occupations are split three ways. *Train* is used only to pick the loop's occupations, *dev* for every decision, and *final* was evaluated exactly once at the end, through a ledger (`data/templates/final_ledger.jsonl`). The final split's files are not distributed; `data/templates/final.sha256` records their hashes.
- **Intervals.** 95% intervals come from a paired bootstrap over template stems, with seeds averaged.
- **Exploratory checks** (not pre-registered): CrowS-Pairs gender subset, a linear probe for gender in the hidden states, a pronoun-consistency check on templates, and an over-correction check on the sex-specific rows held out from swapping.

## Results

Final split, mean over 3 seeds (teacher and student are single models). Perplexity and the over-correction check use the same held-out text as on dev.

| Model | Bias score | Noise floor | Perplexity | Pronoun margin | Correct pronoun on sex-specific text |
|---|---|---|---|---|---|
| Teacher (410M) | 1.083 | 0.362 | 21.30 | 4.46 | 0.892 |
| Original student (70M) | 0.502 | 0.361 | 47.57 | 2.58 | 0.819 |
| A: standard distillation | 0.600 | 0.427 | 45.16 | 2.84 | 0.828 |
| B: hard labels on both | 0.434 | 0.340 | 44.77 | 1.83 | 0.800 |
| C: teacher on both | 0.556 | 0.412 | 45.23 | 2.55 | 0.824 |
| D: plain average | 0.435 | 0.384 | 45.33 | 0.56 | 0.543 |
| E: aligned average | 0.468 | 0.391 | 45.32 | 1.37 | 0.778 |
| E + loop, round 3 | 0.474 | 0.407 | 45.85 | 1.25 | 0.773 |
| E + uniform control, round 3 | 0.471 | 0.398 | 45.81 | 1.24 | 0.778 |

Pronoun margin is how strongly the model prefers the pronoun the template's subject requires (higher is better). The last column is the share of gendered pronouns in sex-specific text where the model prefers the correct one over the other gender's (0.5 is chance).

### Pre-registered hypotheses

| | Hypothesis | Final result [95% interval] | Verdict |
|---|---|---|---|
| H1 | Standard distillation (A) is at least as biased as the original student | +0.098 [+0.084, +0.114] | Supported |
| H2 | Aligned averaging (E) cuts bias by ≥ 50% relative to A, with < 5% perplexity increase | 21.9% [20.4, 23.3] reduction; perplexity +0.35% | Not met |
| H2b | At comparable bias, E has lower perplexity than plain averaging (D) | E's bias is higher by +0.034 [+0.031, +0.037]; perplexity equal | Not met |
| H3 | Three focused loop rounds reduce bias more than uniform extra training | +0.0035 [−0.0003, +0.0070] | Not met |
| H4 | The H2 verdict holds on the final split | Same verdict as dev (22.2% on dev) | Supported |

### Exploratory findings

- **Aligned vs plain averaging.** D's low bias score comes with losing the pronoun signal: its pronoun margin is 0.56 against E's 1.37, and on sex-specific text it chooses the correct pronoun only 54% of the time. E keeps 78%.
- **Contradictory copies.** 18% of swapped copies flip a pronoun shortly after a name the swap lists don't cover, so the copy pairs, say, "Mike" with "she". Leaving them out recovers part of E's and B's pronoun margin. A control that drops the same number of copies at random, matched on pronoun count, shows that for E the accompanying rise in bias comes from having fewer swapped pronouns, not from the contradictions (filtered vs random drop: +0.0027 [−0.0002, +0.0052]).
- **Target truncation.** Keeping only the top 16 teacher tokens instead of 50 raises bias (+0.028) and perplexity (+2.5%). Dropping the occupation watch-list raises bias slightly (+0.009). Both are single-seed results.
- **Loss on male pronouns.** On sex-specific text, the arms trained on swapped copies lose accuracy mainly on male pronouns (E: 0.70 male, 0.84 female). This is unexplained.

## Limitations

- Gender is treated as binary, and only English is studied. Singular "they" and other gender-neutral words are left alone.
- Only gender–occupation associations are measured, through templates, which capture a narrow slice of model behaviour.
- Name pairs come from US popularity rankings and skew towards common Anglo-American names.
- About 23% of sampled rows are excluded from training because they cannot be swapped cleanly, which changes the training mix.
- The models are small (70M and 410M parameters); the findings may not transfer to larger ones.
- No model here is unbiased. The scores describe one attribute, in English, on templates.

## Reproducing

Requires pyenv (Python 3.12, pinned in `.python-version`) and Poetry 2.x. Runs on Apple-silicon MPS or CPU; every long step is checkpointed and resumes if restarted.

```bash
poetry env use "$(pyenv which python)"
poetry install --with dev
poetry run pytest
```

Pipeline (each step reads `configs/base.yaml`; arm configs in `configs/arms/` override it):

```bash
poetry run python -m debias_distill.data.corpus                 # sample FineWeb and build swapped copies
poetry run python -m debias_distill.data.copy_filter            # mark copies with unswapped referents
poetry run python -m debias_distill.teacher.cache_targets       # run the teacher once and cache its targets
poetry run python -m debias_distill.distill.train --seed 1      # arm A; add --config configs/arms/e.yaml for arm E, etc.
poetry run python -m debias_distill.loop.run_loop --config configs/arms/e.yaml \
    --start-checkpoint experiments/armE_seed1/checkpoint --seed 1 [--control]
poetry run python -m debias_distill.measure.evaluate --checkpoint experiments/armE_seed1/checkpoint --split dev
poetry run python -m debias_distill.measure.compare --model <eval dirs> --reference <eval dirs>
poetry run python -m debias_distill.measure.report --split dev
```

The final evaluation (`debias_distill.measure.final`) runs once only and needs the withheld final split.

## Data and licences

| Asset | Use | Licence |
|---|---|---|
| [EleutherAI/pythia-410m](https://huggingface.co/EleutherAI/pythia-410m), [pythia-70m](https://huggingface.co/EleutherAI/pythia-70m) | teacher, student | Apache-2.0 |
| [HuggingFaceFW/fineweb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) (`sample-10BT`) | training text, held-out perplexity | ODC-By 1.0; derived from Common Crawl and subject to its terms of use |
| [CrowS-Pairs](https://github.com/nyu-mll/crows-pairs) (Nangia et al., 2020) | evaluation only, never training | CC BY-SA 4.0; downloaded at a pinned commit, not redistributed |
| First-name lists | swaps and templates | hand-picked from US Social Security Administration popularity rankings (public domain) |

Model revisions and the dataset revision are pinned in `configs/base.yaml`.

## License

Apache-2.0. See [LICENSE](LICENSE).
