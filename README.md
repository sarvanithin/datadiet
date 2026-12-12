# datadiet

Curate a text-classification training set down to a budget (exact dedup, MinHash near-dup removal, quality filters, confident-learning label-noise removal, diversity selection) and measure whether the model trained on less data is as good as the one trained on all of it.

**Live results and browser demo: https://datadiet-iota.vercel.app** (append `?demo=sample` to run the demo on a noisy sample straight away)

## Headline results

Test accuracy on the official test splits, 5 seeds. "Planted noise" adds 15% near-duplicates, 5% junk rows and 10% flipped labels to the public training set (recipe below). Everything in this block is written by `scripts/render_readme_tables.py` from `results/experiment.json`, and a test fails if the two disagree.

<!-- results:start -->
| Data | Model | All rows (random) | Random 25% | datadiet 25% | datadiet minus random at 25% (pts, 95% CI) | Rows datadiet needs to match all rows |
|---|---|---|---|---|---|---|
| AG News, planted noise | TF-IDF + LR | 90.7% | 89.5% | 90.9% | +1.32 ± 0.49 | 23% |
| AG News, planted noise | MiniLM + LR | 89.3% | 88.7% | 89.4% | +0.69 ± 0.31 | 19% |
| AG News, as published | TF-IDF + LR | 92.5% | 90.6% | 90.7% | +0.10 ± 0.24 | not reached |
| AG News, as published | MiniLM + LR | 89.6% | 89.2% | 89.5% | +0.29 ± 0.26 | 43% |
| Emotion, planted noise | TF-IDF + LR | 84.0% | 74.1% | 77.0% | +2.88 ± 1.33 | 66% |
| Emotion, planted noise | MiniLM + LR | 67.9% | 63.4% | 66.2% | +2.86 ± 1.62 | 48% |
| Emotion, as published | TF-IDF + LR | 86.3% | 75.3% | 75.9% | +0.55 ± 0.81 | not reached |
| Emotion, as published | MiniLM + LR | 68.5% | 65.4% | 65.8% | +0.47 ± 1.19 | 62% |

| Planted problem (noisy condition) | Precision | Recall |
|---|---|---|
| AG News: near-duplicates (dedup stages) | 53.4% | 98.3% |
| AG News: flipped labels (label-noise stage alone) | 71.0% | 92.0% |
| AG News: junk rows (quality filters alone) | 96.8% | 81.9% |
| Emotion: near-duplicates (dedup stages) | 80.3% | 84.4% |
| Emotion: flipped labels (label-noise stage alone) | 60.4% | 81.6% |
| Emotion: junk rows (quality filters alone) | 97.3% | 81.6% |

Pipeline wall clock: 69 s per 100k rows (144,000 rows in 100 s, one process, arm, 11 cores; exact_dedup 0.9 s, minhash_dedup 10.1 s, quality_filter 2.0 s, label_noise 51.3 s, diversity_select 4.9 s per 100k).

Mean over 5 seeds; ± is the 95% t-interval of the paired difference. Generated 2026-12-12.
<!-- results:end -->

What this says, plainly:

- **On noisy data, curation wins clearly.** With planted noise, the curated 25% beats a random 25% by 1.3 points on AG News (TF-IDF) and 2.9 points on Emotion, with intervals that exclude zero. It matches training on the whole noisy pool with 23% (AG News) and 66% (Emotion) of the rows. Training on everything datadiet keeps beats training on everything: AG News 91.8% vs 90.7% (+1.10 ± 0.28), Emotion 84.8% vs 84.0% (TF-IDF).
- **On the clean, published datasets, it does not beat random in any way that matters.** AG News TF-IDF: +0.10 ± 0.24 points at 25%, and -0.39 at 100%, because the filters remove 12.5% of the rows (mostly near-duplicates that are already in the public data) and the model misses them. Emotion TF-IDF loses 0.8 points at 100%. The MiniLM model gains a little on clean AG News (+0.1 to +0.7 points), but these datasets are already curated, so there is little to remove.
- **Almost all of the gain comes from the label-noise stage.** Run alone, it recovers most of the full pipeline's improvement (AG News noisy, 25%: +1.19 alone vs +1.32 for everything). Exact dedup, near-dup removal, quality filters and diversity selection alone are each within noise of random on accuracy. They still find what they target (98% of planted near-duplicates, 82% of junk rows), but duplicated or junk rows cost a linear model little.
- **Detection is good but not perfect.** The label-noise stage finds 92% of flipped AG News labels at 71% precision. Some of its "false positives" are genuinely ambiguous originals; it removes about 2% of the rows of the clean AG News pool. Near-dup precision against planted copies is only 53% on AG News because the 120k public training set already holds about 12,000 natural near-duplicates (same wire story, new headline), which the stage also removes; counting those and junk templates, 99.9% of its removals are real duplicates.
- **The pipeline runs at about 69 s per 100k rows** on one laptop process, about three quarters of it in the 5-fold cross-validation of the label-noise stage.

## How it works

```mermaid
flowchart LR
  A[rows in] --> B[exact dedup<br/>normalized hash]
  B --> C[near-dup removal<br/>MinHash 128 perms, LSH 32x4, Jaccard >= 0.6]
  C --> D[quality filters<br/>7 generic rules]
  D --> E[label noise<br/>5-fold OOF probs + confident learning]
  E --> F[diversity selection<br/>class quotas, k-means on LSA, sqrt-size allocation]
  F --> G[curated rows + report]
```

Each stage is a class with a `run(dataset, indices, context)` method that returns the rows it keeps and a reason for every row it drops, so the report can say exactly why each row is gone. Stages can be reordered, dropped or replaced (`--stages exact,minhash,quality`).

- **Exact dedup**: NFKC, lowercase, punctuation to spaces, collapse whitespace, then a BLAKE2 hash. First occurrence wins.
- **Near-duplicates**: character 5-gram shingles, CRC32, 128 MinHash permutations of the form `fmix32(h xor seed_i)`, 32 bands of 4 rows. Bucket collisions are verified by estimated Jaccard >= 0.6 before merging; clusters keep their earliest row. Implemented from scratch (`datasketch` is only used in a test to cross-check the Jaccard estimates).
- **Quality filters**: too short or too long, symbol ratio, letter ratio, mean token length, repeated words or 3-grams, and a function-word ratio as a cheap "is this prose" check. Thresholds are generic and were not tuned on the benchmark.
- **Label noise**: out-of-fold class probabilities from 5-fold TF-IDF + logistic regression, then confident learning written from scratch (per-class thresholds, calibrated confident joint, prune by noise rate, ranked by margin). See `src/datadiet/confident.py`.
- **Diversity selection**: class quotas (proportional by default, `equal` available), k-means per class on a 64-d LSA embedding, cluster quotas proportional to `size ** 0.5`, uniform sampling inside clusters.

The browser demo runs a TypeScript port of the first three stages (`web/src/lib`). The port is tested against a fixture generated by the Python code (`scripts/make_parity_fixture.py`), including signatures for Unicode and emoji input.

## Usage

```bash
uv venv && uv pip install -e .
datadiet curate in.jsonl --budget 0.3 --out curated.jsonl --report report.json --removed removed.jsonl
```

Input is JSONL or CSV with a `text` field and an optional `label` field (`--text-field`, `--label-field`). Without labels the label-noise stage is skipped and selection ignores class balance. `report.json` lists rows in and out, seconds and stats for every stage plus counts by removal reason; `removed.jsonl` has every dropped row with its stage and reason.

## Reproduce

```bash
git clone https://github.com/sarvanithin/datadiet && cd datadiet
uv venv && uv pip install -e ".[experiment,dev]"
python scripts/download_data.py              # AG News + Emotion into data/raw/
python scripts/experiment.py --max-train-rows 0   # ~35 min on an idle 11-core laptop; writes results/experiment.json and results/jobs/
python scripts/render_readme_tables.py --write
python scripts/export_site_data.py           # results/site.json + demo sample for the site
pytest -q && (cd web && npm ci && npm test && npm run build)
```

`python scripts/experiment.py --quick` runs the whole thing on 4k-row pools with 2 seeds in a couple of minutes.

### Experiment design

- **Pools**: for each dataset, the training split as published ("as published") and the same rows with planted noise ("planted noise"). Budgets are fractions of the pool. Both datasets use their full training splits (AG News 120,000 rows, Emotion 16,000; run with `--max-train-rows 0`) and the full official test sets. An earlier pass capped AG News at 30,000 rows; see "Full split vs 30k sample" below.
- **Methods** at 10, 25, 50 and 100% (plus 5 and 75% for the two main curves): random subset; datadiet (all filters, then diversity selection); each stage alone (filters followed by a random fill to the budget; diversity selection on the unfiltered pool).
- **Models**: TF-IDF word 1-2 grams fit on the training subset only + logistic regression (C=4), and frozen `all-MiniLM-L6-v2` sentence embeddings + logistic regression (C=10). Same hyperparameters for every method and budget.
- **Seeds**: 5. A seed changes the planted noise, CV folds, k-means and sampling. Random and curated subsets at the same seed share the pool, so differences are paired; intervals are 95% Student-t over seeds.
- **Rows needed to match**: the smallest share of the pool at which the mean curve reaches the all-rows random score, linearly interpolated between measured budgets.
- **Detection**: in the noisy condition we know which rows are planted copies, flipped labels and junk. Near-dup precision counts only planted copies as correct, so it is a lower bound: AG News already contains about 10% natural near-duplicates (same wire story, different headline).
- **Test sets are never touched** by curation.

### Full split vs 30k sample

The first published run used a fixed 30,000-row sample of AG News to fit a CPU budget. Rerunning on all 120,000 rows with the same seeds and protocol moved the numbers in the expected direction: every model is stronger with more data, so the room for curation shrinks at a fixed share. On noisy AG News (TF-IDF) the 25% gap went from +1.78 to +1.32 points and MiniLM from +1.51 to +0.69, while the rows needed to match the full pool fell from 38% to 23% and the gain from training on everything datadiet keeps grew from +0.67 to +1.10. On clean AG News the TF-IDF loss at 100% grew from -0.10 to -0.39, because the full split has more natural near-duplicates for the filters to take. The conclusions did not change.

### Corruption recipe (exact)

For N training rows and a seed: (1) add round(0.15 N) near-duplicates, each copying a distinct random source row with a random case change (lower, upper, title or none), punctuation edits with p=0.5 (strip all, or `,` to `;` and a trailing `!!`), token drops at p=0.08 per token (at least one, at most 20%), and an adjacent token swap with p=0.5; the copy keeps the source label. (2) Add round(0.05 N) junk rows from six generators (markup soup, keyword spam, five boilerplate templates with small variations, random-letter gibberish, short fragments, URL lists) with random labels. (3) Shuffle. (4) Flip round(0.10 x total) labels of non-junk rows to a uniformly random different class. Code: `src/datadiet/corrupt.py`.

## Datasets and licenses

| Dataset | Source | Rows (train / test) | License | Downloaded |
|---|---|---|---|---|
| AG News | https://huggingface.co/datasets/fancyzhx/ag_news | 120,000 / 7,600 | Non-commercial research use (original AG corpus terms; see dataset card) | 2026-12-12 |
| Emotion | https://huggingface.co/datasets/SetFit/emotion | 16,000 / 2,000 | Research use (derived from dair-ai/emotion; see dataset card) | 2026-12-12 |

Raw data is not committed; `scripts/download_data.py` fetches it. The site ships one derived file, `web/public/demo_sample.jsonl`: 850 AG News training rows with the corruption recipe applied (seed 0), used by the demo's "Load a noisy sample" button.

## Limitations

- The planted noise is synthetic and uniform across classes. Real crawls have subtler duplicates and class-dependent noise, so the detection numbers are an optimistic reference point.
- The label-noise stage and the TF-IDF evaluator share a model family. The MiniLM results are there to check that the gain is not the filter agreeing with itself; they show the same pattern.
- MiniLM is only evaluated for random, datadiet and the label-noise stage to save CPU; the other single-stage ablations use TF-IDF only.
- Confident learning over-flags poorly calibrated minority classes. A per-class cap (no class loses more than 1.5x the overall flagged share) reduced but did not remove the loss on clean Emotion.
- Models are linear on fixed features. Fine-tuned transformers may react differently to curation.
- The browser demo runs only the first three stages; label-noise detection and selection need model training and run in the Python CLI.

## Project structure

```
src/datadiet/
  text.py            normalisation, CRC32 shingles, MinHash primitives
  stages/            exact.py, minhash.py, quality.py, labelnoise.py, diversity.py (+ RandomSelect)
  confident.py       confident learning from scratch
  pipeline.py        stage runner with an audit trail
  corrupt.py         deterministic noise recipe with ground truth
  evaluation.py      models, CIs, rows-to-match interpolation
  cli.py, io.py      `datadiet curate`
scripts/
  download_data.py   fetch datasets
  experiment.py      the benchmark (exp_summary.py aggregates, embed_cache.py caches MiniLM vectors)
  render_readme_tables.py, export_site_data.py, make_parity_fixture.py
results/experiment.json   raw runs + summaries (source of every number)
tests/               pytest (stages, confident learning, selection, pipeline, CLI, README/site consistency)
web/                 Vite + TypeScript site; web/src/lib is the browser port of the first three stages (vitest)
```
