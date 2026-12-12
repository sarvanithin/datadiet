# datadiet

Curate a text-classification training set down to a budget (exact dedup, MinHash near-dup removal, quality filters, confident-learning label-noise removal, diversity selection) and measure whether the model trained on less data is as good as the one trained on all of it.

**Live results and browser demo: https://datadiet-iota.vercel.app** (append `?demo=sample` to run the demo on a noisy sample straight away)

## Headline results

Test accuracy on the official test splits, 5 seeds. "Planted noise" adds 15% near-duplicates, 5% junk rows and 10% flipped labels to the public training set (recipe below). Everything in this block is written by `scripts/render_readme_tables.py` from `results/experiment.json`, and a test fails if the two disagree.

<!-- results:start -->
| Data | Model | All rows (random) | Random 25% | datadiet 25% | datadiet minus random at 25% (pts, 95% CI) | Rows datadiet needs to match all rows |
|---|---|---|---|---|---|---|
| AG News, planted noise | TF-IDF + LR | 89.4% | 87.2% | 88.9% | +1.78 ± 0.35 | 38% |
| AG News, planted noise | MiniLM + LR | 88.8% | 87.1% | 88.6% | +1.51 ± 0.49 | 35% |
| AG News, as published | TF-IDF + LR | 90.6% | 88.6% | 88.7% | +0.19 ± 0.26 | not reached |
| AG News, as published | MiniLM + LR | 89.1% | 88.0% | 88.5% | +0.50 ± 0.30 | 50% |
| Emotion, planted noise | TF-IDF + LR | 84.0% | 74.1% | 77.0% | +2.88 ± 1.33 | 66% |
| Emotion, planted noise | MiniLM + LR | 67.9% | 63.4% | 66.2% | +2.86 ± 1.62 | 48% |
| Emotion, as published | TF-IDF + LR | 86.3% | 75.3% | 75.9% | +0.55 ± 0.81 | not reached |
| Emotion, as published | MiniLM + LR | 68.5% | 65.4% | 65.8% | +0.47 ± 1.19 | 62% |

| Planted problem (noisy condition) | Precision | Recall |
|---|---|---|
| AG News: near-duplicates (dedup stages) | 72.1% | 98.3% |
| AG News: flipped labels (label-noise stage alone) | 67.6% | 90.6% |
| AG News: junk rows (quality filters alone) | 96.6% | 81.2% |
| Emotion: near-duplicates (dedup stages) | 80.3% | 84.4% |
| Emotion: flipped labels (label-noise stage alone) | 60.4% | 81.6% |
| Emotion: junk rows (quality filters alone) | 97.3% | 81.6% |

Pipeline wall clock: 74 s per 100k rows (144,000 rows in 106 s, one process, arm, 11 cores; exact_dedup 0.9 s, minhash_dedup 10.2 s, quality_filter 2.0 s, label_noise 54.2 s, diversity_select 6.3 s per 100k).

Mean over 5 seeds; ± is the 95% t-interval of the paired difference. Generated 2026-12-12.
<!-- results:end -->

What this says, plainly:

- **On noisy data, curation wins clearly.** With planted noise, the curated 25% beats a random 25% by 1.8 points on AG News (TF-IDF) and 2.9 points on Emotion, with intervals that exclude zero, and it matches training on the whole noisy pool with 38% (AG News) and 66% (Emotion) of the rows. Training on everything datadiet keeps beats training on everything, period: AG News 90.0% vs 89.4%, Emotion 84.8% vs 84.0% (TF-IDF).
- **On the clean, published datasets, it does not beat random in any way that matters.** AG News TF-IDF: +0.19 ± 0.26 points at 25%, and -0.10 at 100% (the filters remove 6% of rows and the model misses them). Emotion TF-IDF loses 0.8 points at 100%. The MiniLM model gains a little more on clean AG News (+0.3 to +1.3 points), but these datasets are already curated, so there is little to remove.
- **Almost all of the gain comes from the label-noise stage.** Run alone, it recovers most of the full pipeline's improvement. Exact dedup, near-dup removal, quality filters and diversity selection alone are each within noise of random on accuracy; they still do their job (98% of planted near-duplicates and 81% of junk rows found) but duplicated or junk rows cost a linear model little.
- **Detection is good but not perfect.** The label-noise stage finds 91% of flipped AG News labels at 68% precision; a share of its "false positives" are genuinely ambiguous originals (it removes about 3% of rows from the clean pools). Near-dup precision against planted copies is 72% on AG News because the public data already has many natural near-duplicates (same wire story, new headline), which the stage also removes.
- **The pipeline runs at about 74 s per 100k rows** on one laptop process, about three quarters of it in the 5-fold cross-validation of the label-noise stage.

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
python scripts/experiment.py                 # ~30 min on an idle laptop; writes results/experiment.json and results/jobs/
python scripts/render_readme_tables.py --write
python scripts/export_site_data.py           # results/site.json + demo sample for the site
pytest -q && (cd web && npm ci && npm test && npm run build)
```

`python scripts/experiment.py --quick` runs the whole thing on 4k-row pools with 2 seeds in a couple of minutes.

### Experiment design

- **Pools**: for each dataset, the training split as published ("as published") and the same rows with planted noise ("planted noise"). Budgets are fractions of the pool. AG News is capped at a fixed random 30,000 of its 120,000 training rows so the 20 jobs (2 datasets x 2 conditions x 5 seeds, about 50 model fits each) fit a laptop CPU budget; Emotion (16,000 rows) is used whole. `--max-train-rows 0` runs the full split. The test sets are always the full official ones.
- **Methods** at 10, 25, 50 and 100% (plus 5 and 75% for the two main curves): random subset; datadiet (all filters, then diversity selection); each stage alone (filters followed by a random fill to the budget; diversity selection on the unfiltered pool).
- **Models**: TF-IDF word 1-2 grams fit on the training subset only + logistic regression (C=4), and frozen `all-MiniLM-L6-v2` sentence embeddings + logistic regression (C=10). Same hyperparameters for every method and budget.
- **Seeds**: 5. A seed changes the planted noise, CV folds, k-means and sampling. Random and curated subsets at the same seed share the pool, so differences are paired; intervals are 95% Student-t over seeds.
- **Rows needed to match**: the smallest share of the pool at which the mean curve reaches the all-rows random score, linearly interpolated between measured budgets.
- **Detection**: in the noisy condition we know which rows are planted copies, flipped labels and junk. Near-dup precision counts only planted copies as correct, so it is a lower bound: AG News already contains about 10% natural near-duplicates (same wire story, different headline).
- **Test sets are never touched** by curation.

### Corruption recipe (exact)

For N training rows and a seed: (1) add round(0.15 N) near-duplicates, each copying a distinct random source row with a random case change (lower, upper, title or none), punctuation edits with p=0.5 (strip all, or `,` to `;` and a trailing `!!`), token drops at p=0.08 per token (at least one, at most 20%), and an adjacent token swap with p=0.5; the copy keeps the source label. (2) Add round(0.05 N) junk rows from six generators (markup soup, keyword spam, five boilerplate templates with small variations, random-letter gibberish, short fragments, URL lists) with random labels. (3) Shuffle. (4) Flip round(0.10 x total) labels of non-junk rows to a uniformly random different class. Code: `src/datadiet/corrupt.py`.

## Datasets and licenses

| Dataset | Source | Rows (train / test) | License | Downloaded |
|---|---|---|---|---|
| AG News | https://huggingface.co/datasets/fancyzhx/ag_news | 120,000 / 7,600 | Non-commercial research use (original AG corpus terms; see dataset card) | 2026-12-12 |
| Emotion | https://huggingface.co/datasets/SetFit/emotion | 16,000 / 2,000 | Research use (derived from dair-ai/emotion; see dataset card) | 2026-12-12 |

Raw data is not committed; `scripts/download_data.py` fetches it. The site ships one derived file, `web/public/demo_sample.jsonl`: 850 AG News training rows with the corruption recipe applied (seed 0), used by the demo's "Load a noisy sample" button.

## Limitations

- AG News runs use a fixed random 30,000 of the 120,000 training rows (CPU budget; `--max-train-rows 0` for the full split). The wall-clock figure is measured on the full 144,000-row noisy split.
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
