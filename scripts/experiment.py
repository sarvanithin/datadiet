"""Benchmark: does curated data train as well as (or better than) more random data?

For each dataset x condition (clean | corrupted) x seed, builds the training pool,
runs every curation stage alone and the full chain, selects subsets at each
budget, trains TF-IDF+LR and MiniLM-embedding+LR models and scores them on the
official test split. Writes results/experiment.json (raw runs + summaries).

    python scripts/experiment.py                 # full run (about 30-40 min on a laptop)
    python scripts/experiment.py --quick         # smoke test on small subsets
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import embed_cache  # noqa: E402
from exp_summary import summarize  # noqa: E402

from datadiet.corrupt import CorruptionRecipe, corrupt  # noqa: E402
from datadiet.evaluation import embedding_lr, precision_recall, tfidf_lr  # noqa: E402
from datadiet.pipeline import STAGE_FACTORIES  # noqa: E402
from datadiet.stages import Dataset, DiversitySelect, MinHashDedup, StageContext  # noqa: E402
from datadiet.stages.diversity import RandomSelect  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
FILTERS = ("exact", "minhash", "quality", "labelnoise")
ABLATION_BUDGETS = (0.1, 0.25, 0.5, 1.0)
CURVE_BUDGETS = (0.05, 0.1, 0.25, 0.5, 0.75, 1.0)
METHODS = ("random", "datadiet", "exact", "minhash", "quality", "labelnoise", "diversity")
# The embedding model is run on the main comparison and the strongest single stage only,
# to keep the benchmark inside a laptop CPU budget.
MINILM_METHODS = ("random", "datadiet", "labelnoise")


def load_split(name: str, split: str, limit: int | None = None) -> tuple[list[str], np.ndarray]:
    rows = [json.loads(line) for line in open(RAW / name / f"{split}.jsonl", encoding="utf-8")]
    if limit:
        rows = [rows[i] for i in np.random.default_rng(123).permutation(len(rows))[:limit]]
    return [r["text"] for r in rows], np.array([r["label"] for r in rows], dtype=np.int64)


def build_pool(name: str, condition: str, seed: int, limit: int | None):
    texts, labels = load_split(name, "train", limit)
    if condition == "clean":
        return texts, labels, None
    c = corrupt(texts, labels, seed, CorruptionRecipe())
    return c.texts, c.labels, c


def clean_dup_roots(texts: list[str]) -> np.ndarray:
    """root[i] = representative row of i's near-duplicate cluster in the clean data."""
    out = MinHashDedup().run(Dataset(texts, None), np.arange(len(texts)), StageContext())
    root = np.arange(len(texts))
    for i, reason in out.removed.items():
        root[i] = int(reason.split(":")[1])
    return root


def _rep(reason: str) -> int:
    return int(reason.split(":")[1])


def detection(c, chain_removed: dict[int, tuple[str, str]], alone: dict, kept: np.ndarray, roots: np.ndarray) -> dict:
    n = len(c)
    removed_by = {s: np.zeros(n, bool) for s in ("exact_dedup", "minhash_dedup", "quality_filter", "label_noise")}
    for i, (stage, _) in chain_removed.items():
        if stage in removed_by:
            removed_by[stage][i] = True
    dup_pred = removed_by["exact_dedup"] | removed_by["minhash_dedup"]
    junk = c.origin == "junk"
    natural = 0
    for i, (stage, reason) in chain_removed.items():
        if stage in ("exact_dedup", "minhash_dedup") and not c.redundant[i] and not junk[i]:
            q = _rep(reason)
            if c.source[q] >= 0 and roots[c.source[i]] == roots[c.source[q]] and c.source[i] != c.source[q]:
                natural += 1
    dup_pr = precision_recall(dup_pred, c.redundant)
    dup_pr["natural_dups_removed"] = natural
    dup_pr["junk_removed"] = int((dup_pred & junk).sum())
    dup_pr["precision_counting_natural_and_junk"] = (dup_pr["tp"] + natural + dup_pr["junk_removed"]) / max(dup_pr["predicted"], 1)

    ln_alone = np.zeros(n, bool)
    ln_alone[list(alone["labelnoise"].removed)] = True
    q_alone = np.zeros(n, bool)
    q_alone[list(alone["quality"].removed)] = True
    entering = ~(dup_pred | removed_by["quality_filter"])
    in_kept = np.zeros(n, bool)
    in_kept[kept] = True
    return {
        "near_dup": dup_pr,
        "label_flip_alone": precision_recall(ln_alone, c.flipped),
        "label_flip_in_chain": precision_recall(removed_by["label_noise"][entering], c.flipped[entering]),
        "junk_quality_alone": precision_recall(q_alone, junk),
        "end_to_end_removed": {
            "flipped": float((~in_kept & c.flipped).sum() / max(c.flipped.sum(), 1)),
            "junk": float((~in_kept & junk).sum() / max(junk.sum(), 1)),
            "redundant": float((~in_kept & c.redundant).sum() / max(c.redundant.sum(), 1)),
        },
        "composition": {
            "pool": {"flipped": float(c.flipped.mean()), "junk": float(junk.mean()), "redundant": float(c.redundant.mean())},
            "filtered": {
                "flipped": float(c.flipped[kept].mean()),
                "junk": float(junk[kept].mean()),
                "redundant": float(c.redundant[kept].mean()),
            },
        },
    }


def run_job(job: dict) -> dict:
    name, condition, seed, limit, models = job["dataset"], job["condition"], job["seed"], job["limit"], job["models"]
    t_job = time.time()
    texts, labels, c = build_pool(name, condition, seed, limit)
    test_texts, test_y = load_split(name, "test")
    n = len(texts)
    ds = Dataset(texts, labels)
    all_idx = np.arange(n, dtype=np.int64)

    alone = {f: STAGE_FACTORIES[f]().run(ds, all_idx, StageContext(seed=seed)) for f in FILTERS}
    idx, chain_removed, chain_stats = all_idx, {}, []
    for f in FILTERS:
        stage = STAGE_FACTORIES[f]()
        t0 = time.perf_counter()
        out = stage.run(ds, idx, StageContext(seed=seed))
        chain_stats.append({"stage": stage.name, "rows_in": len(idx), "rows_out": len(out.kept),
                            "seconds": time.perf_counter() - t0, "stats": out.stats})
        chain_removed.update({i: (stage.name, r) for i, r in out.removed.items()})
        idx = out.kept
    filtered = idx

    subsets: dict[tuple[str, float], np.ndarray] = {}
    shared: dict = {}  # LSA embeddings reused across budgets
    for b in sorted(set(ABLATION_BUDGETS) | set(CURVE_BUDGETS)):
        ctx = StageContext(seed=seed, target_size=max(1, round(b * n)), cache=shared)
        methods = METHODS if b in ABLATION_BUDGETS else ("random", "datadiet")
        for m in methods:
            if m == "random":
                sel = RandomSelect().run(ds, all_idx, ctx).kept
            elif m == "datadiet":
                sel = DiversitySelect().run(ds, filtered, ctx).kept
            elif m == "diversity":
                sel = DiversitySelect().run(ds, all_idx, ctx).kept
            else:
                sel = RandomSelect().run(ds, alone[m].kept, ctx).kept
            subsets[(m, b)] = sel

    emb = embed_cache.EmbeddingLookup(name) if "minilm_lr" in models else None
    pool_rows = emb.rows(texts) if emb else None
    test_emb = emb.take(emb.rows(test_texts)) if emb else None
    cache: dict[tuple[bytes, str], dict] = {}
    runs = []
    for (m, b), sel in subsets.items():
        key = hashlib.blake2b(sel.tobytes(), digest_size=16).digest()
        for model in models:
            if model == "minilm_lr" and m not in MINILM_METHODS:
                continue
            if (key, model) not in cache:
                t0 = time.perf_counter()
                if model == "tfidf_lr":
                    s = tfidf_lr([texts[i] for i in sel.tolist()], labels[sel], test_texts, test_y)
                else:
                    s = embedding_lr(emb.take(pool_rows[sel]), labels[sel], test_emb, test_y)
                cache[(key, model)] = {"accuracy": s.accuracy, "macro_f1": s.macro_f1,
                                       "train_seconds": time.perf_counter() - t0}
            runs.append({"dataset": name, "condition": condition, "seed": seed, "method": m, "budget": b,
                         "model": model, "n_train": int(len(sel)), "pool_size": n, **cache[(key, model)]})

    out = {"dataset": name, "condition": condition, "seed": seed, "pool_size": n, "runs": runs,
           "chain": chain_stats,
           "alone_removed": {f: len(alone[f].removed) for f in FILTERS},
           "filtered_size": int(len(filtered)), "job_seconds": time.time() - t_job}
    if c is not None:
        out["detection"] = detection(c, chain_removed, alone, filtered, job["roots"])
    print(f"[done] {name}/{condition}/seed{seed} in {out['job_seconds']:.0f}s "
          f"(filtered {len(filtered)}/{n})", flush=True)
    return out


def code_version() -> str:
    """Hash of the package source and this script, stored with every job result."""
    h = hashlib.sha256()
    files = sorted((ROOT / "src" / "datadiet").rglob("*.py")) + [Path(__file__), ROOT / "scripts" / "embed_cache.py"]
    for f in files:
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def timing_run(limit: int | None) -> dict:
    """Single-process, single-thread-per-fold wall clock of the default pipeline."""
    from datadiet.pipeline import PipelineConfig, curate

    texts, labels, _ = build_pool("ag_news", "corrupted", 0, limit)
    t0, c0 = time.perf_counter(), time.process_time()
    res = curate(texts, labels, PipelineConfig(budget=0.25, seed=0))
    total, cpu = time.perf_counter() - t0, time.process_time() - c0
    per = 100_000 / len(texts)
    return {
        "dataset": "ag_news corrupted, seed 0",
        "rows": len(texts),
        "budget": 0.25,
        "seconds_total": total,
        "seconds_per_100k_rows": total * per,
        "cpu_seconds_total": cpu,
        "cpu_seconds_per_100k_rows": cpu * per,
        "load_average_at_end": os.getloadavg()[0],
        "stages": [{"stage": r.name, "seconds": r.seconds, "seconds_per_100k": r.seconds * per,
                    "rows_in": r.rows_in, "rows_out": r.rows_out} for r in res.reports],
        "machine": {"platform": platform.platform(), "processor": platform.processor() or platform.machine(),
                    "cpus": os.cpu_count(), "python": platform.python_version()},
        "note": "one process, label-noise CV folds sequential (jobs=1); wall clock depends on machine load, "
                "cpu seconds include BLAS threads (OMP_NUM_THREADS=2)",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="ag_news,emotion")
    ap.add_argument("--conditions", default="clean,corrupted")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--models", default="tfidf_lr,minilm_lr")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--quick", action="store_true", help="4k-row pools, 2 seeds, for smoke tests")
    ap.add_argument("--max-train-rows", type=int, default=30_000,
                    help="cap on training rows per dataset before corruption (0 = full split); "
                         "AG News is subsampled to fit a laptop CPU budget, Emotion is used whole")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "experiment.json")
    ap.add_argument("--jobs-dir", type=Path, default=None, help="per-job results (default results/jobs)")
    ap.add_argument("--reuse", action="store_true", help="skip jobs already saved with the same code version")
    args = ap.parse_args()
    jobs_dir = args.jobs_dir or (ROOT / "data" / "cache" / "quick_jobs" if args.quick else ROOT / "results" / "jobs")
    jobs_dir.mkdir(parents=True, exist_ok=True)
    version = code_version()
    limit = 4000 if args.quick else (args.max_train_rows or None)
    seeds = 2 if args.quick else args.seeds
    models = tuple(args.models.split(","))
    datasets = args.datasets.split(",")
    conditions = args.conditions.split(",")

    jobs = []
    for name in datasets:
        clean_texts, _ = load_split(name, "train", limit)
        roots = clean_dup_roots(clean_texts) if "corrupted" in conditions else None
        if "minilm_lr" in models:
            all_texts = set(clean_texts) | set(load_split(name, "test")[0])
            for s in range(seeds):
                if "corrupted" in conditions:
                    all_texts |= set(build_pool(name, "corrupted", s, limit)[0])
            embed_cache.ensure(name, sorted(all_texts))
        for cond in conditions:
            for s in range(seeds):
                jobs.append({"dataset": name, "condition": cond, "seed": s, "limit": limit,
                             "models": models, "roots": roots})
    jobs.sort(key=lambda j: j["dataset"] != "ag_news")  # long jobs first
    path = lambda j: jobs_dir / f"{j['dataset']}__{j['condition']}__seed{j['seed']}.json"  # noqa: E731
    if args.reuse:
        jobs = [j for j in jobs if not (path(j).exists() and json.loads(path(j).read_text()).get("code_version") == version)]
    print(f"[plan] {len(jobs)} jobs to run, code version {version}", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_job, j): j for j in jobs}
        for fut in as_completed(futures):
            res = fut.result()
            res["code_version"] = version
            path(futures[fut]).write_text(json.dumps(res))
    print(f"[all jobs] {time.time() - t0:.0f}s", flush=True)
    results = []
    for f in sorted(jobs_dir.glob("*.json")):
        res = json.loads(f.read_text())
        if res["dataset"] in datasets and res["condition"] in conditions and res["seed"] < seeds:
            if res.get("code_version") != version:
                raise SystemExit(f"{f.name} was produced by code version {res.get('code_version')}, not {version}; rerun it")
            results.append(res)

    manifest = json.loads((RAW / "manifest.json").read_text())
    meta = {
        "generated": dt.datetime.now().isoformat(timespec="seconds"),
        "quick": args.quick,
        "max_train_rows": limit,
        "train_rows_used": {name: min(limit or 10**9, manifest_rows) for name, manifest_rows in
                            ((n, json.loads((RAW / "manifest.json").read_text())["datasets"][n]["rows"]["train"]) for n in datasets)},
        "seeds": seeds,
        "code_version": version,
        "datasets": {k: v for k, v in manifest["datasets"].items() if k in datasets},
        "downloaded": manifest["downloaded"],
        "models": {"tfidf_lr": "TF-IDF word 1-2 grams (fit on the training subset) + logistic regression, C=4",
                   "minilm_lr": "all-MiniLM-L6-v2 sentence embeddings (frozen) + logistic regression, C=10"},
        "methods": {
            "random": "uniform random subset of the pool",
            "datadiet": "exact + near-dup + quality + label-noise filters, then diversity selection to the budget",
            "exact": "exact dedup only, then random subset", "minhash": "near-dup removal only, then random subset",
            "quality": "quality filters only, then random subset", "labelnoise": "label-noise filter only, then random subset",
            "diversity": "diversity selection on the unfiltered pool",
        },
        "ablation_budgets": list(ABLATION_BUDGETS), "curve_budgets": list(CURVE_BUDGETS),
        "corruption_recipe": asdict(CorruptionRecipe()),
        "corruption_doc": sys.modules["datadiet.corrupt"].__doc__,
    }
    timing = timing_run(4000 if args.quick else None)  # wall clock is always measured on the full split
    report = {"meta": meta, "timing": timing, **summarize(results)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
