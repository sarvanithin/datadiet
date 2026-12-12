"""Build the files the website ships, from results/experiment.json and public data.

results/site.json          summaries (no raw runs) + real removal examples
results/demo_sample.jsonl  ~1k-row demo file: the corruption recipe applied to
                           850 AG News training rows (seed 0)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from datadiet.corrupt import corrupt
from datadiet.pipeline import PipelineConfig, curate

ROOT = Path(__file__).resolve().parents[1]
AG_NAMES = ["World", "Sports", "Business", "Sci/Tech"]


def load(name: str, split: str) -> tuple[list[str], np.ndarray]:
    rows = [json.loads(line) for line in open(ROOT / "data" / "raw" / name / f"{split}.jsonl", encoding="utf-8")]
    return [r["text"] for r in rows], np.array([r["label"] for r in rows])


def examples(texts: list[str], labels: np.ndarray, seed: int = 0) -> list[dict]:
    """A few real removals from the corrupted AG News pool, one or two per reason."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(texts), size=12_000, replace=False)
    c = corrupt([texts[i] for i in pick], labels[pick], seed=seed)
    res = curate(c.texts, c.labels, PipelineConfig(stages=("exact", "minhash", "quality", "labelnoise")))
    wanted = {"minhash_dedup": 2, "exact_dedup": 1, "quality_filter": 3, "label_noise": 2}
    out: list[dict] = []
    seen_rules: set[str] = set()
    for i in rng.permutation(len(c)).tolist():
        if i not in res.removed:
            continue
        stage, reason = res.removed[i]
        rule = reason.split(":")[0]
        if wanted.get(stage, 0) <= 0 or (stage == "quality_filter" and rule in seen_rules):
            continue
        if len(c.texts[i]) > 220:
            continue
        item = {"stage": stage, "rule": rule, "text": c.texts[i], "label": AG_NAMES[int(c.labels[i])]}
        if stage.endswith("dedup"):
            rep = int(reason.split(":")[1])
            if len(c.texts[rep]) > 260:
                continue
            item["kept_text"] = c.texts[rep]
        if stage == "label_noise":
            sug = int(reason.split("suggested=")[1])
            item["suggested"] = AG_NAMES[sug]
            item["truly_flipped"] = bool(c.flipped[i])
        seen_rules.add(rule)
        wanted[stage] -= 1
        out.append(item)
    return out


def demo_sample(texts: list[str], labels: np.ndarray) -> list[dict]:
    rng = np.random.default_rng(7)
    pick = rng.choice(len(texts), size=850, replace=False)
    c = corrupt([texts[i] for i in pick], labels[pick], seed=0)
    return [{"text": t, "label": AG_NAMES[int(y)]} for t, y in zip(c.texts, c.labels)]


def main() -> None:
    exp = json.loads((ROOT / "results" / "experiment.json").read_text())
    texts, labels = load("ag_news", "train")
    site = {k: v for k, v in exp.items() if k != "runs"}
    site["meta"] = {k: v for k, v in exp["meta"].items() if k != "corruption_doc"}
    site["examples"] = examples(texts, labels)
    (ROOT / "results" / "site.json").write_text(json.dumps(site, indent=1, ensure_ascii=False))
    with open(ROOT / "results" / "demo_sample.jsonl", "w", encoding="utf-8") as fh:
        for r in demo_sample(texts, labels):
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote results/site.json and results/demo_sample.jsonl")


if __name__ == "__main__":
    main()
