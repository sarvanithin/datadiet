"""Render the README results tables from results/experiment.json.

    python scripts/render_readme_tables.py           # print
    python scripts/render_readme_tables.py --write   # replace the block in README.md

tests/test_readme_numbers.py fails if README.md drifts from the JSON.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- results:start -->", "<!-- results:end -->"
DS = {"ag_news": "AG News", "emotion": "Emotion"}
COND = {"clean": "as published", "corrupted": "planted noise"}
MODEL = {"tfidf_lr": "TF-IDF + LR", "minilm_lr": "MiniLM + LR"}


def _p(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


def _delta(c: dict) -> str:
    sign = "+" if c["mean"] >= 0 else "-"
    return f"{sign}{abs(100 * c['mean']):.2f} ± {100 * c['ci95']:.2f}"


def _at(points: list[dict], budget: float) -> dict:
    return next(p for p in points if p["budget"] == budget)


def render(exp: dict) -> str:
    lines = [
        "| Data | Model | All rows (random) | Random 25% | datadiet 25% | datadiet minus random at 25% (pts, 95% CI) | Rows datadiet needs to match all rows |",
        "|---|---|---|---|---|---|---|",
    ]
    for key in ["ag_news/corrupted", "ag_news/clean", "emotion/corrupted", "emotion/clean"]:
        if key not in exp["summary"]:
            continue
        ds, cond = key.split("/")
        for model in ["tfidf_lr", "minilm_lr"]:
            s = exp["summary"][key].get(model)
            if not s:
                continue
            full = _at(s["random"], 1.0)["accuracy"]["mean"]
            r25 = _at(s["random"], 0.25)["accuracy"]["mean"]
            d25 = _at(s["datadiet"], 0.25)
            need = exp["match_full_data"][key][f"{model}/datadiet"]["fraction_needed"]
            lines.append(
                f"| {DS[ds]}, {COND[cond]} | {MODEL[model]} | {_p(full)} | {_p(r25)} | {_p(d25['accuracy']['mean'])} | "
                f"{_delta(d25['delta_accuracy_vs_random'])} | {'not reached' if need is None else _p(need, 0)} |"
            )
    lines += ["", "| Planted problem (noisy condition) | Precision | Recall |", "|---|---|---|"]
    for key, det in exp["detection"].items():
        ds = DS[key.split("/")[0]]
        lines.append(f"| {ds}: near-duplicates (dedup stages) | {_p(det['near_dup']['precision']['mean'])} | {_p(det['near_dup']['recall']['mean'])} |")
        lines.append(f"| {ds}: flipped labels (label-noise stage alone) | {_p(det['label_flip_alone']['precision']['mean'])} | {_p(det['label_flip_alone']['recall']['mean'])} |")
        lines.append(f"| {ds}: junk rows (quality filters alone) | {_p(det['junk_quality_alone']['precision']['mean'])} | {_p(det['junk_quality_alone']['recall']['mean'])} |")
    t = exp["timing"]
    lines += [
        "",
        f"Pipeline wall clock: {t['seconds_per_100k_rows']:.0f} s per 100k rows "
        f"({t['rows']:,} rows in {t['seconds_total']:.0f} s, one process, {t['machine']['processor']}, {t['machine']['cpus']} cores; "
        + ", ".join(f"{s['stage']} {s['seconds_per_100k']:.1f} s" for s in t["stages"])
        + " per 100k).",
        "",
        f"Mean over {exp['meta']['seeds']} seeds; ± is the 95% t-interval of the paired difference. Generated {exp['meta']['generated'][:10]}.",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    exp = json.loads((ROOT / "results" / "experiment.json").read_text())
    block = render(exp)
    if not args.write:
        print(block)
        return
    readme = (ROOT / "README.md").read_text()
    head, rest = readme.split(START, 1)
    _, tail = rest.split(END, 1)
    (ROOT / "README.md").write_text(f"{head}{START}\n{block}\n{END}{tail}")


if __name__ == "__main__":
    main()
