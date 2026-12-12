"""Aggregate raw experiment runs into the summaries the README and site read."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from datadiet.evaluation import budget_to_match, mean_ci


def _ci(values) -> dict:
    m, h = mean_ci(values)
    return {"mean": round(m, 5), "ci95": round(h, 5), "n": len(values)}


def _mean_dicts(dicts: list[dict]) -> dict:
    """Mean and CI of every numeric leaf across a list of same-shaped dicts."""
    out: dict = {}
    for key in dicts[0]:
        vals = [d[key] for d in dicts]
        if isinstance(vals[0], dict):
            out[key] = _mean_dicts(vals)
        elif isinstance(vals[0], (int, float)):
            out[key] = _ci([float(v) for v in vals])
    return out


def summarize(results: list[dict]) -> dict:
    runs = [r for res in results for r in res["runs"]]
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in runs:
        groups[(r["dataset"], r["condition"], r["model"], r["method"], r["budget"])].append(r)

    summary: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for (d, c, model, method, b), rs in sorted(groups.items()):
        rs = sorted(rs, key=lambda r: r["seed"])
        base = {r["seed"]: r for r in groups[(d, c, model, "random", b)]}
        deltas = [r["accuracy"] - base[r["seed"]]["accuracy"] for r in rs if r["seed"] in base]
        f1_deltas = [r["macro_f1"] - base[r["seed"]]["macro_f1"] for r in rs if r["seed"] in base]
        summary[f"{d}/{c}"][model][method].append({
            "budget": b,
            "n_train": float(np.mean([r["n_train"] for r in rs])),
            "train_fraction": float(np.mean([r["n_train"] / r["pool_size"] for r in rs])),
            "accuracy": _ci([r["accuracy"] for r in rs]),
            "macro_f1": _ci([r["macro_f1"] for r in rs]),
            "delta_accuracy_vs_random": _ci(deltas),
            "delta_macro_f1_vs_random": _ci(f1_deltas),
        })

    match: dict = defaultdict(dict)
    for key, models in summary.items():
        for model, methods in models.items():
            full = next(p for p in methods["random"] if p["budget"] == 1.0)
            target = full["accuracy"]["mean"]
            for method, pts in methods.items():
                x = [p["train_fraction"] for p in pts]
                y = [p["accuracy"]["mean"] for p in pts]
                need = budget_to_match(x, y, target)
                match[key][f"{model}/{method}"] = {
                    "full_data_accuracy": target,
                    "fraction_needed": None if need is None else round(need, 4),
                    "best_accuracy": max(y),
                    "best_at_fraction": x[int(np.argmax(y))],
                }

    detection, removal = {}, {}
    by_cell: dict[str, list[dict]] = defaultdict(list)
    for res in results:
        by_cell[f"{res['dataset']}/{res['condition']}"].append(res)
    for key, cell in by_cell.items():
        removal[key] = {
            "pool_size": cell[0]["pool_size"],
            "filtered_fraction": _ci([r["filtered_size"] / r["pool_size"] for r in cell]),
            "chain": {
                st["stage"]: _ci([r["chain"][i]["rows_in"] - r["chain"][i]["rows_out"] for r in cell])
                for i, st in enumerate(cell[0]["chain"])
            },
            "alone": {f: _ci([r["alone_removed"][f] for r in cell]) for f in cell[0]["alone_removed"]},
            "label_noise_estimated_rate": _ci([r["chain"][-1]["stats"].get("estimated_noise_rate", 0.0) for r in cell]),
        }
        if "detection" in cell[0]:
            detection[key] = _mean_dicts([r["detection"] for r in cell])

    def plain(x):
        if isinstance(x, defaultdict) or isinstance(x, dict):
            return {k: plain(v) for k, v in x.items()}
        return x

    return {"summary": plain(summary), "match_full_data": plain(match), "detection": detection,
            "removal": removal, "runs": runs}
