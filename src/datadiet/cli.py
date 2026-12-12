"""Command line entry point: `datadiet curate in.jsonl --budget 0.3 --out curated.jsonl`."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from datadiet.io import load, write_jsonl
from datadiet.pipeline import DEFAULT_STAGES, STAGE_FACTORIES, PipelineConfig, curate
from datadiet.stages import LabelNoiseFilter, MinHashDedup


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="datadiet", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("curate", help="curate a JSONL or CSV file down to a budget")
    c.add_argument("input", type=Path)
    c.add_argument("--out", type=Path, required=True, help="curated rows, JSONL")
    c.add_argument("--report", type=Path, help="JSON report of every stage")
    c.add_argument("--removed", type=Path, help="JSONL of removed rows with stage and reason")
    c.add_argument("--budget", type=float, default=None, help="fraction of input rows to keep (0, 1]")
    c.add_argument("--stages", default=",".join(DEFAULT_STAGES), help=f"comma list from {sorted(STAGE_FACTORIES)}")
    c.add_argument("--text-field", default="text")
    c.add_argument("--label-field", default="label")
    c.add_argument("--near-dup-threshold", type=float, default=0.6)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--jobs", type=int, default=1, help="parallel CV folds for the label-noise stage")
    c.add_argument("--max-rows", type=int, default=5_000_000)
    return p


def run_curate(args: argparse.Namespace) -> dict:
    data = load(args.input, args.text_field, args.label_field, args.max_rows)
    stages = tuple(s.strip() for s in args.stages.split(",") if s.strip())
    if data.labels is None:
        stages = tuple(s for s in stages if s != "labelnoise")
    config = PipelineConfig(
        stages=stages,
        budget=args.budget,
        seed=args.seed,
        overrides={
            "minhash": MinHashDedup(threshold=args.near_dup_threshold),
            "labelnoise": LabelNoiseFilter(n_jobs=args.jobs),
        },
    )
    result = curate(data.texts, data.labels, config)
    write_jsonl(args.out, [data.rows[i] for i in result.kept.tolist()])
    if args.removed:
        write_jsonl(
            args.removed,
            [{"row": i, "stage": s, "reason": r, **data.rows[i]} for i, (s, r) in sorted(result.removed.items())],
        )
    report = result.summary()
    report["input"] = str(args.input)
    report["removed_by_reason"] = dict(
        Counter(f"{s}:{r.split(':')[0]}" for s, r in result.removed.values()).most_common()
    )
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, default=str))
    return report


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        report = run_curate(args)
    except (ValueError, FileNotFoundError) as exc:
        print(f"datadiet: error: {exc}", file=sys.stderr)
        return 2
    for st in report["stages"]:
        print(f"{st['stage']:<18} {st['rows_in']:>9} -> {st['rows_out']:>9}  ({st['seconds']:.1f}s)")
    print(f"kept {report['rows_out']} of {report['rows_in']} rows -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
