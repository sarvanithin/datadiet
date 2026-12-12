"""Download the public datasets used by the experiment into data/raw/.

AG News:  https://huggingface.co/datasets/fancyzhx/ag_news  (parquet)
Emotion:  https://huggingface.co/datasets/SetFit/emotion     (jsonl)

Writes data/raw/<name>/{train,test}.jsonl with fields {"text", "label"}
and data/raw/manifest.json with row counts and the download date.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

SOURCES = {
    "ag_news": {
        "repo": "fancyzhx/ag_news",
        "files": {"train": "data/train-00000-of-00001.parquet", "test": "data/test-00000-of-00001.parquet"},
        "url": "https://huggingface.co/datasets/fancyzhx/ag_news",
        "license": "Non-commercial research use (see dataset card; original AG corpus terms)",
    },
    "emotion": {
        "repo": "SetFit/emotion",
        "files": {"train": "train.jsonl", "test": "test.jsonl"},
        "url": "https://huggingface.co/datasets/SetFit/emotion",
        "license": "Research use only (see dataset card; derived from dair-ai/emotion)",
    },
}


def _read(path: str) -> list[dict]:
    if path.endswith(".parquet"):
        table = pq.read_table(path).to_pylist()
        return [{"text": r["text"], "label": int(r["label"])} for r in table]
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            rows.append({"text": r["text"], "label": int(r["label"])})
    return rows


def main() -> None:
    manifest: dict = {"downloaded": dt.date.today().isoformat(), "datasets": {}}
    for name, spec in SOURCES.items():
        out_dir = RAW / name
        out_dir.mkdir(parents=True, exist_ok=True)
        counts = {}
        for split, fname in spec["files"].items():
            local = hf_hub_download(spec["repo"], fname, repo_type="dataset")
            rows = _read(local)
            with open(out_dir / f"{split}.jsonl", "w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            counts[split] = len(rows)
        manifest["datasets"][name] = {"url": spec["url"], "license": spec["license"], "rows": counts}
        print(name, counts)
    (RAW / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
