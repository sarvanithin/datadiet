"""Reading and writing row files (JSONL or CSV) with validation."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class LoadedRows:
    rows: list[dict]
    texts: list[str]
    labels: np.ndarray | None  # integer codes
    label_names: list | None  # original label values, indexed by code


def read_rows(path: Path, max_rows: int | None = None) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"input file not found: {path}")
    rows: list[dict] = []
    with open(path, encoding="utf-8", newline="") as fh:
        if path.suffix.lower() == ".csv":
            rows = [dict(r) for r in csv.DictReader(fh)]
        else:
            for n, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"line {n}: invalid JSON ({exc.msg})") from exc
                if not isinstance(obj, dict):
                    raise ValueError(f"line {n}: expected a JSON object")
                rows.append(obj)
                if max_rows is not None and len(rows) > max_rows:
                    break
    if max_rows is not None and len(rows) > max_rows:
        raise ValueError(f"input has more than max_rows={max_rows} rows")
    return rows


def load(path: Path, text_field: str = "text", label_field: str | None = "label", max_rows: int | None = None) -> LoadedRows:
    rows = read_rows(path, max_rows)
    if not rows:
        raise ValueError("input is empty")
    texts: list[str] = []
    for n, r in enumerate(rows, 1):
        t = r.get(text_field)
        if not isinstance(t, str):
            raise ValueError(f"row {n}: field '{text_field}' missing or not a string")
        texts.append(t)
    if label_field is None or label_field not in rows[0]:
        return LoadedRows(rows, texts, None, None)
    raw = [r.get(label_field) for r in rows]
    if any(v is None or isinstance(v, (dict, list)) for v in raw):
        raise ValueError(f"every row needs a scalar '{label_field}'")
    names = sorted({str(v) for v in raw}, key=lambda s: (len(s), s))
    lookup = {name: i for i, name in enumerate(names)}
    codes = np.array([lookup[str(v)] for v in raw], dtype=np.int64)
    return LoadedRows(rows, texts, codes, names)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
