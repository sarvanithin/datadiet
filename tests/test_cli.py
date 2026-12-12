import json

from datadiet.cli import main
from tests.conftest import make_corpus


def _write(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_cli_end_to_end(tmp_path):
    texts, labels = make_corpus(40)
    names = ["business", "sports", "tech"]
    rows = [{"text": t, "label": names[int(y)], "id": i} for i, (t, y) in enumerate(zip(texts, labels))]
    rows.append(dict(rows[0], id=999))
    _write(tmp_path / "in.jsonl", rows)
    out, rep, rem = tmp_path / "c.jsonl", tmp_path / "r.json", tmp_path / "rm.jsonl"
    code = main(["curate", str(tmp_path / "in.jsonl"), "--budget", "0.3", "--out", str(out),
                 "--report", str(rep), "--removed", str(rem)])
    assert code == 0
    kept = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(kept) == round(0.3 * len(rows))
    assert {r["label"] for r in kept} <= set(names)
    report = json.loads(rep.read_text())
    assert report["rows_in"] == len(rows) and report["rows_out"] == len(kept)
    assert "exact_dedup:exact_duplicate_of" in report["removed_by_reason"]
    removed = [json.loads(line) for line in rem.read_text().splitlines()]
    assert len(removed) + len(kept) == len(rows)


def test_cli_csv_unlabeled(tmp_path):
    (tmp_path / "in.csv").write_text("text\nhello there my friend\nhello there my friend\nRead more\n")
    code = main(["curate", str(tmp_path / "in.csv"), "--out", str(tmp_path / "o.jsonl"), "--label-field", "none"])
    assert code == 0
    assert len((tmp_path / "o.jsonl").read_text().splitlines()) == 1


def test_cli_rejects_bad_input(tmp_path, capsys):
    (tmp_path / "bad.jsonl").write_text('{"text": "ok"}\nnot json\n')
    assert main(["curate", str(tmp_path / "bad.jsonl"), "--out", str(tmp_path / "o.jsonl")]) == 2
    assert "invalid JSON" in capsys.readouterr().err
    assert main(["curate", str(tmp_path / "missing.jsonl"), "--out", str(tmp_path / "o.jsonl")]) == 2
    _write(tmp_path / "nt.jsonl", [{"body": "x"}])
    assert main(["curate", str(tmp_path / "nt.jsonl"), "--out", str(tmp_path / "o.jsonl")]) == 2
