"""Every number in the README results block must come from results/experiment.json."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "experiment.json"


@pytest.mark.skipif(not RESULTS.exists(), reason="no results yet")
def test_readme_block_matches_results():
    spec = importlib.util.spec_from_file_location("rrt", ROOT / "scripts" / "render_readme_tables.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    readme = (ROOT / "README.md").read_text()
    block = readme.split(mod.START, 1)[1].split(mod.END, 1)[0].strip()
    assert block == mod.render(json.loads(RESULTS.read_text())).strip()


@pytest.mark.skipif(not (ROOT / "results" / "site.json").exists(), reason="no site data yet")
def test_site_data_matches_results():
    exp = json.loads(RESULTS.read_text())
    site = json.loads((ROOT / "results" / "site.json").read_text())
    shipped = json.loads((ROOT / "web" / "src" / "data" / "results.json").read_text())
    for key in ("summary", "match_full_data", "detection", "timing"):
        assert site[key] == exp[key]
        assert shipped[key] == exp[key]
