import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_parity_fixture_is_current():
    spec = importlib.util.spec_from_file_location("mpf", ROOT / "scripts" / "make_parity_fixture.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    on_disk = json.loads((ROOT / "web" / "src" / "lib" / "__fixtures__" / "parity.json").read_text())
    assert on_disk == json.loads(json.dumps(mod.build(), ensure_ascii=False)), "run scripts/make_parity_fixture.py"
