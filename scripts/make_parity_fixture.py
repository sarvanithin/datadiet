"""Write the Python reference outputs the TypeScript port is tested against.

Output: web/src/lib/__fixtures__/parity.json. tests/test_parity_fixture.py fails
if this file is stale, and web/src/lib/parity.test.ts checks the TS port.
"""

from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np

from datadiet.stages import Dataset, ExactDedup, MinHashDedup, QualityFilter, StageContext
from datadiet.stages.quality import quality_reason
from datadiet.text import normalize, perm_seeds, shingle_hashes, minhash_signature

OUT = Path(__file__).resolve().parents[1] / "web" / "src" / "lib" / "__fixtures__" / "parity.json"

STRINGS = [
    "Wall St. Bears Claw Back Into the Black (Reuters) Reuters - Short-sellers, Wall Street's dwindling band",
    "WALL ST BEARS CLAW BACK INTO THE BLACK REUTERS - Short-sellers Wall Street's dwindling band!!",
    "i didnt feel humiliated",
    "Café déjà vu: naïve résumé, ﬁnal ＴＥＳＴ_case №5",
    "<div> </div> <a href='#'> </a> &nbsp; <br/> {{ }} | >>",
    "buy now buy now buy now buy now buy now buy now buy now buy now",
    "tepxeso oexmztrk gayxdxfqbh udpzd bpty mnkhrari wlpwtvasut qohc vvwetzgg",
    "Read more",
    "https://example1.com/abcdef0123456789 https://cdn2.com/0123456789abcdef https://x.com/a",
    "emoji 😀 test with some words in it, and more words to pass the filter",
    "",
]

DEDUP_TEXTS = [
    "Oil prices struck a fresh record on Thursday, spurred higher by renewed violence in Iraq",
    "Stocks ended slightly higher on Friday but stayed near lows for the year",
    "OIL PRICES STRUCK A RECORD ON THURSDAY SPURRED HIGHER BY RENEWED VIOLENCE IN IRAQ",
    "stocks ended slightly higher on friday, but stayed near lows for the year",
    "The home team won the final match of the season after a late goal",
    "Oil prices struck a fresh record on Thursday spurred by renewed violence in Iraq today",
    "Read more",
    "The home team won the final match of the season after a very late goal",
]


def build() -> dict:
    seeds = perm_seeds(128)
    strings = []
    for s in STRINGS:
        norm = normalize(s)
        strings.append({
            "text": s,
            "normalized": norm,
            "crc32_of_normalized": zlib.crc32(norm.encode("utf-8")),
            "num_shingles": int(shingle_hashes(norm).size),
            "signature_head": minhash_signature(shingle_hashes(norm), seeds)[:16].tolist(),
            "quality": quality_reason(s),
        })
    ds = Dataset(DEDUP_TEXTS, None)
    idx = np.arange(len(DEDUP_TEXTS))
    ex = ExactDedup().run(ds, idx, StageContext())
    mh = MinHashDedup().run(ds, ex.kept, StageContext())
    q = QualityFilter().run(ds, mh.kept, StageContext())
    return {
        "seeds_head": seeds[:8].tolist(),
        "strings": strings,
        "dedup": {
            "texts": DEDUP_TEXTS,
            "after_exact": ex.kept.tolist(),
            "after_minhash": mh.kept.tolist(),
            "after_quality": q.kept.tolist(),
            "removed": {str(k): v for k, v in sorted({**ex.removed, **mh.removed, **q.removed}.items())},
        },
    }


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {OUT}")
