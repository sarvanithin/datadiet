"""Heuristic quality filters. Each rule is generic; none is tuned to a dataset.

Mirrored in web/src/lib/quality.ts. A row fails on the first rule it breaks,
and the reason names that rule.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from datadiet.stages.base import Dataset, StageContext, StageOutcome

# 60 very common English function words, used as a cheap "is this language" signal.
STOPWORDS = frozenset(
    """a about after all also an and any are as at be been but by can could did do for
    from had has have he her his i if in into is it its just me more my no not of on
    or our she so that the their them there they this to was we were what when which
    who will with would you your""".split()
)
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


@dataclass(frozen=True)
class QualityConfig:
    min_words: int = 3
    max_chars: int = 20_000
    max_symbol_ratio: float = 0.25  # non-alnum, non-space chars / non-space chars
    min_alpha_ratio: float = 0.55  # letters / non-space chars
    min_unique_word_ratio: float = 0.3  # checked when >= 10 words
    max_dup_trigram_ratio: float = 0.35  # repeated word 3-grams / all 3-grams
    min_stopword_ratio: float = 0.04  # checked when >= 8 words
    max_mean_word_len: float = 14.0


def quality_reason(text: str, cfg: QualityConfig = QualityConfig()) -> str | None:
    """Return the first failed rule name, or None if the text passes."""
    stripped = text.strip()
    if len(stripped) > cfg.max_chars:
        return "too_long"
    words = stripped.split()
    if len(words) < cfg.min_words:
        return "too_short"
    nonspace = [c for c in stripped if not c.isspace()]
    n = len(nonspace)
    symbols = sum(1 for c in nonspace if not c.isalnum())
    if symbols / n > cfg.max_symbol_ratio:
        return "symbol_ratio"
    letters = sum(1 for c in nonspace if c.isalpha())
    if letters / n < cfg.min_alpha_ratio:
        return "low_alpha_ratio"
    tokens = [t.lower() for t in _TOKEN.findall(stripped)]
    if not tokens:
        return "low_alpha_ratio"
    if sum(len(t) for t in tokens) / len(tokens) > cfg.max_mean_word_len:
        return "long_tokens"
    if len(tokens) >= 10 and len(set(tokens)) / len(tokens) < cfg.min_unique_word_ratio:
        return "repetition"
    if len(tokens) >= 6:
        grams = [" ".join(tokens[i : i + 3]) for i in range(len(tokens) - 2)]
        if 1 - len(set(grams)) / len(grams) > cfg.max_dup_trigram_ratio:
            return "repetition"
    if len(tokens) >= 8:
        if sum(1 for t in tokens if t in STOPWORDS) / len(tokens) < cfg.min_stopword_ratio:
            return "not_language"
    return None


@dataclass
class QualityFilter:
    config: QualityConfig = QualityConfig()
    name: str = "quality_filter"

    def run(self, ds: Dataset, idx: np.ndarray, ctx: StageContext) -> StageOutcome:
        kept: list[int] = []
        removed: dict[int, str] = {}
        counts: dict[str, int] = {}
        for i in idx.tolist():
            reason = quality_reason(ds.texts[i], self.config)
            if reason is None:
                kept.append(i)
            else:
                removed[i] = reason
                counts[reason] = counts.get(reason, 0) + 1
        return StageOutcome(np.asarray(kept, dtype=np.int64), removed, {"by_rule": counts})
