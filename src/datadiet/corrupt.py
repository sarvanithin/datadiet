"""Deterministic "web-realistic" corruption used to test curation with ground truth.

Recipe, for an input of N rows and a seed (all draws from numpy default_rng(seed)):
1. Near-duplicates: add round(dup_rate * N) rows. Each copies a source row chosen
   uniformly without replacement and applies `perturb`: always a case change
   (lower / upper / title / unchanged, uniform), then punctuation edits with
   p=0.5 (strip all punctuation, or swap ',' for ';' and append '!!'), then
   token drops (each token dropped with p=0.08, at least one when >= 6 tokens,
   never more than 20%), then one adjacent token swap with p=0.5.
   The copy keeps the source label.
2. Junk: add round(junk_rate * N) rows from 6 generators (markup soup, keyword
   spam, boilerplate templates, gibberish, short fragments, URL lists), chosen
   uniformly. Junk rows get a uniformly random label.
3. Shuffle all rows.
4. Label noise: flip round(noise_rate * total) rows, chosen uniformly from the
   non-junk rows, to a uniformly random *different* class.

Ground truth returned per row: origin ("original" | "near_dup" | "junk"),
source index for near-dups, and whether the label was flipped. A near-dup row is
"redundant" if its source (or another copy of it) appears earlier in the
shuffled order, which matches datadiet's keep-first policy.
"""

from __future__ import annotations

import re
import string
from dataclasses import dataclass

import numpy as np

_PUNCT = re.compile(r"[^\w\s]")


@dataclass(frozen=True)
class CorruptionRecipe:
    dup_rate: float = 0.15
    noise_rate: float = 0.10
    junk_rate: float = 0.05
    token_drop_p: float = 0.08


@dataclass
class Corrupted:
    texts: list[str]
    labels: np.ndarray
    origin: np.ndarray  # object array of "original" | "near_dup" | "junk"
    source: np.ndarray  # original row index each row came from (-1 for junk)
    flipped: np.ndarray  # bool
    redundant: np.ndarray  # bool: a near-dup whose group already appeared earlier

    def __len__(self) -> int:
        return len(self.texts)


def perturb(text: str, rng: np.random.Generator, drop_p: float = 0.08) -> str:
    case = rng.integers(4)
    t = text.lower() if case == 0 else text.upper() if case == 1 else text.title() if case == 2 else text
    if rng.random() < 0.5:
        t = _PUNCT.sub("", t) if rng.random() < 0.5 else t.replace(",", ";").rstrip() + "!!"
    toks = t.split()
    if len(toks) >= 6:
        keep = rng.random(len(toks)) >= drop_p
        max_drop = max(1, int(0.2 * len(toks)))
        if keep.all():
            keep[rng.integers(len(toks))] = False
        drop_idx = np.nonzero(~keep)[0]
        if len(drop_idx) > max_drop:
            keep[rng.choice(drop_idx, size=len(drop_idx) - max_drop, replace=False)] = True
        toks = [w for w, k in zip(toks, keep) if k]
    if len(toks) >= 3 and rng.random() < 0.5:
        j = int(rng.integers(len(toks) - 1))
        toks[j], toks[j + 1] = toks[j + 1], toks[j]
    return " ".join(toks)


_SPAM = ["buy now", "best price", "free shipping", "limited offer", "click here", "cheap deals", "win big"]
_BOILER = [
    "We use cookies to improve your experience on our site. By continuing to browse you agree to our use of cookies. Privacy Policy | Terms of Use",
    "Subscribe to our newsletter to get the latest stories delivered to your inbox every morning. Sign up now, it only takes a minute.",
    "Copyright {y} All rights reserved. This material may not be published, broadcast, rewritten or redistributed without permission.",
    "Home | News | Sports | Business | Tech | Contact Us | About | Careers | Advertise With Us | Sitemap",
    "Please enable JavaScript in your browser to view this page. If you are having trouble, contact support at extension {n}.",
]
_FRAGMENTS = ["Read more", "Advertisement", "Loading...", "Share this", "Comments (0)", "Next page", "Photo gallery"]


def _junk(rng: np.random.Generator) -> str:
    kind = int(rng.integers(6))
    if kind == 0:  # markup soup
        tags = ["<div>", "</div>", "<a href='#'>", "</a>", "&nbsp;", "<br/>", "{{", "}}", "|", ">>", "<span class='x'>"]
        return " ".join(str(rng.choice(tags)) + str(rng.choice(["", "x", "id=3", "#"])) for _ in range(rng.integers(8, 30)))
    if kind == 1:  # keyword spam
        phrase = str(rng.choice(_SPAM))
        return " ".join([phrase] * int(rng.integers(5, 15)))
    if kind == 2:  # boilerplate template, lightly varied
        tpl = str(rng.choice(_BOILER))
        return tpl.format(y=int(rng.integers(1998, 2025)), n=int(rng.integers(100, 999)))
    if kind == 3:  # gibberish
        letters = np.array(list(string.ascii_lowercase))
        return " ".join("".join(rng.choice(letters, size=int(rng.integers(3, 12)))) for _ in range(rng.integers(6, 25)))
    if kind == 4:  # short fragment
        return str(rng.choice(_FRAGMENTS))
    host = ["example", "site", "cdn", "news", "img"]  # URL list
    return " ".join(
        f"https://{rng.choice(host)}{rng.integers(1, 99)}.com/{''.join(rng.choice(list('abcdef0123456789'), 12))}"
        for _ in range(rng.integers(2, 8))
    )


def corrupt(texts: list[str], labels: np.ndarray, seed: int, recipe: CorruptionRecipe = CorruptionRecipe()) -> Corrupted:
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels, dtype=np.int64)
    n = len(texts)
    k = int(labels.max()) + 1
    n_dup = int(round(recipe.dup_rate * n))
    n_junk = int(round(recipe.junk_rate * n))
    src = rng.choice(n, size=n_dup, replace=False)
    all_texts = list(texts) + [perturb(texts[s], rng, recipe.token_drop_p) for s in src]
    all_labels = np.concatenate([labels, labels[src]])
    origin = ["original"] * n + ["near_dup"] * n_dup
    source = np.concatenate([np.arange(n), src])
    all_texts += [_junk(rng) for _ in range(n_junk)]
    all_labels = np.concatenate([all_labels, rng.integers(k, size=n_junk)])
    origin += ["junk"] * n_junk
    source = np.concatenate([source, -np.ones(n_junk, dtype=np.int64)])

    order = rng.permutation(len(all_texts))
    all_texts = [all_texts[i] for i in order]
    all_labels = all_labels[order]
    origin_arr = np.array(origin, dtype=object)[order]
    source = source[order]

    total = len(all_texts)
    eligible = np.nonzero(origin_arr != "junk")[0]
    flip_idx = rng.choice(eligible, size=int(round(recipe.noise_rate * total)), replace=False)
    flipped = np.zeros(total, dtype=bool)
    flipped[flip_idx] = True
    shift = rng.integers(1, k, size=len(flip_idx))
    all_labels[flip_idx] = (all_labels[flip_idx] + shift) % k

    redundant = np.zeros(total, dtype=bool)
    seen: set[int] = set()
    for pos in range(total):
        s = int(source[pos])
        if s < 0:
            continue
        if s in seen:
            redundant[pos] = True
        seen.add(s)
    return Corrupted(all_texts, all_labels, origin_arr, source, flipped, redundant)
