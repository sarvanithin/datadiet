import numpy as np
import pytest

TOPICS = {
    0: ["stocks", "market", "shares", "investors", "earnings", "bank", "profit", "trade"],
    1: ["match", "team", "season", "coach", "goal", "league", "players", "win"],
    2: ["software", "chip", "internet", "computer", "users", "data", "phone", "network"],
}
FILLER = ["the", "a", "of", "and", "to", "in", "on", "for", "with", "is", "was", "that"]


def make_corpus(n_per_class: int = 60, seed: int = 0) -> tuple[list[str], np.ndarray]:
    rng = np.random.default_rng(seed)
    texts, labels = [], []
    for label, words in TOPICS.items():
        for _ in range(n_per_class):
            toks = []
            for _ in range(int(rng.integers(12, 20))):
                toks.append(str(rng.choice(words)) if rng.random() < 0.5 else str(rng.choice(FILLER)))
            toks.append(f"id{int(rng.integers(1_000_000))}")
            texts.append(" ".join(toks))
            labels.append(label)
    return texts, np.array(labels)


@pytest.fixture
def corpus():
    return make_corpus()
