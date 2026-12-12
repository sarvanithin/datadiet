import pytest

from datadiet.stages.quality import QualityConfig, quality_reason

GOOD = "Stocks ended slightly higher on Friday but stayed near the lows for the year as oil prices surged."


@pytest.mark.parametrize(
    "text,reason",
    [
        (GOOD, None),
        ("i feel quite happy today", None),
        ("Read more", "too_short"),
        ("<div> </div> <a href='#'> </a> &nbsp; <br/> {{ }} | >> <span>", "symbol_ratio"),
        ("1234 5678 9012 3456 7890 2345 6789", "low_alpha_ratio"),
        ("https://example1.com/abcdef0123456789abcdef https://cdn2.com/0123456789abcdef0123 https://news5.com/fedcba9876543210", "low_alpha_ratio"),
        ("aGVsbG8gd29ybGQgdGhpcyBpcyBiYXNl NjQgZW5jb2RlZCBkYXRhIGJsb2I gZm9yIHRlc3Rpbmcgb25seQ", "long_tokens"),
        ("buy now " * 10, "repetition"),
        ("tepxeso oexmztrk gayxdxfqbh udpzd bpty mnkhrari wlpwtvasut qohc vvwetzgg", "not_language"),
        ("x" * 30_000 + " a b c", "too_long"),
    ],
)
def test_rules(text, reason):
    assert quality_reason(text) == reason


def test_thresholds_are_configurable():
    assert quality_reason("two words", QualityConfig(min_words=2)) is None
    assert quality_reason("two words") == "too_short"
