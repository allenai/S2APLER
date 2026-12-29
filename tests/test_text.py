import unittest
import numpy as np
import pandas as pd
from collections import Counter
from typing import Any

from s2apler.text import (
    normalize_text,
    normalize_venue_name,
    prefix_dist,
    name_text_features,
    get_text_ngrams,
    get_text_ngrams_words,
    counter_jaccard,
    diff,
)
from s2apler.consts import NUMPY_NAN


class TestClusterer(unittest.TestCase):
    def test_missing_text_scalars(self):
        # Dataframe inputs can contain missing markers even in text columns.
        values: tuple[Any, ...] = (None, np.nan, pd.NA, pd.NaT)
        for missing in values:
            with self.subTest(missing=missing):
                assert normalize_venue_name(missing) == ""
                assert np.isnan(prefix_dist(missing, "abc"))
                assert np.isnan(prefix_dist("abc", missing))
        assert normalize_venue_name("NaN") == "nan"
        assert prefix_dist("abc", "abc") == 0.0

    def test_normalize_text(self):
        assert "" == normalize_text(None)
        assert "" == normalize_text("")
        assert "text" == normalize_text("TeXt")
        assert "te han zi xt" == normalize_text("te'漢字xt")
        assert "text" == normalize_text("te'xt", True)
        # Malformed LaTeX from a logged prod request; pylatexenc raises KeyError on it.
        assert "8 tev" in normalize_text(r"collisions at $\sqrt[s} = 8$ TeV")
        assert "sqrt n" == normalize_text(r"\sqrt[n]")

    def test_name_similarity_features(self):
        assert [NUMPY_NAN] * 3 == name_text_features("", None)
        assert [0.0, 0.0, 1.0] == name_text_features("text", "text")
        assert all([s >= 0.0 and s <= 1.0 for s in name_text_features("textual", "txt")])

    def test_get_text_ngrams(self):
        assert Counter() == get_text_ngrams(None)
        assert Counter() == get_text_ngrams("the")
        assert Counter(
            ["hell", "ello", "hel", "ell", "llo", "he", "el", "ll", "lo", "wor", "wo", "or"]
        ) == get_text_ngrams("hello wor")
        assert Counter(
            [
                "hell",
                "ello",
                "hel",
                "ell",
                "llo",
                "he",
                "el",
                "ll",
                "lo",
                "wor",
                "wo",
                "or",
                "h",
                "e",
                "l",
                "l",
                "o",
                "w",
                "o",
                "r",
            ]
        ) == get_text_ngrams("hello wor", use_unigrams=True)

    def test_get_text_ngrams_words(self):
        assert Counter() == get_text_ngrams_words(None)
        assert Counter() == get_text_ngrams_words("the")
        assert Counter(
            [
                "quick green fox",
                "green fox jumped",
                "quick green",
                "green fox",
                "fox jumped",
                "quick",
                "green",
                "fox",
                "jumped",
            ]
        ) == get_text_ngrams_words("the quick green fox jumped")

    def test_counter_jaccard(self):
        assert np.isnan(counter_jaccard(Counter(), Counter()))
        self.assertAlmostEqual(4 / 6, counter_jaccard(Counter([1, 2, 3, 4, 5]), Counter([1, 2, 3, 4, 6])))
        self.assertAlmostEqual(4 / 7, counter_jaccard(Counter([1, 2, 3, 4, 5, 5]), Counter([1, 2, 3, 4, 6])))

    def test_diff(self):
        assert np.isnan(diff(None, None))
        assert 5 == diff(10, 5)
        assert 5 == diff(5, 10)
