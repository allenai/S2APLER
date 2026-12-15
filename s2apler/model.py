from __future__ import annotations

from s2apler.eval import b3_precision_recall_fscore
from s2apler.featurizer import FeaturizationInfo, paper_featurizer
from s2apler.data import (
    PDData,
    Paper,
    _AbstractIndex,
    _BlockConstraints,
    _doi_conflict,
    _doi_suffix,
    _is_boilerplate_title,
    _is_strict_publisher,
    _pmid_conflict,
    _publisher_conflict,
    _same_long_abstract,
    _shares_work_evidence,
    _short_title,
    _surname,
    _year,
    condensed_offsets,
)
from s2apler.text import PDF_SOURCES, source_key
from s2apler.consts import LARGE_DISTANCE, LARGE_INTEGER
from s2apler.native_scorer import NativeLightGBMClassifier, _NativeBatchScorer, scoring_classifier
from s2and.thread_config import resolve_n_jobs

from typing import Dict, FrozenSet, Optional, Any, Union, List, Tuple, Set, Iterator, Iterable, cast
from collections import defaultdict
import os
import pickle
import warnings
from functools import partial
from itertools import chain, combinations
from tqdm import tqdm
import logging
import copy
import weakref

import numpy as np
from scipy.cluster.hierarchy import fcluster
from hyperopt import hp, fmin, tpe, Trials, space_eval
from hyperopt.pyll import scope
from fastcluster import linkage

import lightgbm as lgb
from sklearn.metrics import precision_recall_fscore_support
from sklearn.base import clone
from sklearn.base import TransformerMixin, BaseEstimator
from sklearn.exceptions import EfficiencyWarning, InconsistentVersionWarning
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger("s2apler")

_MAX_INFERENCE_PAIRS = 65_536

# The paper order each live distance matrix from make_distance_matrices was built over, by
# id(). predict reads a matrix by position, so it checks this order against its own.
_MATRIX_PAPER_ORDER: Dict[int, Tuple[str, ...]] = {}


def _remember_paper_order(distances: np.ndarray, papers: List[str]) -> None:
    """Records the paper order of a distance matrix until the matrix is freed.

    Parameters
    ----------
    distances: np.ndarray
        the condensed distance matrix
    papers: List[str]
        the paper ids the matrix was built over, in order
    """
    key = id(distances)
    _MATRIX_PAPER_ORDER[key] = tuple(papers)
    # Drop the entry with the matrix, before another object can reuse its id.
    weakref.finalize(distances, _MATRIX_PAPER_ORDER.pop, key, None)


def _split_null_title_papers(
    block_dict: Dict[str, List[str]], dataset: PDData
) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    """Splits each block into titled papers, which the model clusters, and null-title papers.

    Both lists are sorted by paper id. Average linkage breaks distance ties by input position, and
    callers (Scholar builds requests from hash maps) don't fix an order, so sorting makes the
    clusters a function of the papers alone. Precomputed distances must follow this order.

    Parameters
    ----------
    block_dict: Dict[str, List[str]]
        block key to paper ids
    dataset: PDData
        the dataset, which supplies each paper's title

    Returns
    -------
    Dict[str, List[str]]: sorted titled paper ids per block, for blocks that have any
    Dict[str, List[str]]: sorted null-title paper ids per block, for blocks that have any
    """
    titled: Dict[str, List[str]] = defaultdict(list)
    null_titled: Dict[str, List[str]] = defaultdict(list)
    for block_key, paper_ids in block_dict.items():
        for paper_id in paper_ids:
            title = dataset.papers[paper_id].title
            if title is None or len(title) == 0:
                null_titled[block_key].append(paper_id)
            else:
                titled[block_key].append(paper_id)
    return (
        {block_key: sorted(paper_ids) for block_key, paper_ids in titled.items()},
        {block_key: sorted(paper_ids) for block_key, paper_ids in null_titled.items()},
    )


def load_clusterer(path: Union[str, os.PathLike[str]]) -> "Clusterer":
    """Load a pickled S2APLER clusterer, refreshing any legacy sklearn LabelEncoder cleanly."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Trying to unpickle estimator LabelEncoder from version .*",
            category=InconsistentVersionWarning,
        )
        with open(path, "rb") as f:
            clusterer = pickle.load(f)["clusterer"]
    for attr in ("classifier", "nameless_classifier"):
        clf = getattr(clusterer, attr, None)
        if clf is None:
            continue
        le = getattr(clf, "_le", None)
        if isinstance(le, LabelEncoder) and hasattr(le, "classes_"):
            refreshed = LabelEncoder()
            refreshed.classes_ = np.array(le.classes_, copy=True)
            setattr(clf, "_le", refreshed)
    return clusterer


class _BoilerplateBucket:
    """Summary stats for boilerplate-titled records sharing a non-container PDF key (or None)."""

    __slots__ = (
        "count",
        "pids",
        "surnames",
        "pdf_surnames",
        "pdf_missing_surname",
        "min_year",
        "max_year",
        "doi_sufs",
        "pmids",
        "pdfs",
        "ev",
    )

    def __init__(self) -> None:
        self.count: int = 0
        self.pids: List[str] = []
        self.surnames: Set[str] = set()
        self.pdf_surnames: Set[str] = set()
        self.pdf_missing_surname: bool = False
        self.min_year: int = 0
        self.max_year: int = 0
        self.doi_sufs: Set[str] = set()
        self.pmids: Set[str] = set()
        self.pdfs: Set[str] = set()
        self.ev: Optional["_BucketEvidence"] = None

    def add(
        self,
        pid: str,
        paper: Paper,
        ev_keys: Optional[FrozenSet[Tuple[str, str]]] = None,
        abs_words: Optional[FrozenSet[str]] = None,
        *,
        track_pid: bool = True,
    ) -> None:
        was_empty = self.count == 0
        self.count += 1
        if track_pid:
            self.pids.append(pid)
        if was_empty:
            self.ev = _BucketEvidence.from_paper(
                ev_keys if ev_keys is not None else _exact_evidence_keys(paper),
                abs_words if ev_keys is not None else _long_abstract_words(paper),
            )
        elif self.ev is not None:
            if not self.ev.add_paper(
                ev_keys if ev_keys is not None else _exact_evidence_keys(paper),
                abs_words if ev_keys is not None else _long_abstract_words(paper),
            ):
                self.ev = None
        surname = _surname(paper)
        if surname:
            self.surnames.add(surname)
        yr = _year(paper)
        if yr:
            if not self.max_year:
                self.min_year = yr
                self.max_year = yr
            else:
                if yr < self.min_year:
                    self.min_year = yr
                if yr > self.max_year:
                    self.max_year = yr
        dsuf = _doi_suffix(paper)
        if dsuf:
            self.doi_sufs.add(dsuf)
        if paper.pmid:
            self.pmids.add(paper.pmid)
        if paper.pdf_hash:
            self.pdfs.add(paper.pdf_hash)
            if surname:
                self.pdf_surnames.add(surname)
            else:
                self.pdf_missing_surname = True

    def merge_from(self, other: "_BoilerplateBucket", *, track_pids: bool = True) -> None:
        if self.count == 0:
            self.ev = other.ev.copy() if other.ev is not None else None
        elif self.ev is not None and not self.ev.merge_from(other.ev):
            self.ev = None
        self.count += other.count
        if track_pids:
            self.pids.extend(other.pids)
        self.surnames |= other.surnames
        self.pdf_surnames |= other.pdf_surnames
        self.pdf_missing_surname = self.pdf_missing_surname or other.pdf_missing_surname
        if other.max_year:
            if not self.max_year:
                self.min_year = other.min_year
                self.max_year = other.max_year
            else:
                if other.min_year < self.min_year:
                    self.min_year = other.min_year
                if other.max_year > self.max_year:
                    self.max_year = other.max_year
        self.doi_sufs |= other.doi_sufs
        self.pmids |= other.pmids
        self.pdfs |= other.pdfs

    def can_conflict_with_paper(self, paper: Paper) -> bool:
        surname = _surname(paper)
        if surname and self.surnames and (len(self.surnames) > 1 or surname not in self.surnames):
            return True
        yr = _year(paper)
        if yr and self.max_year and (abs(yr - self.min_year) >= 2 or abs(yr - self.max_year) >= 2):
            return True
        dsuf = _doi_suffix(paper)
        if dsuf and self.doi_sufs and (len(self.doi_sufs) > 1 or dsuf not in self.doi_sufs):
            return True
        if paper.pmid and self.pmids and (len(self.pmids) > 1 or paper.pmid not in self.pmids):
            return True
        if paper.pdf_hash and self.pdfs and (len(self.pdfs) > 1 or paper.pdf_hash not in self.pdfs):
            if not (
                surname
                and not self.pdf_missing_surname
                and len(self.pdf_surnames) == 1
                and surname in self.pdf_surnames
            ):
                return True
        return False

    def can_conflict_with_bucket(self, other: "_BoilerplateBucket") -> bool:
        if (
            self.surnames
            and other.surnames
            and (len(self.surnames) > 1 or len(other.surnames) > 1 or self.surnames != other.surnames)
        ):
            return True
        if (
            self.max_year
            and other.max_year
            and (abs(self.min_year - other.max_year) >= 2 or abs(self.max_year - other.min_year) >= 2)
        ):
            return True
        if (
            self.doi_sufs
            and other.doi_sufs
            and (len(self.doi_sufs) > 1 or len(other.doi_sufs) > 1 or self.doi_sufs != other.doi_sufs)
        ):
            return True
        if self.pmids and other.pmids and (len(self.pmids) > 1 or len(other.pmids) > 1 or self.pmids != other.pmids):
            return True
        if self.pdfs and other.pdfs and (len(self.pdfs) > 1 or len(other.pdfs) > 1 or self.pdfs != other.pdfs):
            same_all_pdf_surname = (
                not self.pdf_missing_surname
                and not other.pdf_missing_surname
                and len(self.pdf_surnames) == 1
                and self.pdf_surnames == other.pdf_surnames
            )
            if not same_all_pdf_surname:
                return True
        return False


class _IdCorroborationMeta:
    """Exact O(1) corroboration summary for distinct DOI or PMID groups."""

    __slots__ = (
        "short_surnames",
        "sur_min1_y",
        "sur_min1_s",
        "sur_min2_y",
        "sur_min2_s",
        "sur_max1_y",
        "sur_max1_s",
        "sur_max2_y",
        "sur_max2_s",
        "short_min_year",
        "short_max_year",
        "short_nosur_min_year",
        "short_nosur_max_year",
    )

    def __init__(self) -> None:
        self.short_surnames: Set[str] = set()
        self.sur_min1_y: int = 0
        self.sur_min1_s: str = ""
        self.sur_min2_y: int = 0
        self.sur_min2_s: str = ""
        self.sur_max1_y: int = 0
        self.sur_max1_s: str = ""
        self.sur_max2_y: int = 0
        self.sur_max2_s: str = ""
        self.short_min_year: int = 0
        self.short_max_year: int = 0
        self.short_nosur_min_year: int = 0
        self.short_nosur_max_year: int = 0

    @staticmethod
    def _update_range(cur_min: int, cur_max: int, year: int) -> Tuple[int, int]:
        if cur_max == 0:
            return year, year
        return (year if year < cur_min else cur_min), (year if year > cur_max else cur_max)

    @staticmethod
    def _merge_range(min_a: int, max_a: int, min_b: int, max_b: int) -> Tuple[int, int]:
        if max_b == 0:
            return min_a, max_a
        if max_a == 0:
            return min_b, max_b
        return (min_b if min_b < min_a else min_a), (max_b if max_b > max_a else max_a)

    @staticmethod
    def _update_top2_min(
        m1_y: int, m1_s: str, m2_y: int, m2_s: str, year: int, surname: str
    ) -> Tuple[int, str, int, str]:
        if m1_y == 0:
            return year, surname, 0, ""
        if surname == m1_s:
            return (year if year < m1_y else m1_y), m1_s, m2_y, m2_s
        if year < m1_y:
            return year, surname, m1_y, m1_s
        if m2_y == 0 or year < m2_y:
            return m1_y, m1_s, year, surname
        return m1_y, m1_s, m2_y, m2_s

    @staticmethod
    def _update_top2_max(
        m1_y: int, m1_s: str, m2_y: int, m2_s: str, year: int, surname: str
    ) -> Tuple[int, str, int, str]:
        if m1_y == 0:
            return year, surname, 0, ""
        if surname == m1_s:
            return (year if year > m1_y else m1_y), m1_s, m2_y, m2_s
        if year > m1_y:
            return year, surname, m1_y, m1_s
        if m2_y == 0 or year > m2_y:
            return m1_y, m1_s, year, surname
        return m1_y, m1_s, m2_y, m2_s

    def add(self, paper: Paper) -> None:
        surname = _surname(paper)
        year = _year(paper)
        short_p = _short_title(paper)
        if surname:
            if short_p:
                self.short_surnames.add(surname)
            if year > 0:
                self.sur_min1_y, self.sur_min1_s, self.sur_min2_y, self.sur_min2_s = self._update_top2_min(
                    self.sur_min1_y, self.sur_min1_s, self.sur_min2_y, self.sur_min2_s, year, surname
                )
                self.sur_max1_y, self.sur_max1_s, self.sur_max2_y, self.sur_max2_s = self._update_top2_max(
                    self.sur_max1_y, self.sur_max1_s, self.sur_max2_y, self.sur_max2_s, year, surname
                )
        if short_p and year > 0:
            self.short_min_year, self.short_max_year = self._update_range(
                self.short_min_year, self.short_max_year, year
            )
            if not surname:
                self.short_nosur_min_year, self.short_nosur_max_year = self._update_range(
                    self.short_nosur_min_year, self.short_nosur_max_year, year
                )

    def merge_from(self, other: "_IdCorroborationMeta") -> None:
        self.short_surnames |= other.short_surnames
        if other.sur_min1_y > 0:
            self.sur_min1_y, self.sur_min1_s, self.sur_min2_y, self.sur_min2_s = self._update_top2_min(
                self.sur_min1_y, self.sur_min1_s, self.sur_min2_y, self.sur_min2_s, other.sur_min1_y, other.sur_min1_s
            )
        if other.sur_min2_y > 0:
            self.sur_min1_y, self.sur_min1_s, self.sur_min2_y, self.sur_min2_s = self._update_top2_min(
                self.sur_min1_y, self.sur_min1_s, self.sur_min2_y, self.sur_min2_s, other.sur_min2_y, other.sur_min2_s
            )
        if other.sur_max1_y > 0:
            self.sur_max1_y, self.sur_max1_s, self.sur_max2_y, self.sur_max2_s = self._update_top2_max(
                self.sur_max1_y, self.sur_max1_s, self.sur_max2_y, self.sur_max2_s, other.sur_max1_y, other.sur_max1_s
            )
        if other.sur_max2_y > 0:
            self.sur_max1_y, self.sur_max1_s, self.sur_max2_y, self.sur_max2_s = self._update_top2_max(
                self.sur_max1_y, self.sur_max1_s, self.sur_max2_y, self.sur_max2_s, other.sur_max2_y, other.sur_max2_s
            )
        self.short_min_year, self.short_max_year = self._merge_range(
            self.short_min_year, self.short_max_year, other.short_min_year, other.short_max_year
        )
        self.short_nosur_min_year, self.short_nosur_max_year = self._merge_range(
            self.short_nosur_min_year,
            self.short_nosur_max_year,
            other.short_nosur_min_year,
            other.short_nosur_max_year,
        )

    def can_corroborate_self(self) -> bool:
        if len(self.short_surnames) >= 2:
            return True
        if self.sur_max1_y > 0 and self.sur_min1_y > 0:
            if self.sur_max1_s != self.sur_min1_s:
                if (self.sur_max1_y - self.sur_min1_y) >= 3:
                    return True
            else:
                if self.sur_min2_y > 0 and (self.sur_max1_y - self.sur_min2_y) >= 3:
                    return True
                if self.sur_max2_y > 0 and (self.sur_max2_y - self.sur_min1_y) >= 3:
                    return True
        if (
            self.short_nosur_max_year > 0
            and self.short_max_year > 0
            and max(
                abs(self.short_nosur_max_year - self.short_min_year),
                abs(self.short_max_year - self.short_nosur_min_year),
            )
            >= 5
        ):
            return True
        return False

    def can_corroborate_paper(self, paper: Paper) -> bool:
        surname = _surname(paper)
        year = _year(paper)
        short_p = _short_title(paper)
        if surname:
            if short_p and self.short_surnames and (len(self.short_surnames) > 1 or surname not in self.short_surnames):
                return True
            if year > 0 and self.sur_max1_y > 0:
                other_min = self.sur_min1_y if self.sur_min1_s != surname else self.sur_min2_y
                if other_min > 0 and abs(year - other_min) >= 3:
                    return True
                other_max = self.sur_max1_y if self.sur_max1_s != surname else self.sur_max2_y
                if other_max > 0 and abs(year - other_max) >= 3:
                    return True
        if short_p and year > 0:
            if not surname:
                if (
                    self.short_max_year > 0
                    and max(abs(year - self.short_min_year), abs(year - self.short_max_year)) >= 5
                ):
                    return True
            elif (
                self.short_nosur_max_year > 0
                and max(abs(year - self.short_nosur_min_year), abs(year - self.short_nosur_max_year)) >= 5
            ):
                return True
        return False

    def can_corroborate_meta(self, other: "_IdCorroborationMeta") -> bool:
        if (
            self.short_surnames
            and other.short_surnames
            and (
                len(self.short_surnames) > 1
                or len(other.short_surnames) > 1
                or self.short_surnames != other.short_surnames
            )
        ):
            return True
        if self.sur_max1_y > 0 and other.sur_max1_y > 0:
            for ay, asur in (
                (self.sur_min1_y, self.sur_min1_s),
                (self.sur_min2_y, self.sur_min2_s),
                (self.sur_max1_y, self.sur_max1_s),
                (self.sur_max2_y, self.sur_max2_s),
            ):
                if ay == 0:
                    continue
                omin = other.sur_min1_y if other.sur_min1_s != asur else other.sur_min2_y
                if omin > 0 and abs(ay - omin) >= 3:
                    return True
                omax = other.sur_max1_y if other.sur_max1_s != asur else other.sur_max2_y
                if omax > 0 and abs(ay - omax) >= 3:
                    return True
        if (
            self.short_nosur_max_year > 0
            and other.short_max_year > 0
            and max(
                abs(self.short_nosur_max_year - other.short_min_year),
                abs(other.short_max_year - self.short_nosur_min_year),
            )
            >= 5
        ):
            return True
        if (
            other.short_nosur_max_year > 0
            and self.short_max_year > 0
            and max(
                abs(other.short_nosur_max_year - self.short_min_year),
                abs(self.short_max_year - other.short_nosur_min_year),
            )
            >= 5
        ):
            return True
        return False


def _exact_evidence_keys(paper: Paper) -> FrozenSet[Tuple[str, str]]:
    """Exact work-evidence keys guaranteeing _shares_work_evidence(p1, p2) is True on overlap."""
    keys: List[Tuple[str, str]] = []
    if paper.doi:
        keys.append(("doi", paper.doi))
    if paper.pmid:
        keys.append(("pmid", paper.pmid))
    if paper.arxiv_id:
        keys.append(("arxiv_id", paper.arxiv_id))
    ab = paper.abstract_ngram_text
    if ab and len(ab) >= 200:
        keys.append(("abs200", ab[:200]))
    if paper.source_uris:
        for uri in paper.source_uris:
            keys.append(("uri", uri))
    return frozenset(keys) if keys else frozenset()


def _long_abstract_words(paper: Paper) -> Optional[FrozenSet[str]]:
    ab = paper.abstract_ngram_text
    if not ab or len(ab) < 200:
        return None
    words = frozenset(ab.split())
    return words if len(words) >= 25 else None


class _AbsWordsSummary:
    """Sound O(|W|) lower bound on pairwise long-abstract Jaccard >= 0.85 across a group."""

    __slots__ = ("common_words", "max_len")

    def __init__(self, words: FrozenSet[str]) -> None:
        self.common_words: FrozenSet[str] = words
        self.max_len: int = len(words)

    def add_words(self, words: Optional[FrozenSet[str]]) -> bool:
        if words is None:
            return False
        if not self.common_words.issubset(words):
            self.common_words = self.common_words & words
        if len(words) > self.max_len:
            self.max_len = len(words)
        return len(self.common_words) * 20 >= self.max_len * 17

    def merge_from(self, other: "_AbsWordsSummary") -> bool:
        if not self.common_words.issubset(other.common_words):
            self.common_words = self.common_words & other.common_words
        if other.max_len > self.max_len:
            self.max_len = other.max_len
        return len(self.common_words) * 20 >= self.max_len * 17

    def matches_words(self, words: Optional[FrozenSet[str]]) -> bool:
        if words is None:
            return False
        overlap = len(words & self.common_words)
        denom = len(words) + self.max_len - overlap
        return denom > 0 and (overlap / denom) >= 0.85

    def matches_summary(self, other: "_AbsWordsSummary") -> bool:
        overlap = len(self.common_words & other.common_words)
        denom = self.max_len + other.max_len - overlap
        return denom > 0 and (overlap / denom) >= 0.85


def _words_jaccard_ge_85(wa: FrozenSet[str], wb: FrozenSet[str]) -> bool:
    la, lb = len(wa), len(wb)
    if (la if la < lb else lb) * 20 < (lb if la < lb else la) * 17:
        return False
    inter = len(wa & wb)
    denom = la + lb - inter
    return denom > 0 and (inter / denom) >= 0.85


class _AbsBitsetTracker:
    """Bitset tracker for >=0.85 long-abstract exemptions across arbitrary subsets of an index."""

    __slots__ = ("has_abs_mask", "abs_ev", "by_words")

    def __init__(self) -> None:
        self.has_abs_mask: int = 0
        self.abs_ev: Optional[_AbsWordsSummary] = None
        self.by_words: Optional[Dict[FrozenSet[str], int]] = {}

    def add(self, idx: int, abs_words: Optional[FrozenSet[str]]) -> None:
        if abs_words is None:
            return
        bit = 1 << idx
        was_empty = self.has_abs_mask == 0
        self.has_abs_mask |= bit
        if was_empty:
            self.abs_ev = _AbsWordsSummary(abs_words)
        elif self.abs_ev is not None and not self.abs_ev.add_words(abs_words):
            self.abs_ev = None
        if self.by_words is not None:
            if abs_words in self.by_words:
                self.by_words[abs_words] |= bit
            elif len(self.by_words) < 64:
                self.by_words[abs_words] = bit
            else:
                self.by_words = None

    def merge_shifted(self, other: "_AbsBitsetTracker", shift: int) -> None:
        if not other.has_abs_mask:
            return
        was_empty = self.has_abs_mask == 0
        self.has_abs_mask |= other.has_abs_mask << shift
        if was_empty:
            if other.abs_ev is not None:
                c = _AbsWordsSummary(other.abs_ev.common_words)
                c.max_len = other.abs_ev.max_len
                self.abs_ev = c
            else:
                self.abs_ev = None
        elif self.abs_ev is not None:
            if other.abs_ev is None or not self.abs_ev.merge_from(other.abs_ev):
                self.abs_ev = None
        if self.by_words is not None:
            if other.by_words is None:
                self.by_words = None
            else:
                for w, omask in other.by_words.items():
                    shifted = omask << shift
                    if w in self.by_words:
                        self.by_words[w] |= shifted
                    elif len(self.by_words) < 64:
                        self.by_words[w] = shifted
                    else:
                        self.by_words = None
                        break

    def clear_matches(self, rem: int, abs_words: Optional[FrozenSet[str]]) -> int:
        if not rem or abs_words is None or not (rem & self.has_abs_mask):
            return rem
        if self.abs_ev is not None and self.abs_ev.matches_words(abs_words):
            return rem & ~self.has_abs_mask
        if self.by_words is not None:
            exact = self.by_words.get(abs_words)
            if exact:
                rem &= ~exact
                if not rem:
                    return 0
            for w, wmask in self.by_words.items():
                if (rem & wmask) and _words_jaccard_ge_85(abs_words, w):
                    rem &= ~wmask
                    if not rem:
                        return 0
        return rem


def _idxs_to_mask(idxs: List[int]) -> int:
    max_idx = max(idxs)
    buf = bytearray((max_idx >> 3) + 1)
    for i in idxs:
        buf[i >> 3] |= 1 << (i & 7)
    return int.from_bytes(buf, "little")


class _BitsetMap:
    """Two-tier exact bitset map (int / list[int] -> adaptive Python int bitmask) with linear memory."""

    __slots__ = ("small_pos", "multi_mask")

    def __init__(self) -> None:
        self.small_pos: Dict[Any, Union[int, List[int]]] = {}
        self.multi_mask: Dict[Any, int] = {}

    def add(self, key: Any, idx: int, total_count: int) -> None:
        mm = self.multi_mask
        if key in mm:
            mm[key] |= 1 << idx
            return
        sp = self.small_pos
        cur = sp.get(key)
        if cur is None:
            sp[key] = idx
        elif isinstance(cur, int):
            sp[key] = [cur, idx]
        else:
            cur.append(idx)
            if len(cur) >= max(16, total_count >> 5):
                mm[key] = _idxs_to_mask(cur)
                del sp[key]

    def get_mask(self, key: Any) -> int:
        mm = self.multi_mask
        m = mm.get(key)
        if m is not None:
            return m
        sp = self.small_pos
        cur = sp.get(key)
        if cur is None:
            return 0
        if isinstance(cur, int):
            return 1 << cur
        if len(cur) >= 16 and len(mm) < 4096:
            m = _idxs_to_mask(cur)
            mm[key] = m
            del sp[key]
            return m
        out = 0
        for i in cur:
            out |= 1 << i
        return out

    def cover_mask(self, keys: Iterable[Any], all_mask: int) -> int:
        covered = 0
        for k in keys:
            m = self.get_mask(k)
            if m:
                covered |= m
                if covered == all_mask:
                    return all_mask
        return covered

    def merge_shifted(self, other: "_BitsetMap", shift: int, new_total: int) -> None:
        mm = self.multi_mask
        sp = self.small_pos
        promote_thresh = max(16, new_total >> 5)
        for k, omask in other.multi_mask.items():
            shifted = omask << shift
            if k in mm:
                mm[k] |= shifted
            elif k in sp:
                cur = sp.pop(k)
                cur_mask = (1 << cur) if isinstance(cur, int) else _idxs_to_mask(cur)
                mm[k] = cur_mask | shifted
            else:
                mm[k] = shifted
        for k, ocur in other.small_pos.items():
            if isinstance(ocur, int):
                self.add(k, ocur + shift, new_total)
            else:
                shifted_list = [i + shift for i in ocur]
                if k in mm:
                    mm[k] |= _idxs_to_mask(shifted_list)
                elif k in sp:
                    cur = sp[k]
                    merged = ([cur] if isinstance(cur, int) else cur) + shifted_list
                    if len(merged) >= promote_thresh:
                        mm[k] = _idxs_to_mask(merged)
                        del sp[k]
                    else:
                        sp[k] = merged
                else:
                    if len(shifted_list) >= promote_thresh:
                        mm[k] = _idxs_to_mask(shifted_list)
                    else:
                        sp[k] = shifted_list


def _mask_has_hit(
    mask: int,
    pids: List[str],
    pid: str,
    dataset: PDData,
    require: Dict[str, int],
    seed_pid: Optional[int],
) -> bool:
    while mask:
        lsb = mask & -mask
        other_pid = pids[lsb.bit_length() - 1]
        mask ^= lsb
        if seed_pid is not None and require.get(other_pid) == seed_pid:
            continue
        if dataset.has_post_cluster_conflict(pid, other_pid):
            return True
    return False


class _PubBitsetIndex:
    """Exact bitset index for one strict publisher key: zero caps, zero eviction."""

    __slots__ = ("pids", "all_mask", "strict_mask", "sids", "ev_keys", "reprints", "no_yr_mask", "years", "abs_tracker")

    def __init__(self) -> None:
        self.pids: List[str] = []
        self.all_mask: int = 0
        self.strict_mask: int = 0
        self.sids = _BitsetMap()
        self.ev_keys = _BitsetMap()
        self.reprints = _BitsetMap()
        self.no_yr_mask: int = 0
        self.years = _BitsetMap()
        self.abs_tracker = _AbsBitsetTracker()

    def add_paper(
        self,
        pid: str,
        paper: Paper,
        sid: str,
        ev_keys: FrozenSet[Tuple[str, str]],
        abs_words: Optional[FrozenSet[str]],
    ) -> None:
        idx = len(self.pids)
        self.pids.append(pid)
        n = idx + 1
        bit = 1 << idx
        self.all_mask |= bit
        if _is_strict_publisher(paper):
            self.strict_mask |= bit
        self.sids.add(sid, idx, n)
        for k in ev_keys:
            self.ev_keys.add(k, idx, n)
        if paper.title and (sur := _surname(paper)):
            self.reprints.add((paper.title, sur), idx, n)
            if _short_title(paper):
                yr = _year(paper)
                if yr:
                    self.years.add(yr, idx, n)
                else:
                    self.no_yr_mask |= bit
        self.abs_tracker.add(idx, abs_words)

    @classmethod
    def from_by_sid(cls, by_sid: Dict[str, List[str]], dataset: PDData) -> "_PubBitsetIndex":
        out = cls()
        for sid, pids in by_sid.items():
            for pid in pids:
                p = dataset.papers[pid]
                out.add_paper(pid, p, sid, _exact_evidence_keys(p), _long_abstract_words(p))
        return out

    def merge_from(self, other: "_PubBitsetIndex") -> None:
        shift = len(self.pids)
        self.pids.extend(other.pids)
        n = len(self.pids)
        self.all_mask |= other.all_mask << shift
        self.strict_mask |= other.strict_mask << shift
        self.no_yr_mask |= other.no_yr_mask << shift
        self.sids.merge_shifted(other.sids, shift, n)
        self.ev_keys.merge_shifted(other.ev_keys, shift, n)
        self.reprints.merge_shifted(other.reprints, shift, n)
        self.years.merge_shifted(other.years, shift, n)
        self.abs_tracker.merge_shifted(other.abs_tracker, shift)

    def uncovered_mask(
        self,
        paper: Paper,
        sid: str,
        ev_keys: FrozenSet[Tuple[str, str]],
        abs_words: Optional[FrozenSet[str]],
    ) -> int:
        target = self.all_mask if _is_strict_publisher(paper) else self.strict_mask
        if not target:
            return 0
        covered = self.sids.get_mask(sid)
        if covered & target == target:
            return 0
        if ev_keys:
            covered |= self.ev_keys.cover_mask(ev_keys, self.all_mask)
            if covered & target == target:
                return 0
        if paper.title and (sur := _surname(paper)):
            rep = self.reprints.get_mask((paper.title, sur))
            if rep:
                if _short_title(paper) and (yr := _year(paper)):
                    yr_ok = self.no_yr_mask
                    for y in range(yr - 2, yr + 3):
                        yr_ok |= self.years.get_mask(y)
                    rep &= yr_ok
                covered |= rep
        return self.abs_tracker.clear_matches(target & ~covered, abs_words)


class _BoilerBitsetIndex:
    """Exact bitset index for boilerplate-titled records: zero signature caps."""

    __slots__ = (
        "pids",
        "all_mask",
        "ev_keys",
        "has_sur_mask",
        "surnames",
        "has_yr_mask",
        "years",
        "has_doi_mask",
        "doi_sufs",
        "has_pmid_mask",
        "pmids",
        "has_pdf_mask",
        "pdfs",
        "abs_tracker",
    )

    def __init__(self) -> None:
        self.pids: List[str] = []
        self.all_mask: int = 0
        self.ev_keys = _BitsetMap()
        self.has_sur_mask: int = 0
        self.surnames = _BitsetMap()
        self.has_yr_mask: int = 0
        self.years = _BitsetMap()
        self.has_doi_mask: int = 0
        self.doi_sufs = _BitsetMap()
        self.has_pmid_mask: int = 0
        self.pmids = _BitsetMap()
        self.has_pdf_mask: int = 0
        self.pdfs = _BitsetMap()
        self.abs_tracker = _AbsBitsetTracker()

    def add_paper(
        self,
        pid: str,
        paper: Paper,
        ev_keys: FrozenSet[Tuple[str, str]],
        abs_words: Optional[FrozenSet[str]],
    ) -> None:
        idx = len(self.pids)
        self.pids.append(pid)
        n = idx + 1
        bit = 1 << idx
        self.all_mask |= bit
        for k in ev_keys:
            self.ev_keys.add(k, idx, n)
        if sur := _surname(paper):
            self.has_sur_mask |= bit
            self.surnames.add(sur, idx, n)
        if yr := _year(paper):
            self.has_yr_mask |= bit
            self.years.add(yr, idx, n)
        if dsuf := _doi_suffix(paper):
            self.has_doi_mask |= bit
            self.doi_sufs.add(dsuf, idx, n)
        if paper.pmid:
            self.has_pmid_mask |= bit
            self.pmids.add(paper.pmid, idx, n)
        if paper.pdf_hash:
            self.has_pdf_mask |= bit
            self.pdfs.add(paper.pdf_hash, idx, n)
        self.abs_tracker.add(idx, abs_words)

    @classmethod
    def from_buckets(cls, by_pdf: Dict[Optional[str], _BoilerplateBucket], dataset: PDData) -> "_BoilerBitsetIndex":
        out = cls()
        for bucket in by_pdf.values():
            for pid in bucket.pids:
                p = dataset.papers[pid]
                out.add_paper(pid, p, _exact_evidence_keys(p), _long_abstract_words(p))
        return out

    def merge_from(self, other: "_BoilerBitsetIndex") -> None:
        shift = len(self.pids)
        self.pids.extend(other.pids)
        n = len(self.pids)
        self.all_mask |= other.all_mask << shift
        self.has_sur_mask |= other.has_sur_mask << shift
        self.has_yr_mask |= other.has_yr_mask << shift
        self.has_doi_mask |= other.has_doi_mask << shift
        self.has_pmid_mask |= other.has_pmid_mask << shift
        self.has_pdf_mask |= other.has_pdf_mask << shift
        self.ev_keys.merge_shifted(other.ev_keys, shift, n)
        self.surnames.merge_shifted(other.surnames, shift, n)
        self.years.merge_shifted(other.years, shift, n)
        self.doi_sufs.merge_shifted(other.doi_sufs, shift, n)
        self.pmids.merge_shifted(other.pmids, shift, n)
        self.pdfs.merge_shifted(other.pdfs, shift, n)
        self.abs_tracker.merge_shifted(other.abs_tracker, shift)

    def uncovered_disagrees_mask(
        self,
        paper: Paper,
        non_container_pdf: Optional[str],
        ev_keys: FrozenSet[Tuple[str, str]],
        abs_words: Optional[FrozenSet[str]],
    ) -> int:
        dis = 0
        sur = _surname(paper)
        if sur and self.has_sur_mask:
            dis |= self.has_sur_mask & ~self.surnames.get_mask(sur)
        yr = _year(paper)
        if yr and self.has_yr_mask:
            near = self.years.get_mask(yr - 1) | self.years.get_mask(yr) | self.years.get_mask(yr + 1)
            dis |= self.has_yr_mask & ~near
        dsuf = _doi_suffix(paper)
        if dsuf and self.has_doi_mask:
            dis |= self.has_doi_mask & ~self.doi_sufs.get_mask(dsuf)
        if paper.pmid and self.has_pmid_mask:
            dis |= self.has_pmid_mask & ~self.pmids.get_mask(paper.pmid)
        if paper.pdf_hash and self.has_pdf_mask:
            pm = self.has_pdf_mask & ~self.pdfs.get_mask(paper.pdf_hash)
            if sur and pm:
                pm &= ~self.surnames.get_mask(sur)
            dis |= pm
        if not dis:
            return 0
        if non_container_pdf and self.has_pdf_mask:
            dis &= ~self.pdfs.get_mask(non_container_pdf)
            if not dis:
                return 0
        if ev_keys:
            dis &= ~self.ev_keys.cover_mask(ev_keys, self.all_mask)
        return self.abs_tracker.clear_matches(dis, abs_words)


class _IdBitsetIndex:
    """Exact bitset index for corroborated DOI-suffix or PMID conflicts."""

    __slots__ = (
        "pids",
        "all_mask",
        "id_vals",
        "ev_keys",
        "has_sur_mask",
        "surnames",
        "short_mask",
        "has_yr_mask",
        "years",
        "abs_tracker",
    )

    def __init__(self) -> None:
        self.pids: List[str] = []
        self.all_mask: int = 0
        self.id_vals = _BitsetMap()
        self.ev_keys = _BitsetMap()
        self.has_sur_mask: int = 0
        self.surnames = _BitsetMap()
        self.short_mask: int = 0
        self.has_yr_mask: int = 0
        self.years = _BitsetMap()
        self.abs_tracker = _AbsBitsetTracker()

    def add_paper(
        self,
        pid: str,
        paper: Paper,
        id_val: str,
        ev_keys: FrozenSet[Tuple[str, str]],
        abs_words: Optional[FrozenSet[str]],
    ) -> None:
        idx = len(self.pids)
        self.pids.append(pid)
        n = idx + 1
        bit = 1 << idx
        self.all_mask |= bit
        self.id_vals.add(id_val, idx, n)
        for k in ev_keys:
            self.ev_keys.add(k, idx, n)
        if sur := _surname(paper):
            self.has_sur_mask |= bit
            self.surnames.add(sur, idx, n)
        if _short_title(paper):
            self.short_mask |= bit
        if yr := _year(paper):
            self.has_yr_mask |= bit
            self.years.add(yr, idx, n)
        self.abs_tracker.add(idx, abs_words)

    @classmethod
    def from_by_val(cls, by_val: Dict[str, List[str]], dataset: PDData) -> "_IdBitsetIndex":
        out = cls()
        for val, pids in by_val.items():
            for pid in pids:
                p = dataset.papers[pid]
                out.add_paper(pid, p, val, _exact_evidence_keys(p), _long_abstract_words(p))
        return out

    def merge_from(self, other: "_IdBitsetIndex") -> None:
        shift = len(self.pids)
        self.pids.extend(other.pids)
        n = len(self.pids)
        self.all_mask |= other.all_mask << shift
        self.has_sur_mask |= other.has_sur_mask << shift
        self.short_mask |= other.short_mask << shift
        self.has_yr_mask |= other.has_yr_mask << shift
        self.id_vals.merge_shifted(other.id_vals, shift, n)
        self.ev_keys.merge_shifted(other.ev_keys, shift, n)
        self.surnames.merge_shifted(other.surnames, shift, n)
        self.years.merge_shifted(other.years, shift, n)
        self.abs_tracker.merge_shifted(other.abs_tracker, shift)

    def uncovered_disagrees_mask(
        self,
        paper: Paper,
        id_val: str,
        ev_keys: FrozenSet[Tuple[str, str]],
        abs_words: Optional[FrozenSet[str]],
    ) -> int:
        diff_id = self.all_mask & ~self.id_vals.get_mask(id_val)
        if not diff_id:
            return 0
        sur = _surname(paper)
        yr = _year(paper)
        is_short = _short_title(paper)
        corrob = 0
        if sur and self.has_sur_mask:
            diff_sur = self.has_sur_mask & ~self.surnames.get_mask(sur)
            if diff_sur:
                if is_short:
                    corrob |= diff_sur & self.short_mask
                if yr and self.has_yr_mask:
                    near3 = 0
                    for y in range(yr - 2, yr + 3):
                        near3 |= self.years.get_mask(y)
                    corrob |= diff_sur & (self.has_yr_mask & ~near3)
        if is_short and yr and self.has_yr_mask:
            near5 = 0
            for y in range(yr - 4, yr + 5):
                near5 |= self.years.get_mask(y)
            far5_short = self.short_mask & (self.has_yr_mask & ~near5)
            if sur:
                far5_short &= ~self.has_sur_mask
            corrob |= far5_short
        dis = diff_id & corrob
        if not dis:
            return 0
        if ev_keys:
            dis &= ~self.ev_keys.cover_mask(ev_keys, self.all_mask)
        return self.abs_tracker.clear_matches(dis, abs_words)


class _HeaderBitsetIndex:
    """Exact bitset index for running-header conflicts on one title."""

    __slots__ = ("pids", "all_mask", "hashes", "surnames", "ev_keys", "abs_tracker")

    def __init__(self) -> None:
        self.pids: List[str] = []
        self.all_mask: int = 0
        self.hashes = _BitsetMap()
        self.surnames = _BitsetMap()
        self.ev_keys = _BitsetMap()
        self.abs_tracker = _AbsBitsetTracker()

    def add_paper(
        self,
        pid: str,
        paper: Paper,
        pdf_hash: str,
        ev_keys: FrozenSet[Tuple[str, str]],
        abs_words: Optional[FrozenSet[str]],
    ) -> None:
        idx = len(self.pids)
        self.pids.append(pid)
        n = idx + 1
        self.all_mask |= 1 << idx
        self.hashes.add(pdf_hash, idx, n)
        if sur := _surname(paper):
            self.surnames.add(sur, idx, n)
        for k in ev_keys:
            self.ev_keys.add(k, idx, n)
        self.abs_tracker.add(idx, abs_words)

    @classmethod
    def from_by_hash(cls, by_hash: Dict[str, List[str]], dataset: PDData) -> "_HeaderBitsetIndex":
        out = cls()
        for h, pids in by_hash.items():
            for pid in pids:
                p = dataset.papers[pid]
                out.add_paper(pid, p, h, _exact_evidence_keys(p), _long_abstract_words(p))
        return out

    def merge_from(self, other: "_HeaderBitsetIndex") -> None:
        shift = len(self.pids)
        self.pids.extend(other.pids)
        n = len(self.pids)
        self.all_mask |= other.all_mask << shift
        self.hashes.merge_shifted(other.hashes, shift, n)
        self.surnames.merge_shifted(other.surnames, shift, n)
        self.ev_keys.merge_shifted(other.ev_keys, shift, n)
        self.abs_tracker.merge_shifted(other.abs_tracker, shift)

    def uncovered_disagrees_mask(
        self,
        paper: Paper,
        pdf_hash: str,
        ev_keys: FrozenSet[Tuple[str, str]],
        abs_words: Optional[FrozenSet[str]],
    ) -> int:
        dis = self.all_mask & ~self.hashes.get_mask(pdf_hash)
        if not dis:
            return 0
        if sur := _surname(paper):
            dis &= ~self.surnames.get_mask(sur)
            if not dis:
                return 0
        if ev_keys:
            dis &= ~self.ev_keys.cover_mask(ev_keys, self.all_mask)
        return self.abs_tracker.clear_matches(dis, abs_words)


_KEY_COVER_MAX_MULTI = 512
_KEY_COVER_MAX_SEEN = 1024


class _KeyCoverIndex:
    """Exact bitset/posting index answering whether an incoming key set intersects every indexed paper's keys."""

    __slots__ = ("count", "all_mask", "small_pos", "multi_mask", "seen_sets")

    def __init__(self) -> None:
        self.count: int = 0
        self.all_mask: int = 0
        self.small_pos: Dict[Tuple[str, str], Union[int, List[int]]] = {}
        self.multi_mask: Dict[Tuple[str, str], int] = {}
        self.seen_sets: Optional[Set[FrozenSet[Tuple[str, str]]]] = set()

    @classmethod
    def from_single(cls, ks: FrozenSet[Tuple[str, str]]) -> "_KeyCoverIndex":
        kc = cls()
        kc.count = 1
        kc.all_mask = 1
        kc.small_pos = {k: 0 for k in ks}
        kc.seen_sets = {ks}
        return kc

    @classmethod
    def from_pair(cls, ks1: FrozenSet[Tuple[str, str]], ks2: FrozenSet[Tuple[str, str]]) -> Optional["_KeyCoverIndex"]:
        kc = cls.from_single(ks1)
        return kc if kc.add_keys(ks2) else None

    def copy(self) -> "_KeyCoverIndex":
        kc = _KeyCoverIndex()
        kc.count = self.count
        kc.all_mask = self.all_mask
        kc.small_pos = {k: (v if isinstance(v, int) else list(v)) for k, v in self.small_pos.items()}
        kc.multi_mask = dict(self.multi_mask)
        kc.seen_sets = set(self.seen_sets) if self.seen_sets is not None else None
        return kc

    @staticmethod
    def _idxs_to_mask(idxs: List[int]) -> int:
        max_idx = max(idxs)
        buf = bytearray((max_idx >> 3) + 1)
        for i in idxs:
            buf[i >> 3] |= 1 << (i & 7)
        return int.from_bytes(buf, "little")

    def add_keys(self, ks: FrozenSet[Tuple[str, str]]) -> bool:
        if not ks:
            return False
        if self.seen_sets is not None:
            if ks in self.seen_sets:
                return True
            if len(self.seen_sets) < _KEY_COVER_MAX_SEEN:
                self.seen_sets.add(ks)
            else:
                self.seen_sets = None
        idx = self.count
        self.count += 1
        self.all_mask = (self.all_mask << 1) | 1
        bit: Optional[int] = None
        mm = self.multi_mask
        sp = self.small_pos
        promote_thresh = max(16, self.count >> 6)
        for k in ks:
            if k in mm:
                if bit is None:
                    bit = 1 << idx
                mm[k] |= bit
            elif k in sp:
                cur = sp[k]
                if isinstance(cur, int):
                    sp[k] = [cur, idx]
                else:
                    cur.append(idx)
                    if len(cur) >= promote_thresh and len(mm) < _KEY_COVER_MAX_MULTI:
                        mm[k] = self._idxs_to_mask(cur)
                        del sp[k]
            else:
                sp[k] = idx
        return True

    def merge_from(self, other: "_KeyCoverIndex") -> bool:
        if other.seen_sets is not None:
            for ks in other.seen_sets:
                if not self.add_keys(ks):
                    return False
            return True
        shift = self.count
        self.count += other.count
        self.all_mask |= other.all_mask << shift
        self.seen_sets = None
        mm = self.multi_mask
        sp = self.small_pos
        promote_thresh = max(16, self.count >> 6)
        for k, omask in other.multi_mask.items():
            shifted = omask << shift
            if k in mm:
                mm[k] |= shifted
            elif k in sp:
                cur = sp.pop(k)
                cur_mask = (1 << cur) if isinstance(cur, int) else self._idxs_to_mask(cur)
                mm[k] = cur_mask | shifted
            else:
                mm[k] = shifted
        for k, ocur in other.small_pos.items():
            if isinstance(ocur, int):
                nidx = ocur + shift
                if k in mm:
                    mm[k] |= 1 << nidx
                elif k in sp:
                    cur = sp[k]
                    if isinstance(cur, int):
                        sp[k] = [cur, nidx]
                    else:
                        cur.append(nidx)
                        if len(cur) >= promote_thresh and len(mm) < _KEY_COVER_MAX_MULTI:
                            mm[k] = self._idxs_to_mask(cur)
                            del sp[k]
                else:
                    sp[k] = nidx
            else:
                shifted_list = [i + shift for i in ocur]
                if k in mm:
                    mm[k] |= self._idxs_to_mask(shifted_list)
                elif k in sp:
                    cur = sp[k]
                    merged = ([cur] if isinstance(cur, int) else cur) + shifted_list
                    if len(merged) >= promote_thresh and len(mm) < _KEY_COVER_MAX_MULTI:
                        mm[k] = self._idxs_to_mask(merged)
                        del sp[k]
                    else:
                        sp[k] = merged
                else:
                    if len(shifted_list) >= promote_thresh and len(mm) < _KEY_COVER_MAX_MULTI:
                        mm[k] = self._idxs_to_mask(shifted_list)
                    else:
                        sp[k] = shifted_list
        return True

    def covers(self, ks: FrozenSet[Tuple[str, str]]) -> bool:
        if not ks:
            return False
        covered = 0
        all_mask = self.all_mask
        mm = self.multi_mask
        sp = self.small_pos
        for k in ks:
            m = mm.get(k)
            if m is not None:
                covered |= m
                if covered == all_mask:
                    return True
            else:
                cur = sp.get(k)
                if cur is not None:
                    if isinstance(cur, int):
                        covered |= 1 << cur
                    else:
                        for idx in cur:
                            covered |= 1 << idx
                    if covered == all_mask:
                        return True
        return covered == all_mask


class _BucketEvidence:
    """Exact work-evidence keys (intersection + lazy bitset cover) and long-abstract word summary for one bucket."""

    __slots__ = ("keys", "key_cover", "abs_summary")

    def __init__(
        self,
        keys: Optional[FrozenSet[Tuple[str, str]]],
        abs_summary: Optional[_AbsWordsSummary],
        key_cover: Optional[_KeyCoverIndex] = None,
    ) -> None:
        self.keys = keys
        self.key_cover = key_cover
        self.abs_summary = abs_summary

    @classmethod
    def from_paper(
        cls, ev_keys: FrozenSet[Tuple[str, str]], abs_words: Optional[FrozenSet[str]]
    ) -> Optional["_BucketEvidence"]:
        k = ev_keys if ev_keys else None
        a = _AbsWordsSummary(abs_words) if abs_words is not None else None
        return cls(k, a) if (k is not None or a is not None) else None

    def copy(self) -> "_BucketEvidence":
        a = _AbsWordsSummary(self.abs_summary.common_words) if self.abs_summary is not None else None
        if a is not None and self.abs_summary is not None:
            a.max_len = self.abs_summary.max_len
        kc = self.key_cover.copy() if self.key_cover is not None else None
        return _BucketEvidence(self.keys, a, kc)

    def add_paper(self, ev_keys: FrozenSet[Tuple[str, str]], abs_words: Optional[FrozenSet[str]]) -> bool:
        if self.keys is not None or self.key_cover is not None:
            if not ev_keys:
                self.keys = None
                self.key_cover = None
            elif self.key_cover is None:
                assert self.keys is not None
                if not self.keys.issubset(ev_keys):
                    self.key_cover = _KeyCoverIndex.from_pair(self.keys, ev_keys)
                    self.keys = (self.keys & ev_keys) or None
            else:
                if not self.key_cover.add_keys(ev_keys):
                    self.key_cover = None
                if self.keys is not None and not self.keys.issubset(ev_keys):
                    self.keys = (self.keys & ev_keys) or None
        if self.abs_summary is not None and not self.abs_summary.add_words(abs_words):
            self.abs_summary = None
        return self.keys is not None or self.key_cover is not None or self.abs_summary is not None

    def merge_from(self, other: Optional["_BucketEvidence"]) -> bool:
        if other is None:
            self.keys = None
            self.key_cover = None
            self.abs_summary = None
            return False
        if self.keys is not None or self.key_cover is not None:
            if other.keys is None and other.key_cover is None:
                self.keys = None
                self.key_cover = None
            elif self.key_cover is None and other.key_cover is None:
                assert self.keys is not None and other.keys is not None
                if self.keys.issubset(other.keys):
                    pass
                elif other.keys.issubset(self.keys):
                    self.keys = other.keys
                else:
                    self.key_cover = _KeyCoverIndex.from_pair(self.keys, other.keys)
                    self.keys = (self.keys & other.keys) or None
            else:
                if self.key_cover is None:
                    assert self.keys is not None
                    self.key_cover = _KeyCoverIndex.from_single(self.keys)
                if other.key_cover is None:
                    assert other.keys is not None
                    if not self.key_cover.add_keys(other.keys):
                        self.key_cover = None
                else:
                    if not self.key_cover.merge_from(other.key_cover):
                        self.key_cover = None
                if self.keys is not None:
                    if other.keys is not None:
                        if not self.keys.issubset(other.keys):
                            self.keys = (self.keys & other.keys) or None
                    else:
                        self.keys = None
        if self.abs_summary is not None:
            if other.abs_summary is None or not self.abs_summary.merge_from(other.abs_summary):
                self.abs_summary = None
        return self.keys is not None or self.key_cover is not None or self.abs_summary is not None

    def exempts_paper(self, ev_keys: FrozenSet[Tuple[str, str]], abs_words: Optional[FrozenSet[str]]) -> bool:
        if self.keys is not None and not self.keys.isdisjoint(ev_keys):
            return True
        if self.key_cover is not None and self.key_cover.covers(ev_keys):
            return True
        if self.abs_summary is not None and self.abs_summary.matches_words(abs_words):
            return True
        return False

    def exempts_bucket(self, other: Optional["_BucketEvidence"]) -> bool:
        if other is None:
            return False
        if self.keys is not None and other.keys is not None and not self.keys.isdisjoint(other.keys):
            return True
        if self.key_cover is not None:
            if other.keys is not None and self.key_cover.covers(other.keys):
                return True
            if (
                other.key_cover is not None
                and other.key_cover.seen_sets is not None
                and len(other.key_cover.seen_sets) <= 16
                and all(self.key_cover.covers(ks) for ks in other.key_cover.seen_sets)
            ):
                return True
        if other.key_cover is not None:
            if self.keys is not None and other.key_cover.covers(self.keys):
                return True
            if (
                self.key_cover is not None
                and self.key_cover.seen_sets is not None
                and len(self.key_cover.seen_sets) <= 16
                and all(other.key_cover.covers(ks) for ks in self.key_cover.seen_sets)
            ):
                return True
        if (
            self.abs_summary is not None
            and other.abs_summary is not None
            and self.abs_summary.matches_summary(other.abs_summary)
        ):
            return True
        return False


class _GroupConflictIndex:
    """Per-cluster O(1) conflict-screening index with lazy slots so inert singletons stay tiny."""

    __slots__ = (
        "size",
        "single_pid",
        "work_ids",
        "group_ev",
        "pub_by_key",
        "pub_ev",
        "pub_bitsets",
        "strict_pub_keys",
        "doi_by_suffix",
        "doi_meta",
        "doi_ev",
        "doi_bitset",
        "pmid_by_val",
        "pmid_meta",
        "pmid_ev",
        "pmid_bitset",
        "headers_by_title",
        "header_ev",
        "header_bitsets",
        "notices",
        "notice_ev",
        "non_notices",
        "non_notice_ev",
        "boiler_by_pdf",
        "boiler_all",
        "boiler_bitset",
    )

    def __init__(self) -> None:
        self.size: int = 0
        self.single_pid: Optional[str] = None
        self.work_ids: Optional[Set[Tuple[str, str]]] = None
        self.group_ev: Optional[_BucketEvidence] = None
        self.pub_by_key: Optional[Dict[str, Dict[str, List[str]]]] = None
        self.pub_ev: Optional[Dict[str, Optional[_BucketEvidence]]] = None
        self.pub_bitsets: Optional[Dict[str, _PubBitsetIndex]] = None
        self.strict_pub_keys: Optional[Set[str]] = None
        self.doi_by_suffix: Optional[Dict[str, List[str]]] = None
        self.doi_meta: Optional[_IdCorroborationMeta] = None
        self.doi_ev: Optional[_BucketEvidence] = None
        self.doi_bitset: Optional[_IdBitsetIndex] = None
        self.pmid_by_val: Optional[Dict[str, List[str]]] = None
        self.pmid_meta: Optional[_IdCorroborationMeta] = None
        self.pmid_ev: Optional[_BucketEvidence] = None
        self.pmid_bitset: Optional[_IdBitsetIndex] = None
        self.headers_by_title: Optional[Dict[str, Dict[str, List[str]]]] = None
        self.header_ev: Optional[Dict[str, Optional[_BucketEvidence]]] = None
        self.header_bitsets: Optional[Dict[str, _HeaderBitsetIndex]] = None
        self.notices: Optional[List[str]] = None
        self.notice_ev: Optional[_BucketEvidence] = None
        self.non_notices: Optional[List[str]] = None
        self.non_notice_ev: Optional[_BucketEvidence] = None
        self.boiler_by_pdf: Optional[Dict[Optional[str], _BoilerplateBucket]] = None
        self.boiler_all: Optional[_BoilerplateBucket] = None
        self.boiler_bitset: Optional[_BoilerBitsetIndex] = None

    def all_pids(self) -> List[str]:
        if self.notices and self.non_notices:
            return self.notices + self.non_notices
        if self.notices:
            return list(self.notices)
        if self.non_notices:
            return list(self.non_notices)
        return []

    def add(self, pid: str, dataset: PDData) -> None:
        paper = dataset.papers[pid]
        was_empty = self.size == 0
        self.single_pid = pid if was_empty else None
        self.size += 1

        ev_computed = False
        ev_keys: FrozenSet[Tuple[str, str]] = frozenset()
        abs_words: Optional[FrozenSet[str]] = None

        def _get_ev() -> Tuple[FrozenSet[Tuple[str, str]], Optional[FrozenSet[str]]]:
            nonlocal ev_computed, ev_keys, abs_words
            if not ev_computed:
                ev_keys = _exact_evidence_keys(paper)
                abs_words = _long_abstract_words(paper)
                ev_computed = True
            return ev_keys, abs_words

        if was_empty:
            ek, aw = _get_ev()
            self.group_ev = _BucketEvidence.from_paper(ek, aw)
        elif self.group_ev is not None:
            ek, aw = _get_ev()
            if not self.group_ev.add_paper(ek, aw):
                self.group_ev = None

        if paper.doi or paper.pmid or paper.arxiv_id:
            if self.work_ids is None:
                self.work_ids = set()
            if paper.doi:
                self.work_ids.add(("doi", paper.doi))
            if paper.pmid:
                self.work_ids.add(("pmid", paper.pmid))
                if self.pmid_by_val is None:
                    self.pmid_by_val = {}
                    self.pmid_meta = _IdCorroborationMeta()
                    ek, aw = _get_ev()
                    self.pmid_ev = _BucketEvidence.from_paper(ek, aw)
                elif self.pmid_ev is not None:
                    ek, aw = _get_ev()
                    if not self.pmid_ev.add_paper(ek, aw):
                        self.pmid_ev = None
                self.pmid_by_val.setdefault(paper.pmid, []).append(pid)
                assert self.pmid_meta is not None
                self.pmid_meta.add(paper)
                if self.pmid_bitset is not None:
                    ek, aw = _get_ev()
                    self.pmid_bitset.add_paper(pid, paper, paper.pmid, ek, aw)
            if paper.arxiv_id:
                self.work_ids.add(("arxiv_id", paper.arxiv_id))
        if paper.allow_merge_distinct_ids is not True and isinstance(paper.source_id, str):
            sid = paper.source_id.strip()
            if sid:
                key = source_key(paper.source)
                if key:
                    if self.pub_by_key is None:
                        self.pub_by_key = {}
                        self.pub_ev = {}
                    assert self.pub_ev is not None
                    is_new_pub = key not in self.pub_by_key
                    by_sid = self.pub_by_key.setdefault(key, {})
                    by_sid.setdefault(sid, []).append(pid)
                    if is_new_pub:
                        ek, aw = _get_ev()
                        self.pub_ev[key] = _BucketEvidence.from_paper(ek, aw)
                    else:
                        cur_pev = self.pub_ev[key]
                        if cur_pev is not None:
                            ek, aw = _get_ev()
                            if not cur_pev.add_paper(ek, aw):
                                self.pub_ev[key] = None
                    if self.pub_bitsets is not None and key in self.pub_bitsets:
                        ek, aw = _get_ev()
                        self.pub_bitsets[key].add_paper(pid, paper, sid, ek, aw)
                    if _is_strict_publisher(paper):
                        if self.strict_pub_keys is None:
                            self.strict_pub_keys = set()
                        self.strict_pub_keys.add(key)
        dsuf = _doi_suffix(paper)
        if dsuf is not None:
            if self.doi_by_suffix is None:
                self.doi_by_suffix = {}
                self.doi_meta = _IdCorroborationMeta()
                ek, aw = _get_ev()
                self.doi_ev = _BucketEvidence.from_paper(ek, aw)
            elif self.doi_ev is not None:
                ek, aw = _get_ev()
                if not self.doi_ev.add_paper(ek, aw):
                    self.doi_ev = None
            self.doi_by_suffix.setdefault(dsuf, []).append(pid)
            assert self.doi_meta is not None
            self.doi_meta.add(paper)
            if self.doi_bitset is not None:
                ek, aw = _get_ev()
                self.doi_bitset.add_paper(pid, paper, dsuf, ek, aw)
        if pid in dataset.running_headers and paper.title and paper.pdf_hash:
            if self.headers_by_title is None:
                self.headers_by_title = {}
                self.header_ev = {}
            assert self.header_ev is not None
            is_new_hdr = paper.title not in self.headers_by_title
            self.headers_by_title.setdefault(paper.title, {}).setdefault(paper.pdf_hash, []).append(pid)
            if is_new_hdr:
                ek, aw = _get_ev()
                self.header_ev[paper.title] = _BucketEvidence.from_paper(ek, aw)
            else:
                cur_hev = self.header_ev[paper.title]
                if cur_hev is not None:
                    ek, aw = _get_ev()
                    if not cur_hev.add_paper(ek, aw):
                        self.header_ev[paper.title] = None
            if self.header_bitsets is not None and paper.title in self.header_bitsets:
                ek, aw = _get_ev()
                self.header_bitsets[paper.title].add_paper(pid, paper, paper.pdf_hash, ek, aw)
        if pid in dataset.correction_notices:
            if self.notices is None:
                self.notices = []
                ek, aw = _get_ev()
                self.notice_ev = _BucketEvidence.from_paper(ek, aw)
            elif self.notice_ev is not None:
                ek, aw = _get_ev()
                if not self.notice_ev.add_paper(ek, aw):
                    self.notice_ev = None
            self.notices.append(pid)
        else:
            if self.non_notices is None:
                self.non_notices = []
                ek, aw = _get_ev()
                self.non_notice_ev = _BucketEvidence.from_paper(ek, aw)
            elif self.non_notice_ev is not None:
                ek, aw = _get_ev()
                if not self.non_notice_ev.add_paper(ek, aw):
                    self.non_notice_ev = None
            self.non_notices.append(pid)
        if _is_boilerplate_title(paper.title):
            if self.boiler_by_pdf is None:
                self.boiler_by_pdf = {}
                self.boiler_all = _BoilerplateBucket()
            assert self.boiler_all is not None
            pdf_key = paper.pdf_hash if paper.pdf_hash and paper.pdf_hash not in dataset.multi_doi_pdf_hashes else None
            bucket = self.boiler_by_pdf.get(pdf_key)
            if bucket is None:
                bucket = _BoilerplateBucket()
                self.boiler_by_pdf[pdf_key] = bucket
            if (
                bucket.count == 0
                or bucket.ev is not None
                or self.boiler_all.count == 0
                or self.boiler_all.ev is not None
                or self.boiler_bitset is not None
            ):
                ek, aw = _get_ev()
                bucket.add(pid, paper, ek, aw)
                self.boiler_all.add(pid, paper, ek, aw, track_pid=False)
                if self.boiler_bitset is not None:
                    self.boiler_bitset.add_paper(pid, paper, ek, aw)
            else:
                bucket.add(pid, paper)
                self.boiler_all.add(pid, paper, track_pid=False)

    def _get_pub_bitset(self, key: str, dataset: PDData) -> _PubBitsetIndex:
        if self.pub_bitsets is None:
            self.pub_bitsets = {}
        pidx = self.pub_bitsets.get(key)
        if pidx is None:
            assert self.pub_by_key is not None
            pidx = _PubBitsetIndex.from_by_sid(self.pub_by_key[key], dataset)
            self.pub_bitsets[key] = pidx
        return pidx

    def _get_boiler_bitset(self, dataset: PDData) -> _BoilerBitsetIndex:
        if self.boiler_bitset is None:
            assert self.boiler_by_pdf is not None
            self.boiler_bitset = _BoilerBitsetIndex.from_buckets(self.boiler_by_pdf, dataset)
        return self.boiler_bitset

    def _get_doi_bitset(self, dataset: PDData) -> _IdBitsetIndex:
        if self.doi_bitset is None:
            assert self.doi_by_suffix is not None
            self.doi_bitset = _IdBitsetIndex.from_by_val(self.doi_by_suffix, dataset)
        return self.doi_bitset

    def _get_pmid_bitset(self, dataset: PDData) -> _IdBitsetIndex:
        if self.pmid_bitset is None:
            assert self.pmid_by_val is not None
            self.pmid_bitset = _IdBitsetIndex.from_by_val(self.pmid_by_val, dataset)
        return self.pmid_bitset

    def _get_header_bitset(self, title: str, dataset: PDData) -> _HeaderBitsetIndex:
        if self.header_bitsets is None:
            self.header_bitsets = {}
        hidx = self.header_bitsets.get(title)
        if hidx is None:
            assert self.headers_by_title is not None
            hidx = _HeaderBitsetIndex.from_by_hash(self.headers_by_title[title], dataset)
            self.header_bitsets[title] = hidx
        return hidx

    def merge_from(self, other: "_GroupConflictIndex", dataset: Optional[PDData] = None) -> None:
        if self.size == 0:
            self.group_ev = other.group_ev.copy() if other.group_ev is not None else None
        elif self.group_ev is not None and not self.group_ev.merge_from(other.group_ev):
            self.group_ev = None
        self.size += other.size
        self.single_pid = None
        if other.work_ids:
            if self.work_ids is None:
                self.work_ids = set(other.work_ids)
            else:
                self.work_ids |= other.work_ids
        if other.pub_by_key:
            if self.pub_by_key is None:
                self.pub_by_key = other.pub_by_key
                self.pub_ev = other.pub_ev
                self.pub_bitsets = other.pub_bitsets
            else:
                assert self.pub_ev is not None and other.pub_ev is not None
                for key, oth_by_sid in other.pub_by_key.items():
                    if key not in self.pub_by_key:
                        self.pub_by_key[key] = oth_by_sid
                        self.pub_ev[key] = other.pub_ev.get(key)
                        if other.pub_bitsets is not None and key in other.pub_bitsets:
                            if self.pub_bitsets is None:
                                self.pub_bitsets = {}
                            self.pub_bitsets[key] = other.pub_bitsets[key]
                    else:
                        dest_by_sid = self.pub_by_key[key]
                        if self.pub_bitsets is not None and key in self.pub_bitsets:
                            dest_pidx = self.pub_bitsets[key]
                            if other.pub_bitsets is not None and key in other.pub_bitsets:
                                dest_pidx.merge_from(other.pub_bitsets[key])
                            elif dataset is not None:
                                for sid, pids in oth_by_sid.items():
                                    for pid in pids:
                                        p = dataset.papers[pid]
                                        dest_pidx.add_paper(
                                            pid, p, sid, _exact_evidence_keys(p), _long_abstract_words(p)
                                        )
                            else:
                                del self.pub_bitsets[key]
                        for sid, pids in oth_by_sid.items():
                            if sid not in dest_by_sid:
                                dest_by_sid[sid] = pids
                            else:
                                dest_by_sid[sid].extend(pids)
                        cur_pev = self.pub_ev[key]
                        if cur_pev is not None and not cur_pev.merge_from(other.pub_ev.get(key)):
                            self.pub_ev[key] = None
        if other.strict_pub_keys:
            if self.strict_pub_keys is None:
                self.strict_pub_keys = set(other.strict_pub_keys)
            else:
                self.strict_pub_keys |= other.strict_pub_keys
        if other.doi_by_suffix:
            assert other.doi_meta is not None
            if self.doi_by_suffix is None:
                self.doi_by_suffix = other.doi_by_suffix
                self.doi_meta = other.doi_meta
                self.doi_ev = other.doi_ev
                self.doi_bitset = other.doi_bitset
            else:
                assert self.doi_meta is not None
                if self.doi_bitset is not None:
                    if other.doi_bitset is not None:
                        self.doi_bitset.merge_from(other.doi_bitset)
                    elif dataset is not None:
                        for suf, pids in other.doi_by_suffix.items():
                            for pid in pids:
                                p = dataset.papers[pid]
                                self.doi_bitset.add_paper(pid, p, suf, _exact_evidence_keys(p), _long_abstract_words(p))
                    else:
                        self.doi_bitset = None
                for suf, pids in other.doi_by_suffix.items():
                    self.doi_by_suffix.setdefault(suf, []).extend(pids)
                self.doi_meta.merge_from(other.doi_meta)
                if self.doi_ev is not None and not self.doi_ev.merge_from(other.doi_ev):
                    self.doi_ev = None
        if other.pmid_by_val:
            assert other.pmid_meta is not None
            if self.pmid_by_val is None:
                self.pmid_by_val = other.pmid_by_val
                self.pmid_meta = other.pmid_meta
                self.pmid_ev = other.pmid_ev
                self.pmid_bitset = other.pmid_bitset
            else:
                assert self.pmid_meta is not None
                if self.pmid_bitset is not None:
                    if other.pmid_bitset is not None:
                        self.pmid_bitset.merge_from(other.pmid_bitset)
                    elif dataset is not None:
                        for pm, pids in other.pmid_by_val.items():
                            for pid in pids:
                                p = dataset.papers[pid]
                                self.pmid_bitset.add_paper(pid, p, pm, _exact_evidence_keys(p), _long_abstract_words(p))
                    else:
                        self.pmid_bitset = None
                for pm, pids in other.pmid_by_val.items():
                    self.pmid_by_val.setdefault(pm, []).extend(pids)
                self.pmid_meta.merge_from(other.pmid_meta)
                if self.pmid_ev is not None and not self.pmid_ev.merge_from(other.pmid_ev):
                    self.pmid_ev = None
        if other.headers_by_title:
            if self.headers_by_title is None:
                self.headers_by_title = other.headers_by_title
                self.header_ev = other.header_ev
                self.header_bitsets = other.header_bitsets
            else:
                assert self.header_ev is not None and other.header_ev is not None
                for title, by_hash in other.headers_by_title.items():
                    is_new_hdr = title not in self.headers_by_title
                    if is_new_hdr:
                        self.headers_by_title[title] = by_hash
                        self.header_ev[title] = other.header_ev.get(title)
                        if other.header_bitsets is not None and title in other.header_bitsets:
                            if self.header_bitsets is None:
                                self.header_bitsets = {}
                            self.header_bitsets[title] = other.header_bitsets[title]
                    else:
                        if self.header_bitsets is not None and title in self.header_bitsets:
                            dest_hidx = self.header_bitsets[title]
                            if other.header_bitsets is not None and title in other.header_bitsets:
                                dest_hidx.merge_from(other.header_bitsets[title])
                            elif dataset is not None:
                                for h, pids in by_hash.items():
                                    for pid in pids:
                                        p = dataset.papers[pid]
                                        dest_hidx.add_paper(pid, p, h, _exact_evidence_keys(p), _long_abstract_words(p))
                            else:
                                del self.header_bitsets[title]
                        dest = self.headers_by_title[title]
                        for h, pids in by_hash.items():
                            dest.setdefault(h, []).extend(pids)
                        cur_hev = self.header_ev[title]
                        if cur_hev is not None and not cur_hev.merge_from(other.header_ev.get(title)):
                            self.header_ev[title] = None
        if other.notices:
            if self.notices is None:
                self.notices = other.notices
                self.notice_ev = other.notice_ev
            else:
                self.notices.extend(other.notices)
                if self.notice_ev is not None and not self.notice_ev.merge_from(other.notice_ev):
                    self.notice_ev = None
        if other.non_notices:
            if self.non_notices is None:
                self.non_notices = other.non_notices
                self.non_notice_ev = other.non_notice_ev
            else:
                self.non_notices.extend(other.non_notices)
                if self.non_notice_ev is not None and not self.non_notice_ev.merge_from(other.non_notice_ev):
                    self.non_notice_ev = None
        if other.boiler_by_pdf:
            assert other.boiler_all is not None
            if self.boiler_by_pdf is None:
                self.boiler_by_pdf = other.boiler_by_pdf
                self.boiler_all = other.boiler_all
                self.boiler_bitset = other.boiler_bitset
            else:
                assert self.boiler_all is not None
                if self.boiler_bitset is not None:
                    if other.boiler_bitset is not None:
                        self.boiler_bitset.merge_from(other.boiler_bitset)
                    elif dataset is not None:
                        for bucket in other.boiler_by_pdf.values():
                            for pid in bucket.pids:
                                p = dataset.papers[pid]
                                self.boiler_bitset.add_paper(pid, p, _exact_evidence_keys(p), _long_abstract_words(p))
                    else:
                        self.boiler_bitset = None
                self.boiler_all.merge_from(other.boiler_all, track_pids=False)
                for pdf_key, bucket in other.boiler_by_pdf.items():
                    dest_bucket = self.boiler_by_pdf.get(pdf_key)
                    if dest_bucket is None:
                        self.boiler_by_pdf[pdf_key] = bucket
                    else:
                        dest_bucket.merge_from(bucket)

    def shares_direct_work_id(self, paper: Paper) -> bool:
        if not self.work_ids:
            return False
        if paper.doi and ("doi", paper.doi) in self.work_ids:
            return True
        if paper.pmid and ("pmid", paper.pmid) in self.work_ids:
            return True
        if paper.arxiv_id and ("arxiv_id", paper.arxiv_id) in self.work_ids:
            return True
        return False

    def conflicts_with_paper(self, pid: str, dataset: PDData, *, ignore_cluster_seeds: bool = True) -> bool:
        paper = dataset.papers[pid]
        ev_computed = False
        ev_keys: FrozenSet[Tuple[str, str]] = frozenset()
        abs_words: Optional[FrozenSet[str]] = None

        def _ensure_ev() -> None:
            nonlocal ev_computed, ev_keys, abs_words
            if not ev_computed:
                ev_keys = _exact_evidence_keys(paper)
                abs_words = _long_abstract_words(paper)
                ev_computed = True

        def _exempt_by(bev: Optional[_BucketEvidence]) -> bool:
            if bev is None:
                return False
            _ensure_ev()
            return bev.exempts_paper(ev_keys, abs_words)

        if _exempt_by(self.group_ev):
            return False
        require = {} if ignore_cluster_seeds else dataset.cluster_seeds_require
        seed_pid = require.get(pid)

        def _has_hit(candidates: List[str]) -> bool:
            for other_pid in candidates:
                if seed_pid is not None and require.get(other_pid) == seed_pid:
                    continue
                if dataset.has_post_cluster_conflict(pid, other_pid):
                    return True
            return False

        if pid in dataset.correction_notices:
            if self.non_notices and not _exempt_by(self.non_notice_ev) and _has_hit(self.non_notices):
                return True
        elif self.notices and not _exempt_by(self.notice_ev) and _has_hit(self.notices):
            return True

        if self.pub_by_key and paper.allow_merge_distinct_ids is not True and isinstance(paper.source_id, str):
            sid = paper.source_id.strip()
            if sid:
                key = source_key(paper.source)
                if (
                    key
                    and key in self.pub_by_key
                    and (
                        _is_strict_publisher(paper)
                        or (self.strict_pub_keys is not None and key in self.strict_pub_keys)
                    )
                ):
                    by_sid = self.pub_by_key[key]
                    if len(by_sid) > 1 or sid not in by_sid:
                        pev = self.pub_ev.get(key) if self.pub_ev is not None else None
                        if not _exempt_by(pev):
                            if len(by_sid) == 1:
                                only_pids = next(iter(by_sid.values()))
                                if len(only_pids) == 1:
                                    if _has_hit(only_pids):
                                        return True
                                else:
                                    _ensure_ev()
                                    pidx = self._get_pub_bitset(key, dataset)
                                    unc = pidx.uncovered_mask(paper, sid, ev_keys, abs_words)
                                    if unc and _mask_has_hit(unc, pidx.pids, pid, dataset, require, seed_pid):
                                        return True
                            else:
                                _ensure_ev()
                                pidx = self._get_pub_bitset(key, dataset)
                                unc = pidx.uncovered_mask(paper, sid, ev_keys, abs_words)
                                if unc and _mask_has_hit(unc, pidx.pids, pid, dataset, require, seed_pid):
                                    return True

        dsuf = _doi_suffix(paper)
        if (
            dsuf is not None
            and self.doi_by_suffix
            and self.doi_meta is not None
            and (len(self.doi_by_suffix) > 1 or dsuf not in self.doi_by_suffix)
            and self.doi_meta.can_corroborate_paper(paper)
            and not _exempt_by(self.doi_ev)
        ):
            if len(self.doi_by_suffix) == 1 and len(next(iter(self.doi_by_suffix.values()))) == 1:
                if _has_hit(next(iter(self.doi_by_suffix.values()))):
                    return True
            else:
                _ensure_ev()
                didx = self._get_doi_bitset(dataset)
                unc = didx.uncovered_disagrees_mask(paper, dsuf, ev_keys, abs_words)
                if unc and _mask_has_hit(unc, didx.pids, pid, dataset, require, seed_pid):
                    return True

        if (
            paper.pmid
            and self.pmid_by_val
            and self.pmid_meta is not None
            and (len(self.pmid_by_val) > 1 or paper.pmid not in self.pmid_by_val)
            and self.pmid_meta.can_corroborate_paper(paper)
            and not _exempt_by(self.pmid_ev)
        ):
            if len(self.pmid_by_val) == 1 and len(next(iter(self.pmid_by_val.values()))) == 1:
                if _has_hit(next(iter(self.pmid_by_val.values()))):
                    return True
            else:
                _ensure_ev()
                midx = self._get_pmid_bitset(dataset)
                unc = midx.uncovered_disagrees_mask(paper, paper.pmid, ev_keys, abs_words)
                if unc and _mask_has_hit(unc, midx.pids, pid, dataset, require, seed_pid):
                    return True

        if self.headers_by_title and pid in dataset.running_headers and paper.title and paper.pdf_hash:
            by_hash = self.headers_by_title.get(paper.title)
            if (
                by_hash
                and (len(by_hash) > 1 or paper.pdf_hash not in by_hash)
                and not _exempt_by(self.header_ev.get(paper.title) if self.header_ev else None)
            ):
                if len(by_hash) == 1 and len(next(iter(by_hash.values()))) == 1:
                    if _has_hit(next(iter(by_hash.values()))):
                        return True
                else:
                    _ensure_ev()
                    hidx = self._get_header_bitset(paper.title, dataset)
                    unc = hidx.uncovered_disagrees_mask(paper, paper.pdf_hash, ev_keys, abs_words)
                    if unc and _mask_has_hit(unc, hidx.pids, pid, dataset, require, seed_pid):
                        return True

        if (
            self.boiler_by_pdf
            and self.boiler_all is not None
            and _is_boilerplate_title(paper.title)
            and self.boiler_all.can_conflict_with_paper(paper)
            and not _exempt_by(self.boiler_all.ev)
        ):
            my_pdf = paper.pdf_hash if paper.pdf_hash and paper.pdf_hash not in dataset.multi_doi_pdf_hashes else None
            if self.boiler_all.count == 1:
                only_pdf, only_bucket = next(iter(self.boiler_by_pdf.items()))
                if (my_pdf is None or only_pdf != my_pdf) and _has_hit(only_bucket.pids):
                    return True
            else:
                _ensure_ev()
                bidx = self._get_boiler_bitset(dataset)
                unc = bidx.uncovered_disagrees_mask(paper, my_pdf, ev_keys, abs_words)
                if unc and _mask_has_hit(unc, bidx.pids, pid, dataset, require, seed_pid):
                    return True

        return False

    def conflicts_with_group(
        self, other: "_GroupConflictIndex", dataset: PDData, *, ignore_cluster_seeds: bool = False
    ) -> bool:
        a, b = (self, other) if self.size <= other.size else (other, self)
        if a.size == 0 or b.size == 0:
            return False
        if a.size == 1 and a.single_pid is not None:
            return b.conflicts_with_paper(a.single_pid, dataset, ignore_cluster_seeds=ignore_cluster_seeds)
        if a.group_ev is not None and a.group_ev.exempts_bucket(b.group_ev):
            return False

        require = {} if ignore_cluster_seeds else dataset.cluster_seeds_require

        def _lists_conflict(list_a: List[str], list_b: List[str]) -> bool:
            return _cross_lists_conflict(list_a, list_b, dataset, ignore_cluster_seeds=ignore_cluster_seeds)

        if (
            a.notices
            and b.non_notices
            and not (a.notice_ev is not None and a.notice_ev.exempts_bucket(b.non_notice_ev))
            and _lists_conflict(a.notices, b.non_notices)
        ) or (
            b.notices
            and a.non_notices
            and not (b.notice_ev is not None and b.notice_ev.exempts_bucket(a.non_notice_ev))
            and _lists_conflict(b.notices, a.non_notices)
        ):
            return True

        if a.pub_by_key and b.pub_by_key and (a.strict_pub_keys or b.strict_pub_keys):
            for key in a.pub_by_key.keys() & b.pub_by_key.keys():
                if (a.strict_pub_keys and key in a.strict_pub_keys) or (b.strict_pub_keys and key in b.strict_pub_keys):
                    by_a, by_b = a.pub_by_key[key], b.pub_by_key[key]
                    if len(by_a) > 1 or len(by_b) > 1 or by_a.keys() != by_b.keys():
                        eva = a.pub_ev.get(key) if a.pub_ev is not None else None
                        evb = b.pub_ev.get(key) if b.pub_ev is not None else None
                        if eva is not None and eva.exempts_bucket(evb):
                            continue
                        na = sum(len(ps) for ps in by_a.values())
                        nb = sum(len(ps) for ps in by_b.values())
                        small_by, big_grp = (by_a, b) if na <= nb else (by_b, a)
                        big_pidx = big_grp._get_pub_bitset(key, dataset)
                        for sid_s, pids_s in small_by.items():
                            for pid_s in pids_s:
                                ps = dataset.papers[pid_s]
                                unc = big_pidx.uncovered_mask(
                                    ps, sid_s, _exact_evidence_keys(ps), _long_abstract_words(ps)
                                )
                                if unc and _mask_has_hit(
                                    unc, big_pidx.pids, pid_s, dataset, require, require.get(pid_s)
                                ):
                                    return True

        if (
            a.doi_by_suffix
            and b.doi_by_suffix
            and a.doi_meta is not None
            and b.doi_meta is not None
            and (
                len(a.doi_by_suffix) > 1 or len(b.doi_by_suffix) > 1 or a.doi_by_suffix.keys() != b.doi_by_suffix.keys()
            )
            and a.doi_meta.can_corroborate_meta(b.doi_meta)
            and not (a.doi_ev is not None and a.doi_ev.exempts_bucket(b.doi_ev))
        ):
            na = sum(len(ps) for ps in a.doi_by_suffix.values())
            nb = sum(len(ps) for ps in b.doi_by_suffix.values())
            small_by, big_grp = (a.doi_by_suffix, b) if na <= nb else (b.doi_by_suffix, a)
            big_didx = big_grp._get_doi_bitset(dataset)
            for suf_s, pids_s in small_by.items():
                for pid_s in pids_s:
                    ps = dataset.papers[pid_s]
                    unc = big_didx.uncovered_disagrees_mask(
                        ps, suf_s, _exact_evidence_keys(ps), _long_abstract_words(ps)
                    )
                    if unc and _mask_has_hit(unc, big_didx.pids, pid_s, dataset, require, require.get(pid_s)):
                        return True

        if (
            a.pmid_by_val
            and b.pmid_by_val
            and a.pmid_meta is not None
            and b.pmid_meta is not None
            and (len(a.pmid_by_val) > 1 or len(b.pmid_by_val) > 1 or a.pmid_by_val.keys() != b.pmid_by_val.keys())
            and a.pmid_meta.can_corroborate_meta(b.pmid_meta)
            and not (a.pmid_ev is not None and a.pmid_ev.exempts_bucket(b.pmid_ev))
        ):
            na = sum(len(ps) for ps in a.pmid_by_val.values())
            nb = sum(len(ps) for ps in b.pmid_by_val.values())
            small_by, big_grp = (a.pmid_by_val, b) if na <= nb else (b.pmid_by_val, a)
            big_midx = big_grp._get_pmid_bitset(dataset)
            for pm_s, pids_s in small_by.items():
                for pid_s in pids_s:
                    ps = dataset.papers[pid_s]
                    unc = big_midx.uncovered_disagrees_mask(
                        ps, pm_s, _exact_evidence_keys(ps), _long_abstract_words(ps)
                    )
                    if unc and _mask_has_hit(unc, big_midx.pids, pid_s, dataset, require, require.get(pid_s)):
                        return True

        if a.headers_by_title and b.headers_by_title:
            for title in a.headers_by_title.keys() & b.headers_by_title.keys():
                hev_a = a.header_ev.get(title) if a.header_ev else None
                hev_b = b.header_ev.get(title) if b.header_ev else None
                if hev_a is not None and hev_a.exempts_bucket(hev_b):
                    continue
                ha, hb = a.headers_by_title[title], b.headers_by_title[title]
                if len(ha) > 1 or len(hb) > 1 or ha.keys() != hb.keys():
                    na = sum(len(ps) for ps in ha.values())
                    nb = sum(len(ps) for ps in hb.values())
                    small_by, big_grp = (ha, b) if na <= nb else (hb, a)
                    big_hidx = big_grp._get_header_bitset(title, dataset)
                    for h_s, pids_s in small_by.items():
                        for pid_s in pids_s:
                            ps = dataset.papers[pid_s]
                            unc = big_hidx.uncovered_disagrees_mask(
                                ps, h_s, _exact_evidence_keys(ps), _long_abstract_words(ps)
                            )
                            if unc and _mask_has_hit(unc, big_hidx.pids, pid_s, dataset, require, require.get(pid_s)):
                                return True

        if (
            a.boiler_by_pdf
            and b.boiler_by_pdf
            and a.boiler_all is not None
            and b.boiler_all is not None
            and a.boiler_all.can_conflict_with_bucket(b.boiler_all)
            and not (a.boiler_all.ev is not None and a.boiler_all.ev.exempts_bucket(b.boiler_all.ev))
        ):
            small_by, big_grp = (
                (a.boiler_by_pdf, b) if a.boiler_all.count <= b.boiler_all.count else (b.boiler_by_pdf, a)
            )
            big_bidx = big_grp._get_boiler_bitset(dataset)
            for pdf_s, bucket_s in small_by.items():
                for pid_s in bucket_s.pids:
                    ps = dataset.papers[pid_s]
                    unc = big_bidx.uncovered_disagrees_mask(
                        ps, pdf_s, _exact_evidence_keys(ps), _long_abstract_words(ps)
                    )
                    if unc and _mask_has_hit(unc, big_bidx.pids, pid_s, dataset, require, require.get(pid_s)):
                        return True

        return False


def _reattach_conflicts(
    pid: str,
    anchor_idx: _GroupConflictIndex,
    dataset: PDData,
    *,
    ignore_cluster_seeds: bool = False,
) -> bool:
    """True when reattaching a blocked PDF-only copy to anchor_idx would violate a real conflict.

    Only permits the narrow case where the sole conflict is a boilerplate-title mismatch against a
    PDF-less metadata sibling (e.g. MAG/Unpaywall) already grouped with the copy's non-PDF anchor.
    """
    if not anchor_idx.conflicts_with_paper(pid, dataset, ignore_cluster_seeds=ignore_cluster_seeds):
        return False
    p1 = dataset.papers[pid]
    require = {} if ignore_cluster_seeds else dataset.cluster_seeds_require
    seed_pid = require.get(pid)
    for other_pid in anchor_idx.all_pids():
        if seed_pid is not None and require.get(other_pid) == seed_pid:
            continue
        if not dataset.has_post_cluster_conflict(pid, other_pid):
            continue
        p2 = dataset.papers[other_pid]
        if p2.pdf_hash is not None:
            return True
        if (pid in dataset.correction_notices) != (
            other_pid in dataset.correction_notices
        ) and not _shares_work_evidence(p1, p2):
            return True
        if _publisher_conflict(p1, p2) or _doi_conflict(p1, p2) or _pmid_conflict(p1, p2):
            return True
    return False


class _MustLinkContext:
    """Compact O(|block| + |direct_cannot|) must-link constraints for one block.

    - comp_of / comp_cannot_adj: ONLY explicit direct cannot-links (disallow seeds and
      partial_supervision >= LARGE_DISTANCE) lifted to must-link component IDs.
      Memory is strictly O(|direct_cannot|), never quadratic in block or seed count.
    - inherited_req_seeds: maps paper_id -> require-seed ID inherited from its must-link
      component when paper_id does not already carry that require seed directly.
    - titled_to_comp / comp_titled / comp_nulls: linear O(|block|) mapping between titled
      papers and their must-link component's titled siblings / null-title companions so
      _refine_conflicting_clusters and _join_clusters_by_ids enforce mixed-component
      conflicts without materializing O(N^2) adjacency sets.
    """

    __slots__ = (
        "comp_of",
        "comp_cannot_adj",
        "inherited_req_seeds",
        "titled_to_comp",
        "comp_titled",
        "comp_nulls",
    )

    def __init__(
        self,
        comp_of: Dict[str, int],
        comp_cannot_adj: Dict[int, Set[int]],
        inherited_req_seeds: Dict[str, int],
        titled_to_comp: Dict[str, int],
        comp_titled: Dict[int, List[str]],
        comp_nulls: Dict[int, List[str]],
    ) -> None:
        self.comp_of = comp_of
        self.comp_cannot_adj = comp_cannot_adj
        self.inherited_req_seeds = inherited_req_seeds
        self.titled_to_comp = titled_to_comp
        self.comp_titled = comp_titled
        self.comp_nulls = comp_nulls


def _build_must_link_context(
    titled_paper_ids: List[str],
    null_title_paper_ids: List[str],
    dataset: PDData,
    partial_supervision: Dict[Tuple[str, str], Union[int, float]],
    *,
    dont_merge_cluster_seeds: bool = True,
    ignore_cluster_seeds: bool = False,
    use_cluster_seeds: bool = True,
    check_null_title_conflicts: bool = True,
    disallow_partners: Optional[Dict[str, Set[str]]] = None,
) -> Optional[_MustLinkContext]:
    """Build compact O(|block| + |direct_cannot|) must-link context for one block."""
    has_req = use_cluster_seeds and (not ignore_cluster_seeds) and bool(dataset.cluster_seeds_require)
    has_dis = use_cluster_seeds and bool(dataset.cluster_seeds_disallow)
    has_ps = bool(partial_supervision)
    if not (has_req or has_ps):
        return None
    if len(titled_paper_ids) + len(null_title_paper_ids) < 2:
        return None

    block_paper_ids = titled_paper_ids + null_title_paper_ids
    if not has_ps and not any(pid in dataset.cluster_seeds_require for pid in block_paper_ids):
        return None
    block_set = set(block_paper_ids)
    titled_set = set(titled_paper_ids)
    ps_allows: Set[Tuple[str, str]] = set()
    direct_cannot: Set[Tuple[str, str]] = set()
    if has_ps:
        for (pa, pb), dist_val in partial_supervision.items():
            if pa in block_set and pb in block_set and pa != pb:
                key = (pa, pb) if pa < pb else (pb, pa)
                if dist_val >= LARGE_DISTANCE:
                    direct_cannot.add(key)
                else:
                    ps_allows.add(key)
    if has_dis:
        partners = disallow_partners if disallow_partners is not None else dataset._disallow_partners()
        for pa in block_set:
            others = partners.get(pa)
            if not others:
                continue
            for pb in others:
                if pb in block_set and pa < pb:
                    key = (pa, pb)
                    # Explicit partial supervision overrides cluster_seeds_disallow, matching make_distance_matrices.
                    if key not in ps_allows:
                        direct_cannot.add(key)

    ml_parent: Dict[str, str] = {}
    root_req_seed: Dict[str, int] = {}
    req_map = dataset.cluster_seeds_require if use_cluster_seeds else {}

    def _find(x: str) -> str:
        while ml_parent[x] != x:
            ml_parent[x] = ml_parent[ml_parent[x]]
            x = ml_parent[x]
        return x

    def _ensure(pid: str) -> None:
        if pid not in ml_parent:
            ml_parent[pid] = pid
            if dont_merge_cluster_seeds and req_map:
                seed = req_map.get(pid)
                if seed is not None:
                    root_req_seed[pid] = seed

    def _union(pa: str, pb: str) -> None:
        key = (pa, pb) if pa < pb else (pb, pa)
        if key in direct_cannot:
            return
        _ensure(pa)
        _ensure(pb)
        ra, rb = _find(pa), _find(pb)
        if ra == rb:
            return
        if dont_merge_cluster_seeds and req_map:
            sa, sb = root_req_seed.get(ra), root_req_seed.get(rb)
            if sa is not None and sb is not None and sa != sb:
                return
            if sa is None and sb is not None:
                root_req_seed[ra] = sb
            root_req_seed.pop(rb, None)
        ml_parent[rb] = ra

    if has_req:
        req_groups: Dict[int, List[str]] = defaultdict(list)
        for pid in block_paper_ids:
            cid = req_map.get(pid)
            if cid is not None:
                req_groups[cid].append(pid)
        for pids in req_groups.values():
            for other in pids[1:]:
                _union(pids[0], other)

    ps_zero_linked = False
    if has_ps:
        for (pa, pb), dist_val in partial_supervision.items():
            if dist_val == 0 and pa in block_set and pb in block_set and pa != pb:
                _union(pa, pb)
                ps_zero_linked = True

    if not ml_parent:
        return None

    root_to_cid: Dict[str, int] = {}
    comp_sizes: Dict[int, int] = defaultdict(int)
    comp_titled_all: Dict[int, List[str]] = defaultdict(list)
    comp_null_all: Dict[int, List[str]] = defaultdict(list)
    for pid in ml_parent:
        r = _find(pid)
        cid = root_to_cid.get(r)
        if cid is None:
            cid = len(root_to_cid)
            root_to_cid[r] = cid
        comp_sizes[cid] += 1
        if pid in titled_set:
            comp_titled_all[cid].append(pid)
        else:
            comp_null_all[cid].append(pid)

    comp_cannot_adj: Dict[int, Set[int]] = defaultdict(set)
    singleton_cids: Dict[str, int] = {}

    def _cid_for(pid: str) -> int:
        if pid in ml_parent:
            return root_to_cid[_find(pid)]
        cid = singleton_cids.get(pid)
        if cid is None:
            cid = len(root_to_cid) + len(singleton_cids)
            singleton_cids[pid] = cid
        return cid

    for pa, pb in direct_cannot:
        in_a, in_b = pa in ml_parent, pb in ml_parent
        if not in_a and not in_b:
            continue
        if in_a and in_b and _find(pa) == _find(pb):
            continue
        ca, cb = _cid_for(pa), _cid_for(pb)
        if comp_sizes.get(ca, 1) == 1 and comp_sizes.get(cb, 1) == 1:
            continue
        comp_cannot_adj[ca].add(cb)
        comp_cannot_adj[cb].add(ca)

    inherited_req_seeds: Dict[str, int] = {}
    if dont_merge_cluster_seeds and ps_zero_linked and req_map:
        for pid in ml_parent:
            seed = root_req_seed.get(_find(pid))
            if seed is not None and req_map.get(pid) != seed:
                inherited_req_seeds[pid] = seed

    comp_nulls: Dict[int, List[str]] = {}
    if (
        check_null_title_conflicts
        and titled_paper_ids
        and comp_null_all
        and hasattr(dataset, "has_post_cluster_conflict")
    ):
        for cid, null_pids in comp_null_all.items():
            if cid in comp_titled_all:
                comp_nulls[cid] = null_pids

    comp_titled: Dict[int, List[str]] = {}
    for cid, t_pids in comp_titled_all.items():
        if len(t_pids) >= 2 and (cid in comp_null_all or ps_zero_linked):
            comp_titled[cid] = t_pids

    titled_to_comp: Dict[str, int] = {}
    for cid in set(comp_nulls) | set(comp_titled):
        for t_pid in comp_titled_all[cid]:
            titled_to_comp[t_pid] = cid

    if not (comp_cannot_adj or inherited_req_seeds or comp_titled or comp_nulls):
        return None

    comp_of: Dict[str, int] = {}
    if comp_cannot_adj:
        for pid in ml_parent:
            cid = root_to_cid[_find(pid)]
            if cid in comp_cannot_adj:
                comp_of[pid] = cid
        for pid, cid in singleton_cids.items():
            if cid in comp_cannot_adj:
                comp_of[pid] = cid

    return _MustLinkContext(
        comp_of=comp_of,
        comp_cannot_adj=dict(comp_cannot_adj),
        inherited_req_seeds=inherited_req_seeds,
        titled_to_comp=titled_to_comp,
        comp_titled=comp_titled,
        comp_nulls=comp_nulls,
    )


def _join_clusters_by_ids(
    paper_ids: List[str],
    labels: List[int],
    dataset: PDData,
    first_null_label: int,
    join_titled: bool,
    dont_merge_cluster_seeds: bool = True,
    ignore_cluster_seeds: bool = False,
    partial_supervision: Optional[Dict[Tuple[str, str], Union[int, float]]] = None,
    must_link_ctx: Optional[_MustLinkContext] = None,
    *,
    use_cluster_seeds: bool = True,
    join_ids: bool = True,
    disallow_partners: Optional[Dict[str, Set[str]]] = None,
) -> List[int]:
    """Joins clusters whose papers share an identifier.

    Titled papers join first, transitively, by union-find. That replaces an in-place label
    remap that lost track of earlier joins and left clusters sharing an ID apart. Null-title
    papers then join each other and attach to at most one titled cluster. They never bridge
    two titled clusters: a title-less record often carries one item's DOI and a multi-item
    PDF's hash, and bridging would merge distinct papers.

    An arXiv id joins like any other identifier, across different published DOIs too. A
    preprint, its conference paper and its journal version are one work to a reader.

    Parameters
    ----------
    paper_ids: List[str]
        papers in the block, titled papers first
    labels: List[int]
        cluster label for each paper; titled papers' labels are below first_null_label,
        and each null-title paper has its own label from first_null_label up
    dataset: PDData
        the dataset, which supplies each paper's identifiers
    first_null_label: int
        the smallest label given to a null-title paper
    join_titled: bool
        whether titled clusters sharing an identifier join each other
    dont_merge_cluster_seeds: bool
        whether papers seeded into different "require" clusters stay apart, as in get_constraint

    Returns
    -------
    List[int]: labels where each joined group takes its smallest label, and groups holding
        only null-title papers are numbered from first_null_label in order of appearance
    """
    parent = {label: label for label in labels}
    # A pair the cluster seeds disallow never joins, even through a shared identifier, so a
    # split pinned by a seed stays split. Only seeds between papers of this block matter.
    if partial_supervision:
        partial_supervision = _canonical_block_supervision(paper_ids, partial_supervision)
    label_of = dict(zip(paper_ids, labels))
    ps_allows: Set[Tuple[str, str]] = set()
    partners: Dict[str, List[str]] = {}
    if partial_supervision:
        for (pid_a, pid_b), dist_val in partial_supervision.items():
            if pid_a in label_of and pid_b in label_of and pid_a != pid_b:
                if dist_val >= LARGE_DISTANCE:
                    partners.setdefault(pid_a, []).append(pid_b)
                    partners.setdefault(pid_b, []).append(pid_a)
                else:
                    ps_allows.add((pid_a, pid_b) if pid_a < pid_b else (pid_b, pid_a))
    if use_cluster_seeds and dataset.cluster_seeds_disallow:
        dis_map = disallow_partners if disallow_partners is not None else dataset._disallow_partners()
        for paper_id in label_of:
            others = dis_map.get(paper_id)
            if not others:
                continue
            inside = [
                other
                for other in others
                if other in label_of and ((paper_id, other) if paper_id < other else (other, paper_id)) not in ps_allows
            ]
            if inside:
                partners.setdefault(paper_id, []).extend(inside)
    seeded: Dict[int, List[str]] = defaultdict(list)
    for paper_id in partners:
        seeded[label_of[paper_id]].append(paper_id)
    # get_constraint keeps papers of different "require" seeds apart; the join must too.
    # Each group tracks the require seeds its papers carry (including seeds inherited via
    # zero-distance partial supervision to a require-seeded partner).
    require_seeds: Dict[int, Set[int]] = defaultdict(set)
    if use_cluster_seeds and dont_merge_cluster_seeds:
        inherited_seeds = must_link_ctx.inherited_req_seeds if must_link_ctx is not None else {}
        for paper_id, label in label_of.items():
            seed = dataset.cluster_seeds_require.get(paper_id)
            if seed is not None:
                require_seeds[label].add(seed)
            inh = inherited_seeds.get(paper_id)
            if inh is not None:
                require_seeds[label].add(inh)
    # Component-level transitive cannot-links (compact O(|direct_cannot|) representation).
    comp_of: Dict[str, int] = {}
    comp_cannot_adj: Dict[int, Set[int]] = {}
    ml_comps: Dict[int, Set[int]] = defaultdict(set)
    if must_link_ctx is not None and must_link_ctx.comp_cannot_adj:
        comp_of = must_link_ctx.comp_of
        comp_cannot_adj = must_link_ctx.comp_cannot_adj
        for paper_id, label in label_of.items():
            cid = comp_of.get(paper_id)
            if cid is not None:
                ml_comps[label].add(cid)
    # A shared pdf_hash can bridge otherwise unrelated publisher/work clusters through
    # extraction copies (or null-title publisher records). Track per-group conflict indices so
    # pdf_hash bridges check conflicts in O(1) when no conflict triggers apply.
    has_conflict_fn = hasattr(dataset, "has_post_cluster_conflict")
    need_conflict_indices = (
        join_ids
        and has_conflict_fn
        and (
            any(dataset.papers[pid].pdf_hash for pid in paper_ids)
            if join_titled
            else any(dataset.papers[pid].pdf_hash for pid, lbl in label_of.items() if lbl >= first_null_label)
        )
    )
    group_indices: Dict[int, _GroupConflictIndex] = {}
    constrained = bool(partners) or bool(require_seeds) or bool(comp_cannot_adj) or need_conflict_indices

    def find(label: int) -> int:
        while parent[label] != label:
            parent[label] = parent[parent[label]]
            label = parent[label]
        return label

    blocked_pdfs: Set[str] = set()
    # Conflicts are monotonic under union-find merges, and only multi-paper roots (size > 1)
    # can ever appear in more than one pdf_hash. Caching rejected multi-paper root pairs avoids
    # repeating conflict checks across distinct shared pdf_hashes without quadratic singleton memory.
    rejected_pdf_pairs: Set[Tuple[int, int]] = set()

    def union(label_a: int, label_b: int, may_join_titled: bool, pdf: Optional[str] = None) -> bool:
        root_a, root_b = find(label_a), find(label_b)
        if root_a == root_b:
            return False
        # A root below first_null_label means the group already holds a titled cluster.
        if not may_join_titled and root_a < first_null_label and root_b < first_null_label:
            return False
        if partners:
            # Seeds are symmetric, so scanning the group with fewer seeded papers suffices.
            fewer, more = sorted((root_a, root_b), key=lambda root: len(seeded.get(root, ())))
            if any(find(label_of[other]) == more for paper_id in seeded.get(fewer, ()) for other in partners[paper_id]):
                return False
        seeds_a, seeds_b = require_seeds.get(root_a), require_seeds.get(root_b)
        if seeds_a and seeds_b and len(seeds_a | seeds_b) > 1:
            return False
        if comp_cannot_adj:
            ca_set, cb_set = ml_comps.get(root_a), ml_comps.get(root_b)
            if ca_set and cb_set:
                small_c, big_c = (ca_set, cb_set) if len(ca_set) <= len(cb_set) else (cb_set, ca_set)
                if any(not comp_cannot_adj[c].isdisjoint(big_c) for c in small_c if c in comp_cannot_adj):
                    return False
        if pdf and group_indices:
            pair_key = (root_a, root_b) if root_a < root_b else (root_b, root_a)
            if pair_key in rejected_pdf_pairs:
                blocked_pdfs.add(pdf)
                return False
            idx_a, idx_b = group_indices[root_a], group_indices[root_b]
            if idx_a.conflicts_with_group(idx_b, dataset, ignore_cluster_seeds=ignore_cluster_seeds):
                if len(pdf_entries) > 1 and idx_a.size > 1 and idx_b.size > 1:
                    rejected_pdf_pairs.add(pair_key)
                blocked_pdfs.add(pdf)
                return False
        kept, merged = min(root_a, root_b), max(root_a, root_b)
        parent[merged] = kept
        if group_indices:
            kept_idx = group_indices[kept]
            merged_idx = group_indices.pop(merged)
            # Small-to-large merge keeps total index work O(N log N) while preserving cluster IDs.
            if kept_idx.size < merged_idx.size:
                merged_idx.merge_from(kept_idx, dataset)
                group_indices[kept] = merged_idx
            else:
                kept_idx.merge_from(merged_idx, dataset)
        if merged in seeded:
            seeded[kept].extend(seeded.pop(merged))
        if merged in require_seeds:
            require_seeds[kept] |= require_seeds.pop(merged)
        if merged in ml_comps:
            ml_comps[kept] |= ml_comps.pop(merged)
        return True

    # Resolve explicit must-links (require seeds and zero-distance partial_supervision) before
    # optional pdf_hash bridges so greedy PDF attachment cannot split a must-link component.
    # Explicit must-links may join titled clusters transitively (e.g. a - b(null) - c).
    explicit_ml_edges: List[Tuple[str, str]] = []
    if use_cluster_seeds and not ignore_cluster_seeds and dataset.cluster_seeds_require:
        by_req: Dict[int, List[str]] = defaultdict(list)
        for pid in paper_ids:
            cid = dataset.cluster_seeds_require.get(pid)
            if cid is not None:
                by_req[cid].append(pid)
        for req_pids in by_req.values():
            if len(req_pids) > 1:
                first_pid = req_pids[0]
                for other_pid in req_pids[1:]:
                    explicit_ml_edges.append((first_pid, other_pid))
    if partial_supervision:
        for (pid_a, pid_b), dist_val in partial_supervision.items():
            if dist_val == 0 and pid_a in label_of and pid_b in label_of and pid_a != pid_b:
                explicit_ml_edges.append((pid_a, pid_b))
    if (join_titled or not join_ids) and must_link_ctx is not None and must_link_ctx.comp_titled:
        for t_pids in must_link_ctx.comp_titled.values():
            present = [pid for pid in t_pids if pid in label_of]
            if len(present) > 1:
                first_pid = present[0]
                for other_pid in present[1:]:
                    explicit_ml_edges.append((first_pid, other_pid))

    blocked_ml_edges: List[Tuple[str, str]] = []
    for pid_a, pid_b in explicit_ml_edges:
        la, lb = label_of[pid_a], label_of[pid_b]
        if find(la) != find(lb):
            if not union(la, lb, may_join_titled=True, pdf=None):
                blocked_ml_edges.append((pid_a, pid_b))

    next_detached_titled = -1
    if blocked_ml_edges:
        # An explicit must-link can fail when incompatible bystanders sit in the endpoints' existing
        # clusters (e.g. DOI/model merges). Detach any internally consistent must-link component
        # into its own cluster so explicit must-links beat implicit heuristic attachments.
        inherited_seeds = must_link_ctx.inherited_req_seeds if must_link_ctx is not None else {}

        def _direct_pair_conflicts(pa: str, pb: str) -> bool:
            if pb in partners.get(pa, ()):
                return True
            if use_cluster_seeds and dont_merge_cluster_seeds:
                sa = dataset.cluster_seeds_require.get(pa)
                if sa is None:
                    sa = inherited_seeds.get(pa)
                sb = dataset.cluster_seeds_require.get(pb)
                if sb is None:
                    sb = inherited_seeds.get(pb)
                if sa is not None and sb is not None and sa != sb:
                    return True
            if comp_cannot_adj:
                ca, cb = comp_of.get(pa), comp_of.get(pb)
                if ca is not None and cb is not None and cb in comp_cannot_adj.get(ca, ()):
                    return True
            return False

        ml_adj: Dict[str, List[str]] = defaultdict(list)
        for pa, pb in explicit_ml_edges:
            if not _direct_pair_conflicts(pa, pb):
                ml_adj[pa].append(pb)
                ml_adj[pb].append(pa)

        detached_any = False
        visited_ml: Set[str] = set()
        pid_to_pos = {pid: idx for idx, pid in enumerate(paper_ids)}
        for pa, pb in blocked_ml_edges:
            if find(label_of[pa]) == find(label_of[pb]) or _direct_pair_conflicts(pa, pb):
                continue
            if pa in visited_ml:
                continue
            comp_nodes: List[str] = []
            stack = [pa]
            visited_ml.add(pa)
            while stack:
                cur = stack.pop()
                comp_nodes.append(cur)
                for nxt in ml_adj.get(cur, ()):
                    if nxt not in visited_ml:
                        visited_ml.add(nxt)
                        stack.append(nxt)
            if len({find(label_of[p]) for p in comp_nodes}) <= 1:
                continue
            comp_set = set(comp_nodes)
            consistent = not any(other in comp_set for p in comp_nodes if p in partners for other in partners[p])
            if consistent and use_cluster_seeds and dont_merge_cluster_seeds:
                comp_seeds: Set[int] = set()
                for p in comp_nodes:
                    s = dataset.cluster_seeds_require.get(p)
                    if s is None:
                        s = inherited_seeds.get(p)
                    if s is not None:
                        comp_seeds.add(s)
                        if len(comp_seeds) > 1:
                            consistent = False
                            break
            if consistent and comp_cannot_adj:
                cids = {comp_of[p] for p in comp_nodes if p in comp_of}
                if any(not comp_cannot_adj[c].isdisjoint(cids) for c in cids if c in comp_cannot_adj):
                    consistent = False
            if not consistent:
                continue
            if not detached_any:
                labels = labels.copy()
                detached_any = True
            if any(label_of[p] < first_null_label for p in comp_nodes):
                new_lbl = next_detached_titled
                next_detached_titled -= 1
            else:
                new_lbl = max(parent, default=first_null_label - 1) + 1
                if new_lbl < first_null_label:
                    new_lbl = first_null_label
            parent[new_lbl] = new_lbl
            for p in comp_nodes:
                label_of[p] = new_lbl
                labels[pid_to_pos[p]] = new_lbl

        if detached_any:
            seeded.clear()
            for paper_id in partners:
                seeded[find(label_of[paper_id])].append(paper_id)
            require_seeds.clear()
            if use_cluster_seeds and dont_merge_cluster_seeds:
                for paper_id, label in label_of.items():
                    root = find(label)
                    seed = dataset.cluster_seeds_require.get(paper_id)
                    if seed is not None:
                        require_seeds[root].add(seed)
                    inh = inherited_seeds.get(paper_id)
                    if inh is not None:
                        require_seeds[root].add(inh)
            ml_comps.clear()
            if comp_cannot_adj:
                for paper_id, label in label_of.items():
                    cid = comp_of.get(paper_id)
                    if cid is not None:
                        ml_comps[find(label)].add(cid)

    def _finalize_labels() -> List[int]:
        renumbered: Dict[int, int] = {}
        if next_detached_titled < -1:
            pos_titled_max = max((find(lbl) for lbl in labels if 0 <= find(lbl) < first_null_label), default=-1)
            neg_map: Dict[int, int] = {}
            next_titled = pos_titled_max + 1
            for lbl in labels:
                r = find(lbl)
                if r < 0 and r not in neg_map:
                    neg_map[r] = next_titled
                    next_titled += 1
            null_base = max(first_null_label, next_titled)
            out: List[int] = []
            for lbl in labels:
                root = find(lbl)
                if root < 0:
                    root = neg_map[root]
                elif root >= first_null_label:
                    root = renumbered.setdefault(root, null_base + len(renumbered))
                out.append(root)
            return out
        out = []
        for label in labels:
            root = find(label)
            if root >= first_null_label:
                root = renumbered.setdefault(root, first_null_label + len(renumbered))
            out.append(root)
        return out

    if not join_ids:
        return _finalize_labels()

    # Populate conflict indices on post-must-link roots (including null-title companions of
    # mixed must-link components during the titled pass, once per component per root).
    if need_conflict_indices:
        for paper_id, label in label_of.items():
            root = find(label)
            idx = group_indices.get(root)
            if idx is None:
                idx = _GroupConflictIndex()
                group_indices[root] = idx
            idx.add(paper_id, dataset)
        if join_titled and must_link_ctx is not None and must_link_ctx.comp_nulls:
            added_null_comps: Dict[int, Set[int]] = defaultdict(set)
            for paper_id, label in label_of.items():
                cid = must_link_ctx.titled_to_comp.get(paper_id)
                if cid is not None and cid in must_link_ctx.comp_nulls:
                    root = find(label)
                    if cid not in added_null_comps[root]:
                        added_null_comps[root].add(cid)
                        idx = group_indices[root]
                        for npid in must_link_ctx.comp_nulls[cid]:
                            idx.add(npid, dataset)

    # Resolve direct work identifiers (doi/pmid/arxiv_id) first so a noisy PDF bridge cannot
    # preempt or tangle work-ID groups.
    groups_for_key: Dict[Tuple[str, str], List[int]] = {}
    pdf_entries: Dict[str, List[Tuple[int, bool]]] = defaultdict(list)
    for paper_id, label in zip(paper_ids, labels):
        is_titled = label < first_null_label
        for key in dataset.id_merge_keys(paper_id):
            if key[0] == "pdf_hash":
                pdf_entries[key[1]].append((label, is_titled))
                continue
            earlier = groups_for_key.get(key, [])
            for other in earlier:
                union(other, label, may_join_titled=join_titled and is_titled, pdf=None)
            if constrained:
                groups_for_key[key] = list(dict.fromkeys(find(group) for group in [*earlier, label]))
            elif not earlier:
                groups_for_key[key] = [label]

    def _union_compatible_roots(roots: List[int], may_join_titled: bool) -> None:
        has_constraints = bool(partners) or bool(require_seeds) or bool(comp_cannot_adj)
        if may_join_titled:
            if not has_constraints:
                first = roots[0]
                for root in roots[1:]:
                    union(first, root, may_join_titled=True, pdf=None)
                return
            reps: List[int] = [roots[0]]
            for root in roots[1:]:
                for idx, rep in enumerate(reps):
                    if union(rep, root, may_join_titled=True, pdf=None):
                        reps[idx] = find(rep)
                        break
                else:
                    reps.append(root)
            return

        titled = [r for r in roots if find(r) < first_null_label]
        nulls = [r for r in roots if find(r) >= first_null_label]
        if not nulls:
            return
        if not has_constraints:
            anchor = titled[0] if titled else nulls[0]
            for n_root in nulls:
                if n_root != anchor:
                    union(anchor, n_root, may_join_titled=False, pdf=None)
            return
        unattached: List[int] = []
        for n_root in nulls:
            for t_root in titled:
                if union(t_root, n_root, may_join_titled=False, pdf=None):
                    break
            else:
                for idx, rep in enumerate(unattached):
                    if union(rep, n_root, may_join_titled=False, pdf=None):
                        unattached[idx] = find(rep)
                        break
                else:
                    unattached.append(n_root)

    def _pairwise_join_pdf_roots(roots: List[int], pdf_hash: str, may_join_titled: bool) -> None:
        for i_pos in range(len(roots)):
            ri = find(roots[i_pos])
            ri_titled = not may_join_titled and ri < first_null_label
            for j_pos in range(i_pos + 1, len(roots)):
                if ri_titled and find(roots[j_pos]) < first_null_label:
                    continue
                union(ri, roots[j_pos], may_join_titled=may_join_titled, pdf=pdf_hash)
                ri = find(ri)
                if not may_join_titled and ri < first_null_label:
                    ri_titled = True

    def _attach_inert_roots(
        surviving_active: List[int], inert_roots: List[int], pdf_hash: str, may_join_titled: bool
    ) -> None:
        """Attach conflict-inert roots without ever merging two surviving_active roots together."""
        if not inert_roots:
            return
        if may_join_titled:
            active_reps = list(dict.fromkeys(find(r) for r in surviving_active))
            inert_reps: List[int] = []
            for ir in inert_roots:
                for idx, rep in enumerate(active_reps):
                    if union(rep, ir, may_join_titled=True, pdf=None):
                        active_reps[idx] = find(rep)
                        break
                else:
                    for idx, rep in enumerate(inert_reps):
                        if union(rep, ir, may_join_titled=True, pdf=None):
                            inert_reps[idx] = find(rep)
                            break
                    else:
                        inert_reps.append(find(ir))
            return

        # may_join_titled=False: titled roots stay separate anchors. Attach surviving active null
        # roots to inert titled anchors first (checking pdf_hash conflicts so two conflicting active
        # nulls can never bridge through one inert titled anchor), then attach inert null roots.
        active_dedup = list(dict.fromkeys(find(r) for r in surviving_active))
        active_titled = [r for r in active_dedup if r < first_null_label]
        active_nulls = [r for r in active_dedup if r >= first_null_label]
        inert_titled: List[int] = []
        inert_nulls: List[int] = []
        for ir in inert_roots:
            r = find(ir)
            if r < first_null_label:
                inert_titled.append(r)
            else:
                inert_nulls.append(r)

        remaining_active_nulls: List[int] = []
        if inert_titled and active_nulls:
            for n_root in active_nulls:
                for t_root in inert_titled:
                    if union(t_root, n_root, may_join_titled=False, pdf=pdf_hash):
                        break
                else:
                    remaining_active_nulls.append(find(n_root))
        else:
            remaining_active_nulls = active_nulls

        if not inert_nulls:
            return
        titled_anchors = active_titled + inert_titled
        inert_null_reps: List[int] = []
        for n_root in inert_nulls:
            attached = False
            for t_root in titled_anchors:
                if union(t_root, n_root, may_join_titled=False, pdf=None):
                    attached = True
                    break
            if attached:
                continue
            for idx, rep in enumerate(remaining_active_nulls):
                if union(rep, n_root, may_join_titled=False, pdf=None):
                    remaining_active_nulls[idx] = find(rep)
                    attached = True
                    break
            if attached:
                continue
            for idx, rep in enumerate(inert_null_reps):
                if union(rep, n_root, may_join_titled=False, pdf=None):
                    inert_null_reps[idx] = find(rep)
                    break
            else:
                inert_null_reps.append(find(n_root))

    def _partition_active_roots(roots: List[int]) -> Tuple[List[int], List[int]]:
        """Split roots in O(R) into those that can participate in an active conflict trigger vs inert roots."""
        gs = [group_indices[r] for r in roots]
        if any(g.notices for g in gs):
            return roots, []

        pub_sids_all: Dict[str, Set[str]] = defaultdict(set)
        strict_pub_all: Set[str] = set()
        doi_sufs_all: Set[str] = set()
        doi_meta_all = _IdCorroborationMeta()
        pmid_vals_all: Set[str] = set()
        pmid_meta_all = _IdCorroborationMeta()
        header_hashes_all: Dict[str, Set[str]] = defaultdict(set)
        boiler_roots = 0
        boiler_pdfs_all: Set[Optional[str]] = set()

        for g in gs:
            if g.pub_by_key:
                for k, by_sid in g.pub_by_key.items():
                    pub_sids_all[k].update(by_sid)
            if g.strict_pub_keys:
                strict_pub_all |= g.strict_pub_keys
            if g.doi_by_suffix and g.doi_meta is not None:
                doi_sufs_all |= g.doi_by_suffix.keys()
                doi_meta_all.merge_from(g.doi_meta)
            if g.pmid_by_val and g.pmid_meta is not None:
                pmid_vals_all |= g.pmid_by_val.keys()
                pmid_meta_all.merge_from(g.pmid_meta)
            if g.headers_by_title:
                for title, hmap in g.headers_by_title.items():
                    header_hashes_all[title].update(hmap.keys())
            if g.boiler_by_pdf:
                boiler_roots += 1
                boiler_pdfs_all |= g.boiler_by_pdf.keys()

        active_pub_keys = {k for k in strict_pub_all if len(pub_sids_all[k]) >= 2}
        active_doi = len(doi_sufs_all) >= 2 and doi_meta_all.can_corroborate_self()
        active_pmid = len(pmid_vals_all) >= 2 and pmid_meta_all.can_corroborate_self()
        active_header_titles = {t for t, hs in header_hashes_all.items() if len(hs) >= 2}
        active_boiler = boiler_roots >= 2 and not (len(boiler_pdfs_all) == 1 and None not in boiler_pdfs_all)

        if not (active_pub_keys or active_doi or active_pmid or active_header_titles or active_boiler):
            return [], roots

        active: List[int] = []
        inert: List[int] = []
        for r, g in zip(roots, gs):
            if (
                (active_pub_keys and g.pub_by_key and not active_pub_keys.isdisjoint(g.pub_by_key))
                or (active_doi and g.doi_by_suffix)
                or (active_pmid and g.pmid_by_val)
                or (
                    active_header_titles
                    and g.headers_by_title
                    and not active_header_titles.isdisjoint(g.headers_by_title)
                )
                or (active_boiler and g.boiler_by_pdf)
            ):
                active.append(r)
            else:
                inert.append(r)
        return active, inert

    def _batch_join_pdf_roots(roots: List[int], pdf_hash: str, may_join_titled: bool) -> None:
        active_roots, inert_roots = _partition_active_roots(roots)
        if not active_roots:
            _union_compatible_roots(roots, may_join_titled=may_join_titled)
            return
        if len(active_roots) <= 8:
            _pairwise_join_pdf_roots(active_roots, pdf_hash, may_join_titled=may_join_titled)
            _attach_inert_roots(active_roots, inert_roots, pdf_hash, may_join_titled=may_join_titled)
            return

        # Bounded-memory streaming batch resolution: evaluates conflicts in O(m) linear memory
        # using chunks of <=128k pairs, never allocating a full O(m^2) triangular pair matrix.
        all_pids: List[str] = []
        root_pos: List[List[int]] = []
        for root in active_roots:
            g_pids = group_indices[root].all_pids()
            start = len(all_pids)
            all_pids.extend(g_pids)
            root_pos.append(list(range(start, start + len(g_pids))))

        prep = _PreparedConflictArrays.build(all_pids, dataset, ignore_cluster_seeds=ignore_cluster_seeds)
        if prep is None:
            _union_compatible_roots(roots, may_join_titled=may_join_titled)
            return

        uri_sets: Optional[List[Set[str]]] = None
        if any(p.source_uris for p in prep.member_papers):
            uri_sets = [set(p.source_uris) if p.source_uris else set() for p in prep.member_papers]

        def _uri_ev_for(i_arr: np.ndarray, j_arr: np.ndarray) -> Optional[np.ndarray]:
            if uri_sets is None:
                return None
            return np.fromiter(
                (
                    bool(uri_sets[int(a)] and not uri_sets[int(a)].isdisjoint(uri_sets[int(b)]))
                    for a, b in zip(i_arr, j_arr)
                ),
                dtype=bool,
                count=len(i_arr),
            )

        rep_roots: List[int] = []
        rep_pos: List[List[int]] = []
        # When may_join_titled=False, seed all titled active roots as fixed initial reps first so
        # titled roots never merge with each other and null roots prefer titled anchors.
        if not may_join_titled:
            stream_indices: List[int] = []
            for idx, r in enumerate(active_roots):
                if find(r) < first_null_label:
                    rep_roots.append(find(r))
                    rep_pos.append(list(root_pos[idx]))
                else:
                    stream_indices.append(idx)
        else:
            stream_indices = list(range(len(active_roots)))

        batch_size = 64
        max_batch_papers = 256
        max_chunk_pairs = 128_000
        b_cursor = 0
        while b_cursor < len(stream_indices):
            batch_idxs: List[int] = []
            batch_papers = 0
            while b_cursor < len(stream_indices) and len(batch_idxs) < batch_size:
                nxt_idx = stream_indices[b_cursor]
                nxt_len = len(root_pos[nxt_idx])
                if batch_idxs and batch_papers + nxt_len > max_batch_papers:
                    break
                batch_idxs.append(nxt_idx)
                batch_papers += nxt_len
                b_cursor += 1
            nb = len(batch_idxs)
            k_reps = len(rep_roots)

            batch_pids_arr = np.array([p for idx in batch_idxs for p in root_pos[idx]], dtype=np.int32)
            batch_owner = np.array([b_i for b_i, idx in enumerate(batch_idxs) for _ in root_pos[idx]], dtype=np.int32)

            # Columns 0..k_reps-1: pre-existing reps; columns k_reps..k_reps+nb-1: within-batch.
            batch_conflict = np.zeros((nb, k_reps + nb), dtype=bool)
            within_conflict = np.zeros((nb, nb), dtype=bool)

            if k_reps > 0 and len(batch_pids_arr) > 0:
                rep_pids_arr = np.array([p for positions in rep_pos for p in positions], dtype=np.int32)
                rep_owner = np.array([r_k for r_k, positions in enumerate(rep_pos) for _ in positions], dtype=np.int32)
                n_bp = len(batch_pids_arr)
                n_rp = len(rep_pids_arr)
                chunk_r = max(1, max_chunk_pairs // max(1, n_bp))
                for r0 in range(0, n_rp, chunk_r):
                    r1 = min(n_rp, r0 + chunk_r)
                    cr = r1 - r0
                    i_c = np.repeat(batch_pids_arr, cr)
                    j_c = np.tile(rep_pids_arr[r0:r1], n_bp)
                    cm = prep.eval_pairs(i_c, j_c, _uri_ev_for(i_c, j_c))
                    if cm.any():
                        blocked_pdfs.add(pdf_hash)
                        hits = np.flatnonzero(cm)
                        b_hits = batch_owner[hits // cr]
                        r_hits = rep_owner[r0 + (hits % cr)]
                        batch_conflict[b_hits, r_hits] = True

            if nb >= 2:
                # Generate strictly inter-root pairs (never expanding intra-root triangles).
                inter_i_parts: List[np.ndarray] = []
                inter_j_parts: List[np.ndarray] = []
                inter_bi_parts: List[np.ndarray] = []
                inter_bj_parts: List[np.ndarray] = []
                batch_root_arrs = [np.asarray(root_pos[idx], dtype=np.int32) for idx in batch_idxs]
                for b1 in range(nb):
                    arr1 = batch_root_arrs[b1]
                    if len(arr1) == 0:
                        continue
                    for b2 in range(b1 + 1, nb):
                        arr2 = batch_root_arrs[b2]
                        if len(arr2) == 0:
                            continue
                        inter_i_parts.append(np.repeat(arr1, len(arr2)))
                        inter_j_parts.append(np.tile(arr2, len(arr1)))
                        n_p = len(arr1) * len(arr2)
                        inter_bi_parts.append(np.full(n_p, b1, dtype=np.int32))
                        inter_bj_parts.append(np.full(n_p, b2, dtype=np.int32))
                if inter_i_parts:
                    pi = np.concatenate(inter_i_parts)
                    pj = np.concatenate(inter_j_parts)
                    bi_arr = np.concatenate(inter_bi_parts)
                    bj_arr = np.concatenate(inter_bj_parts)
                    for c0 in range(0, len(pi), max_chunk_pairs):
                        c1 = min(len(pi), c0 + max_chunk_pairs)
                        cm = prep.eval_pairs(pi[c0:c1], pj[c0:c1], _uri_ev_for(pi[c0:c1], pj[c0:c1]))
                        if cm.any():
                            blocked_pdfs.add(pdf_hash)
                            ci_d = bi_arr[c0:c1][cm]
                            cj_d = bj_arr[c0:c1][cm]
                            within_conflict[ci_d, cj_d] = True
                            within_conflict[cj_d, ci_d] = True
                    batch_conflict[:, k_reps:] = within_conflict

            # Active column indices: pre-existing 0..k_reps-1 plus newly created reps in this batch.
            # Keep active columns compact in 0..n_active-1 via a direct list so NumPy flatnonzero
            # skips all-conflicting rows in C instead of scanning O(R^2) True booleans in Python.
            active_cols: List[int] = list(range(k_reps))
            col_to_rep: Dict[int, int] = {c: c for c in range(k_reps)}
            for b_i, r_idx in enumerate(batch_idxs):
                cand_root = find(active_roots[r_idx])
                cand_titled = not may_join_titled and cand_root < first_null_label
                merged = False
                row = batch_conflict[b_i]
                compat_positions = np.flatnonzero(~row[active_cols]) if active_cols else ()
                for pos in compat_positions:
                    col = active_cols[int(pos)]
                    rep_k = col_to_rep[col]
                    if cand_titled and rep_roots[rep_k] < first_null_label:
                        continue
                    if union(rep_roots[rep_k], cand_root, may_join_titled=may_join_titled, pdf=None):
                        rep_roots[rep_k] = find(rep_roots[rep_k])
                        rep_pos[rep_k].extend(root_pos[r_idx])
                        if b_i + 1 < nb:
                            batch_conflict[b_i + 1 :, col] |= within_conflict[b_i + 1 :, b_i]
                        merged = True
                        break
                if not merged:
                    new_rep_k = len(rep_roots)
                    rep_roots.append(cand_root)
                    rep_pos.append(list(root_pos[r_idx]))
                    new_col = k_reps + b_i
                    active_cols.append(new_col)
                    col_to_rep[new_col] = new_rep_k

        _attach_inert_roots(rep_roots, inert_roots, pdf_hash, may_join_titled=may_join_titled)

    def _join_pdf_roots(roots: List[int], pdf_hash: str, may_join_titled: bool) -> None:
        if len(roots) < 2:
            return
        if not group_indices:
            _union_compatible_roots(roots, may_join_titled=may_join_titled)
            return
        if len(roots) <= 8:
            _pairwise_join_pdf_roots(roots, pdf_hash, may_join_titled=may_join_titled)
            return
        # Dispatch by maximum individual root size (not average) so one large cluster (e.g. a
        # 1,024-paper PMID group) is never expanded inside small-root batching.
        if max(group_indices[r].size for r in roots) <= 16:
            _batch_join_pdf_roots(roots, pdf_hash, may_join_titled=may_join_titled)
            return
        big_roots = [r for r in roots if group_indices[r].size > 16]
        small_roots = [r for r in roots if group_indices[r].size <= 16]
        if len(big_roots) >= 2:
            _pairwise_join_pdf_roots(big_roots, pdf_hash, may_join_titled=may_join_titled)
            big_roots = list(dict.fromkeys(find(r) for r in big_roots))
        for b_root in big_roots:
            br = find(b_root)
            br_titled = not may_join_titled and br < first_null_label
            for s_root in small_roots:
                sr = find(s_root)
                if br_titled and sr < first_null_label:
                    continue
                if union(br, sr, may_join_titled=may_join_titled, pdf=pdf_hash):
                    br = find(br)
                    if not may_join_titled and br < first_null_label:
                        br_titled = True
        big_root_set = {find(r) for r in big_roots}
        rem_small = list(dict.fromkeys(r for sr in small_roots if (r := find(sr)) not in big_root_set))
        if not may_join_titled:
            rem_titled = [r for r in rem_small if r < first_null_label]
            rem_nulls = [r for r in rem_small if r >= first_null_label]
            rem_small = rem_titled + rem_nulls if rem_nulls else []
        if len(rem_small) <= 8:
            _pairwise_join_pdf_roots(rem_small, pdf_hash, may_join_titled=may_join_titled)
        else:
            _batch_join_pdf_roots(rem_small, pdf_hash, may_join_titled=may_join_titled)

    # Resolve pdf_hash bridges per hash. Deduplicating to current roots avoids rescanning
    # repeated papers in the same cluster, and batching large fragmented root sets (> 8)
    # through one vectorized _cluster_conflict_mask avoids O(R^2) Python loops and caches.
    for pdf_hash, entries in pdf_entries.items():
        titled_roots = list(dict.fromkeys(find(lbl) for lbl, is_titled in entries if is_titled))
        null_labels = [lbl for lbl, is_titled in entries if not is_titled]
        if join_titled and len(titled_roots) >= 2:
            _join_pdf_roots(titled_roots, pdf_hash, may_join_titled=True)

        if null_labels:
            all_roots = list(dict.fromkeys(find(lbl) for lbl, _ in entries))
            active_titled = [r for r in all_roots if r < first_null_label]
            active_nulls = [r for r in all_roots if r >= first_null_label]
            if active_nulls and (active_titled or len(active_nulls) >= 2):
                _join_pdf_roots(active_titled + active_nulls, pdf_hash, may_join_titled=False)

    # When a pdf_hash bridge was blocked, still attach any unseeded PDF-only extraction
    # carrying that hash to its single unambiguous non-PDF anchor (never moving papers that
    # participate in explicit partial supervision).
    if join_titled and blocked_pdfs:
        supervised_pids: Set[str] = set()
        if partial_supervision:
            for pid_a, pid_b in partial_supervision:
                supervised_pids.add(pid_a)
                supervised_pids.add(pid_b)
        anchors: Dict[str, Set[int]] = defaultdict(set)
        copies: List[Tuple[int, str]] = []
        for index, pid in enumerate(paper_ids):
            paper = dataset.papers[pid]
            pdf = paper.pdf_hash
            if not pdf or pdf not in blocked_pdfs or labels[index] >= first_null_label:
                continue
            if paper.source not in PDF_SOURCES:
                anchors[pdf].add(find(labels[index]))
            elif (
                pid not in partners
                and pid not in comp_of
                and (
                    must_link_ctx is None
                    or (pid not in must_link_ctx.titled_to_comp and pid not in must_link_ctx.inherited_req_seeds)
                )
                and pid not in dataset.cluster_seeds_require
                and pid not in supervised_pids
                and paper.allow_merge_distinct_ids is not False
                and not (paper.doi or paper.pmid or paper.arxiv_id)
            ):
                copies.append((index, pdf))
        labels = labels.copy()
        for index, pdf in copies:
            if len(anchors[pdf]) == 1:
                anchor_root = next(iter(anchors[pdf]))
                pid = paper_ids[index]
                if find(labels[index]) == anchor_root:
                    continue
                if group_indices and _reattach_conflicts(
                    pid, group_indices[anchor_root], dataset, ignore_cluster_seeds=ignore_cluster_seeds
                ):
                    continue
                labels[index] = anchor_root
                if group_indices:
                    group_indices[anchor_root].add(pid, dataset)

    # Number detached negative titled roots and null-only groups cleanly as non-negative ints.
    return _finalize_labels()


def _encode_optional(values: List[Optional[str]]) -> np.ndarray:
    """Encode optional strings as int32 IDs (0 for None/empty, 1..k for distinct values)."""
    mapping: Dict[str, int] = {}
    encoded = np.zeros(len(values), dtype=np.int32)
    for idx, val in enumerate(values):
        if val:
            code = mapping.get(val)
            if code is None:
                code = len(mapping) + 1
                mapping[val] = code
            encoded[idx] = code
    return encoded


class _PreparedConflictArrays:
    """Linear O(m) encoded per-paper arrays for vectorized conflict evaluation over arbitrary index pairs."""

    def __init__(
        self,
        member_pids: List[str],
        member_papers: List[Paper],
        dataset: PDData,
        *,
        maybe_pub: bool,
        maybe_doi: bool,
        maybe_pmid: bool,
        maybe_boiler: bool,
        maybe_header: bool,
        maybe_notice: bool,
        ignore_cluster_seeds: bool,
    ) -> None:
        self.member_papers = member_papers
        self.maybe_pub = maybe_pub
        self.maybe_doi = maybe_doi
        self.maybe_pmid = maybe_pmid
        self.maybe_boiler = maybe_boiler
        self.maybe_header = maybe_header
        self.maybe_notice = maybe_notice

        self.doi_ids = _encode_optional([p.doi for p in member_papers])
        self.pmid_ids = _encode_optional([p.pmid for p in member_papers])
        self.arxiv_ids = _encode_optional([p.arxiv_id for p in member_papers])
        self.abs_prefix_ids = _encode_optional(
            [
                p.abstract_ngram_text[:200] if p.abstract_ngram_text and len(p.abstract_ngram_text) >= 200 else None
                for p in member_papers
            ]
        )
        self._abs_index_built = False
        self.abs_index: Optional[_AbstractIndex] = None
        self.is_notice = (
            np.array([pid in dataset.correction_notices for pid in member_pids], dtype=bool) if maybe_notice else None
        )
        self.surname_ids = _encode_optional([_surname(p) for p in member_papers])
        self.years = np.array([_year(p) for p in member_papers], dtype=np.int32)
        self.is_short = np.array([_short_title(p) for p in member_papers], dtype=bool)
        self.title_ids = _encode_optional([p.title if p.title else None for p in member_papers])

        self.pub_keys = _encode_optional([source_key(p.source) or None for p in member_papers]) if maybe_pub else None
        self.sid_ids = (
            _encode_optional(
                [
                    p.source_id.strip() if isinstance(p.source_id, str) and p.source_id.strip() else None
                    for p in member_papers
                ]
            )
            if maybe_pub
            else None
        )
        self.allow_merge_true = (
            np.array([p.allow_merge_distinct_ids is True for p in member_papers], dtype=bool) if maybe_pub else None
        )
        self.strict_pub = np.array([_is_strict_publisher(p) for p in member_papers], dtype=bool) if maybe_pub else None
        self.doi_suf_ids = (
            _encode_optional([_doi_suffix(p) for p in member_papers]) if (maybe_doi or maybe_boiler) else None
        )
        self.pdf_ids = _encode_optional([p.pdf_hash for p in member_papers]) if (maybe_boiler or maybe_header) else None
        self.is_boiler = (
            np.array([_is_boilerplate_title(p.title) for p in member_papers], dtype=bool) if maybe_boiler else None
        )
        self.non_container_pdf_ids = (
            _encode_optional(
                [
                    p.pdf_hash if p.pdf_hash and p.pdf_hash not in dataset.multi_doi_pdf_hashes else None
                    for p in member_papers
                ]
            )
            if maybe_boiler
            else None
        )
        self.is_header = (
            np.array([pid in dataset.running_headers for pid in member_pids], dtype=bool) if maybe_header else None
        )
        require = {} if ignore_cluster_seeds else dataset.cluster_seeds_require
        self.req_ids = np.array([require.get(pid, -1) for pid in member_pids], dtype=np.int64) if require else None

    @classmethod
    def build(
        cls, member_pids: List[str], dataset: PDData, *, ignore_cluster_seeds: bool = False
    ) -> Optional["_PreparedConflictArrays"]:
        member_papers = [dataset.papers[pid] for pid in member_pids]

        pub_sids: Dict[str, Set[str]] = defaultdict(set)
        strict_pub_keys: Set[str] = set()
        doi_suffixes: Set[str] = set()
        doi_meta = _IdCorroborationMeta()
        pmids: Set[str] = set()
        pmid_meta = _IdCorroborationMeta()
        boilerplate_count = 0
        boiler_pdfs: Set[Optional[str]] = set()
        header_hashes: Dict[str, Set[str]] = defaultdict(set)
        has_notice = False
        has_non_notice = False

        for pid, paper in zip(member_pids, member_papers):
            if (
                paper.allow_merge_distinct_ids is not True
                and isinstance(paper.source_id, str)
                and paper.source_id.strip()
            ):
                key = source_key(paper.source)
                if key:
                    pub_sids[key].add(paper.source_id.strip())
                    if _is_strict_publisher(paper):
                        strict_pub_keys.add(key)
            suffix = _doi_suffix(paper)
            if suffix is not None:
                doi_suffixes.add(suffix)
                doi_meta.add(paper)
            if paper.pmid is not None:
                pmids.add(paper.pmid)
                pmid_meta.add(paper)
            if _is_boilerplate_title(paper.title):
                boilerplate_count += 1
                boiler_pdfs.add(
                    paper.pdf_hash if paper.pdf_hash and paper.pdf_hash not in dataset.multi_doi_pdf_hashes else None
                )
            if pid in dataset.running_headers and paper.title and paper.pdf_hash:
                header_hashes[paper.title].add(paper.pdf_hash)
            if pid in dataset.correction_notices:
                has_notice = True
            else:
                has_non_notice = True

        maybe_pub = any(len(pub_sids[k]) >= 2 for k in strict_pub_keys)
        maybe_doi = len(doi_suffixes) >= 2 and doi_meta.can_corroborate_self()
        maybe_pmid = len(pmids) >= 2 and pmid_meta.can_corroborate_self()
        maybe_boiler = boilerplate_count >= 2 and not (len(boiler_pdfs) == 1 and None not in boiler_pdfs)
        maybe_header = any(len(hashes) >= 2 for hashes in header_hashes.values())
        maybe_notice = has_notice and has_non_notice
        if not (maybe_pub or maybe_doi or maybe_pmid or maybe_boiler or maybe_header or maybe_notice):
            return None

        return cls(
            member_pids,
            member_papers,
            dataset,
            maybe_pub=maybe_pub,
            maybe_doi=maybe_doi,
            maybe_pmid=maybe_pmid,
            maybe_boiler=maybe_boiler,
            maybe_header=maybe_header,
            maybe_notice=maybe_notice,
            ignore_cluster_seeds=ignore_cluster_seeds,
        )

    def _mark_abstract_matches(self, i_cand: np.ndarray, j_cand: np.ndarray, evidence: np.ndarray) -> None:
        unresolved = np.flatnonzero(~evidence)
        if len(unresolved) == 0:
            return
        if not self._abs_index_built and len(unresolved) <= 64:
            for pos in unresolved.tolist():
                if _same_long_abstract(self.member_papers[int(i_cand[pos])], self.member_papers[int(j_cand[pos])]):
                    evidence[pos] = True
            return
        if not self._abs_index_built:
            self.abs_index = _AbstractIndex.build(self.member_papers)
            self._abs_index_built = True
        if self.abs_index is not None:
            self.abs_index.mark_matches(i_cand, j_cand, evidence)

    def eval_pairs(self, i_sub: np.ndarray, j_sub: np.ndarray, uri_evidence: Optional[np.ndarray] = None) -> np.ndarray:
        conflict_mask = np.zeros(len(i_sub), dtype=bool)

        if self.maybe_notice and self.is_notice is not None:
            conflict_mask |= self.is_notice[i_sub] != self.is_notice[j_sub]

        need_meta = self.maybe_pub or self.maybe_doi or self.maybe_pmid or self.maybe_boiler or self.maybe_header
        if need_meta:
            both_years = (self.years[i_sub] > 0) & (self.years[j_sub] > 0)
            year_gap = np.where(both_years, np.abs(self.years[i_sub] - self.years[j_sub]), 0)
            both_surnames = (self.surname_ids[i_sub] > 0) & (self.surname_ids[j_sub] > 0)
            same_surname = both_surnames & (self.surname_ids[i_sub] == self.surname_ids[j_sub])
            diff_surname = both_surnames & (self.surname_ids[i_sub] != self.surname_ids[j_sub])

            if (
                self.maybe_pub
                and self.pub_keys is not None
                and self.sid_ids is not None
                and self.allow_merge_true is not None
                and self.strict_pub is not None
            ):
                same_title = (self.title_ids[i_sub] > 0) & (self.title_ids[i_sub] == self.title_ids[j_sub])
                reprint_exempt = same_title & same_surname & (~self.is_short[i_sub] | (year_gap < 3))
                conflict_mask |= (
                    (self.pub_keys[i_sub] > 0)
                    & (self.pub_keys[i_sub] == self.pub_keys[j_sub])
                    & ~self.allow_merge_true[i_sub]
                    & ~self.allow_merge_true[j_sub]
                    & (self.strict_pub[i_sub] | self.strict_pub[j_sub])
                    & (self.sid_ids[i_sub] > 0)
                    & (self.sid_ids[j_sub] > 0)
                    & (self.sid_ids[i_sub] != self.sid_ids[j_sub])
                    & ~reprint_exempt
                )

            if self.maybe_doi or self.maybe_pmid:
                both_short = self.is_short[i_sub] & self.is_short[j_sub]
                corroborated = (diff_surname & (both_short | (year_gap >= 3))) | (
                    both_short & (year_gap >= 5) & ~both_surnames
                )
                if self.maybe_doi and self.doi_suf_ids is not None:
                    conflict_mask |= (
                        (self.doi_suf_ids[i_sub] > 0)
                        & (self.doi_suf_ids[j_sub] > 0)
                        & (self.doi_suf_ids[i_sub] != self.doi_suf_ids[j_sub])
                        & corroborated
                    )
                if self.maybe_pmid:
                    conflict_mask |= (
                        (self.pmid_ids[i_sub] > 0)
                        & (self.pmid_ids[j_sub] > 0)
                        & (self.pmid_ids[i_sub] != self.pmid_ids[j_sub])
                        & corroborated
                    )

            if (self.maybe_boiler or self.maybe_header) and self.pdf_ids is not None:
                if self.maybe_boiler and self.is_boiler is not None and self.non_container_pdf_ids is not None:
                    same_non_container_pdf = (self.non_container_pdf_ids[i_sub] > 0) & (
                        self.non_container_pdf_ids[i_sub] == self.non_container_pdf_ids[j_sub]
                    )
                    boiler_disagree = (
                        diff_surname
                        | (both_years & (year_gap >= 2))
                        | (
                            (self.pmid_ids[i_sub] > 0)
                            & (self.pmid_ids[j_sub] > 0)
                            & (self.pmid_ids[i_sub] != self.pmid_ids[j_sub])
                        )
                        | (
                            (self.pdf_ids[i_sub] > 0)
                            & (self.pdf_ids[j_sub] > 0)
                            & (self.pdf_ids[i_sub] != self.pdf_ids[j_sub])
                            & ~same_surname
                        )
                    )
                    if self.doi_suf_ids is not None:
                        boiler_disagree |= (
                            (self.doi_suf_ids[i_sub] > 0)
                            & (self.doi_suf_ids[j_sub] > 0)
                            & (self.doi_suf_ids[i_sub] != self.doi_suf_ids[j_sub])
                        )
                    conflict_mask |= (
                        self.is_boiler[i_sub] & self.is_boiler[j_sub] & ~same_non_container_pdf & boiler_disagree
                    )
                if self.maybe_header and self.is_header is not None:
                    conflict_mask |= (
                        self.is_header[i_sub]
                        & self.is_header[j_sub]
                        & (self.title_ids[i_sub] == self.title_ids[j_sub])
                        & (self.pdf_ids[i_sub] != self.pdf_ids[j_sub])
                        & ~same_surname
                    )

        if self.req_ids is not None and conflict_mask.any():
            conflict_mask &= ~((self.req_ids[i_sub] >= 0) & (self.req_ids[i_sub] == self.req_ids[j_sub]))

        if not conflict_mask.any():
            return conflict_mask

        cand = np.flatnonzero(conflict_mask)
        ic = i_sub[cand]
        jc = j_sub[cand]
        evidence = (
            ((self.doi_ids[ic] > 0) & (self.doi_ids[ic] == self.doi_ids[jc]))
            | ((self.pmid_ids[ic] > 0) & (self.pmid_ids[ic] == self.pmid_ids[jc]))
            | ((self.arxiv_ids[ic] > 0) & (self.arxiv_ids[ic] == self.arxiv_ids[jc]))
            | ((self.abs_prefix_ids[ic] > 0) & (self.abs_prefix_ids[ic] == self.abs_prefix_ids[jc]))
        )
        if uri_evidence is not None:
            evidence |= uri_evidence[cand]
        self._mark_abstract_matches(ic, jc, evidence)
        if evidence.any():
            conflict_mask[cand[evidence]] = False

        return conflict_mask


def _cross_lists_conflict(
    list_a: List[str], list_b: List[str], dataset: PDData, *, ignore_cluster_seeds: bool = False
) -> bool:
    """True if any cross-pair (a in list_a, b in list_b) triggers a post-cluster conflict.

    Evaluates strictly O(|list_a| * |list_b|) cross-pairs in bounded memory chunks, never
    computing intra-group pairs (avoiding cubic scaling when small roots merge into a large root).
    """
    na, nb = len(list_a), len(list_b)
    if na == 0 or nb == 0:
        return False
    if na > nb:
        list_a, list_b = list_b, list_a
        na, nb = nb, na

    require = {} if ignore_cluster_seeds else dataset.cluster_seeds_require
    if na * nb <= 256:
        for pid_a in list_a:
            seed_a = require.get(pid_a)
            for pid_b in list_b:
                if seed_a is not None and require.get(pid_b) == seed_a:
                    continue
                if dataset.has_post_cluster_conflict(pid_a, pid_b):
                    return True
        return False

    # Fast 4x4 probe: conflicting publisher/DOI/PMID clusters typically trigger immediately.
    for pid_a in list_a[:4]:
        seed_a = require.get(pid_a)
        for pid_b in list_b[:4]:
            if seed_a is not None and require.get(pid_b) == seed_a:
                continue
            if dataset.has_post_cluster_conflict(pid_a, pid_b):
                return True

    member_pids = list_a + list_b
    prep = _PreparedConflictArrays.build(member_pids, dataset, ignore_cluster_seeds=ignore_cluster_seeds)
    if prep is None:
        return False

    uri_a: Dict[str, List[int]] = defaultdict(list)
    for idx in range(na):
        uris = prep.member_papers[idx].source_uris
        if uris:
            for uri in set(uris):
                uri_a[uri].append(idx)
    shared_uris: Dict[str, Tuple[np.ndarray, List[int]]] = {}
    if uri_a:
        uri_b: Dict[str, List[int]] = defaultdict(list)
        for idx in range(nb):
            uris = prep.member_papers[na + idx].source_uris
            if uris:
                for uri in set(uris):
                    if uri in uri_a:
                        uri_b[uri].append(idx)
        for uri, b_idxs in uri_b.items():
            shared_uris[uri] = (np.array(uri_a[uri], dtype=np.int32), b_idxs)

    chunk_b = max(1, 250_000 // na)
    a_range = np.arange(na, dtype=np.int32)
    for j0 in range(0, nb, chunk_b):
        j1 = min(nb, j0 + chunk_b)
        cb = j1 - j0
        i_chunk = np.repeat(a_range, cb)
        j_chunk = np.tile(np.arange(na + j0, na + j1, dtype=np.int32), na)
        uri_ev: Optional[np.ndarray] = None
        if shared_uris:
            uri_ev_2d = np.zeros((na, cb), dtype=bool)
            for a_arr, b_idxs in shared_uris.values():
                local_b = [b_i - j0 for b_i in b_idxs if j0 <= b_i < j1]
                if local_b:
                    uri_ev_2d[np.ix_(a_arr, np.array(local_b, dtype=np.int32))] = True
            uri_ev = uri_ev_2d.ravel()
        if prep.eval_pairs(i_chunk, j_chunk, uri_ev).any():
            return True
    return False


def _canonical_block_supervision(
    block_paper_ids: List[str],
    partial_supervision: Optional[Dict[Tuple[str, str], Union[int, float]]],
) -> Dict[Tuple[str, str], Union[int, float]]:
    """Resolve bidirectional partial_supervision entries for one block in block-order precedence."""
    if not partial_supervision:
        return {}
    pos = {pid: idx for idx, pid in enumerate(block_paper_ids)}
    resolved: Dict[Tuple[str, str], Union[int, float]] = {}
    for in_block_order in (False, True):
        for (pa, pb), val in partial_supervision.items():
            ia = pos.get(pa)
            ib = pos.get(pb)
            if ia is None or ib is None or ia == ib or (ia < ib) != in_block_order:
                continue
            key = (pa, pb) if ia < ib else (pb, pa)
            resolved[key] = val
    return resolved


def _partition_block_supervision(
    block_keys: List[Any],
    titled_blocks: Dict[Any, List[str]],
    null_blocks: Dict[Any, List[str]],
    partial_supervision: Optional[Dict[Tuple[str, str], Union[int, float]]],
) -> Dict[Any, Dict[Tuple[str, str], Union[int, float]]]:
    """Partition and canonicalize partial_supervision across blocks in O(|blocks| + |ps|)."""
    if not partial_supervision:
        return {}
    places: Dict[str, List[Tuple[Any, int]]] = defaultdict(list)
    for bkey in block_keys:
        idx = 0
        for pid in titled_blocks.get(bkey, ()):
            places[pid].append((bkey, idx))
            idx += 1
        for pid in null_blocks.get(bkey, ()):
            places[pid].append((bkey, idx))
            idx += 1
    out: Dict[Any, Dict[Tuple[str, str], Union[int, float]]] = defaultdict(dict)
    for in_block_order in (False, True):
        for (pa, pb), val in partial_supervision.items():
            for bkey, ia in places.get(pa, ()):
                for obkey, ib in places.get(pb, ()):
                    if obkey != bkey or ia == ib or (ia < ib) != in_block_order:
                        continue
                    key = (pa, pb) if ia < ib else (pb, pa)
                    out[bkey][key] = val
    return out


def _bucket_condensed_offset_chunks(bucket: List[int], m: int, chunk_pairs: int = 65_536) -> Iterator[np.ndarray]:
    """Yield condensed offsets for all pairs inside a sorted local-index bucket in bounded chunks."""
    k = len(bucket)
    if k < 2:
        return
    arr = np.asarray(bucket, dtype=np.int64)
    if k * (k - 1) // 2 <= chunk_pairs:
        bi, bj = np.triu_indices(k, k=1)
        yield condensed_offsets(arr[bi], arr[bj], m)
        return
    for bi, bj, _ in _condensed_pair_chunks(k, chunk_pairs):
        yield condensed_offsets(arr[bi], arr[bj], m)


def _cross_condensed_offset_chunks(
    arr_a: np.ndarray, arr_b: np.ndarray, n: int, chunk_pairs: int = 65_536
) -> Iterator[np.ndarray]:
    """Yield condensed offsets for the Cartesian product arr_a x arr_b in bounded chunks."""
    na, nb = len(arr_a), len(arr_b)
    if na == 0 or nb == 0:
        return
    if na > nb:
        arr_a, arr_b = arr_b, arr_a
        na, nb = nb, na
    step_b = max(1, chunk_pairs // na)
    for b0 in range(0, nb, step_b):
        sub_b = arr_b[b0 : b0 + step_b]
        ia = np.repeat(arr_a, len(sub_b))
        ib = np.tile(sub_b, na)
        yield condensed_offsets(np.minimum(ia, ib), np.maximum(ia, ib), n)


def _condensed_offsets_to_pairs(offsets: np.ndarray, m: int) -> Tuple[np.ndarray, np.ndarray]:
    """Invert condensed_offsets for a subset of offsets without materializing triu_indices(m, k=1)."""
    if len(offsets) == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    row_ends = np.cumsum(np.arange(m - 1, 0, -1, dtype=np.int64))
    left = row_ends.searchsorted(offsets, side="right")
    right = m - (row_ends[left] - offsets)
    return left, right


def _eval_titled_triangle(
    prep: _PreparedConflictArrays,
    m: int,
    uri_sets: Optional[List[Set[str]]] = None,
    chunk_pairs: int = 65_536,
) -> Optional[np.ndarray]:
    """Evaluate the m-paper upper triangle in bounded chunks, lazily allocating the bool mask."""
    total = m * (m - 1) // 2
    conflict_mask: Optional[np.ndarray] = None
    for left, right, start in _condensed_pair_chunks(m, chunk_pairs):
        uri_ev: Optional[np.ndarray] = None
        if uri_sets is not None:
            uri_ev = np.fromiter(
                (
                    bool(uri_sets[int(a)] and not uri_sets[int(a)].isdisjoint(uri_sets[int(b)]))
                    for a, b in zip(left, right)
                ),
                dtype=bool,
                count=len(left),
            )
        cm = prep.eval_pairs(left, right, uri_ev)
        if cm.any():
            if conflict_mask is None:
                conflict_mask = np.zeros(total, dtype=bool)
            conflict_mask[start : start + len(cm)] = cm
    return conflict_mask


def _cluster_conflict_mask(
    member_pids: List[str],
    dataset: PDData,
    partial_supervision: Dict[Tuple[str, str], Union[int, float]],
    ignore_cluster_seeds: bool = False,
) -> Optional[np.ndarray]:
    """Return condensed bool conflict_mask for a cluster, or None if no safeguards trigger.

    Uses an O(|C|) bucket and corroboration screen first, then evaluates exact conflict semantics
    in bounded vectorized chunks without materializing full O(|C|^2) index or temporary arrays.
    """
    m = len(member_pids)
    prep = _PreparedConflictArrays.build(member_pids, dataset, ignore_cluster_seeds=ignore_cluster_seeds)
    if prep is None:
        return None

    uri_sets: Optional[List[Set[str]]] = None
    if any(p.source_uris for p in prep.member_papers):
        uri_sets = [set(p.source_uris) if p.source_uris else set() for p in prep.member_papers]

    conflict_mask = _eval_titled_triangle(prep, m, uri_sets)
    if conflict_mask is None:
        return None

    if partial_supervision:
        pid_to_local = {pid: idx for idx, pid in enumerate(member_pids)}
        for pid_a, pid_b in partial_supervision:
            ia = pid_to_local.get(pid_a)
            ib = pid_to_local.get(pid_b)
            if ia is not None and ib is not None and ia != ib:
                if ia > ib:
                    ia, ib = ib, ia
                conflict_mask[ia * m - ia * (ia + 1) // 2 + (ib - ia - 1)] = False

    if not conflict_mask.any():
        return None
    return conflict_mask


def _cluster_conflict_pairs(
    member_pids: List[str],
    dataset: PDData,
    partial_supervision: Dict[Tuple[str, str], Union[int, float]],
    ignore_cluster_seeds: bool = False,
) -> List[Tuple[int, int]]:
    """Return local (i, j) pairs inside one cluster that violate a post-clustering safeguard."""
    conflict_mask = _cluster_conflict_mask(member_pids, dataset, partial_supervision, ignore_cluster_seeds)
    if conflict_mask is None:
        return []
    ci, cj = _condensed_offsets_to_pairs(np.flatnonzero(conflict_mask), len(member_pids))
    return [(int(a), int(b)) for a, b in zip(ci.tolist(), cj.tolist())]


def _augmented_cluster_conflict_mask(
    member_pids: List[str],
    must_link_ctx: _MustLinkContext,
    dataset: PDData,
    partial_supervision: Dict[Tuple[str, str], Union[int, float]],
    ignore_cluster_seeds: bool = False,
    *,
    null_supervision: Optional[Dict[Tuple[str, str], Union[int, float]]] = None,
) -> Optional[np.ndarray]:
    """Evaluate conflicts for a titled cluster including null-title companions of mixed must-link components.

    Evaluates Titled x Titled, Extra-Null x Titled, and Extra-Null x Extra-Null pairs in bounded
    chunks, projecting inter-component conflicts onto the m x m titled condensed mask.
    """
    m = len(member_pids)
    cids_with_nulls: Dict[int, List[int]] = defaultdict(list)
    cids_all: Dict[int, List[int]] = defaultdict(list)
    for local_idx, pid in enumerate(member_pids):
        cid = must_link_ctx.titled_to_comp.get(pid)
        if cid is not None:
            cids_all[cid].append(local_idx)
            if cid in must_link_ctx.comp_nulls:
                cids_with_nulls[cid].append(local_idx)

    if not cids_with_nulls:
        conflict_mask = _cluster_conflict_mask(member_pids, dataset, partial_supervision, ignore_cluster_seeds)
        if conflict_mask is None:
            return None
        for local_idxs in cids_all.values():
            if len(local_idxs) > 1:
                for offs in _bucket_condensed_offset_chunks(local_idxs, m):
                    conflict_mask[offs] = False
        if not conflict_mask.any():
            return None
        return conflict_mask

    cid_to_gid: Dict[int, int] = {}
    gid_to_titled: List[List[int]] = []
    owner_gid_list: List[int] = [0] * m
    for local_idx, pid in enumerate(member_pids):
        cid = must_link_ctx.titled_to_comp.get(pid)
        if cid is not None:
            gid = cid_to_gid.get(cid)
            if gid is None:
                gid = len(gid_to_titled)
                cid_to_gid[cid] = gid
                gid_to_titled.append([])
            gid_to_titled[gid].append(local_idx)
            owner_gid_list[local_idx] = gid
        else:
            gid = len(gid_to_titled)
            gid_to_titled.append([local_idx])
            owner_gid_list[local_idx] = gid

    extra_null_pids: List[str] = []
    null_comp_ranges: List[Tuple[int, int]] = []
    for cid in sorted(cids_with_nulls, key=lambda c: len(must_link_ctx.comp_nulls[c])):
        gid = cid_to_gid[cid]
        start = m + len(extra_null_pids)
        for npid in must_link_ctx.comp_nulls[cid]:
            extra_null_pids.append(npid)
            owner_gid_list.append(gid)
        null_comp_ranges.append((start, m + len(extra_null_pids)))

    aug_pids = member_pids + extra_null_pids
    total_m = len(aug_pids)
    prep = _PreparedConflictArrays.build(aug_pids, dataset, ignore_cluster_seeds=ignore_cluster_seeds)
    if prep is None:
        return None

    owner_gid = np.asarray(owner_gid_list, dtype=np.int32)
    gid_first_titled = np.asarray([ts[0] for ts in gid_to_titled], dtype=np.int64)
    multi_gid_mask = np.asarray([len(ts) > 1 for ts in gid_to_titled], dtype=bool)
    multi_titled_gids = np.flatnonzero(multi_gid_mask).tolist()

    uri_sets: Optional[List[Set[str]]] = None
    if any(p.source_uris for p in prep.member_papers):
        uri_sets = [set(p.source_uris) if p.source_uris else set() for p in prep.member_papers]

    conflict_mask = _eval_titled_triangle(prep, m, uri_sets)
    # Direct titled-titled partial supervision overrides direct heuristic conflicts on that pair,
    # but must NOT erase conflicts projected from an unsupervised null-title companion below.
    if partial_supervision and conflict_mask is not None:
        pid_to_local = {pid: idx for idx, pid in enumerate(member_pids)}
        for pid_a, pid_b in partial_supervision:
            ia = pid_to_local.get(pid_a)
            ib = pid_to_local.get(pid_b)
            if ia is not None and ib is not None and ia != ib:
                if ia > ib:
                    ia, ib = ib, ia
                conflict_mask[ia * m - ia * (ia + 1) // 2 + (ib - ia - 1)] = False
    total_pairs = m * (m - 1) // 2

    def _uri_ev_for(i_arr: np.ndarray, j_arr: np.ndarray) -> Optional[np.ndarray]:
        if uri_sets is None:
            return None
        return np.fromiter(
            (
                bool(uri_sets[int(a)] and not uri_sets[int(a)].isdisjoint(uri_sets[int(b)]))
                for a, b in zip(i_arr, j_arr)
            ),
            dtype=bool,
            count=len(i_arr),
        )

    n_gids = len(gid_to_titled)
    seen_multi: Optional[np.ndarray] = None
    gid_sizes = np.asarray([len(ts) for ts in gid_to_titled], dtype=np.int32)
    gid_arrs: Optional[List[np.ndarray]] = None
    small_pad: Optional[np.ndarray] = None
    small_cap = 8

    def _project_hits(i_hits: np.ndarray, j_hits: np.ndarray) -> None:
        nonlocal conflict_mask, seen_multi, gid_arrs, small_pad
        ga = owner_gid[i_hits]
        gb = owner_gid[j_hits]
        diff = ga != gb
        if not diff.any():
            return
        i_hits, j_hits, ga, gb = i_hits[diff], j_hits[diff], ga[diff], gb[diff]
        null_sup = partial_supervision if null_supervision is None else null_supervision
        if null_sup:
            keep = np.fromiter(
                (
                    (aug_pids[int(a)], aug_pids[int(b)]) not in null_sup
                    and (aug_pids[int(b)], aug_pids[int(a)]) not in null_sup
                    for a, b in zip(i_hits, j_hits)
                ),
                dtype=bool,
                count=len(i_hits),
            )
            if not keep.any():
                return
            ga, gb = ga[keep], gb[keep]
        if conflict_mask is None:
            conflict_mask = np.zeros(total_pairs, dtype=bool)
        if not multi_titled_gids:
            ia = gid_first_titled[ga]
            ib = gid_first_titled[gb]
            conflict_mask[condensed_offsets(np.minimum(ia, ib), np.maximum(ia, ib), m)] = True
            return
        # Keep single-titled x single-titled hits fully vectorized even when a multi-titled
        # component exists in the same cluster; deduplicate multi-titled component pairs in a
        # compact boolean bitmap and vectorize small-component expansions.
        is_multi = multi_gid_mask[ga] | multi_gid_mask[gb]
        single_mask = ~is_multi
        if single_mask.any():
            ia = gid_first_titled[ga[single_mask]]
            ib = gid_first_titled[gb[single_mask]]
            conflict_mask[condensed_offsets(np.minimum(ia, ib), np.maximum(ia, ib), m)] = True
        if is_multi.any():
            if seen_multi is None:
                seen_multi = np.zeros(n_gids * (n_gids - 1) // 2, dtype=bool)
            g_lo = np.minimum(ga[is_multi], gb[is_multi]).astype(np.int64, copy=False)
            g_hi = np.maximum(ga[is_multi], gb[is_multi]).astype(np.int64, copy=False)
            g_off = condensed_offsets(g_lo, g_hi, n_gids)
            unseen = ~seen_multi[g_off]
            if unseen.any():
                new_off = np.unique(g_off[unseen])
                seen_multi[new_off] = True
                ng1, ng2 = _condensed_offsets_to_pairs(new_off, n_gids)
                both_small = (gid_sizes[ng1] <= small_cap) & (gid_sizes[ng2] <= small_cap)
                if both_small.any():
                    if small_pad is None:
                        max_s = int(gid_sizes[gid_sizes <= small_cap].max())
                        small_pad = np.full((n_gids, max_s), -1, dtype=np.int64)
                        for g_idx, ts in enumerate(gid_to_titled):
                            if len(ts) <= max_s:
                                small_pad[g_idx, : len(ts)] = ts
                    s1 = ng1[both_small]
                    s2 = ng2[both_small]
                    w = small_pad.shape[1]
                    pair_chunk = max(1, 65_536 // (w * w))
                    for p0 in range(0, len(s1), pair_chunk):
                        p1 = min(len(s1), p0 + pair_chunk)
                        a_mat = small_pad[s1[p0:p1]]
                        b_mat = small_pad[s2[p0:p1]]
                        a_exp = np.broadcast_to(a_mat[:, :, None], (p1 - p0, w, w))
                        b_exp = np.broadcast_to(b_mat[:, None, :], (p1 - p0, w, w))
                        valid = (a_exp >= 0) & (b_exp >= 0)
                        ia_v = a_exp[valid]
                        ib_v = b_exp[valid]
                        conflict_mask[condensed_offsets(np.minimum(ia_v, ib_v), np.maximum(ia_v, ib_v), m)] = True
                if (~both_small).any():
                    if gid_arrs is None:
                        gid_arrs = [np.asarray(ts, dtype=np.int64) for ts in gid_to_titled]
                    for g1, g2 in zip(ng1[~both_small].tolist(), ng2[~both_small].tolist()):
                        for offs in _cross_condensed_offset_chunks(gid_arrs[g1], gid_arrs[g2], m):
                            conflict_mask[offs] = True

    max_chunk = 65_536
    chunk_i = max(1, max_chunk // max(1, m))
    for i0 in range(m, total_m, chunk_i):
        i1 = min(total_m, i0 + chunk_i)
        i_c = np.repeat(np.arange(i0, i1, dtype=np.int32), m)
        j_c = np.tile(np.arange(m, dtype=np.int32), i1 - i0)
        cm = prep.eval_pairs(i_c, j_c, _uri_ev_for(i_c, j_c))
        if cm.any():
            _project_hits(i_c[cm], j_c[cm])

    if len(null_comp_ranges) >= 2:

        def _eval_null_rect(r0: int, r1: int, c0: int, c1: int) -> None:
            nr = r1 - r0
            nc = c1 - c0
            if nr <= 0 or nc <= 0:
                return
            step_r = max(1, max_chunk // max(1, min(nc, max_chunk)))
            for i0 in range(r0, r1, step_r):
                i1 = min(r1, i0 + step_r)
                ni = i1 - i0
                step_c = max(1, max_chunk // max(1, ni))
                for j0 in range(c0, c1, step_c):
                    j1 = min(c1, j0 + step_c)
                    i_c = np.repeat(np.arange(i0, i1, dtype=np.int32), j1 - j0)
                    j_c = np.tile(np.arange(j0, j1, dtype=np.int32), ni)
                    cm = prep.eval_pairs(i_c, j_c, _uri_ev_for(i_c, j_c))
                    if cm.any():
                        _project_hits(i_c[cm], j_c[cm])

        # Evaluate only strictly cross-component extra-null pairs: group consecutive small components
        # (< 64) for vectorized upper-triangle chunks, and emit exact cross-component rectangles for
        # large components so uneven sizes (e.g. 1 vs 7,999) never evaluate intra-component pairs.
        idx_r = 0
        n_ranges = len(null_comp_ranges)
        while idx_r < n_ranges:
            s_r, e_r = null_comp_ranges[idx_r]
            if (e_r - s_r) >= 64:
                if e_r < total_m:
                    _eval_null_rect(s_r, e_r, e_r, total_m)
                idx_r += 1
            else:
                run_start = s_r
                run_ranges: List[Tuple[int, int]] = []
                while idx_r < n_ranges and (null_comp_ranges[idx_r][1] - null_comp_ranges[idx_r][0]) < 64:
                    run_ranges.append(null_comp_ranges[idx_r])
                    idx_r += 1
                run_end = run_ranges[-1][1]
                if run_end < total_m:
                    _eval_null_rect(run_start, run_end, run_end, total_m)
                if len(run_ranges) >= 2:
                    run_len = run_end - run_start
                    comp_end = np.empty(run_len, dtype=np.int32)
                    for rs, re in run_ranges:
                        comp_end[rs - run_start : re - run_start] = re
                    chunk_ni = max(1, max_chunk // max(1, run_len))
                    for i0 in range(run_start, run_end, chunk_ni):
                        i1 = min(run_end, i0 + chunk_ni)
                        ni = i1 - i0
                        chunk_nj = max(1, max_chunk // max(1, ni))
                        for j0 in range(i0, run_end, chunk_nj):
                            j1 = min(run_end, j0 + chunk_nj)
                            i_c = np.repeat(np.arange(i0, i1, dtype=np.int32), j1 - j0)
                            j_c = np.tile(np.arange(j0, j1, dtype=np.int32), ni)
                            cross = j_c >= comp_end[i_c - run_start]
                            if not cross.any():
                                continue
                            i_c, j_c = i_c[cross], j_c[cross]
                            cm = prep.eval_pairs(i_c, j_c, _uri_ev_for(i_c, j_c))
                            if cm.any():
                                _project_hits(i_c[cm], j_c[cm])

    if conflict_mask is None or not conflict_mask.any():
        return None

    # Never mark titled pairs in the same must-link component or sharing a require seed or direct supervision.
    for gid in multi_titled_gids:
        for offs in _bucket_condensed_offset_chunks(gid_to_titled[gid], m):
            conflict_mask[offs] = False
    if not ignore_cluster_seeds and dataset.cluster_seeds_require:
        seed_buckets: Dict[int, List[int]] = defaultdict(list)
        for idx, pid in enumerate(member_pids):
            seed = dataset.cluster_seeds_require.get(pid)
            if seed is not None:
                seed_buckets[seed].append(idx)
        for bucket in seed_buckets.values():
            if len(bucket) > 1:
                for offs in _bucket_condensed_offset_chunks(bucket, m):
                    conflict_mask[offs] = False
    if partial_supervision:
        pid_to_local = {pid: idx for idx, pid in enumerate(member_pids)}
        for (pid_a, pid_b), dist_val in partial_supervision.items():
            if dist_val != 0:
                continue
            ia = pid_to_local.get(pid_a)
            ib = pid_to_local.get(pid_b)
            if ia is not None and ib is not None and ia != ib:
                if ia > ib:
                    ia, ib = ib, ia
                conflict_mask[ia * m - ia * (ia + 1) // 2 + (ib - ia - 1)] = False

    if not conflict_mask.any():
        return None
    return conflict_mask


def _cluster_hard_cannot_mask(
    member_pids: List[str],
    dataset: PDData,
    partial_supervision: Dict[Tuple[str, str], Union[int, float]],
    *,
    dont_merge_cluster_seeds: bool = True,
    use_cluster_seeds: bool = True,
    must_link_ctx: Optional[_MustLinkContext] = None,
    disallow_partners: Optional[Dict[str, Set[str]]] = None,
) -> Optional[np.ndarray]:
    """Detect hard cannot-link violations inside one cluster (e.g. when average linkage dilutes LARGE_DISTANCE)."""
    m = len(member_pids)
    total = m * (m - 1) // 2
    hard_mask: Optional[np.ndarray] = None
    pid_to_local: Optional[Dict[str, int]] = None

    def _get_pid_to_local() -> Dict[str, int]:
        nonlocal pid_to_local
        if pid_to_local is None:
            pid_to_local = {pid: idx for idx, pid in enumerate(member_pids)}
        return pid_to_local

    def _ps_allows(pa: str, pb: str) -> bool:
        if not partial_supervision:
            return False
        if (pa, pb) in partial_supervision and partial_supervision[(pa, pb)] < LARGE_DISTANCE:
            return True
        if (pb, pa) in partial_supervision and partial_supervision[(pb, pa)] < LARGE_DISTANCE:
            return True
        return False

    if (
        use_cluster_seeds
        and dont_merge_cluster_seeds
        and (dataset.cluster_seeds_require or (must_link_ctx is not None and must_link_ctx.inherited_req_seeds))
    ):
        inh_map = must_link_ctx.inherited_req_seeds if must_link_ctx is not None else {}
        req_map = dataset.cluster_seeds_require
        by_seed: Dict[int, List[int]] = defaultdict(list)
        for idx, pid in enumerate(member_pids):
            seed = inh_map.get(pid)
            if seed is None:
                seed = req_map.get(pid)
            if seed is not None:
                by_seed[seed].append(idx)
        if len(by_seed) >= 2:
            seed_arr = np.full(m, -1, dtype=np.int64)
            for s_val, idxs in by_seed.items():
                seed_arr[idxs] = s_val
            hard_mask = np.zeros(total, dtype=bool)
            for left, right, start in _condensed_pair_chunks(m, 65_536):
                sl, sr = seed_arr[left], seed_arr[right]
                hard_mask[start : start + len(left)] = (sl >= 0) & (sr >= 0) & (sl != sr)

    if use_cluster_seeds and dataset.cluster_seeds_disallow:
        disallow = disallow_partners if disallow_partners is not None else dataset._disallow_partners()
        p2l = _get_pid_to_local()
        for local_idx, pid in enumerate(member_pids):
            others = disallow.get(pid)
            if not others:
                continue
            for other in others:
                j = p2l.get(other)
                if j is not None and j > local_idx and not _ps_allows(pid, other):
                    if hard_mask is None:
                        hard_mask = np.zeros(total, dtype=bool)
                    hard_mask[local_idx * m - local_idx * (local_idx + 1) // 2 + (j - local_idx - 1)] = True

    if partial_supervision:
        p2l = _get_pid_to_local()
        for (pa, pb), dist_val in partial_supervision.items():
            ia = p2l.get(pa)
            ib = p2l.get(pb)
            if ia is None or ib is None or ia == ib:
                continue
            if ia > ib:
                ia, ib = ib, ia
            off = ia * m - ia * (ia + 1) // 2 + (ib - ia - 1)
            if dist_val >= LARGE_DISTANCE:
                if hard_mask is None:
                    hard_mask = np.zeros(total, dtype=bool)
                hard_mask[off] = True
            elif hard_mask is not None:
                hard_mask[off] = False

    if must_link_ctx is not None and must_link_ctx.comp_cannot_adj:
        by_comp: Dict[int, List[int]] = defaultdict(list)
        for idx, pid in enumerate(member_pids):
            cid = must_link_ctx.comp_of.get(pid)
            if cid is not None:
                by_comp[cid].append(idx)
        if len(by_comp) >= 2:
            for ca, idxs_a in by_comp.items():
                cbs = must_link_ctx.comp_cannot_adj.get(ca)
                if not cbs:
                    continue
                arr_a = np.asarray(idxs_a, dtype=np.int64)
                for cb in cbs:
                    if cb <= ca or cb not in by_comp:
                        continue
                    arr_b = np.asarray(by_comp[cb], dtype=np.int64)
                    if hard_mask is None:
                        hard_mask = np.zeros(total, dtype=bool)
                    for offs in _cross_condensed_offset_chunks(arr_a, arr_b, m):
                        hard_mask[offs] = True

    if hard_mask is None or not hard_mask.any():
        return None
    return hard_mask


def _refine_conflicting_clusters(
    titled_paper_ids: List[str],
    labels: List[int],
    distances: np.ndarray,
    dataset: PDData,
    make_cluster_model: Any,
    partial_supervision: Dict[Tuple[str, str], Union[int, float]],
    ignore_cluster_seeds: bool = False,
    dont_merge_cluster_seeds: bool = True,
    must_link_ctx: Optional[_MustLinkContext] = None,
    *,
    check_post_cluster_conflicts: bool = True,
    use_cluster_seeds: bool = True,
    disallow_partners: Optional[Dict[str, Set[str]]] = None,
) -> List[int]:
    """Split only clusters that contain a high-confidence conflict, without merging across clusters.

    Re-clusters each conflicting cluster independently using its existing submatrix of pairwise
    distances with a non-dilutable separation on conflicting pairs. Because every output subcluster
    is a subset of its input cluster, this cannot introduce any cross-cluster merges.
    """
    if check_post_cluster_conflicts and not hasattr(dataset, "has_post_cluster_conflict"):
        check_post_cluster_conflicts = False
    if (
        not check_post_cluster_conflicts
        and not partial_supervision
        and (must_link_ctx is None or not must_link_ctx.comp_cannot_adj)
        and not (
            use_cluster_seeds
            and (dataset.cluster_seeds_disallow or (dont_merge_cluster_seeds and dataset.cluster_seeds_require))
        )
    ):
        return labels
    by_label: Dict[int, List[int]] = defaultdict(list)
    for idx, label in enumerate(labels):
        by_label[label].append(idx)

    n = len(titled_paper_ids)
    # Partition titled-titled partial_supervision by nonsingleton predicted cluster once per block
    # so dense supervision stays O(|partial_supervision|) in both time and memory across all clusters.
    # Pairs touching null-title companions are never duplicated per label; _augmented_cluster_conflict_mask
    # checks them directly against the shared block partial_supervision dict in O(1).
    ps_by_label: Dict[int, Dict[Tuple[str, str], Union[int, float]]] = defaultdict(dict)
    if partial_supervision:
        nonsingleton_labels = {lbl for lbl, pos in by_label.items() if len(pos) >= 2}
        if nonsingleton_labels:
            pid_to_label = dict(zip(titled_paper_ids, labels))
            canonical_ps = _canonical_block_supervision(titled_paper_ids, partial_supervision)
            for pair, dist_val in canonical_ps.items():
                la = pid_to_label.get(pair[0])
                if la is not None and la in nonsingleton_labels and la == pid_to_label.get(pair[1]):
                    ps_by_label[la][pair] = dist_val

    refined: Optional[List[int]] = None
    next_label = max(labels, default=-1) + 1
    require_seeds = {} if (ignore_cluster_seeds or not use_cluster_seeds) else dataset.cluster_seeds_require
    disallow = (
        (disallow_partners if disallow_partners is not None else dataset._disallow_partners())
        if (use_cluster_seeds and dataset.cluster_seeds_disallow)
        else {}
    )

    for label, positions in by_label.items():
        m = len(positions)
        if m < 2:
            continue
        member_pids = [titled_paper_ids[i] for i in positions]
        cluster_ps = ps_by_label.get(label, {})
        if check_post_cluster_conflicts:
            if must_link_ctx is not None and must_link_ctx.titled_to_comp:
                conflict_mask = _augmented_cluster_conflict_mask(
                    member_pids,
                    must_link_ctx,
                    dataset,
                    cluster_ps,
                    ignore_cluster_seeds,
                    null_supervision=partial_supervision,
                )
            else:
                conflict_mask = _cluster_conflict_mask(member_pids, dataset, cluster_ps, ignore_cluster_seeds)
        else:
            conflict_mask = None
        hard_mask = _cluster_hard_cannot_mask(
            member_pids,
            dataset,
            cluster_ps,
            dont_merge_cluster_seeds=dont_merge_cluster_seeds,
            use_cluster_seeds=use_cluster_seeds,
            must_link_ctx=must_link_ctx,
            disallow_partners=disallow,
        )
        if hard_mask is not None:
            if conflict_mask is None:
                conflict_mask = hard_mask
            else:
                conflict_mask |= hard_mask
        if conflict_mask is None:
            continue

        if m == n:
            sub_dists = distances.astype(np.float64, copy=True)
        else:
            sub_dists = np.empty(m * (m - 1) // 2, dtype=np.float64)
            pos_arr = np.asarray(positions, dtype=np.int64)
            for left, right, start in _condensed_pair_chunks(m, 65_536):
                sub_dists[start : start + len(left)] = distances[condensed_offsets(pos_arr[left], pos_arr[right], n)]

        pid_to_local = {pid: idx for idx, pid in enumerate(member_pids)}
        if check_post_cluster_conflicts:
            # Keep non-conflicting copies that share an identical long abstract prefix together
            # when splitting a conflicting cluster, unless that prefix spans conflicting works (boilerplate).
            abs_buckets: Dict[str, List[int]] = defaultdict(list)
            for local_idx, pid in enumerate(member_pids):
                ab = dataset.papers[pid].abstract_ngram_text
                if ab and len(ab) >= 200:
                    abs_buckets[ab[:200]].append(local_idx)
            eligible_buckets: List[List[int]] = []
            bucket_of: List[int] = [-1] * m
            for bucket in abs_buckets.values():
                if len(bucket) < 2:
                    continue
                if any(conflict_mask[offs].any() for offs in _bucket_condensed_offset_chunks(bucket, m)):
                    continue
                bid = len(eligible_buckets)
                eligible_buckets.append(bucket)
                for idx in bucket:
                    bucket_of[idx] = bid
            if eligible_buckets:
                preserved: List[Tuple[int, float]] = []
                if cluster_ps:
                    for pid_a, pid_b in cluster_ps:
                        ia = pid_to_local.get(pid_a)
                        ib = pid_to_local.get(pid_b)
                        if (
                            ia is not None
                            and ib is not None
                            and ia != ib
                            and bucket_of[ia] >= 0
                            and bucket_of[ia] == bucket_of[ib]
                        ):
                            u, v = (ia, ib) if ia < ib else (ib, ia)
                            off = u * m - u * (u + 1) // 2 + (v - u - 1)
                            preserved.append((off, float(sub_dists[off])))
                if disallow:
                    for bucket in eligible_buckets:
                        bid = bucket_of[bucket[0]]
                        for a_idx in bucket:
                            others = disallow.get(member_pids[a_idx])
                            if not others:
                                continue
                            for other_pid in others:
                                b_idx = pid_to_local.get(other_pid)
                                if b_idx is not None and b_idx > a_idx and bucket_of[b_idx] == bid:
                                    off = a_idx * m - a_idx * (a_idx + 1) // 2 + (b_idx - a_idx - 1)
                                    preserved.append((off, float(sub_dists[off])))
                zero = np.asarray(0.0, dtype=sub_dists.dtype)
                for bucket in eligible_buckets:
                    for offs in _bucket_condensed_offset_chunks(bucket, m):
                        sub_dists[offs] = zero
                for off, orig_val in preserved:
                    sub_dists[off] = orig_val

        # Propagate conflicts across records in this cluster that share a direct work ID
        # (DOI, PMID, arXiv ID) or explicit must-link so a copy of work B cannot land in work A's subcluster.
        id_parent = list(range(m))

        def _id_find(x: int) -> int:
            while id_parent[x] != x:
                id_parent[x] = id_parent[id_parent[x]]
                x = id_parent[x]
            return x

        seen_work_id: Dict[Tuple[str, str], int] = {}
        merged_any_work_id = False

        def _is_disallowed(ia: int, ib: int) -> bool:
            pa, pb = member_pids[ia], member_pids[ib]
            if cluster_ps:
                if (pa, pb) in cluster_ps:
                    return cluster_ps[(pa, pb)] >= LARGE_DISTANCE
                if (pb, pa) in cluster_ps:
                    return cluster_ps[(pb, pa)] >= LARGE_DISTANCE
            if pb in disallow.get(pa, ()):
                return True
            return False

        must_link_pairs: List[Tuple[int, int]] = []
        if check_post_cluster_conflicts or require_seeds:
            for local_idx, pid in enumerate(member_pids):
                paper = dataset.papers[pid]
                keys = (
                    (
                        (("doi", paper.doi) if paper.doi else None),
                        (("pmid", paper.pmid) if paper.pmid else None),
                        (("arxiv_id", paper.arxiv_id) if paper.arxiv_id else None),
                        (("req_seed", str(require_seeds[pid])) if pid in require_seeds else None),
                    )
                    if check_post_cluster_conflicts
                    else ((("req_seed", str(require_seeds[pid])) if pid in require_seeds else None),)
                )
                for key in keys:
                    if key is None:
                        continue
                    first_idx = seen_work_id.get(key)
                    if first_idx is None:
                        seen_work_id[key] = local_idx
                    else:
                        if key[0] == "req_seed":
                            if _is_disallowed(first_idx, local_idx):
                                continue
                            must_link_pairs.append((first_idx, local_idx))
                        ra, rb = _id_find(first_idx), _id_find(local_idx)
                        if ra != rb:
                            id_parent[rb] = ra
                            merged_any_work_id = True

        if cluster_ps:
            for (pid_a, pid_b), dist_val in cluster_ps.items():
                if dist_val == 0:
                    ia = pid_to_local.get(pid_a)
                    ib = pid_to_local.get(pid_b)
                    if ia is not None and ib is not None and ia != ib and not _is_disallowed(ia, ib):
                        must_link_pairs.append((ia, ib))
                        ra, rb = _id_find(ia), _id_find(ib)
                        if ra != rb:
                            id_parent[rb] = ra
                            merged_any_work_id = True
        if must_link_ctx is not None and must_link_ctx.comp_titled:
            by_ml_cid: Dict[int, List[int]] = defaultdict(list)
            for local_idx, pid in enumerate(member_pids):
                cid = must_link_ctx.titled_to_comp.get(pid)
                if cid is not None and cid in must_link_ctx.comp_titled:
                    by_ml_cid[cid].append(local_idx)
            for local_idxs in by_ml_cid.values():
                if len(local_idxs) > 1:
                    first_i = local_idxs[0]
                    for other_i in local_idxs[1:]:
                        if not _is_disallowed(first_i, other_i):
                            must_link_pairs.append((first_i, other_i))
                            ra, rb = _id_find(first_i), _id_find(other_i)
                            if ra != rb:
                                id_parent[rb] = ra
                                merged_any_work_id = True

        propagated_mask = conflict_mask
        if merged_any_work_id:
            root_to_gid: Dict[int, int] = {}
            gid_of = np.empty(m, dtype=np.int32)
            for local_idx in range(m):
                r = _id_find(local_idx)
                gid = root_to_gid.get(r)
                if gid is None:
                    gid = len(root_to_gid)
                    root_to_gid[r] = gid
                gid_of[local_idx] = gid
            n_groups = len(root_to_gid)
            group_conflict = np.zeros((n_groups, n_groups), dtype=bool)
            any_group_conflict = False
            for left, right, start in _condensed_pair_chunks(m, 65_536):
                cm_chunk = conflict_mask[start : start + len(left)]
                if not cm_chunk.any():
                    continue
                ci = gid_of[left[cm_chunk]]
                cj = gid_of[right[cm_chunk]]
                diff_group = ci != cj
                if diff_group.any():
                    ci_d, cj_d = ci[diff_group], cj[diff_group]
                    group_conflict[ci_d, cj_d] = True
                    group_conflict[cj_d, ci_d] = True
                    any_group_conflict = True
            if any_group_conflict:
                propagated_mask = conflict_mask.copy()
                for left, right, start in _condensed_pair_chunks(m, 65_536):
                    propagated_mask[start : start + len(left)] |= group_conflict[gid_of[left], gid_of[right]]
            del group_conflict
            if any_group_conflict:
                if require_seeds:
                    req_buckets: Dict[int, List[int]] = defaultdict(list)
                    for idx, pid in enumerate(member_pids):
                        seed = require_seeds.get(pid)
                        if seed is not None:
                            req_buckets[seed].append(idx)
                    for bucket in req_buckets.values():
                        if len(bucket) > 1:
                            for offs in _bucket_condensed_offset_chunks(bucket, m):
                                propagated_mask[offs] = False
                if cluster_ps:
                    for (pid_a, pid_b), dist_val in cluster_ps.items():
                        if dist_val != 0:
                            continue
                        ia = pid_to_local.get(pid_a)
                        ib = pid_to_local.get(pid_b)
                        if ia is not None and ib is not None and ia != ib:
                            if ia > ib:
                                ia, ib = ib, ia
                            propagated_mask[ia * m - ia * (ia + 1) // 2 + (ib - ia - 1)] = False

        sub_model = make_cluster_model()
        if isinstance(sub_model, FastCluster):
            sub_model.preserve_input = False
            if sub_model.linkage not in ("average", "complete"):
                sub_model.linkage = "average"
        eps_val = float(getattr(sub_model, "eps", 1.0))
        large_sep = max(float(LARGE_DISTANCE), float(m) * float(m) * max(100.0, eps_val * 10.0))
        sub_dists[propagated_mask] = large_sep
        # Ensure explicit must-link pairs merge before any non-zero or conflicting edges.
        for ia, ib in must_link_pairs:
            u, v = (ia, ib) if ia < ib else (ib, ia)
            sub_dists[u * m - u * (u + 1) // 2 + (v - u - 1)] = 0.0

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=EfficiencyWarning)
            sub_model.fit(sub_dists)
        sub_labels = [int(x) for x in sub_model.labels_]

        # Never split papers that share a require seed or an explicit zero-distance partial_supervision link,
        # without reintroducing a prohibited conflict between unrelated subcluster members.
        if must_link_pairs:
            ml_parent = list(range(m))

            def _ml_find(x: int) -> int:
                while ml_parent[x] != x:
                    ml_parent[x] = ml_parent[ml_parent[x]]
                    x = ml_parent[x]
                return x

            for ia, ib in must_link_pairs:
                ra, rb = _ml_find(ia), _ml_find(ib)
                if ra != rb:
                    ml_parent[rb] = ra

            ml_comps: Dict[int, List[int]] = defaultdict(list)
            for idx in range(m):
                ml_comps[_ml_find(idx)].append(idx)

            next_sub_lbl = max(sub_labels, default=-1) + 1
            for comp in ml_comps.values():
                if len(comp) < 2:
                    continue
                comp_lbls = set(sub_labels[idx] for idx in comp)
                if len(comp_lbls) <= 1:
                    continue
                # Gather only the must-link component into a conflict-free target label (or a fresh
                # label if every existing candidate label contains a conflicting bystander).
                comp_set = set(comp)
                target_lbl: Optional[int] = None
                for cand_lbl in sorted(comp_lbls):
                    others = [idx for idx, lbl in enumerate(sub_labels) if lbl == cand_lbl and idx not in comp_set]
                    if not any(
                        conflict_mask[
                            (c * m - c * (c + 1) // 2 + (o - c - 1))
                            if c < o
                            else (o * m - o * (o + 1) // 2 + (c - o - 1))
                        ]
                        for c in comp
                        for o in others
                    ):
                        target_lbl = cand_lbl
                        break
                if target_lbl is None:
                    target_lbl = next_sub_lbl
                    next_sub_lbl += 1
                for idx in comp:
                    sub_labels[idx] = target_lbl

        if len(set(sub_labels)) <= 1:
            continue

        if refined is None:
            refined = labels.copy()
        assigned = {sub_labels[0]: label}
        for orig_idx, sub_label in zip(positions, sub_labels):
            if sub_label not in assigned:
                assigned[sub_label] = next_label
                next_label += 1
            refined[orig_idx] = assigned[sub_label]

    return refined if refined is not None else labels


def _supervision_by_block(
    block_dict: Dict[str, List[str]], partial_supervision: Dict[Tuple[str, str], Union[int, float]]
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Places partial supervision into blocks once, as condensed offsets and values.

    distance_matrix_helper checks a pair in block order before the reverse order, so an entry
    given in block order wins over one given in reverse.

    Parameters
    ----------
    block_dict: Dict
        block key to paper ids
    partial_supervision: Dict
        (paper id, paper id) to the value to use for that pair

    Returns
    -------
    Dict: block key to (offsets, values) for the blocks with any supervised pair
    """
    if not partial_supervision:
        return {}
    places: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
    for block_key, papers in block_dict.items():
        for k, paper_id in enumerate(papers):
            places[paper_id].append((block_key, k))
    found: Dict[str, Dict[int, Union[int, float]]] = defaultdict(dict)
    for in_block_order in (False, True):
        for (paper_a, paper_b), value in partial_supervision.items():
            for block_key, i in places.get(paper_a, ()):
                for other_key, j in places.get(paper_b, ()):
                    if other_key != block_key or i == j or (i < j) != in_block_order:
                        continue
                    n = len(block_dict[block_key])
                    found[block_key][int(condensed_offsets(np.array(min(i, j)), np.array(max(i, j)), n))] = value
    return {
        block_key: (np.fromiter(entries, dtype=np.int64), np.array(list(entries.values()), dtype=float))
        for block_key, entries in found.items()
    }


def _condensed_pair_chunks(n: int, max_pairs: int):
    """Yields an n-paper block's pairs in condensed order, a few rows of the matrix at a time.

    Parameters
    ----------
    n: int
        the number of papers in the block
    max_pairs: int
        the most pairs to yield at once, including within a single row

    Yields
    ------
    (left, right, first_offset): paper indices of each pair, and the first pair's offset
    """
    row_ends = np.cumsum(np.arange(n - 1, 0, -1, dtype=np.int64))
    total = n * (n - 1) // 2
    for start in range(0, total, max_pairs):
        offsets = np.arange(start, min(start + max_pairs, total), dtype=np.int64)
        left = row_ends.searchsorted(offsets, side="right")
        right = n - (row_ends[left] - offsets)
        yield left, right, start


class _PairScorer:
    """Pack papers lazily once per prediction and score bounded batches by position."""

    def __init__(self, clusterer: Clusterer, dataset: PDData, paper_ids: List[str]):
        requested = clusterer.batch_size if clusterer.batch_size > 0 else _MAX_INFERENCE_PAIRS
        self.batch_size = min(requested, _MAX_INFERENCE_PAIRS)
        self.clusterer = clusterer
        self.dataset = dataset
        self.paper_ids = paper_ids
        self.num_threads = resolve_n_jobs(clusterer.n_jobs) if clusterer.n_jobs != 0 else 1
        self.featurizer = None
        self.scorer: Any = None

    def score(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Return full-precision P(not the same) for the unconstrained pairs."""
        if self.featurizer is None:
            self.featurizer = paper_featurizer(self.dataset.papers, self.paper_ids)
            self.scorer = self.clusterer._scorer(self.clusterer.classifier)
            if type(self.scorer) is NativeLightGBMClassifier:
                self.scorer = _NativeBatchScorer(self.scorer, self.batch_size)
        features = self.featurizer.featurize(left, right, num_threads=self.num_threads)
        indices = self.clusterer.featurizer_info.indices_to_use
        if indices != list(range(features.shape[1])):
            features = np.take(features, indices, axis=1)
        return self.scorer.predict_proba(features)[:, 0]


class Clusterer:
    """
    A wrapper for learning a clusterer

    Args:
        featurizer_info: FeaturizationInfo
            Featurization information
        classifier: sklearn compatible model
            Classifier which uses pairwise features to make a distance matrix
        val_blocks_size: int
            How many blocks to use during hyperparam optimization.
            Defaults to None, which uses all of them.
        cluster_model: FastCluster
            Clusterer model
            Defaults to None, which uses FastCluster with average linking.
        search_space: Dict
            Search space for the hyperpamater optimization.
            Defaults to None, which uses a space appropriate to FastCluster.
        n_iter: int
            Number of hyperparameter evaluations
        n_jobs: int
            Parallelize each clusterer this many ways
        use_default_constraints_as_supervision: bool
            Whether to use the default constraints when constructing the distance matrices.
            These are high precision and can save a lot of compute/time.
        random_state: int
            Random state
        dont_merge_cluster_seeds: bool
            this flag controls whether to use cluster seeds to enforce "dont merge"
            as well as "must merge" constraints
        batch_size: int
            upper bound for inference pairs per batch; capped internally to limit peak memory
    """

    def __init__(
        self,
        featurizer_info: FeaturizationInfo,
        classifier: Any,
        val_blocks_size: Optional[int] = None,
        cluster_model: Optional[FastCluster] = None,
        search_space: Optional[Dict[str, Any]] = None,
        n_iter: int = 25,
        n_jobs: int = 16,
        # Keyword-only: removed parameters used to sit here, so old positional calls must fail.
        *,
        use_default_constraints_as_supervision: bool = True,
        random_state: int = 42,
        dont_merge_cluster_seeds: bool = True,
        batch_size: int = 1000000,
    ):
        self.featurizer_info = featurizer_info
        self.classifier = copy.deepcopy(classifier)
        self.val_blocks_size = val_blocks_size
        self.n_iter = n_iter
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.use_default_constraints_as_supervision = use_default_constraints_as_supervision
        self.dont_merge_cluster_seeds = dont_merge_cluster_seeds
        if cluster_model is None:
            self.cluster_model = FastCluster(linkage="average")
        elif isinstance(cluster_model, FastCluster):
            self.cluster_model = copy.deepcopy(cluster_model)
        else:
            # Distances are built as condensed vectors, which only FastCluster reads.
            raise TypeError(f"cluster_model must be a FastCluster, got {type(cluster_model).__name__}")

        if search_space is None:
            self.search_space = {"eps": hp.uniform("eps", 0.2, 0.8)}
        else:
            self.search_space = search_space

        self.hyperopt_trials_store: Optional[Union[Trials, List[Trials]]] = None
        self.best_params: Optional[Dict[Any, Any]] = None
        self.batch_size = batch_size

    def _scorer(self, classifier: Any) -> Any:
        """Returns what scores pairs for `classifier`: the native booster when it is exact.

        Parameters
        ----------
        classifier: Any
            the pairwise classifier

        Returns
        -------
        Any: an object with `predict_proba`
        """
        # n_jobs below 1 follows scikit-learn (-1 is all CPUs); 0 runs on one thread.
        num_threads = resolve_n_jobs(self.n_jobs) if self.n_jobs != 0 else 1
        return scoring_classifier(classifier, num_threads)

    @staticmethod
    def filter_blocks(block_dict: Dict[str, List[str]], num_to_keep: Optional[int] = None) -> Dict[str, List[str]]:
        """
        Filter out blocks of size 1, as they are not useful or train/val

        Parameters
        ----------
        block_dict: Dict
            the block dictionary
        num_to_keep: int
            the number of blocks to keep, keeps all if None

        Returns
        -------
        either the loaded json, or the passed in object
        """
        # blocks with only 1 element are useless for train/val
        # and we can only keep as many as is specified
        out_dict = {}
        count = 0
        for block_key, paper_ids in block_dict.items():
            if len(paper_ids) > 1:
                out_dict[block_key] = paper_ids
                count += 1
                # early stopping if we have enough
                if num_to_keep is not None and count == num_to_keep:
                    return out_dict
        return out_dict

    def distance_matrix_helper(
        self,
        block_dict: Dict,
        dataset: PDData,
        partial_supervision: Dict[Tuple[str, str], Union[int, float]],
        incremental_dont_use_cluster_seeds: bool = False,
    ):
        """
        Helper generator function to yield one pair for batch featurization on the fly

        Parameters
        ----------
        block_dict: Dict
            the block dictionary
        dataset: PDData
            the dataset
        partial_supervision: Dict
            the dictionary of partial supervision provided with this dataset/these blocks
        incremental_dont_use_cluster_seeds: bool
            Are we clustering in incremental mode? If so, don't use the cluster seeds that came with the dataset

        Returns
        -------
        yields pairs of ((paper id 1, paper id 2, label), index pair into the distance matrix, block key)
        """
        for block_key, papers in block_dict.items():
            for i, j in combinations(range(len(papers)), 2):
                # subtracting LARGE_INTEGER so many_pairs_featurize knows not to make features
                label = np.nan
                if (papers[i], papers[j]) in partial_supervision:
                    label = partial_supervision[(papers[i], papers[j])] - LARGE_INTEGER
                elif (papers[j], papers[i]) in partial_supervision:
                    label = partial_supervision[(papers[j], papers[i])] - LARGE_INTEGER
                elif self.use_default_constraints_as_supervision:
                    value = dataset.get_constraint(
                        papers[i],
                        papers[j],
                        dont_merge_cluster_seeds=self.dont_merge_cluster_seeds,
                        incremental_dont_use_cluster_seeds=incremental_dont_use_cluster_seeds,
                    )
                    if value is not None:
                        label = value - LARGE_INTEGER

                yield ((papers[i], papers[j], label), (i, j), block_key)

    def make_distance_matrices(
        self,
        block_dict: Dict[str, List[str]],
        dataset: PDData,
        partial_supervision: Dict[Tuple[str, str], Union[int, float]] = {},
        disable_tqdm: bool = False,
        incremental_dont_use_cluster_seeds: bool = False,
    ) -> Dict[str, np.ndarray]:
        """
        Creates the distance matrices for the input blocks.

        Pairs are handled as arrays, not one Python object each: constraints are encoded
        once per block, the native featurizer takes pair positions, and at most
        min(batch_size, 65_536) pairs are scored at a time. The distances are the same as
        building each pair with distance_matrix_helper, which stays as the reference.

        Parameters
        ----------
        block_dict: Dict
            the block dictionary to make distances for
        dataset: PDData
            the dataset
        partial_supervision: Dict
            the dictionary of partial supervision provided with this dataset/these blocks
        disable_tqdm: bool
            whether to turn off the tqdm progress bars in this function
        incremental_dont_use_cluster_seeds: bool
            Are we clustering in incremental mode? If so, don't use the cluster seeds that came with the dataset

        Returns
        -------
        Dict: the distance matrix dictionary, keyed by block key
        """
        logger.debug(f"Making {len(block_dict)} distance matrices")
        paper_ids = list(dict.fromkeys(paper_id for papers in block_dict.values() for paper_id in papers))
        position = {paper_id: i for i, paper_id in enumerate(paper_ids)}
        scorer = _PairScorer(self, dataset, paper_ids)
        # Scored pairs wait here until a batch is full: (distances, offsets, left, right).
        pending: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        pending_count = 0

        def score_pending():
            nonlocal pending_count
            if len(pending) == 1:
                _, _, left, right = pending[0]
            else:
                left = np.concatenate([item[2] for item in pending])
                right = np.concatenate([item[3] for item in pending])
            probabilities = scorer.score(left, right)
            start = 0
            for distances, offsets, _, _ in pending:
                distances[offsets] = probabilities[start : start + len(offsets)]
                start += len(offsets)
            pending.clear()
            pending_count = 0

        supervision = _supervision_by_block(block_dict, partial_supervision)
        disallow_partners = (
            dataset._disallow_partners()
            if (
                self.use_default_constraints_as_supervision
                and type(dataset) is PDData
                and dataset.cluster_seeds_disallow
            )
            else None
        )
        distance_matrices = {}
        for block_key, papers in tqdm(block_dict.items(), desc="Making distance matrices", disable=disable_tqdm):
            n = len(papers)
            # flattened pdist style
            distances = np.zeros(n * (n - 1) // 2, dtype=np.float16)
            distance_matrices[block_key] = distances
            _remember_paper_order(distances, papers)
            if n < 2:
                continue
            constraints = None
            if self.use_default_constraints_as_supervision and type(dataset) is PDData:
                constraints = _BlockConstraints(dataset, papers, disallow_partners=disallow_partners)
                if block_key not in supervision and constraints.all_required(self.dont_merge_cluster_seeds):
                    continue
            block_positions = np.array([position[paper_id] for paper_id in papers], dtype=np.uint32)
            for left, right, first_offset in _condensed_pair_chunks(n, scorer.batch_size):
                labels = self._pair_labels(
                    papers,
                    left,
                    right,
                    first_offset,
                    dataset,
                    supervision.get(block_key),
                    incremental_dont_use_cluster_seeds,
                    constraints,
                )
                fixed = ~np.isnan(labels)
                # The same arithmetic as the per-pair path, which offset labels by LARGE_INTEGER.
                chunk = distances[first_offset : first_offset + len(left)]
                chunk[fixed] = (labels[fixed] - LARGE_INTEGER) + LARGE_INTEGER
                scored = np.flatnonzero(~fixed)
                if not len(scored):
                    continue
                if pending_count + len(scored) > scorer.batch_size:
                    score_pending()
                pending.append((chunk, scored, block_positions[left[scored]], block_positions[right[scored]]))
                pending_count += len(scored)
                if pending_count == scorer.batch_size:
                    score_pending()
        if pending:
            score_pending()

        logger.debug(f"{len(block_dict)} distance matrices made")
        return distance_matrices

    def _pair_labels(
        self,
        papers: List[str],
        left: np.ndarray,
        right: np.ndarray,
        first_offset: int,
        dataset: PDData,
        supervision: Optional[Tuple[np.ndarray, np.ndarray]],
        incremental_dont_use_cluster_seeds: bool,
        constraints: Optional[_BlockConstraints],
    ) -> np.ndarray:
        """Labels for pairs of one block, as distance_matrix_helper gives them, without its offset.

        Parameters
        ----------
        papers: List[str]
            the block's paper ids
        left: np.ndarray
            the first paper of each pair, as an index into papers
        right: np.ndarray
            the second paper of each pair
        first_offset: int
            the condensed offset of the first pair
        dataset: PDData
            the dataset
        supervision: Tuple[np.ndarray, np.ndarray]
            the block's partial supervision from _supervision_by_block, or None
        incremental_dont_use_cluster_seeds: bool
            whether to ignore the dataset's cluster seeds
        constraints: _BlockConstraints
            precomputed rules for a standard PDData block

        Returns
        -------
        np.ndarray: each pair's partial supervision or constraint value, NaN where neither applies
        """
        if constraints is not None:
            labels = constraints.values(left, right, self.dont_merge_cluster_seeds, incremental_dont_use_cluster_seeds)
        elif self.use_default_constraints_as_supervision:
            labels = dataset.constraint_values(
                papers,
                left,
                right,
                first_offset,
                dont_merge_cluster_seeds=self.dont_merge_cluster_seeds,
                incremental_dont_use_cluster_seeds=incremental_dont_use_cluster_seeds,
                pair_rules=dataset.block_pair_rules(papers),
            )
        else:
            labels = np.full(len(left), np.nan)
        if supervision is not None:
            # Partial supervision overrides constraints.
            offsets, values = supervision
            in_chunk = (offsets >= first_offset) & (offsets < first_offset + len(labels))
            labels[offsets[in_chunk] - first_offset] = values[in_chunk]
        return labels

    def fit(
        self,
        datasets: Union[PDData, List[PDData]],
        val_dists_precomputed: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
        metric_for_hyperopt: str = "b3",
    ) -> Clusterer:
        """
        Fits the clusterer

        Parameters
        ----------
        datasets: List[PDData]
            the list of datasets to use for validations
        val_dists_precomputed: Dict
            precomputed distance matrices by dataset name, over each validation block's titled
            papers sorted by id, as predict reads them; a matrix in another order is misread
        metric_for_hyperopt: string
            the metric to use for hyperparamter optimization

        Returns
        -------
        Clusterer: a fit clusterer, also sets the best params
        """
        assert metric_for_hyperopt in {"b3", "ratio"}
        logger.debug("Fitting clusterer")
        if isinstance(datasets, PDData):
            datasets = [datasets]
        val_block_dict_list = []
        val_cluster_to_papers_list = []
        val_dists_list = []
        weights = []
        for dataset in datasets:
            # blocks
            # the block-wise split uses only the validation blocks to fit the clustering model
            _, val_block_dict, _ = dataset.split_cluster_papers()

            # we don't need val blocks with only a single element
            val_block_dict = self.filter_blocks(val_block_dict, self.val_blocks_size)
            val_block_dict_list.append(val_block_dict)

            # block ground truth labels: cluster_to_papers
            val_cluster_to_papers = dataset.construct_cluster_to_papers(val_block_dict)
            val_cluster_to_papers_list.append(val_cluster_to_papers)

            # distance matrix
            if val_dists_precomputed is None:
                # predict clusters titled papers only, so its distances must cover exactly those.
                titled_val_block_dict, _ = _split_null_title_papers(val_block_dict, dataset)
                val_dists = self.make_distance_matrices(titled_val_block_dict, dataset)
            else:
                val_dists = val_dists_precomputed[dataset.name]
            val_dists_list.append(val_dists)

            # weights for weighted F1 average: total # of paper_ids in dataset
            weights.append(np.sum([len(i) for i in val_block_dict.values()]))

        def obj(params):
            self.set_params(params)
            f1s = []
            ratios = []
            for dataset, val_block_dict, val_cluster_to_papers, val_dists in zip(
                datasets, val_block_dict_list, val_cluster_to_papers_list, val_dists_list
            ):
                # predict reads paper titles to set aside null-title papers, so it needs the dataset.
                pred_clusters, _ = self.predict(val_block_dict, dataset=dataset, dists=val_dists)
                (
                    _,
                    _,
                    f1,
                    _,
                    pred_bigger_ratios,
                    true_bigger_ratios,
                ) = b3_precision_recall_fscore(val_cluster_to_papers, pred_clusters)
                ratios.append(np.mean(pred_bigger_ratios + true_bigger_ratios))
                f1s.append(f1)
            if metric_for_hyperopt == "ratio":
                return np.average(ratios, weights=weights)
            elif metric_for_hyperopt == "b3":
                # minimize means we need to negate
                return -np.average(f1s, weights=weights)

        self.hyperopt_trials_store = Trials()
        _ = fmin(
            fn=obj,
            space=self.search_space,
            algo=partial(tpe.suggest, n_startup_jobs=5),
            max_evals=self.n_iter,
            trials=self.hyperopt_trials_store,
            # hyperopt calls rstate.integers, which only numpy Generators have.
            rstate=np.random.default_rng(self.random_state),
        )
        # hyperopt has some problems with hp.choice so we need to do this:
        best_params = space_eval(self.search_space, self.hyperopt_trials_store.argmin)
        self.best_params = {k: intify(v) for k, v in best_params.items()}
        self.set_params(self.best_params)

        logger.debug("Clusterer fit")
        return self

    def set_params(self, params: Optional[Dict[str, Any]], clone_flag: bool = False):
        """
        Sets params on the cluster model

        Parameters
        ----------
        params: Dict
            the params to set
        clone_flag: bool
            whether to return a clone of the cluster model
        """
        if params is None:
            params = {}
        else:
            params = {k: intify(v) for k, v in params.items()}
        if clone_flag:
            cluster_model = clone(self.cluster_model)
            cluster_model.set_params(**params)
            return cluster_model
        else:
            self.cluster_model.set_params(**params)

    def predict(
        self,
        block_dict: Dict[str, List[str]],
        dataset: PDData,
        dists: Optional[Dict[str, np.ndarray]] = None,
        cluster_model_params: Optional[Dict[str, Any]] = None,
        partial_supervision: Dict[Tuple[str, str], Union[int, float]] = {},
        use_s2_clusters: bool = False,
        incremental_dont_use_cluster_seeds: bool = False,
    ) -> Tuple[Dict[str, List[str]], Optional[Dict[str, np.ndarray]]]:
        """
        Predicts clusters

        Parameters
        ----------
        block_dict: Dict
            the block dict to predict clusters from
        dataset: PDData
            the dataset
        dists: Dict
            (optional) precomputed distance matrices, over each block's titled papers sorted by id
        cluster_model_params: Dict
            params to set on the cluster model
        partial_supervision: Dict
            the dictionary of partial supervision provided with this dataset/these blocks
        use_s2_clusters: bool
            whether to "predict" using the clusters from Semantic Scholar's old system
        incremental_dont_use_cluster_seeds: bool
            Are we clustering in incremental mode? If so, don't use the cluster seeds that came with the dataset

        Returns
        -------
        Dict: the predicted clusters
        Dict: the predicted distance matrices
        """

        pred_clusters = defaultdict(list)

        if use_s2_clusters:
            for _, papers_list in block_dict.items():
                for _paper in papers_list:
                    s2_cluster_key = dataset.papers[_paper].corpus_paper_id
                    if s2_cluster_key is None:
                        s2_cluster_key = _paper  # this means S2 didn't cluster it with anything, so it's by itself
                    pred_clusters[s2_cluster_key].append(_paper)

            return dict(pred_clusters), dists

        # we need to remove all the null titles from the block_dict and then reattach them later
        block_dict_no_null_titles, block_dict_null_titles = _split_null_title_papers(block_dict, dataset)
        block_dict = block_dict_no_null_titles

        if dists is None:
            dists = self.make_distance_matrices(
                block_dict,
                dataset,
                partial_supervision,
                incremental_dont_use_cluster_seeds=incremental_dont_use_cluster_seeds,
            )

        # Walk every input block, not just blocks with titled papers: a block whose papers all
        # lack titles used to vanish from the output.
        all_block_keys = list(dict.fromkeys(list(block_dict_no_null_titles) + list(block_dict_null_titles)))
        block_supervision = _partition_block_supervision(
            all_block_keys, block_dict, block_dict_null_titles, partial_supervision
        )
        has_multi_block = any(
            len(block_dict.get(bk, ())) + len(block_dict_null_titles.get(bk, ())) >= 2 for bk in all_block_keys
        )
        disallow_partners = (
            dataset._disallow_partners()
            if (has_multi_block and self.use_default_constraints_as_supervision and dataset.cluster_seeds_disallow)
            else {}
        )
        for block_key in all_block_keys:
            titled_paper_ids = block_dict.get(block_key, [])
            null_title_paper_ids = block_dict_null_titles.get(block_key, [])
            block_ps = block_supervision.get(block_key, {})
            effective_ignore_seeds = (
                incremental_dont_use_cluster_seeds or not self.use_default_constraints_as_supervision
            )
            must_link_ctx = _build_must_link_context(
                titled_paper_ids,
                null_title_paper_ids,
                dataset,
                block_ps,
                dont_merge_cluster_seeds=self.dont_merge_cluster_seeds,
                ignore_cluster_seeds=effective_ignore_seeds,
                use_cluster_seeds=self.use_default_constraints_as_supervision,
                check_null_title_conflicts=self.use_default_constraints_as_supervision,
                disallow_partners=disallow_partners,
            )
            has_ps_cannot = any(v >= LARGE_DISTANCE for v in block_ps.values())
            has_ps_zero = any(v == 0 for v in block_ps.values())
            if len(titled_paper_ids) > 1:
                if block_key not in dists:
                    raise ValueError(f"No distance matrix for block {block_key!r} with {len(titled_paper_ids)} papers")
                # Distances are read by position, so a matrix built over other papers mislabels silently.
                n = len(titled_paper_ids)
                expected_shape = (n * (n - 1) // 2,)
                if dists[block_key].shape != expected_shape:
                    raise ValueError(
                        f"Distance matrix for block {block_key!r} has shape {dists[block_key].shape}, "
                        f"expected {expected_shape} for its {n} titled papers"
                    )
                # A matrix from make_distance_matrices over the caller's own order has the right
                # shape, yet pairs each distance with the wrong papers.
                built_over = _MATRIX_PAPER_ORDER.get(id(dists[block_key]))
                if built_over is not None and list(built_over) != titled_paper_ids:
                    raise ValueError(
                        f"Distance matrix for block {block_key!r} was built over another paper order. "
                        "Build it over the block's titled papers sorted by id, or let predict build it."
                    )
                cluster_model = self.set_params(cluster_model_params, clone_flag=True)
                distances = dists[block_key]
                if must_link_ctx is not None:
                    copied_dists = False
                    large_val: Optional[np.ndarray] = None

                    def _ensure_mutable_dists() -> np.ndarray:
                        nonlocal distances, copied_dists, large_val
                        if not copied_dists:
                            if np.issubdtype(distances.dtype, np.floating):
                                distances = distances.copy()
                            else:
                                distances = distances.astype(np.float64, copy=True)
                            large_val = np.asarray(LARGE_DISTANCE, dtype=distances.dtype)
                            copied_dists = True
                        assert large_val is not None
                        return large_val

                    if must_link_ctx.comp_cannot_adj:
                        titled_by_comp: Dict[int, List[int]] = defaultdict(list)
                        for idx, pid in enumerate(titled_paper_ids):
                            cid = must_link_ctx.comp_of.get(pid)
                            if cid is not None:
                                titled_by_comp[cid].append(idx)
                        if titled_by_comp:
                            for ca, cbs in must_link_ctx.comp_cannot_adj.items():
                                idxs_a = titled_by_comp.get(ca)
                                if not idxs_a:
                                    continue
                                arr_a = np.asarray(idxs_a, dtype=np.int64)
                                for cb in cbs:
                                    if cb <= ca:
                                        continue
                                    idxs_b = titled_by_comp.get(cb)
                                    if not idxs_b:
                                        continue
                                    lv = _ensure_mutable_dists()
                                    arr_b = np.asarray(idxs_b, dtype=np.int64)
                                    for offs in _cross_condensed_offset_chunks(arr_a, arr_b, n):
                                        distances[offs] = lv
                    if (
                        self.use_default_constraints_as_supervision
                        and self.dont_merge_cluster_seeds
                        and must_link_ctx.inherited_req_seeds
                    ):
                        eff_seed = np.full(n, -1, dtype=np.int64)
                        inherited_by_seed: Dict[int, List[int]] = defaultdict(list)
                        for idx, pid in enumerate(titled_paper_ids):
                            inh = must_link_ctx.inherited_req_seeds.get(pid)
                            if inh is not None:
                                eff_seed[idx] = inh
                                inherited_by_seed[inh].append(idx)
                            else:
                                direct = dataset.cluster_seeds_require.get(pid)
                                if direct is not None:
                                    eff_seed[idx] = direct
                        if inherited_by_seed:
                            seeded_mask = eff_seed >= 0
                            for seed, idxs_a in inherited_by_seed.items():
                                other_idxs = np.flatnonzero(seeded_mask & (eff_seed != seed))
                                if len(other_idxs) == 0:
                                    continue
                                lv = _ensure_mutable_dists()
                                arr_a = np.asarray(idxs_a, dtype=np.int64)
                                arr_b = other_idxs.astype(np.int64, copy=False)
                                for offs in _cross_condensed_offset_chunks(arr_a, arr_b, n):
                                    distances[offs] = lv
                if (
                    type(cluster_model) is FastCluster
                    and cluster_model.linkage == "average"
                    and not cluster_model.input_as_observation_matrix
                    and cluster_model.eps >= 0
                    and distances.dtype == np.float16
                    and distances.flags.c_contiguous
                    and not distances.view(np.uint8).any()
                ):
                    labels = [1] * n
                else:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", category=EfficiencyWarning)
                        cluster_model.fit(distances)
                    labels = [int(label) for label in cluster_model.labels_]
                if self.use_default_constraints_as_supervision or has_ps_cannot:
                    labels = _refine_conflicting_clusters(
                        titled_paper_ids,
                        labels,
                        distances,
                        dataset,
                        lambda: self.set_params(cluster_model_params, clone_flag=True),
                        block_ps,
                        ignore_cluster_seeds=effective_ignore_seeds,
                        dont_merge_cluster_seeds=self.dont_merge_cluster_seeds,
                        must_link_ctx=must_link_ctx,
                        check_post_cluster_conflicts=self.use_default_constraints_as_supervision,
                        use_cluster_seeds=self.use_default_constraints_as_supervision,
                        disallow_partners=disallow_partners,
                    )
            else:
                labels = [0] * len(titled_paper_ids)

            if len(titled_paper_ids) > 1 and (self.use_default_constraints_as_supervision or has_ps_zero):
                joined_titled = _join_clusters_by_ids(
                    titled_paper_ids,
                    labels,
                    dataset,
                    first_null_label=max(labels, default=-1) + 1,
                    join_titled=self.use_default_constraints_as_supervision,
                    join_ids=self.use_default_constraints_as_supervision,
                    dont_merge_cluster_seeds=self.dont_merge_cluster_seeds,
                    ignore_cluster_seeds=effective_ignore_seeds,
                    use_cluster_seeds=self.use_default_constraints_as_supervision,
                    partial_supervision=block_ps,
                    must_link_ctx=must_link_ctx,
                    disallow_partners=disallow_partners,
                )
                if joined_titled != labels and (self.use_default_constraints_as_supervision or has_ps_cannot):
                    refined_titled = _refine_conflicting_clusters(
                        titled_paper_ids,
                        joined_titled,
                        distances,
                        dataset,
                        lambda: self.set_params(cluster_model_params, clone_flag=True),
                        block_ps,
                        ignore_cluster_seeds=effective_ignore_seeds,
                        dont_merge_cluster_seeds=self.dont_merge_cluster_seeds,
                        must_link_ctx=must_link_ctx,
                        check_post_cluster_conflicts=self.use_default_constraints_as_supervision,
                        use_cluster_seeds=self.use_default_constraints_as_supervision,
                        disallow_partners=disallow_partners,
                    )
                    if refined_titled != joined_titled:
                        labels = _join_clusters_by_ids(
                            titled_paper_ids,
                            refined_titled,
                            dataset,
                            first_null_label=max(refined_titled, default=-1) + 1,
                            join_titled=self.use_default_constraints_as_supervision,
                            join_ids=self.use_default_constraints_as_supervision,
                            dont_merge_cluster_seeds=self.dont_merge_cluster_seeds,
                            ignore_cluster_seeds=effective_ignore_seeds,
                            use_cluster_seeds=self.use_default_constraints_as_supervision,
                            partial_supervision=block_ps,
                            must_link_ctx=must_link_ctx,
                            disallow_partners=disallow_partners,
                        )
                    else:
                        labels = joined_titled
                else:
                    labels = joined_titled

            # Null-title papers skip the model; each starts as a singleton and joins others by ID.
            next_label = max(labels, default=-1) + 1
            paper_ids_for_block = titled_paper_ids + null_title_paper_ids
            labels = labels + list(range(next_label, next_label + len(null_title_paper_ids)))

            # Attach null-title papers by ID (they never bridge two titled clusters).
            if null_title_paper_ids:
                labels = _join_clusters_by_ids(
                    paper_ids_for_block,
                    labels,
                    dataset,
                    first_null_label=next_label,
                    join_titled=False,
                    dont_merge_cluster_seeds=self.dont_merge_cluster_seeds,
                    ignore_cluster_seeds=effective_ignore_seeds,
                    use_cluster_seeds=self.use_default_constraints_as_supervision,
                    partial_supervision=block_ps,
                    must_link_ctx=must_link_ctx,
                    disallow_partners=disallow_partners,
                )

            block_clusters: Dict[int, List[str]] = defaultdict(list)
            for paper_id, label in zip(paper_ids_for_block, labels):
                block_clusters[label].append(paper_id)
            for label, pids in block_clusters.items():
                key = f"{block_key}_{label}"
                if key in pred_clusters:
                    suffix = 1
                    while f"{key}_{suffix}" in pred_clusters:
                        suffix += 1
                    key = f"{key}_{suffix}"
                pred_clusters[key] = pids

        return dict(pred_clusters), dists

    def _incremental_distances(self, dataset: PDData, unassigned: List[str], seeds: List[str]) -> Iterator[np.ndarray]:
        """Score the new-paper by seed rectangle in row order, even when a row spans batches."""
        paper_ids = unassigned + seeds
        scorer = _PairScorer(self, dataset, paper_ids)
        constraints = None
        if self.use_default_constraints_as_supervision and type(dataset) is PDData:
            constraints = _BlockConstraints(dataset, paper_ids)
        total = len(unassigned) * len(seeds)
        for start in range(0, total, scorer.batch_size):
            offsets = np.arange(start, min(start + scorer.batch_size, total), dtype=np.int64)
            left, right = np.divmod(offsets, len(seeds))
            right += len(unassigned)
            if constraints is not None:
                distances = constraints.values(left, right, self.dont_merge_cluster_seeds)
            elif self.use_default_constraints_as_supervision:
                distances = np.fromiter(
                    (
                        dataset.get_constraint(
                            paper_ids[row], paper_ids[column], dont_merge_cluster_seeds=self.dont_merge_cluster_seeds
                        )
                        for row, column in zip(left, right)
                    ),
                    dtype=float,
                    count=len(left),
                )
            else:
                distances = np.full(len(left), np.nan)
            unknown = np.isnan(distances)
            distances[~unknown] = (distances[~unknown] - LARGE_INTEGER) + LARGE_INTEGER
            if unknown.any():
                distances[unknown] = scorer.score(left[unknown].astype(np.uint32), right[unknown].astype(np.uint32))
            yield distances

    def predict_incremental(self, block_papers: Iterable[str], dataset: PDData):
        """
        Predict clustering in incremental mode. This assumes that the majority of the labels are passed
        in using the cluster_seeds parameter of the dataset class, and skips work by simply assigning each
        unassigned paper to the closest cluster if distance is less than eps, and then separately cluster all
        the unassigned papers that are not within eps of any existing cluster.

        Corrected, claimed profiles should be noted via the altered_cluster_papers parameter (in PDData).
        Then predict_incremental performs a pre-clustering step on each altered cluster to determine how
        S2APLER would divide it into clusters. Mentions are incrementally added to these new subclusters,
        then reassembled to restore the complete claimed profile when S2APLER returns results.

        Comparisons to the existing seeds are streamed in bounded batches. Only the current
        paper's cluster averages are retained, at full precision and in seed insertion order.

        Note: this function was designed to work on a single block at a time.

        Parameters
        ----------
        block_papers: List[str]
            the paper_ids in the block to predict from
        dataset: PDData
            the dataset

        Returns
        -------
        Dict: the predicted clusters
        """
        recluster_map = {}
        cluster_seeds_require: Dict[str, Union[int, str]] = {
            pid: cid for pid, cid in dataset.cluster_seeds_require.items() if pid in dataset.papers
        }
        if dataset.altered_cluster_papers is not None:
            altered_cluster_nums = set(
                cluster_seeds_require[altered_paper_id]
                for altered_paper_id in dataset.altered_cluster_papers
                if altered_paper_id in cluster_seeds_require
            )
            if len(altered_cluster_nums) > 0:
                cluster_seeds_require_inverse: Dict[Union[int, str], list] = {}
                for papers_id, cluster_num in cluster_seeds_require.items():
                    if cluster_num not in cluster_seeds_require_inverse:
                        cluster_seeds_require_inverse[cluster_num] = []
                    cluster_seeds_require_inverse[cluster_num].append(papers_id)
                for altered_cluster_num in altered_cluster_nums:
                    papers_ids_for_cluster_num = cluster_seeds_require_inverse[altered_cluster_num]

                    # Note: incremental_dont_use_cluster_seeds is set to True, because at this stage
                    # of incremental clustering we are splitting up the claimed profiles that we received
                    # from production so that they align with s2aplers's predictions. When doing this, we
                    # don't want to use the passed in cluster seeds, because they reflect the claimed profile, not
                    # s2apler's predictions
                    reclustered_output, _ = self.predict(
                        {"block": papers_ids_for_cluster_num},
                        dataset,
                        incremental_dont_use_cluster_seeds=True,
                    )
                    if len(reclustered_output) > 1:
                        for i, new_cluster_of_papers in enumerate(reclustered_output.values()):
                            new_cluster_num = str(altered_cluster_num) + f"_{i}"
                            recluster_map[new_cluster_num] = altered_cluster_num
                            for reclustered_papers_id in new_cluster_of_papers:
                                cluster_seeds_require[reclustered_papers_id] = new_cluster_num

        logger.debug("Assigning unassigned papers")
        pred_clusters = defaultdict(list)
        pred_cluster_sets: Dict[str, Set[str]] = defaultdict(set)
        singleton_papers = []
        for papers_id, cluster_id in dataset.cluster_seeds_require.items():
            if papers_id not in dataset.papers:
                continue
            key = f"{cluster_id}"
            pred_clusters[key].append(papers_id)
            pred_cluster_sets[key].add(papers_id)
        seeds = list(cluster_seeds_require)
        if not seeds:
            return {}
        check_conflicts = self.use_default_constraints_as_supervision and hasattr(dataset, "has_post_cluster_conflict")
        subcluster_indices: Dict[Union[int, str], _GroupConflictIndex] = {}
        if check_conflicts:
            for seed_id, subcluster_id in cluster_seeds_require.items():
                idx = subcluster_indices.get(subcluster_id)
                if idx is None:
                    idx = _GroupConflictIndex()
                    subcluster_indices[subcluster_id] = idx
                idx.add(seed_id, dataset)
        disallow_partners = (
            dataset._disallow_partners()
            if self.use_default_constraints_as_supervision and dataset.cluster_seeds_disallow
            else {}
        )
        unassigned = list(dict.fromkeys(paper_id for paper_id in block_papers if paper_id not in cluster_seeds_require))
        if unassigned:
            distances = chain.from_iterable(self._incremental_distances(dataset, unassigned, seeds))
            for unassigned_paper in unassigned:
                cluster_dists: Dict[Union[int, str], Tuple[float, int]] = {}
                for cluster_id in cluster_seeds_require.values():
                    previous_average, previous_count = cluster_dists.get(cluster_id, (0.0, 0))
                    cluster_dists[cluster_id] = (
                        (previous_average * previous_count + next(distances)) / (previous_count + 1),
                        previous_count + 1,
                    )
                disallowed_for_paper = disallow_partners.get(unassigned_paper, ())
                paper_obj = dataset.papers[unassigned_paper] if check_conflicts else None
                best_cluster_id = None
                best_dist = float("inf")
                for cluster_id, (average_dist, _) in cluster_dists.items():
                    if average_dist >= best_dist or average_dist >= self.cluster_model.eps:
                        continue
                    resolved_key = f"{recluster_map.get(cluster_id, cluster_id)}"
                    if disallowed_for_paper:
                        target_set = pred_cluster_sets[resolved_key]
                        if any(partner in target_set for partner in disallowed_for_paper):
                            continue
                    if check_conflicts and paper_obj is not None:
                        idx = subcluster_indices[cluster_id]
                        if not idx.shares_direct_work_id(paper_obj) and idx.conflicts_with_paper(
                            unassigned_paper, dataset, ignore_cluster_seeds=True
                        ):
                            continue
                    best_cluster_id = cluster_id
                    best_dist = average_dist
                if best_cluster_id is not None:
                    if check_conflicts:
                        subcluster_indices[best_cluster_id].add(unassigned_paper, dataset)
                    # undo the reclustering step
                    if best_cluster_id in recluster_map:
                        best_cluster_id = recluster_map[best_cluster_id]
                    resolved_key = f"{best_cluster_id}"
                    pred_clusters[resolved_key].append(unassigned_paper)
                    pred_cluster_sets[resolved_key].add(unassigned_paper)
                else:
                    singleton_papers.append(unassigned_paper)
            del distances
        if singleton_papers:
            reclustered_output, _ = self.predict({"block": singleton_papers}, dataset)
            new_cluster_id = dataset.max_seed_cluster_id or 0
            for new_cluster in reclustered_output.values():
                pred_clusters[str(new_cluster_id)] = new_cluster
                new_cluster_id += 1

        logger.debug("Returning incrementally predicted clusters")
        return dict(pred_clusters)


class PairwiseModeler:
    """
    Wrapper to learn the pairwise model + hyperparameter optimization

    Parameters
    ----------
    estimator: sklearn compatible classifier
        A binary classifier with fit/predict interface.
        Defaults to LGBMClassifier if not specified. Will be cloned.
    search_space: Dict:
            A hyperopt search space for hyperparam optimization.
            Defaults to an appropriate LGBMClassifier space if not specified.
    n_iter: int
        Number of iterations for hyperparam optimization.
    n_jobs: int
        Parallelization for the classifier.
        Note: the hyperopt is serial, but can be made semi-parallel with batch search.
    random_state: int
        Random state for classifier and hyperopt.
    """

    def __init__(
        self,
        estimator: Optional[Any] = None,
        search_space: Optional[Dict[str, Any]] = None,
        n_iter: int = 50,
        n_jobs: int = 16,  # for the model, not the hyperopt
        random_state: int = 42,
    ):
        if estimator is None:
            self.estimator = lgb.LGBMClassifier(
                objective="binary",
                metric="average_precision",  # lightgbm doesn't do F1 directly
                n_jobs=n_jobs,
                verbose=-1,
                tree_learner="data",
                random_state=random_state,
            )
        else:
            self.estimator = clone(estimator)

        if search_space is None:
            self.search_space = {
                "learning_rate": hp.loguniform("learning_rate", -7, 0),
                "num_leaves": scope.int(hp.qloguniform("num_leaves", 2, 7, 1)),
                "colsample_bytree": hp.uniform("colsample_bytree", 0.5, 1),
                "subsample": hp.uniform("subsample", 0.5, 1),
                "min_child_samples": scope.int(hp.qloguniform("min_child_samples", 3, 9, 1)),
                "min_child_weight": hp.loguniform("min_child_weight", -16, 5),
                "reg_alpha": hp.loguniform("reg_alpha", -16, 2),
                "reg_lambda": hp.loguniform("reg_lambda", -16, 2),
                "n_estimators": scope.int(hp.quniform("n_estimators", 1000, 2500, 1)),
                "max_depth": scope.int(hp.quniform("max_depth", 1, 100, 1)),
                "min_split_gain": hp.uniform("min_split_gain", 0, 2),
            }
        else:
            self.search_space = search_space

        self.n_iter = n_iter
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.best_params: Optional[Dict] = None
        self.hyperopt_trials_store: Optional[Trials] = None
        self.classifier: Optional[Any] = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> Optional[Trials]:
        """
        Fits the classifier

        Parameters
        ----------
        X_train: np.ndarray
            feature matrix for the training set
        y_train: np.ndarray
            labels for the training set
        X_val: np.ndarray
            feature matrix for the validation set
        y_val: np.ndarray
            labels for the validation set

        Returns
        -------
        Trials: the Trials object from hyperparameter optimization
        """
        if len(self.search_space) > 0:

            def obj(params):
                params = {k: intify(v) for k, v in params.items()}
                self.estimator.set_params(**params)
                self.estimator.fit(X_train, y_train)
                y_pred_proba = np.asarray(self.estimator.predict_proba(X_val))[:, 1]
                return -precision_recall_fscore_support(y_val, y_pred_proba > 0.5, beta=1.0, average="macro")[2]

            self.hyperopt_trials_store = Trials()
            _ = fmin(
                fn=obj,
                space=self.search_space,
                algo=tpe.suggest,
                max_evals=self.n_iter,
                trials=self.hyperopt_trials_store,
                rstate=np.random.default_rng(self.random_state),
            )
            best_params = space_eval(self.search_space, self.hyperopt_trials_store.argmin)
            self.best_params = {k: intify(v) for k, v in best_params.items()}
            self.estimator.set_params(**self.best_params)
        else:
            self.best_params = {}
            # No search ran, so drop trials from any earlier fit (this was a no-op comparison).
            self.hyperopt_trials_store = None

        # refitting but only on training data so as not to leak anything
        self.classifier = self.estimator.fit(X_train, y_train)

        return self.hyperopt_trials_store

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.classifier is not None, "You need to call fit first"
        return self.classifier.predict_proba(X)


def intify(x):
    """Hyperopt is bad at ints..."""
    if hasattr(x, "is_integer") and x.is_integer():
        return int(x)
    else:
        return x


class FastCluster(TransformerMixin, BaseEstimator):
    """
    A scikit-learn wrapper for fastcluster.
    Inputs:
        linkage: string (default="average")
            Agglomerative linkage method. Defaults to "average".
            Must be one of "'complete', 'average', 'single,
            'weighted', 'ward', 'centroid', 'median'."
        eps: float (default = 0.65)
            Cutoff used to determine number of clusters.
        preserve_input: bool (default=True)
            Whether to preserve the X input or modify in place.
            Defaults to False, which modifies in place.
        input_as_observation_matrix: bool (default=False)
            If True, the input to fit/transform must be a 2-D array
            of observation vectors (N by d). If False input to fit/transform
            must be a 1-D condensed distance matrix, then it must be a
            (N choose 2) sized vector, where N is the number
            of original observations paired in the distance matrix, and
            d is the dimensionality of the vector space.

    Note: FastCluster does *not* support two-dimensional distance matrices
    as input. They *must* be flattened. For more details, please see:
    https://cran.r-project.org/web/packages/fastcluster/vignettes/fastcluster.pdf
    """

    def __init__(
        self,
        linkage: str = "average",
        eps: float = 0.65,
        preserve_input: bool = True,
        input_as_observation_matrix: bool = False,
    ):
        if linkage not in {
            "complete",
            "average",
            "weighted",
            "ward",
            "centroid",
            "median",
            "single",
        }:
            raise Exception(
                "The 'linkage' parameter has to be one of: "
                + "'single', complete', 'average', 'weighted', 'ward', 'centroid', 'median'."
            )

        self.linkage = linkage
        self.eps = eps
        self.preserve_input = preserve_input
        self.input_as_observation_matrix = input_as_observation_matrix
        self.labels_ = None

    def fit(self, X: np.ndarray) -> "FastCluster":
        """
        Fit the estimator on input data. The results are stored in self.labels_.
        Parameters
        ----------
        X: np.ndarray
            The input may be either a 1-D condensed distance matrix
            or a 2-D array of observation vectors. If X is a 1-D condensed distance
            matrix, then it must be (N choose 2) sized vector, where N is the number
            of original observations paired in the distance matrix. If X is 2-D
            then the flag `input_as_observation_matrix` must be set to True in init.
        Returns
        -------
        self
        """
        X = np.asarray(X)
        if len(X.shape) == 1 and self.input_as_observation_matrix:
            raise Exception(
                "Input to fit is one-dimensional, but input_as_observation_matrix flag is set to True. "
                "If you intended to pass in an observation matrix, it must be 2-D (N x feature_dimension)."
            )
        elif len(X.shape) == 2 and not self.input_as_observation_matrix:
            raise Exception(
                "Input to fit is two-dimensional, but input_as_observation_matrix flag is set to False. "
                "If you intended to pass in a distance matrix, it must be flattened (1-D)."
            )
        elif len(X.shape) > 2:
            raise Exception("The input to fit can only be one-dimensional or two-dimensional.")
        Z = linkage(X, self.linkage, preserve_input=self.preserve_input)
        self.labels_ = fcluster(Z, t=self.eps, criterion="distance")
        return self

    def fit_transform(self, X: np.ndarray, y: Any = None, **fit_params: Any) -> np.ndarray:
        """
        Fit the estimator on input data, and returns results.
        Parameters
        ----------
        X: np.ndarray
            The input may be either a 1-D condensed distance matrix
            or a 2-D array of observation vectors. If X is a 1-D condensed distance
            matrix, then it must be (N choose 2) sized vector, where N is the number
            of original observations paired in the distance matrix.
        y: Any
            ignored; present for scikit-learn API compatibility
        **fit_params: Any
            ignored; present for scikit-learn API compatibility
        Returns
        -------
        np.ndarray: A N-length array of clustering labels.
        """
        return cast(np.ndarray, self.fit(X).labels_)

    def transform(self, X: np.ndarray):
        raise Exception("FastCluster has no inductive mode. Use 'fit' or 'fit_transform' instead.")
