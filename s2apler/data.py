from typing import Optional, Union, Dict, List, Any, Tuple, Set, NamedTuple, Collection

import copy
import random
import re
import urllib.parse
import json
import numpy as np
import logging
import multiprocessing
from tqdm import tqdm

from collections import defaultdict, Counter

from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split


from s2apler.consts import (
    NUMPY_NAN,
    LARGE_DISTANCE,
    CLUSTER_SEEDS_LOOKUP,
    ORPHAN_CLUSTER_KEY,
    DEFAULT_CHUNK_SIZE,
)
from s2apler.text import (
    normalize_text,
    get_text_ngrams,
    get_text_ngrams_words,
    normalize_venue_name,
    NAME_PREFIXES,
    A_THROUGH_Z,
    PDF_SOURCES,
    PUBLISHER_SOURCES,
    is_publisher,
    source_key,
    is_correction_notice,
    marks_notice_identifiers,
)

logger = logging.getLogger("s2apler")


class Author(NamedTuple):
    author_info_first: str
    author_info_first_normalized_without_apostrophe: Optional[str]
    author_info_middle: str
    author_info_middle_normalized_without_apostrophe: Optional[str]
    author_info_last_normalized: Optional[str]
    author_info_last: str
    author_info_suffix_normalized: Optional[str]
    author_info_suffix: str
    author_info_full_name: Optional[str]
    author_info_first_letters: Optional[set]


class Paper(NamedTuple):
    title: str
    abstract: Optional[str]
    has_abstract: Optional[bool]
    abstract_ngrams_words: Optional[Counter]
    authors: List[Author]
    venue: Optional[str]
    journal_name: Optional[str]
    title_ngrams_chars: Optional[Counter]
    venue_ngrams: Optional[Counter]
    author_info_coauthor_n_grams: Optional[Counter]
    year: Optional[int]
    sourced_paper_id: str
    corpus_paper_id: Optional[int]  # this is the id of the paper's current mapping in the corpus
    doi: Optional[str]
    pmid: Optional[str]
    source_id: Optional[str]
    pdf_hash: Optional[str]
    source: Optional[str]
    block: Optional[str]
    source_uris: Optional[List[str]] = None
    # The texts the n-gram counters above come from. Preprocessing keeps these and leaves the
    # counters empty: the native featurizer counts n-grams itself, and with_counters builds
    # the Counters when Python needs them.
    title_ngram_text: Optional[str] = None
    abstract_ngram_text: Optional[str] = None
    venue_ngram_text: Optional[str] = None
    coauthor_ngram_text: Optional[str] = None
    arxiv_id: Optional[str] = None
    allow_merge_distinct_ids: Optional[bool] = None


# Resolver URLs, with or without scheme or host prefix: https://doi.org/, http://dx.doi.org/, doi.org/.
DOI_URL_PREFIX = re.compile(r"^(?:https?://)?(?:dx\.|www\.)?doi\.org/", re.IGNORECASE)
# Scheme labels: doi:10.1/a, urn:doi:10.1/a.
DOI_SCHEME_PREFIX = re.compile(r"^(?:urn:)?doi:\s*", re.IGNORECASE)


def _blank_to_none(value: Any) -> Optional[str]:
    """Trims an identifier to a string, treating blanks as missing.

    Blank IDs would otherwise force unrelated papers together. Training data stores some
    PMIDs as JSON ints, so non-strings are converted rather than rejected.
    """
    if value is None:
        return None
    return str(value).strip() or None


def _clean_source_uris(values: Any) -> Optional[List[str]]:
    """Drops blank or missing source URIs so empty entries cannot force unrelated papers together."""
    if not values or isinstance(values, (str, bytes)):
        return None
    cleaned = [uri for uri in values if isinstance(uri, str) and uri.strip()]
    return cleaned or None


def normalize_doi(doi: Optional[str]) -> Optional[str]:
    """Canonicalizes a DOI: trims, strips resolver prefixes, decodes URL escapes, lowercases.

    One work can arrive as "10.1/a#b" and "https://doi.org/10.1/A%23b". Without this, the two
    don't match, and a PDF they share looks like it holds two different DOI'd items.
    A trailing period is sentence punctuation copied with the DOI, so it goes too.
    """
    if doi is None:
        return None
    doi = doi.strip()
    url_prefix = DOI_URL_PREFIX.match(doi)
    if url_prefix:
        # URLs percent-encode DOI characters such as "#"; a bare DOI may hold a literal "%".
        doi = urllib.parse.unquote(doi[url_prefix.end() :])
    else:
        doi = DOI_SCHEME_PREFIX.sub("", doi, count=1)
    return doi.strip().rstrip(".").strip().lower() or None


def _codes(values: List[Any]) -> np.ndarray:
    """Integer codes for hashable values, equal codes for equal values; None becomes -1.

    A value unequal to itself, such as NaN, gets a code of its own, as == and != treat it.
    A dict would match one NaN object to itself by identity.
    """
    table: Dict[Any, int] = {}

    def code(value: Any) -> int:
        if value is None:
            return -1
        if value != value:
            table[object()] = len(table)
            return len(table) - 1
        return table.setdefault(value, len(table))

    return np.fromiter((code(value) for value in values), dtype=np.int64, count=len(values))


def condensed_offsets(i: np.ndarray, j: np.ndarray, n: int) -> np.ndarray:
    """Positions of pairs (i, j), i < j, in a condensed n-by-n distance vector."""
    return i * n - i * (i + 1) // 2 + (j - i - 1)


RE_ARXIV_DOI = re.compile(r"^10\.48550/arxiv\.(.+)$", re.IGNORECASE)
RE_ARXIV_VERSION = re.compile(r"v\d+$", re.IGNORECASE)

# DOI suffixes are opaque: short suffixes, extra slashes, SICI punctuation and percent
# escapes all occur in real identifiers. Reject only clear non-work/corrupted strings.
_DOI_SHAPE = re.compile(r"(10\.[0-9]+(?:\.[0-9]+)*)/([^\s\x00-\x1f\x7f]+)")
_DOI_TEMPLATE = re.compile(r"%(?:p|x|s|j)\b|\{\{[^{}]+\}\}|^(?:x{4,}|<doi>|<suffix>)$")
_DOI_LIST = re.compile(r"[\s,;|](?:https?://(?:dx\.)?doi\.org/|doi:)?10\.[0-9]{4,9}/")
_SHORT_DOI = re.compile(r"10\.[0-9]{4,9}/[a-z]{1,4}")

# Exempt preprints from post-clustering distinct-DOI conflict splitting only.
_PREPRINT_DOI = re.compile(
    r"10\.(?:1101/|64898/|48550/arxiv\.|20944/preprints|2139/ssrn|21203/rs\.|22541/au\.|"
    r"26434/chemrxiv|36227/techrxiv|1590/scielopreprints|7287/peerj\.preprints|2196/preprints|"
    r"33774/|31223/|[0-9]+/(?:osf\.io/|preprints?[./]))"
)
_HEADER_STOPWORDS = {"a", "the", "of", "in", "and", "for", "on"}
_WORD_RE = re.compile(r"[^\W_]{2,}", re.UNICODE)
_TITLE_STOPWORDS = {
    "a",
    "an",
    "the",
    "of",
    "in",
    "on",
    "for",
    "and",
    "to",
    "with",
    "by",
    "from",
    "at",
    "is",
    "are",
    "de",
    "la",
    "el",
    "en",
    "et",
    "du",
    "le",
    "les",
    "des",
    "und",
    "der",
    "die",
    "das",
    "di",
    "da",
}
_BOILERPLATE_EXACT = {
    "front matter",
    "frontmatter",
    "back matter",
    "backmatter",
    "table of contents",
    "contents",
    "issue information",
    "cover image",
    "cover picture",
    "inside cover",
    "front cover",
    "back cover",
    "author index",
    "subject index",
    "keyword index",
    "title index",
    "advertising index",
    "advertisers index",
    "index",
    "editorial board",
    "masthead",
    "list of contributors",
    "contributors",
    "title page",
    "not available",
    "no title",
    "untitled",
    "book reviews",
    "book review",
    "books received",
    "notes and news",
    "announcements",
    "correspondence",
    "letters to the editor",
    "letter to the editor",
    "oral abstracts",
    "poster abstracts",
    "research abstracts",
    "poster presentation",
    "poster presentations",
    "oral presentation",
    "oral presentations",
    "abstracts",
    "acknowledgments",
    "acknowledgements",
    "reviewer acknowledgments",
    "list of reviewers",
}
_BOILERPLATE_PREFIXES = (
    "approved for public release",
    "distribution unlimited",
    "distribution statement",
    "this document is discoverable and free to research",
    "issue information ",
    "correspondence to author",
    "correspondence email",
    "book reviews ",
)


def _work_doi(doi: Optional[str]) -> Optional[str]:
    """Keep only normalized DOIs usable as work identifiers."""
    if not doi:
        return None
    match = _DOI_SHAPE.fullmatch(doi)
    if not match:
        return None
    prefix, suffix = match.groups()
    if prefix == "10.13039" or suffix == prefix or suffix.startswith(prefix + "/"):
        return None
    if _DOI_TEMPLATE.search(suffix) or _DOI_LIST.search(suffix):
        return None
    return doi


def _doi_suffix(paper: "Paper") -> Optional[str]:
    """Identify published works conservatively across publisher transfers and twin editions."""
    if not paper.doi or _PREPRINT_DOI.match(paper.doi):
        return None
    return paper.doi.partition("/")[2].replace("ange.", "anie.")


def _surname(paper: "Paper") -> Optional[str]:
    return (paper.authors[0].author_info_last_normalized or None) if paper.authors else None


def _year(paper: "Paper") -> int:
    y = paper.year
    if y is None or isinstance(y, bool):
        return 0
    if not isinstance(y, int):
        try:
            y = int(y)
        except (TypeError, ValueError, OverflowError):
            return 0
    return y if 1800 <= y <= 2100 else 0


def _short_title(paper: "Paper") -> bool:
    return bool(paper.title) and len(paper.title.split()) <= 4


def _same_long_abstract(p1: "Paper", p2: "Paper") -> bool:
    """True when two records carry substantially identical long normalized abstracts."""
    a, b = p1.abstract_ngram_text, p2.abstract_ngram_text
    if not a or not b or len(a) < 200 or len(b) < 200:
        return False
    if a[:200] == b[:200]:
        return True
    wa, wb = set(a.split()), set(b.split())
    if len(wa) < 25 or len(wb) < 25:
        return False
    if min(len(wa), len(wb)) / max(len(wa), len(wb)) < 0.85:
        return False
    return len(wa & wb) / len(wa | wb) >= 0.85


class _AbstractIndex:
    """Linear-memory CSR word-set index for exact Jaccard >= 0.85 long-abstract matching.

    Evaluates arbitrary pair arrays in bounded CSR row-strips (<= 65,536 entries / ~256 KB per
    strip) so streaming PDF joins never materialize an O(N^2) dense match matrix or full sparse
    doc_term @ doc_term.T product.
    """

    __slots__ = ("uid_of", "doc_term", "lengths")

    def __init__(self, uid_of: np.ndarray, doc_term: Any, lengths: np.ndarray) -> None:
        self.uid_of = uid_of
        self.doc_term = doc_term
        self.lengths = lengths

    @classmethod
    def build(cls, papers: List["Paper"]) -> Optional["_AbstractIndex"]:
        from scipy.sparse import csr_matrix

        uid_of = np.full(len(papers), -1, dtype=np.int32)
        word_set_to_uid: Dict[frozenset[str], int] = {}
        unique_word_sets: List[frozenset[str]] = []
        distinct_prefixes: Set[str] = set()
        eligible_count = 0

        for idx, paper in enumerate(papers):
            text = paper.abstract_ngram_text
            if not text or len(text) < 200:
                continue
            words = frozenset(text.split())
            if len(words) < 25:
                continue
            distinct_prefixes.add(text[:200])
            eligible_count += 1
            uid = word_set_to_uid.get(words)
            if uid is None:
                uid = len(unique_word_sets)
                word_set_to_uid[words] = uid
                unique_word_sets.append(words)
            uid_of[idx] = uid

        if eligible_count < 2 or len(distinct_prefixes) <= 1:
            return None

        num_sets = len(unique_word_sets)
        token_to_col: Dict[str, int] = {}
        indptr = np.empty(num_sets + 1, dtype=np.int32)
        indptr[0] = 0
        total_nnz = sum(len(words) for words in unique_word_sets)
        indices = np.empty(total_nnz, dtype=np.int32)
        lengths = np.empty(num_sets, dtype=np.int32)
        pos = 0
        for uid, words in enumerate(unique_word_sets):
            lengths[uid] = len(words)
            for token in words:
                col = token_to_col.get(token)
                if col is None:
                    col = len(token_to_col)
                    token_to_col[token] = col
                indices[pos] = col
                pos += 1
            indptr[uid + 1] = pos

        data = np.ones(total_nnz, dtype=np.int32)
        doc_term = csr_matrix((data, indices, indptr), shape=(num_sets, len(token_to_col)))
        return cls(uid_of, doc_term, lengths)

    def mark_matches(self, i_sub: np.ndarray, j_sub: np.ndarray, evidence: np.ndarray) -> None:
        """Set evidence[k] = True in-place wherever (i_sub[k], j_sub[k]) have Jaccard >= 0.85."""
        ua = self.uid_of[i_sub]
        ub = self.uid_of[j_sub]
        rem_mask = (~evidence) & (ua >= 0) & (ub >= 0)
        if not rem_mask.any():
            return
        rem_idx = np.flatnonzero(rem_mask)
        ua_r = ua[rem_idx]
        ub_r = ub[rem_idx]
        same_uid = ua_r == ub_r
        if same_uid.any():
            evidence[rem_idx[same_uid]] = True
            keep = ~same_uid
            if not keep.any():
                return
            rem_idx = rem_idx[keep]
            ua_r = ua_r[keep]
            ub_r = ub_r[keep]

        # Exact integer length-ratio screen: Jaccard(A, B) <= min(|A|, |B|) / max(|A|, |B|).
        la = self.lengths[ua_r]
        lb = self.lengths[ub_r]
        len_ok = 100 * np.minimum(la, lb) >= 85 * np.maximum(la, lb)
        if not len_ok.any():
            return
        rem_idx = rem_idx[len_ok]
        ua_r = ua_r[len_ok]
        ub_r = ub_r[len_ok]

        u_left, inv_left = np.unique(ua_r, return_inverse=True)
        u_right, inv_right = np.unique(ub_r, return_inverse=True)
        if len(u_left) > len(u_right):
            u_left, u_right = u_right, u_left
            inv_left, inv_right = inv_right, inv_left

        order = np.argsort(inv_left, kind="mergesort")
        inv_left_s = inv_left[order]
        inv_right_s = inv_right[order]
        rem_idx_s = rem_idx[order]
        la_s = self.lengths[u_left[inv_left_s]]
        lb_s = self.lengths[u_right[inv_right_s]]

        n_left = len(u_left)
        n_right = len(u_right)
        right_mat_t = self.doc_term[u_right].T
        strip = max(1, 65_536 // max(1, n_right))
        boundaries = np.searchsorted(inv_left_s, np.arange(0, n_left + 1, dtype=np.int64))

        for s0 in range(0, n_left, strip):
            s1 = min(n_left, s0 + strip)
            p0 = int(boundaries[s0])
            p1 = int(boundaries[s1])
            if p0 == p1:
                continue
            inter_mat = (self.doc_term[u_left[s0:s1]] @ right_mat_t).toarray()
            inter = inter_mat[inv_left_s[p0:p1] - s0, inv_right_s[p0:p1]]
            denom = la_s[p0:p1] + lb_s[p0:p1] - inter
            ok = (inter.astype(np.float64) / denom) >= 0.85
            if ok.any():
                evidence[rem_idx_s[p0:p1][ok]] = True


def _shares_work_evidence(p1: "Paper", p2: "Paper") -> bool:
    """True when strong positive identity evidence connects two records of the same work."""
    if p1.doi and p2.doi and p1.doi == p2.doi:
        return True
    if p1.pmid and p2.pmid and p1.pmid == p2.pmid:
        return True
    if p1.arxiv_id and p2.arxiv_id and p1.arxiv_id == p2.arxiv_id:
        return True
    if p1.source_uris and p2.source_uris and not set(p1.source_uris).isdisjoint(p2.source_uris):
        return True
    return _same_long_abstract(p1, p2)


def _is_strict_publisher(paper: "Paper") -> bool:
    """Honor explicit per-record merge policy when supplied, else fall back to is_publisher()."""
    if paper.allow_merge_distinct_ids is not None:
        return not paper.allow_merge_distinct_ids
    return is_publisher(paper.source)


def _is_boilerplate_title(title: Optional[str]) -> bool:
    """True for generic front-matter, section, or distribution-notice titles."""
    if not title:
        return False
    norm = " ".join(title.lower().split())
    if norm in _BOILERPLATE_EXACT:
        return True
    return norm.startswith(_BOILERPLATE_PREFIXES)


def _publisher_conflict(p1: "Paper", p2: "Paper") -> bool:
    """Same strict publisher (case-insensitive / Dynamic:-normalized / explicit policy) with distinct source IDs."""
    key = source_key(p1.source)
    if not key or key != source_key(p2.source):
        return False
    if p1.allow_merge_distinct_ids is True or p2.allow_merge_distinct_ids is True:
        return False
    if not (_is_strict_publisher(p1) or _is_strict_publisher(p2)):
        return False
    sid1 = p1.source_id.strip() if isinstance(p1.source_id, str) else ""
    sid2 = p2.source_id.strip() if isinstance(p2.source_id, str) else ""
    if not sid1 or not sid2 or sid1 == sid2:
        return False
    if _shares_work_evidence(p1, p2):
        return False
    # Protect duplicate ingestion / publisher transfer / sister-journal republication of the same work.
    if p1.title and p1.title == p2.title:
        s1 = _surname(p1)
        if s1 and s1 == _surname(p2):
            gap = abs(_year(p1) - _year(p2)) if _year(p1) and _year(p2) else 0
            if not _short_title(p1) or gap < 3:
                return False
    return True


def _corroborated_id_disagreement(p1: "Paper", p2: "Paper") -> bool:
    """Shared corroboration check for distinct published DOIs or distinct PMIDs."""
    first, second = _surname(p1), _surname(p2)
    different = bool(first and second and first != second)
    gap = abs(_year(p1) - _year(p2)) if _year(p1) and _year(p2) else 0
    brief = _short_title(p1) and _short_title(p2)
    return (different and (brief or gap >= 3)) or (brief and gap >= 5 and not (first and second))


def _doi_conflict(p1: "Paper", p2: "Paper") -> bool:
    """Distinct published DOI suffixes corroborated by author/year/short-title disagreement."""
    left, right = _doi_suffix(p1), _doi_suffix(p2)
    if not left or not right or left == right:
        return False
    if not _corroborated_id_disagreement(p1, p2):
        return False
    return not _shares_work_evidence(p1, p2)


def _pmid_conflict(p1: "Paper", p2: "Paper") -> bool:
    """Distinct PMIDs corroborated by author/year/short-title disagreement (when no shared work evidence)."""
    if not p1.pmid or not p2.pmid or p1.pmid == p2.pmid:
        return False
    if not _corroborated_id_disagreement(p1, p2):
        return False
    return not _shares_work_evidence(p1, p2)


def _boilerplate_conflict(p1: "Paper", p2: "Paper", containers: Set[str]) -> bool:
    """Generic boilerplate/front-matter titles should not merge across distinct authors, years, IDs, or PDFs."""
    if not (_is_boilerplate_title(p1.title) and _is_boilerplate_title(p2.title)):
        return False
    if p1.pdf_hash and p1.pdf_hash == p2.pdf_hash and p1.pdf_hash not in containers:
        return False
    s1, s2 = _surname(p1), _surname(p2)
    y1, y2 = _year(p1), _year(p2)
    d1, d2 = _doi_suffix(p1), _doi_suffix(p2)
    disagrees = (
        bool(s1 and s2 and s1 != s2)
        or bool(y1 and y2 and abs(y1 - y2) >= 2)
        or bool(d1 and d2 and d1 != d2)
        or bool(p1.pmid and p2.pmid and p1.pmid != p2.pmid)
        or bool(p1.pdf_hash and p2.pdf_hash and p1.pdf_hash != p2.pdf_hash and not (s1 and s1 == s2))
    )
    if not disagrees:
        return False
    return not _shares_work_evidence(p1, p2)


def _has_unrelated_works(recs: List["Paper"], min_count: int = 3) -> bool:
    """True when records span >= min_count distinct first authors with essentially disjoint titles."""
    chosen_surnames: Set[str] = set()
    chosen_tokens: List[Set[str]] = []
    # Sort by sourced_paper_id so greedy selection is independent of input dict order.
    for p in sorted(recs, key=lambda rec: rec.sourced_paper_id):
        if not p.title:
            continue
        surname = _surname(p)
        if not surname or surname in chosen_surnames:
            continue
        tokens = {w for w in _WORD_RE.findall(p.title.lower()) if w not in _TITLE_STOPWORDS and not w.isdigit()}
        if not tokens:
            continue
        # Require near-zero word overlap with every previously selected work (tolerating a single shared prefix tag
        # on long titles, e.g. archive markers, while keeping any real duplicate/subtitle pair well above 0.10).
        if all(
            (
                tokens.isdisjoint(prev)
                if min(len(tokens), len(prev)) <= 4
                else len(tokens & prev) / len(tokens | prev) <= 0.15
            )
            for prev in chosen_tokens
        ):
            chosen_surnames.add(surname)
            chosen_tokens.append(tokens)
            if len(chosen_tokens) >= min_count:
                return True
    return False


def _filter_poison_dois(
    papers: Dict[str, "Paper"],
    rejected_by_pdf: Optional[Dict[str, Set[str]]] = None,
) -> None:
    """Drop DOIs reused across unrelated works in one block (short journal codes or contaminated issue DOIs)."""
    groups: Dict[Tuple[Any, str], List[str]] = defaultdict(list)
    for pid, paper in papers.items():
        if paper.doi:
            groups[paper.block, paper.doi].append(pid)
    for (_, doi), ids in groups.items():
        if len(ids) < 3:
            continue
        recs = [papers[i] for i in ids]
        is_poison = False
        if _SHORT_DOI.fullmatch(doi):
            evidence = [p for p in recs if p.title and _surname(p)]
            is_poison = len({_surname(p) for p in evidence}) >= 3 and len({p.title for p in evidence}) >= 3
        else:
            is_poison = _has_unrelated_works(recs, min_count=3)
        if is_poison:
            for pid in ids:
                if rejected_by_pdf is not None and (pdf_hash := papers[pid].pdf_hash):
                    rejected_by_pdf[pdf_hash].add(doi)
                papers[pid] = papers[pid]._replace(doi=None)


def _running_headers(papers: Dict[str, "Paper"], containers: Set[str]) -> Set[str]:
    """Find repeated PDF-extraction titles contradicted by distinct article titles on different PDFs."""
    by_hash: Dict[Tuple[Any, str], Set[str]] = defaultdict(set)
    extracts: Dict[Tuple[Any, str], List[str]] = defaultdict(list)
    for pid, paper in papers.items():
        if not paper.title or not paper.pdf_hash or paper.pdf_hash in containers:
            continue
        by_hash[paper.block, paper.pdf_hash].add(paper.title)
        if paper.source in PDF_SOURCES:
            extracts[paper.block, paper.title].append(pid)
    headers: Set[str] = set()
    hash_index: Dict[Tuple[Any, str], Tuple[List[str], int, Set[str], Dict[str, int], Dict[str, Set[int]]]] = {}
    for (block, title), ids in extracts.items():
        if len(ids) < 2:
            continue
        unique_hashes = {pdf_hash for i in ids if (pdf_hash := papers[i].pdf_hash)}
        if len(unique_hashes) < 2:
            continue
        tokens = set(title.split()) - _HEADER_STOPWORDS
        conflict_hashes: Set[str] = set()
        conflict_titles: Set[str] = set()
        for pdf_hash in unique_hashes:
            key = (block, pdf_hash)
            titles = by_hash[key]
            if not tokens:
                it = iter(titles)
                first = next(it, None)
                if first is not None:
                    conflict_hashes.add(pdf_hash)
                    conflict_titles.add(first)
                    if len(conflict_titles) < 2:
                        second = next(it, None)
                        if second is not None:
                            conflict_titles.add(second)
            elif len(titles) <= 16:
                for other in titles:
                    if tokens.isdisjoint(other.split()):
                        conflict_hashes.add(pdf_hash)
                        conflict_titles.add(other)
                        if len(conflict_titles) >= 2:
                            break
            else:
                idx_entry = hash_index.get(key)
                if idx_entry is None:
                    titles_list = list(titles)
                    m = len(titles_list)
                    postings: Dict[str, List[int]] = defaultdict(list)
                    for idx, other in enumerate(titles_list):
                        for tok in set(other.split()):
                            postings[tok].append(idx)
                    all_mask = (1 << m) - 1
                    heavy_thresh = max(32, m // 64)
                    n_bytes = (m + 7) // 8
                    all_tokens: Set[str] = set()
                    heavy_masks: Dict[str, int] = {}
                    light_postings: Dict[str, Set[int]] = {}
                    for tok, idxs in postings.items():
                        if len(idxs) == m:
                            all_tokens.add(tok)
                        elif len(idxs) >= heavy_thresh:
                            buf = bytearray(n_bytes)
                            for idx in idxs:
                                buf[idx >> 3] |= 1 << (idx & 7)
                            heavy_masks[tok] = int.from_bytes(buf, "little")
                        else:
                            light_postings[tok] = set(idxs)
                    idx_entry = (titles_list, all_mask, all_tokens, heavy_masks, light_postings)
                    hash_index[key] = idx_entry
                titles_list, all_mask, all_tokens, heavy_masks, light_postings = idx_entry
                if not tokens.isdisjoint(all_tokens):
                    continue
                covered = 0
                for tok in tokens:
                    if (hm := heavy_masks.get(tok)) is not None:
                        covered |= hm
                        if covered == all_mask:
                            break
                if covered == all_mask:
                    continue
                rem = all_mask & ~covered
                light_sets = [lp for tok in tokens if (lp := light_postings.get(tok)) is not None]
                if not light_sets:
                    lsb = rem & -rem
                    conflict_hashes.add(pdf_hash)
                    conflict_titles.add(titles_list[lsb.bit_length() - 1])
                    if len(conflict_titles) < 2:
                        rem ^= lsb
                        if rem:
                            conflict_titles.add(titles_list[(rem & -rem).bit_length() - 1])
                else:
                    excluded = light_sets[0] if len(light_sets) == 1 else set().union(*light_sets)
                    while rem:
                        lsb = rem & -rem
                        idx = lsb.bit_length() - 1
                        rem ^= lsb
                        if idx not in excluded:
                            conflict_hashes.add(pdf_hash)
                            conflict_titles.add(titles_list[idx])
                            if len(conflict_titles) >= 2:
                                break
            if len(conflict_hashes) >= 2 and len(conflict_titles) >= 2:
                headers.update(ids)
                break
    if not headers:
        return headers
    # Separate downloads of one work can differ in hash and parsed authors; keep copies sharing a long abstract.
    copies: Dict[Tuple[Any, str], Set[str]] = defaultdict(set)
    for paper in papers.values():
        abstract = paper.abstract_ngram_text
        if paper.source in PDF_SOURCES and paper.pdf_hash and abstract and len(abstract) >= 200:
            copies[paper.block, abstract[:200]].add(paper.pdf_hash)
    return {pid for pid in headers if len(copies[papers[pid].block, (papers[pid].abstract_ngram_text or "")[:200]]) < 2}


def _normalize_arxiv_id(arxiv_id: Any) -> Optional[str]:
    """Lowercase and strip a trailing version suffix (e.g. '2512.13961v2' -> '2512.13961').

    JSON input can hold a number. A float has lost trailing zeros ('2101.10000' reads as
    2101.1), so only a string or an int yields an id."""
    if isinstance(arxiv_id, int) and not isinstance(arxiv_id, bool):
        arxiv_id = str(arxiv_id)
    if not isinstance(arxiv_id, str) or not arxiv_id:
        return None
    normalized = RE_ARXIV_VERSION.sub("", arxiv_id.strip().lower())
    return normalized or None


def extract_arxiv_id(
    source: Optional[str],
    source_id: Optional[str],
    doi: Optional[str],
    explicit: Optional[str] = None,
) -> Optional[str]:
    """Derive a normalized arXiv id from (in priority order) an explicit field, the arXiv
    DataCite DOI '10.48550/arXiv.<id>', or an ArXiv-sourced record's source_id. Returns None if
    none apply.

    This backs the arXiv-id merge key (see id_merge_keys). Clusters sharing the id join after
    clustering. It is intentionally
    kept out of `doi`: S2 does not synthesize the '10.48550/arXiv.<id>' DOI onto arXiv-only
    records, so an arXiv-only record (source_id=<id>, doi=None) and a DBLP record for the same
    paper (doi='10.48550/arXiv.<id>') otherwise share no hard identifier. Folding it into `doi`
    instead would make a preprint and its published version (a real, different DOI) look like
    disagreeing strong signals -- see `_strong_signals_disagree` / allenai/scholar#41863."""
    if explicit:
        return _normalize_arxiv_id(explicit)
    if doi:
        match = RE_ARXIV_DOI.match(doi.strip())
        if match:
            return _normalize_arxiv_id(match.group(1))
    if source and source_id and source.lower() == "arxiv":
        return _normalize_arxiv_id(source_id)
    return None


def published_doi(paper: "Paper") -> Optional[str]:
    """Returns the paper's DOI unless it is the arXiv DataCite DOI '10.48550/arXiv.<id>'.

    The arXiv DOI names the preprint of a paper, not a second paper. So a PDF shared by a
    preprint record and a published record holds one item, and a correction notice is told
    from its article by their published DOIs."""
    if paper.doi is None or RE_ARXIV_DOI.match(paper.doi):
        return None
    return paper.doi


def _strong_signals_disagree(p1: "Paper", p2: "Paper") -> bool:
    """True if any of {DOI, PMID, first-author last name} are populated on both
    papers and conflict. Used to gate URL+title-based hard merge: see allenai/scholar#41863."""
    if p1.doi and p2.doi and p1.doi != p2.doi:
        return True
    if p1.pmid and p2.pmid and p1.pmid != p2.pmid:
        return True
    if p1.authors and p2.authors:
        a1 = p1.authors[0].author_info_last_normalized
        a2 = p2.authors[0].author_info_last_normalized
        if a1 and a2 and a1 != a2:
            return True
    return False


def _uri_groups(papers: List[Paper]) -> Dict[int, List[np.ndarray]]:
    """Index shared URI/title groups by member, retaining each sorted group only once."""
    groups = defaultdict(list)
    for position, paper in enumerate(papers):
        if paper.source_uris and paper.title:
            for uri in set(paper.source_uris):
                groups[uri, paper.title].append(position)
    memberships = defaultdict(list)
    for members in groups.values():
        if len(members) > 1:
            positions = np.asarray(members, dtype=np.int64)
            for member in members:
                memberships[member].append(positions)
    return memberships


def _row_matches(left: np.ndarray, right: np.ndarray, groups: Dict[int, List[np.ndarray]]) -> np.ndarray:
    """Match sorted member lists against a chunk of consecutive, row-major pairs."""
    matched = np.zeros(len(left), dtype=bool)
    starts = np.flatnonzero(left[1:] != left[:-1]) + 1
    for start, end in zip(np.r_[0, starts], np.r_[starts, len(left)]):
        for members in groups.get(left[start], ()):
            first = right[start]
            lower, upper = members.searchsorted([first, right[end - 1] + 1])
            matched[start + (members[lower:upper] - first)] = True
    return matched


class _BlockConstraints:
    """Encode paper attributes once and apply get_constraint in reverse priority order."""

    def __init__(self, dataset: "PDData", paper_ids: List[str], *, indexed: bool = True):
        papers = [dataset.papers[str(paper_id)] for paper_id in paper_ids]
        self.source = _codes([paper.source for paper in papers])
        self.publisher = np.array(
            [paper.source in PUBLISHER_SOURCES and paper.allow_merge_distinct_ids is not True for paper in papers],
            dtype=bool,
        )
        self.source_id = _codes([paper.source_id for paper in papers])
        self.notice = np.array([paper_id in dataset.correction_notices for paper_id in paper_ids], dtype=bool)
        self.doi = _codes([paper.doi for paper in papers])
        self.pmid = _codes([paper.pmid for paper in papers])
        self.pdf = _codes(
            [paper.pdf_hash if paper.pdf_hash not in dataset.multi_doi_pdf_hashes else None for paper in papers]
        )
        self.seed = _codes([dataset.cluster_seeds_require.get(paper_id) for paper_id in paper_ids])
        self.uri_groups = _uri_groups(papers) if indexed else {}
        if self.uri_groups:
            self.surname = _codes(
                [paper.authors[0].author_info_last_normalized or None if paper.authors else None for paper in papers]
            )
        self.disallowed: Dict[int, List[np.ndarray]] = {}
        if indexed and dataset.cluster_seeds_disallow:
            positions = {paper_id: index for index, paper_id in enumerate(paper_ids)}
            partners = dataset._disallow_partners()
            for paper_id, index in positions.items():
                others = sorted(positions[other] for other in partners.get(paper_id, ()) if other in positions)
                if others:
                    self.disallowed[index] = [np.asarray(others, dtype=np.int64)]

    def all_required(self, dont_merge_cluster_seeds: bool) -> bool:
        """Whether one pairwise identifier forces every distance to zero without a seed veto."""
        if self.disallowed or (dont_merge_cluster_seeds and np.any(self.seed > 0)):
            return False
        return any(np.all(codes == 0) for codes in (self.doi, self.pmid, self.pdf))

    def values(
        self,
        left: np.ndarray,
        right: np.ndarray,
        dont_merge_cluster_seeds: bool,
        incremental_dont_use_cluster_seeds: bool = False,
        pair_rules: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> np.ndarray:
        """Resolve a chunk of condensed or rectangular pairs; optional rule offsets are chunk-local."""
        values = np.full(len(left), np.nan)
        if not len(left):
            return values
        if self.publisher.any():
            same = (
                (self.source_id[left] >= 0)
                & (self.source_id[right] >= 0)
                & (self.source[left] == self.source[right])
                & self.publisher[left]
                & self.publisher[right]
                & (self.source_id[left] != self.source_id[right])
            )
            values[same] = CLUSTER_SEEDS_LOOKUP["disallow"]
        if self.notice.any():
            values[self.notice[left] != self.notice[right]] = CLUSTER_SEEDS_LOOKUP["disallow"]

        if pair_rules is not None:
            values[pair_rules[0]] = CLUSTER_SEEDS_LOOKUP["require"]
        elif self.uri_groups:
            matched = _row_matches(left, right, self.uri_groups)
            for codes in (self.doi, self.pmid, self.surname):
                matched &= (codes[left] < 0) | (codes[right] < 0) | (codes[left] == codes[right])
            values[matched] = CLUSTER_SEEDS_LOOKUP["require"]

        for codes in (self.pdf, self.pmid, self.doi):
            if np.any(codes >= 0):
                values[(codes[left] >= 0) & (codes[left] == codes[right])] = CLUSTER_SEEDS_LOOKUP["require"]

        if np.any(self.seed >= 0):
            both_seeded = (self.seed[left] >= 0) & (self.seed[right] >= 0)
            if dont_merge_cluster_seeds:
                values[both_seeded & (self.seed[left] != self.seed[right])] = CLUSTER_SEEDS_LOOKUP["disallow"]
            if not incremental_dont_use_cluster_seeds:
                values[both_seeded & (self.seed[left] == self.seed[right])] = CLUSTER_SEEDS_LOOKUP["require"]

        if pair_rules is not None:
            values[pair_rules[1]] = CLUSTER_SEEDS_LOOKUP["disallow"]
        elif self.disallowed:
            values[_row_matches(left, right, self.disallowed)] = CLUSTER_SEEDS_LOOKUP["disallow"]
        return values


class PDData:
    """
    The main class for holding our representation of an paper disambiguation data

    Input:
        papers: path to the papers information json file (or the json object)
        name: name of the dataset; Clusterer.fit looks up precomputed distances by it
        mode: 'train' or 'inference'; if 'inference', everything related to splitting will be ignored
        clusters: path to the clusters json file (or the json object)
            - a cluster may span multiple blocks, but we will only consider in-block clusters
            - there will be individual papers that definitely do not belong to any of the known clusters
              but which may or may not cluster with each other.
              papers in these clusters will all appear in clusters.json under the key clusterid_ORPHAN_CLUSTER_KEY
        cluster_seeds: path to the cluster seed json file (or the json object)
        altered_cluster_papers: path to the paper ids \n-separated txt file (or a list or set object)
            Clusters that these papers appear in will be marked as "altered"
        num_clusters_for_block_size: probably leave as default,
            controls train/val/test splits based on block size
        train_ratio: training ratio of instances for clustering
        val_ratio: validation ratio of instances for clustering
        test_ratio: test ratio of instances for clustering
        train_pairs_size: number of training pairs for learning the linkage function
        val_pairs_size: number of validation pairs for fine-tuning the linkage function parameters
        test_pairs_size: number of test pairs for evaluating the linkage function
        balanced_pair_sample: whether to sample pairs in a class-balanced way
        all_test_pairs_flag: With blocking, for the linkage function evaluation task, should the test
            contain all possible pairs from test blocks, or the given number of pairs (test_pairs_size)
        random_seed: random seed
        n_jobs: number of cpus to use
    """

    def __init__(
        self,
        papers: Union[str, Dict],
        name: str,
        mode: str = "train",
        clusters: Optional[Union[str, Dict]] = None,
        # Keyword-only: removed parameters used to sit here, so old positional calls must fail.
        *,
        cluster_seeds: Optional[Union[str, Dict]] = None,
        altered_cluster_papers: Optional[Union[str, List, Set]] = None,
        num_clusters_for_block_size: int = 1,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        train_pairs_size: int = 30000,
        val_pairs_size: int = 5000,
        test_pairs_size: int = 5000,
        balanced_pair_sample: bool = True,
        all_test_pairs_flag: bool = False,
        random_seed: int = 1111,
        n_jobs: int = 1,
    ):
        logger.debug("loading papers")
        self.papers = self.maybe_load_json(papers)
        rejected_by_pdf: Dict[str, Set[str]] = defaultdict(set)

        # convert dictionary to namedtuples for memory reduction
        for sourced_paper_id, paper in self.papers.items():
            sourced_paper_id = str(sourced_paper_id)
            normalized_doi = normalize_doi(paper.get("doi", None))
            doi = _work_doi(normalized_doi)
            pdf_hash = _blank_to_none(paper.get("pdf_hash", None))
            if pdf_hash and normalized_doi and doi is None:
                rejected_by_pdf[pdf_hash].add(normalized_doi)
            self.papers[sourced_paper_id] = Paper(
                title=paper.get("title", ""),
                abstract=paper.get("abstract", None),
                has_abstract=paper.get("abstract", None) not in {"", None},
                title_ngrams_chars=None,
                abstract_ngrams_words=None,
                authors=[
                    Author(
                        author_info_first=author.get("first", None) or author.get("author_info_first", None),
                        author_info_first_normalized_without_apostrophe=None,
                        author_info_middle=" ".join(
                            author.get("middle", [])
                            + [i for i in [author.get("author_info_middle", None)] if i is not None]
                        ),
                        author_info_middle_normalized_without_apostrophe=None,
                        author_info_last_normalized=None,
                        author_info_last=author.get("last", None) or author.get("author_info_last", None),
                        author_info_suffix_normalized=None,
                        author_info_suffix=author.get("suffix", None) or author.get("author_info_suffix", None),
                        author_info_full_name=None,
                        author_info_first_letters=None,
                    )
                    for author in (paper.get("authors") or [])
                ],
                venue=paper.get("venue", None),
                journal_name=paper.get("journal_name", None),
                venue_ngrams=None,
                author_info_coauthor_n_grams=None,
                year=paper.get("year", None),
                sourced_paper_id=sourced_paper_id,
                doi=doi,
                pmid=_blank_to_none(paper.get("pmid", None)),
                source=paper.get("source", None),
                source_id=paper.get("source_id", None),
                pdf_hash=pdf_hash,
                block=paper.get("block", None),
                corpus_paper_id=paper.get("corpus_paper_id", None),
                source_uris=_clean_source_uris(paper.get("source_uris", None)),
                arxiv_id=extract_arxiv_id(
                    paper.get("source", None),
                    paper.get("source_id", None),
                    # The normalized DOI, so a resolver URL for the arXiv DOI still yields the id.
                    doi,
                    paper.get("arxiv_id", None),
                ),
                allow_merge_distinct_ids=(
                    paper.get("allow_merge_distinct_ids")
                    if isinstance(paper.get("allow_merge_distinct_ids"), bool)
                    else None
                ),
            )
        logger.debug("loaded papers")

        self.name = name
        self.mode = mode
        logger.debug("loading clusters")
        self.clusters: Optional[Dict] = self.maybe_load_json(clusters)
        logger.debug("loaded clusters, loading cluster seeds")
        cluster_seeds_dict = self.maybe_load_json(cluster_seeds)
        self.altered_cluster_papers = self.maybe_load_list(altered_cluster_papers)
        self.cluster_seeds_disallow = set()
        self.cluster_seeds_require = {}
        self.max_seed_cluster_id = None
        if cluster_seeds_dict is not None:
            require_parent: Dict[str, str] = {}
            require_order: List[str] = []

            def _req_find(pid: str) -> str:
                while require_parent[pid] != pid:
                    require_parent[pid] = require_parent[require_parent[pid]]
                    pid = require_parent[pid]
                return pid

            for paper_id_a, values in cluster_seeds_dict.items():
                for paper_id_b, constraint_string in values.items():
                    if constraint_string == "disallow":
                        self.cluster_seeds_disallow.add((paper_id_a, paper_id_b))
                    elif constraint_string == "require":
                        for pid in (paper_id_a, paper_id_b):
                            if pid not in require_parent:
                                require_parent[pid] = pid
                                require_order.append(pid)
                        ra, rb = _req_find(paper_id_a), _req_find(paper_id_b)
                        if ra != rb:
                            require_parent[rb] = ra

            root_to_cluster: Dict[str, int] = {}
            for pid in require_order:
                root = _req_find(pid)
                cid = root_to_cluster.get(root)
                if cid is None:
                    cid = len(root_to_cluster)
                    root_to_cluster[root] = cid
                self.cluster_seeds_require[pid] = cid
            self.max_seed_cluster_id = len(root_to_cluster)
        logger.debug("loaded cluster seeds")
        self.num_clusters_for_block_size = num_clusters_for_block_size
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        assert self.train_ratio + self.val_ratio + self.test_ratio == 1, "train/val/test ratio should add to 1"
        self.train_pairs_size = train_pairs_size
        self.val_pairs_size = val_pairs_size
        self.test_pairs_size = test_pairs_size
        self.balanced_pair_sample = balanced_pair_sample
        self.all_test_pairs_flag = all_test_pairs_flag
        self.random_seed = random_seed

        self.paper_to_cluster_id: Optional[Dict[str, str]] = None

        if self.mode == "train":
            if self.clusters is not None:
                self.paper_to_cluster_id = {}
                logger.debug("making paper to cluster id")
                for cluster_id, cluster_info in self.clusters.items():
                    for sourced_paper_id in cluster_info["sourced_paper_ids"]:
                        self.paper_to_cluster_id[str(sourced_paper_id)] = cluster_id
                logger.debug("made paper to cluster id")
        elif self.mode == "inference":
            self.all_test_pairs_flag = True
        else:
            raise Exception(f"Unknown mode: {self.mode}")

        self.n_jobs = n_jobs
        self.paper_to_block = self.get_papers_to_block()

        logger.debug("preprocessing papers")
        self.papers = preprocess_papers_parallel(self.papers, self.n_jobs)
        logger.debug("preprocessed papers")
        _filter_poison_dois(self.papers, rejected_by_pdf)
        self.multi_doi_pdf_hashes = self.get_multi_doi_pdf_hashes()
        if rejected_by_pdf:
            # Dropping an invalid/multi-DOI field must not reactivate a container PDF.
            for p in self.papers.values():
                if p.pdf_hash in rejected_by_pdf and (valid_doi := published_doi(p)):
                    rejected_by_pdf[p.pdf_hash].add(valid_doi)
            for pdf, values in rejected_by_pdf.items():
                if len(values) > 1 or any(_DOI_LIST.search(value) for value in values):
                    self.multi_doi_pdf_hashes.add(pdf)
        self.running_headers = _running_headers(self.papers, self.multi_doi_pdf_hashes)
        self.correction_notices = self.get_correction_notices()

    def subset_for_seeds(
        self,
        paper_ids: Collection[str],
        *,
        require_order: Optional[Dict[str, int]] = None,
        disallow_partners: Optional[Dict[str, Set[str]]] = None,
        altered_order: Optional[Dict[str, int]] = None,
    ) -> "PDData":
        """Shallow view sharing preprocessed papers and dataset-wide hygiene sets, scoped to paper_ids' seeds."""
        paper_id_set = paper_ids if isinstance(paper_ids, (set, frozenset)) else set(paper_ids)
        sub = copy.copy(self)
        cid_map: Dict[int, int] = {}
        scoped_require: Dict[str, int] = {}
        require = self.cluster_seeds_require
        if require:
            matched_pids = [pid for pid in paper_id_set if pid in require]
            if len(matched_pids) > 1:
                if require_order is not None:
                    matched_pids.sort(key=require_order.__getitem__)
                elif len(require) <= 4 * len(matched_pids):
                    matched_set = set(matched_pids)
                    matched_pids = [pid for pid in require if pid in matched_set]
                else:
                    req_ord = self.__dict__.get("_require_order_cache")
                    if req_ord is None or len(req_ord) != len(require):
                        req_ord = {pid: idx for idx, pid in enumerate(require)}
                        self.__dict__["_require_order_cache"] = req_ord
                    matched_pids.sort(key=req_ord.__getitem__)
            for pid in matched_pids:
                cid = require[pid]
                new_cid = cid_map.get(cid)
                if new_cid is None:
                    new_cid = len(cid_map)
                    cid_map[cid] = new_cid
                scoped_require[pid] = new_cid
        sub.cluster_seeds_require = scoped_require
        sub.max_seed_cluster_id = len(cid_map)
        if self.cluster_seeds_disallow:
            partners = disallow_partners if disallow_partners is not None else self._disallow_partners()
            scoped_disallow: Set[Tuple[str, str]] = set()
            for a in paper_id_set:
                if (ps := partners.get(a)) is not None:
                    for b in ps:
                        if b in paper_id_set and (a, b) in self.cluster_seeds_disallow:
                            scoped_disallow.add((a, b))
            sub.cluster_seeds_disallow = scoped_disallow
        else:
            sub.cluster_seeds_disallow = set()
        sub.__dict__.pop("_disallow_partners_cache", None)
        sub.__dict__.pop("_require_order_cache", None)
        if self.altered_cluster_papers is not None:
            if not scoped_require or not self.altered_cluster_papers:
                sub.altered_cluster_papers = []
            elif altered_order is not None:
                scoped_altered = [pid for pid in scoped_require if pid in altered_order]
                scoped_altered.sort(key=altered_order.__getitem__)
                sub.altered_cluster_papers = scoped_altered
            else:
                sub.altered_cluster_papers = [pid for pid in self.altered_cluster_papers if pid in scoped_require]
        return sub

    def has_post_cluster_conflict(self, paper_id_1: str, paper_id_2: str) -> bool:
        """True when two records have a high-confidence post-clustering conflict."""
        p1 = self.papers[paper_id_1]
        p2 = self.papers[paper_id_2]
        if (paper_id_1 in self.correction_notices) != (paper_id_2 in self.correction_notices):
            if not _shares_work_evidence(p1, p2):
                return True
        if _publisher_conflict(p1, p2):
            return True
        if _doi_conflict(p1, p2):
            return True
        if _pmid_conflict(p1, p2):
            return True
        if _boilerplate_conflict(p1, p2, self.multi_doi_pdf_hashes):
            return True
        if (
            paper_id_1 in self.running_headers
            and paper_id_2 in self.running_headers
            and p1.title == p2.title
            and p1.pdf_hash != p2.pdf_hash
            and not (_surname(p1) and _surname(p1) == _surname(p2))
            and not _shares_work_evidence(p1, p2)
        ):
            return True
        return False

    def get_multi_doi_pdf_hashes(self) -> Set[str]:
        """Finds pdf_hashes that act as multi-work containers (multiple published DOIs or unrelated works).

        One PDF often holds several short items: a page of BMJ letters, Nature research
        highlights, a meeting-abstract supplement, or a DOI-less magazine/archive bundle.
        Such a pdf_hash names a container, not a single paper, and must not force merges.
        This spans the whole dataset, not one block: a container PDF is one everywhere.
        The arXiv DOI doesn't count: a preprint record and its published record share one PDF.

        Returns
        -------
        Set[str]: the pdf_hashes that map to more than one distinct published DOI or >=3 unrelated works
        """
        dois_by_hash: Dict[str, Set[str]] = defaultdict(set)
        papers_by_hash: Dict[str, List[Paper]] = defaultdict(list)
        for paper in self.papers.values():
            if paper.pdf_hash is not None:
                papers_by_hash[paper.pdf_hash].append(paper)
                doi = published_doi(paper)
                if doi is not None:
                    dois_by_hash[paper.pdf_hash].add(doi)
        containers = {pdf_hash for pdf_hash, dois in dois_by_hash.items() if len(dois) > 1}
        for pdf_hash, recs in papers_by_hash.items():
            if pdf_hash not in containers:
                # Only count non-PDF metadata records: multiple PDF extractors (e.g. Grobid + ScienceParse)
                # parsing one paper's PDF often mis-extract different titles/authors from headers.
                non_pdf = [p for p in recs if p.source not in PDF_SOURCES]
                if len(non_pdf) >= 3 and _has_unrelated_works(non_pdf, min_count=3):
                    containers.add(pdf_hash)
        return containers

    def get_correction_notices(self) -> Set[str]:
        """Finds the papers that are correction notices.

        Papers linked by a shared DOI, PMID, usable pdf_hash or arXiv id end up in one cluster, so each
        linked group is all notices or none; anything else would contradict the forced merge.
        A group is a notice when it holds a "Correction: X" paper with its own DOI or PMID,
        because a notice's copies often drop the prefix and its PDF often carries the
        article's title. A PDF record linked only by pdf_hash doesn't count: some carry the
        notice's title but the article's PDF. A group is also a notice when every titled
        paper in it is one. A group mixing other notice titles, such
        as "Retraction note: X", with plain titles counts as the article: such records
        sometimes carry the article's own DOI.

        Returns
        -------
        Set[str]: ids of the papers that are correction notices
        """
        parent = {paper_id: paper_id for paper_id in self.papers}

        def find(paper_id: str) -> str:
            while parent[paper_id] != paper_id:
                parent[paper_id] = parent[parent[paper_id]]
                paper_id = parent[paper_id]
            return paper_id

        # Link as the join after clustering does: arXiv ids last, and never between groups
        # that hold different published DOIs. Otherwise a notice and its article, sharing
        # one preprint, would count as one group and both be marked.
        published: Dict[str, Set[str]] = defaultdict(set)
        for paper_id, paper in self.papers.items():
            doi = published_doi(paper)
            if doi is not None:
                published[paper_id].add(doi)
        groups_for_key: Dict[Tuple[str, str], List[str]] = defaultdict(list)
        for by_arxiv_id in (False, True):
            for paper_id in self.papers:
                for key in self.id_merge_keys(paper_id):
                    if (key[0] == "arxiv_id") != by_arxiv_id:
                        continue
                    for other in groups_for_key[key]:
                        root_a, root_b = find(paper_id), find(other)
                        if root_a == root_b:
                            continue
                        dois_a, dois_b = published.get(root_a), published.get(root_b)
                        if by_arxiv_id and dois_a and dois_b and dois_a.isdisjoint(dois_b):
                            continue
                        parent[root_a] = root_b
                        if dois_a:
                            published[root_b].update(published.pop(root_a))
                    groups_for_key[key] = list(dict.fromkeys(find(p) for p in [*groups_for_key[key], paper_id]))
        marked: Set[str] = set()
        titled_notices: Dict[str, bool] = {}
        for paper_id, paper in self.papers.items():
            root = find(paper_id)
            if marks_notice_identifiers(paper.title) and (paper.doi is not None or paper.pmid is not None):
                marked.add(root)
            if paper.title:
                titled_notices[root] = titled_notices.get(root, True) and is_correction_notice(paper.title)
        notice_roots = marked | {root for root, all_notices in titled_notices.items() if all_notices}
        return {paper_id for paper_id in self.papers if find(paper_id) in notice_roots}

    def id_merge_keys(self, paper_id: str) -> List[Tuple[str, str]]:
        """Lists the identifiers that force a paper into the same cluster as others.

        Parameters
        ----------
        paper_id: string
            the paper id

        Returns
        -------
        List[Tuple[str, str]]: (id type, value) pairs for the DOI, PMID, usable pdf_hash and arXiv id
        """
        paper = self.papers[str(paper_id)]
        keys = []
        if paper.doi is not None:
            keys.append(("doi", paper.doi))
        if paper.pmid is not None:
            keys.append(("pmid", paper.pmid))
        if paper.pdf_hash is not None and paper.pdf_hash not in self.multi_doi_pdf_hashes:
            keys.append(("pdf_hash", paper.pdf_hash))
        if paper.arxiv_id is not None:
            keys.append(("arxiv_id", paper.arxiv_id))
        return keys

    @staticmethod
    def maybe_load_json(path_or_json: Optional[Union[str, Union[List, Dict]]]) -> Any:
        """
        Either loads a dictionary from a json file or passes through the object

        Parameters
        ----------
        path_or_json: string or Dict
            the file path or the object

        Returns
        -------
        either the loaded json, or the passed in object
        """
        if isinstance(path_or_json, str):
            with open(path_or_json) as _json_file:
                output = json.load(_json_file)
            return output
        else:
            return path_or_json

    @staticmethod
    def maybe_load_list(path_or_list: Optional[Union[str, list, Set]]) -> Optional[Union[list, Set]]:
        """
        Either loads a list from a text file or passes through the object

        Parameters
        ----------
        path_or_list: string or list
            the file path or the object

        Returns
        -------
        either the loaded list, or the passed in object
        """
        if isinstance(path_or_list, str):
            with open(path_or_list, "r") as f:
                return f.read().strip().split("\n")
        else:
            return path_or_list

    def get_constraint(
        self,
        paper_id_1: str,
        paper_id_2: str,
        low_value: Union[float, int] = 0,
        high_value: Union[float, int] = LARGE_DISTANCE,
        dont_merge_cluster_seeds: bool = True,
        incremental_dont_use_cluster_seeds: bool = False,
    ) -> Optional[float]:
        """Applies the passed-in cluster_seeds

        Parameters
        ----------
        paper_id_1: string
            one paper id in the pair
        paper_id_2: string
            the other paper id in the pair
        low_value: float
            value to assign to same person override
        high_value: float
            value to assign to different person overrid
        dont_merge_cluster_seeds: bool
            this flag controls whether to use cluster seeds to enforce "dont merge"
            as well as "must merge" constraints
        incremental_dont_use_cluster_seeds: bool
            Are we clustering in incremental mode? If so, don't use the cluster seeds that came with the dataset

        Returns
        -------
        float: the constraint value
        """

        paper_1 = self.papers[str(paper_id_1)]
        paper_2 = self.papers[str(paper_id_2)]

        # cluster seeds have precedence
        if (paper_id_1, paper_id_2) in self.cluster_seeds_disallow or (
            paper_id_2,
            paper_id_1,
        ) in self.cluster_seeds_disallow:
            return CLUSTER_SEEDS_LOOKUP["disallow"]
        elif (self.cluster_seeds_require.get(paper_id_1, -1) == self.cluster_seeds_require.get(paper_id_2, -2)) and (
            not incremental_dont_use_cluster_seeds
        ):
            return CLUSTER_SEEDS_LOOKUP["require"]
        elif (
            dont_merge_cluster_seeds
            and (paper_id_1 in self.cluster_seeds_require and paper_id_2 in self.cluster_seeds_require)
            and (self.cluster_seeds_require[paper_id_1] != self.cluster_seeds_require[paper_id_2])
        ):
            return CLUSTER_SEEDS_LOOKUP["disallow"]
        elif paper_1.doi is not None and paper_2.doi is not None and paper_1.doi == paper_2.doi:
            # if dois is the same - same paper
            return CLUSTER_SEEDS_LOOKUP["require"]
        elif paper_1.pmid is not None and paper_2.pmid is not None and paper_1.pmid == paper_2.pmid:
            # if pmid is the same - same paper
            return CLUSTER_SEEDS_LOOKUP["require"]
        elif (
            paper_1.pdf_hash is not None
            and paper_1.pdf_hash == paper_2.pdf_hash
            and paper_1.pdf_hash not in self.multi_doi_pdf_hashes
        ):
            # same pdf hash - same paper, unless the PDF holds several DOI'd items
            return CLUSTER_SEEDS_LOOKUP["require"]
        elif (
            paper_1.source_uris
            and paper_2.source_uris
            and not set(paper_1.source_uris).isdisjoint(paper_2.source_uris)
            and paper_1.title
            and paper_2.title
            and paper_1.title == paper_2.title
            and not _strong_signals_disagree(paper_1, paper_2)
        ):
            # PDF was fetched from the same URL AND extracted titles match. pdf_hash alone
            # isn't sufficient because some hosts (e.g. inria.hal.science) serve byte-different
            # PDFs per fetch (added watermark/timestamp), producing a fresh pdf_hash on every
            # recrawl. The title-equality and strong-signal-agreement guards together rule out
            # URLs that legitimately serve multiple papers — proceedings volumes (different
            # titles), publisher domains hosting many issues' "Front Matter"/"Editorial" entries
            # (different DOIs), or college catalog pages (different first-authors per faculty).
            # Titles compared post-preprocessing — already lowercased/unidecoded/whitespace-normed.
            return CLUSTER_SEEDS_LOOKUP["require"]
        elif (
            paper_1.source_id is not None
            and paper_2.source_id is not None
            and paper_1.source == paper_2.source
            and paper_1.source in PUBLISHER_SOURCES
            and paper_1.allow_merge_distinct_ids is not True
            and paper_2.allow_merge_distinct_ids is not True
            and paper_1.source_id != paper_2.source_id
        ):
            # same source but different ids: can't be the same paper
            return CLUSTER_SEEDS_LOOKUP["disallow"]
        elif (paper_id_1 in self.correction_notices) != (paper_id_2 in self.correction_notices):
            # a correction notice and the paper it corrects share title, authors and venue,
            # but are different works (allenai/scholar#42255); shared identifiers still merge
            return CLUSTER_SEEDS_LOOKUP["disallow"]
        else:
            return None

    def block_pair_rules(self, paper_ids: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        """Finds the pairs of one block that constraint rules match by index, not by array.

        This explicit list can be quadratic for a shared URI and title. Inference uses
        _BlockConstraints to resolve those groups a chunk at a time instead.

        Parameters
        ----------
        paper_ids: List[str]
            the block's paper ids

        Returns
        -------
        np.ndarray: condensed offsets of pairs with the same source URI and title, whose
            strong signals agree
        np.ndarray: condensed offsets of pairs the cluster seeds disallow
        """
        papers = [self.papers[str(paper_id)] for paper_id in paper_ids]
        n = len(papers)

        def offsets(pairs: List[Tuple[int, int]]) -> np.ndarray:
            if not pairs:
                return np.array([], dtype=np.int64)
            i, j = np.array(pairs, dtype=np.int64).T
            return condensed_offsets(np.minimum(i, j), np.maximum(i, j), n)

        def uri_offsets():
            for row, groups in sorted(_uri_groups(papers).items()):
                candidates = {other for members in groups for other in members if other > row}
                for other in sorted(candidates):
                    if not _strong_signals_disagree(papers[row], papers[other]):
                        yield row * n - row * (row + 1) // 2 + other - row - 1

        position = {paper_id: k for k, paper_id in enumerate(paper_ids)}
        partners = self._disallow_partners()
        disallowed = [
            (position[paper_id], position[partner])
            for paper_id in paper_ids
            for partner in partners.get(paper_id, ())
            if partner in position and partner != paper_id
        ]
        return np.fromiter(uri_offsets(), dtype=np.int64), offsets(disallowed)

    def _disallow_partners(self) -> Dict[str, Set[str]]:
        """Each paper's disallowed partners, rebuilt only when the seed set changes."""
        # A caller can replace a pair in place without changing the set's identity or length.
        cached = getattr(self, "_disallow_partners_cache", None)
        if cached is None or cached[0] != self.cluster_seeds_disallow:
            partners: Dict[str, Set[str]] = defaultdict(set)
            for paper_a, paper_b in self.cluster_seeds_disallow:
                partners[paper_a].add(paper_b)
                partners[paper_b].add(paper_a)
            cached = (frozenset(self.cluster_seeds_disallow), dict(partners))
            self._disallow_partners_cache = cached
        return cached[1]

    def constraint_values(
        self,
        paper_ids: List[str],
        left: np.ndarray,
        right: np.ndarray,
        first_offset: int = 0,
        dont_merge_cluster_seeds: bool = True,
        incremental_dont_use_cluster_seeds: bool = False,
        pair_rules: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> np.ndarray:
        """Applies get_constraint to many pairs of one block at once.

        Pairs (left[k], right[k]) index into paper_ids, with left[k] < right[k], and are
        consecutive entries of the block's condensed distance vector from first_offset on.
        Each rule fills its pairs from the lowest precedence up, so the rule that
        get_constraint checks first wins.

        Parameters
        ----------
        paper_ids: List[str]
            the block's paper ids
        left: np.ndarray
            the first paper of each pair
        right: np.ndarray
            the second paper of each pair
        first_offset: int
            the condensed offset of the first pair
        dont_merge_cluster_seeds: bool
            as for get_constraint
        incremental_dont_use_cluster_seeds: bool
            as for get_constraint
        pair_rules: Tuple[np.ndarray, np.ndarray]
            block_pair_rules(paper_ids), when the caller already has it for this block

        Returns
        -------
        np.ndarray: the constraint value of each pair, NaN where get_constraint returns None
        """

        def local_offsets(offsets: np.ndarray) -> np.ndarray:
            return offsets[(offsets >= first_offset) & (offsets < first_offset + len(left))] - first_offset

        constraints = _BlockConstraints(self, paper_ids, indexed=pair_rules is None)
        if pair_rules is not None:
            pair_rules = local_offsets(pair_rules[0]), local_offsets(pair_rules[1])
        return constraints.values(left, right, dont_merge_cluster_seeds, incremental_dont_use_cluster_seeds, pair_rules)

    def get_blocks(self) -> Dict[str, List[str]]:
        """
        Gets the block dict based on the blocks provided

        Returns
        -------
        Dict: mapping from block id to list of papers in the block
        """
        block: Dict[str, List[str]] = {}
        for sourced_paper_id, paper in self.papers.items():
            block_id = paper.block
            if block_id not in block:
                block[block_id] = [sourced_paper_id]
            else:
                block[block_id].append(sourced_paper_id)
        return block

    def get_papers_to_block(self) -> Dict[str, str]:
        """
        Creates a dictionary mapping paper id to block key

        Each paper can only belong to a single block

        Returns
        -------
        Dict: the papers to block dictionary
        """
        paper_to_block: Dict[str, str] = {}
        block_dict = self.get_blocks()
        for block_key, papers in block_dict.items():
            for sourced_paper_id in papers:
                if sourced_paper_id in paper_to_block:
                    raise ValueError(
                        f"Paper {sourced_paper_id} is in \
                            multiple blocks: {paper_to_block[sourced_paper_id]} and {block_key}"
                    )
                paper_to_block[sourced_paper_id] = block_key
        return paper_to_block

    def split_blocks_helper(
        self, blocks: Dict[str, List[str]]
    ) -> Tuple[Dict[str, List[str]], Dict[str, List[str]], Dict[str, List[str]]]:
        """
        Splits the block dict into train/val/test blocks, while trying to preserve
        the distribution of block sizes between the splits.

        Parameters
        ----------
        blocks: Dict
            the full block dictionary

        Returns
        -------
        train/val/test block dictionaries
        """
        x = []
        y = []
        for block_id, papers in blocks.items():
            x.append(block_id)
            y.append(len(papers))

        # scikit-learn 1.4 changed the default to n_init="auto" (one run); keep the old 10 runs
        # so the same random_seed gives the same block-size groups and splits.
        clustering_model = KMeans(
            n_clusters=self.num_clusters_for_block_size,
            n_init=10,
            random_state=self.random_seed,
        ).fit(np.array(y).reshape(-1, 1))
        y_group = clustering_model.labels_

        train_blocks, val_test_blocks, _, val_test_length = train_test_split(
            x,
            y_group,
            test_size=self.val_ratio + self.test_ratio,
            stratify=y_group,
            random_state=self.random_seed,
        )
        val_blocks, test_blocks = train_test_split(
            val_test_blocks,
            test_size=self.test_ratio / (self.val_ratio + self.test_ratio),
            stratify=val_test_length,
            random_state=self.random_seed,
        )

        train_block_dict = {k: blocks[k] for k in train_blocks}
        val_block_dict = {k: blocks[k] for k in val_blocks}
        test_block_dict = {k: blocks[k] for k in test_blocks}

        return train_block_dict, val_block_dict, test_block_dict

    def split_cluster_papers(
        self,
    ) -> Tuple[Dict[str, List[str]], Dict[str, List[str]], Dict[str, List[str]]]:
        """
        Splits the blocks into train/val/test blocks, keeping each block whole

        Returns
        -------
        train/val/test block dictionaries
        """
        return self.split_blocks_helper(self.get_blocks())

    def split_pairs(
        self,
        train_papers_dict: Dict[str, List[str]],
        val_papers_dict: Dict[str, List[str]],
        test_papers_dict: Dict[str, List[str]],
    ) -> Tuple[
        List[Tuple[str, str, Union[int, float]]],
        List[Tuple[str, str, Union[int, float]]],
        List[Tuple[str, str, Union[int, float]]],
    ]:
        """
        creates pairs for the pairwise classification task

        Parameters
        ----------
        train_papers_dict: Dict
            the train block dict
        val_papers_dict: Dict
            the val block dict
        test_papers_dict: Dict
            the test block dict

        Returns
        -------
        train/val/test pairs, where each pair is (paper_id_1, paper_id_2, label)
        """
        assert (
            isinstance(train_papers_dict, dict)
            and isinstance(val_papers_dict, dict)
            and isinstance(test_papers_dict, dict)
        )
        train_pairs = self.pair_sampling(
            self.train_pairs_size,
            train_papers_dict,
            all_pairs=False,
            balanced_pair_sample=self.balanced_pair_sample,
        )
        val_pairs = (
            self.pair_sampling(
                self.val_pairs_size,
                val_papers_dict,
                all_pairs=False,
                balanced_pair_sample=self.balanced_pair_sample,
            )
            if len(val_papers_dict) > 0
            else []
        )

        test_pairs = self.pair_sampling(
            self.test_pairs_size,
            test_papers_dict,
            self.all_test_pairs_flag,
            balanced_pair_sample=False,
        )

        return train_pairs, val_pairs, test_pairs

    def construct_cluster_to_papers(
        self,
        block_dict: Dict[str, List[str]],
    ) -> Dict[str, List[str]]:
        """
        creates a dictionary mapping cluster to papers

        Parameters
        ----------
        block_dict: Dict
            the block dict to construct cluster to papers for

        Returns
        -------
        Dict: the dictionary mapping cluster to papers
        """
        assert self.paper_to_cluster_id is not None, "needs a dataset loaded with clusters in train mode"
        cluster_to_papers = defaultdict(list)
        for papers in block_dict.values():
            for paper in papers:
                true_cluster_id = self.paper_to_cluster_id[paper]
                cluster_to_papers[true_cluster_id].append(paper)

        return dict(cluster_to_papers)

    def all_pairs(self) -> List[Tuple[str, str, Union[int, float]]]:
        """
        creates all pairs within blocks, probably used for inference

        Returns
        -------
        all pairs, where each pair is (paper_id_1, paper_id_2, label)
        """
        all_pairs_output = self.pair_sampling(
            0,
            self.get_blocks(),
            self.all_test_pairs_flag,  # ignored when all_test_pairs_flag is True
        )
        return all_pairs_output

    def pair_sampling(
        self,
        sample_size: int,
        blocks: Dict[str, List[str]],
        all_pairs: bool = False,
        balanced_pair_sample: bool = True,
    ) -> List[Tuple[str, str, Union[int, float]]]:
        """
        Enumerates all pairs exhaustively, and samples pairs from each class.

        Note: we don't know the label when either of the papers have the cluster clusterid_ORPHAN_CLUSTER_KEY.

        Parameters
        ----------
        sample_size: integer
            The desired sample size
        blocks: dict
            It has block ids as keys, and list of paper ids under each block as values.
            Must be provided when blocking is used
        all_pairs: bool
            Whether or not to return all pairs
        balanced_pair_sample: bool
            Whether to sample class-balanced pairs or not

        Returns
        -------
        list: list of paper pairs
        """

        possible: List[Tuple[str, str, Union[int, float]]] = []

        for _, papers in blocks.items():
            for i, s1 in enumerate(papers):
                for s2 in papers[i + 1 :]:
                    if self.paper_to_cluster_id is not None:  # we have ground truth
                        s1_cluster = self.paper_to_cluster_id[s1]
                        s2_cluster = self.paper_to_cluster_id[s2]
                        # we have to exclude orphans entirely from the labeled data set
                        if not (s1_cluster.endswith(ORPHAN_CLUSTER_KEY) or s2_cluster.endswith(ORPHAN_CLUSTER_KEY)):
                            if s1_cluster == s2_cluster:
                                possible.append((s1, s2, 1))
                            else:
                                possible.append((s1, s2, 0))
                        else:  # will be removed later if not all_pairs
                            possible.append((s1, s2, NUMPY_NAN))
                    else:  # we don't have labels so we are just going to make everything
                        possible.append((s1, s2, NUMPY_NAN))

        if all_pairs:
            pairs = possible
        else:
            random.seed(self.random_seed)
            if balanced_pair_sample:
                # make a balanced dataset by sampling from each class
                pairs_1 = [i for i in possible if i[2] == 1]
                pairs_0 = [i for i in possible if i[2] == 0]
                pairs_1 = random.sample(pairs_1, min(len(pairs_1), sample_size // 2))
                pairs_0 = random.sample(pairs_0, min(len(pairs_0), sample_size // 2))
                pairs = pairs_1 + pairs_0
            else:
                possible = [i for i in possible if not np.isnan(i[2])]
                pairs = random.sample(possible, min(len(possible), sample_size))
        return pairs


def get_full_name_for_features(author: Author, include_last: bool = True, include_suffix: bool = True) -> str:
    """
    Creates the full name from the name parts.

    Parameters
    ----------
    authir: Author
        the author to create the full name for
    include_last: bool
        whether to include the last name
    include_suffix: bool
        whether to include the suffix

    Returns
    -------
    string: the full name
    """
    first = author.author_info_first_normalized_without_apostrophe or author.author_info_first
    middle = author.author_info_middle_normalized_without_apostrophe or author.author_info_middle
    last = author.author_info_last_normalized or author.author_info_last
    suffix = author.author_info_suffix_normalized or author.author_info_suffix
    list_of_parts = [first, middle]
    if include_last:
        list_of_parts.append(last)
    if include_suffix:
        list_of_parts.append(suffix)
    name_parts = [part.strip() for part in list_of_parts if part is not None and len(part) != 0]
    return " ".join(name_parts)


def preprocess_authors(author):
    """
    Preprocess the authors, doing lots of normalization and feature creation
    TODO: fix here as described in https://github.com/allenai/S2AND/issues/39
    TODO: middle="Le", last="Merdy" vs middle = "" last = "Le Merdy"
    """

    # our normalization scheme is to normalize first and middle separately,
    # join them, then take the first token of the combined join
    first_normed = normalize_text(author.author_info_first or "", special_case_apostrophes_and_dashes=True)
    middle_normed = normalize_text(author.author_info_middle or "", special_case_apostrophes_and_dashes=True)
    last_normed = normalize_text(author.author_info_last or "", special_case_apostrophes_and_dashes=True)
    suffix_normed = normalize_text(author.author_info_suffix or "", special_case_apostrophes_and_dashes=True)

    first_middle_normed = (first_normed + " " + middle_normed).split(" ")

    if first_middle_normed[0] in NAME_PREFIXES and len(first_middle_normed) > 1:
        first_middle_normed = first_middle_normed[1:]

    author = author._replace(
        author_info_first_normalized_without_apostrophe=first_middle_normed[0],
        author_info_middle_normalized_without_apostrophe=" ".join(first_middle_normed[1:]),
        author_info_last_normalized=last_normed,
        author_info_suffix_normalized=suffix_normed,
    )

    author_info_first_letters = set()
    if len(first_normed) > 0:
        author_info_first_letters.add(first_normed[0])
    if len(first_normed[1:]) > 0:
        for i in first_normed[1:]:
            author_info_first_letters.add(i[0])
    if len(last_normed) > 0:
        author_info_first_letters.add(last_normed[0])

    author = author._replace(
        author_info_full_name=get_full_name_for_features(author).strip(),
        author_info_first_letters=author_info_first_letters,
    )

    return author


def preprocess_paper_1(item: Tuple[str, Paper]) -> Tuple[str, Paper]:
    """
    helper function to perform most of the preprocessing of a paper

    Parameters
    ----------
    item: Tuple[str, Paper]
        tuple of paper id and Paper object

    Returns
    -------
    Tuple[str, Paper]: tuple of paper id and preprocessed Paper object
    """

    key, paper = item

    title = normalize_text(paper.title)
    abstract = ""
    if paper.has_abstract:
        abstract = normalize_text(paper.abstract)
    if paper.title is None:
        title_lower_simple = ""
    else:
        title_lower_simple = paper.title.lower().replace(" ", "")
    paper = paper._replace(title=title, title_ngram_text=title_lower_simple, abstract_ngram_text=abstract)
    venue = normalize_venue_name(paper.venue)
    journal_name = normalize_venue_name(paper.journal_name)
    if venue != journal_name:
        combined_venue = (journal_name + " " + venue).strip()
    else:
        combined_venue = venue
    # sometimes venues have no letters a-z, in which case it's just page numbers
    if A_THROUGH_Z.search(combined_venue) is None:
        combined_venue = ""
    paper = paper._replace(venue=venue, journal_name=journal_name, venue_ngram_text=combined_venue)

    authors = [preprocess_authors(author) for author in paper.authors]
    paper = paper._replace(
        authors=authors,
        coauthor_ngram_text=" ".join([i.author_info_full_name for i in authors]),
    )

    return (key, paper)


def with_counters(paper: Paper) -> Paper:
    """Fills a preprocessed paper's empty n-gram counters from its n-gram texts.

    Parameters
    ----------
    paper: Paper
        a preprocessed paper; counters it already holds are kept

    Returns
    -------
    Paper: the paper with every n-gram counter set
    """
    return paper._replace(
        title_ngrams_chars=paper.title_ngrams_chars
        if paper.title_ngrams_chars is not None
        else get_text_ngrams(paper.title_ngram_text, stopwords=None, use_bigrams=False),
        abstract_ngrams_words=paper.abstract_ngrams_words
        if paper.abstract_ngrams_words is not None
        else get_text_ngrams_words(paper.abstract_ngram_text, stopwords=None),
        venue_ngrams=paper.venue_ngrams
        if paper.venue_ngrams is not None
        else get_text_ngrams(paper.venue_ngram_text, stopwords=None, use_bigrams=True),
        author_info_coauthor_n_grams=paper.author_info_coauthor_n_grams
        if paper.author_info_coauthor_n_grams is not None
        else get_text_ngrams(paper.coauthor_ngram_text, stopwords=None, use_unigrams=True, use_bigrams=True),
    )


# Below this many papers, starting a process pool costs more than it saves: about 4 s on
# Windows for a 1,500-paper request that preprocesses in under 1.5 s on one process. s2and
# uses the same threshold for its parallel builds.
PREPROCESS_POOL_MIN_PAPERS = 20000


def preprocess_papers_parallel(papers_dict: Dict, n_jobs: int) -> Dict:
    """
    helper function to preprocess papers

    Parameters
    ----------
    papers_dict: Dict
        the papers dictionary
    n_jobs: int
        how many cpus to use, for at least PREPROCESS_POOL_MIN_PAPERS papers

    Returns
    -------
    Dict: the preprocessed papers dictionary
    """

    output = {}
    if n_jobs > 1 and len(papers_dict) >= PREPROCESS_POOL_MIN_PAPERS:
        with multiprocessing.Pool(processes=n_jobs) as p:
            _max = len(papers_dict)
            with tqdm(total=_max, desc="Preprocessing papers") as pbar:
                for key, value in p.imap(preprocess_paper_1, papers_dict.items(), DEFAULT_CHUNK_SIZE):
                    output[key] = value
                    pbar.update()
    else:
        for item in tqdm(papers_dict.items(), total=len(papers_dict), desc="Preprocessing papers"):
            result = preprocess_paper_1(item)
            output[result[0]] = result[1]

    return output


if __name__ == "__main__":
    pddata = PDData(
        papers="tests/test_dataset/papers.json",
        clusters="tests/test_dataset/clusters.json",
        name="test",
    )
