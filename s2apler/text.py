from typing import List, Optional, Set

import re
import string
from itertools import zip_longest
import numpy as np
import logging
from collections import Counter
from pylatexenc.latex2text import LatexNodes2Text
from text_unidecode import unidecode
import jellyfish

from s2apler.consts import NUMPY_NAN

logger = logging.getLogger("s2apler")

latex_to_text = LatexNodes2Text().latex_to_text

dashes = [
    "\\u002D",
    "\\u058A",
    "\\u05BE",
    "\\u1400",
    "\\u1806",
    "\\u2010",
    "-",
    "\\u2015",
    "\\u2E17",
    "\\u2E1A",
    "\\u2E3A",
    "\\u2E3B",
    "\\u2E40",
    "\\u301C",
    "\\u3030",
    "\\u30A0",
    "\\uFE31",
    "\\uFE32",
    "\\uFE58",
    "\\uFE63",
    "\\uFF0D",
]

RE_DASHES = re.compile(rf"[{''.join(dashes)}]")
A_THROUGH_Z = re.compile(r"[a-z]")
RE_APOSTRAPHE_S = re.compile(r"(\w+)'s")
REMOVE_PUNC = str.maketrans(string.punctuation.replace("&", ""), " " * (len(string.punctuation) - 1))
RE_SPACES = re.compile(r"\s+")


PUBLISHER_SOURCES = {
    "ACL",
    "ACM",
    "ACP",
    "ASMUSA",
    "BioOne",
    "BMJ",
    "Cambridge",
    "DeGruyter",
    "Elsevier",
    "ElsevierCorona",
    "Frontier",
    "Highwire",
    "IEEE",
    "IOP",
    "JhuPress",
    "Karger",
    "Medline",
    "MIT",
    "Nature",
    "PubMedCentral",
    "PubMed",
    "PMCManuscript",
    "RoyalSociety",
    "Sage",
    "Science",
    "ScientificNet",
    "SPIE",
    "Springer",
    "SpringerNature",
    "TaylorAndFrancis",
    "Thieme",
    # Callers send "UChicago". The featurizer matches this set exactly, and the model was trained that way,
    # so keep the spelling; rules use is_publisher()/source_key(), which match case-insensitively.
    "Uchicago",
    "Wiley",
    "HumanGeneratedMetadata",  # Not a publisher, but is high quality and source papers with the same source ID
    # must not be clustered together
    #  "WoltersKluwer", # untrustworthy or something?
}

_PUBLISHER_SOURCE_KEYS = {source.casefold() for source in PUBLISHER_SOURCES} | {"scielo"}
PDF_SOURCES = {"MergedPDFExtraction", "ScienceParseMerged", "ScienceParsePlus", "Grobid"}


def source_key(source: Optional[str]) -> str:
    """Normalize a source name for publisher comparisons, stripping any Dynamic: prefix."""
    return (source or "").strip().casefold().removeprefix("dynamic:").strip()


def is_publisher(source: Optional[str]) -> bool:
    """Return True if source (case-insensitively, ignoring a Dynamic: prefix) is in PUBLISHER_SOURCES."""
    return source_key(source) in _PUBLISHER_SOURCE_KEYS


WORD_REPLACEMENTS = {
    "the": "",
    "a": "",
    "of": "",
    "&": "and",
}

RE_NORMALIZE_WHOLE_NAME = re.compile(r"[^a-zA-Z0-9\s]+")


# TODO: stop-words list must be updated for citations title/abstract related information
STOPWORDS = set(
    [
        "i",
        "me",
        "my",
        "myself",
        "we",
        "our",
        "ours",
        "ourselves",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
        "he",
        "him",
        "his",
        "himself",
        "she",
        "her",
        "hers",
        "herself",
        "it",
        "its",
        "itself",
        "they",
        "them",
        "their",
        "theirs",
        "themselves",
        "what",
        "which",
        "who",
        "whom",
        "this",
        "that",
        "these",
        "those",
        "am",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "having",
        "do",
        "does",
        "did",
        "doing",
        "a",
        "an",
        "the",
        "and",
        "but",
        "if",
        "or",
        "because",
        "as",
        "until",
        "while",
        "of",
        "at",
        "by",
        "for",
        "with",
        "about",
        "against",
        "between",
        "into",
        "through",
        "during",
        "before",
        "after",
        "above",
        "below",
        "to",
        "from",
        "up",
        "down",
        "in",
        "out",
        "on",
        "off",
        "over",
        "under",
        "again",
        "further",
        "then",
        "once",
        "here",
        "there",
        "when",
        "where",
        "why",
        "how",
        "all",
        "any",
        "both",
        "each",
        "few",
        "more",
        "most",
        "other",
        "some",
        "such",
        "no",
        "nor",
        "not",
        "only",
        "own",
        "same",
        "so",
        "than",
        "too",
        "very",
        "s",
        "t",
        "can",
        "will",
        "just",
        "don",
        "should",
        "now",
    ]
)

NAME_PREFIXES = {
    "dr",
    "prof",
    "professor",
    "mr",
    "miss",
    "mrs",
    "ms",
    "mx",
    "sir",
    "phd",
    "md",
    "doctor",
}

NUMERALS = {
    "i",
    "ii",
    "iii",
    "iv",
    "v",
    "vi",
    "vii",
    "viii",
    "ix",
    "x",
    "xi",
    "xii",
    "xiii",
    "xiv",
    "xv",
    "xvi",
    "xvii",
    "xviii",
    "xix",
    "xx",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "10",
    "11",
    "12",
    "13",
    "14",
    "15",
    "16",
    "17",
    "18",
    "19",
    "20",
    "PAD",  # for padding
}

NUMERAL_PRECEDING_WORDS = {
    "vol",
    "volume",
    "part",
    "issue",
    "number",
    "no",
    "chapter",
    "chap",
    "iss",
    "version",
    "edition",
    "ed",
}

SPECIAL_PUBLICATION_WORDS = {
    "comment",
    "response",
    "letter",
    "editorial",
    "republished",
    "reply",
    "re",
    "erratum",
    "withdrawn",
    "withdrawal",
    "note",
    "notes",
    "correction",
    "review",
    "reviews",
    "author",
    "commentary",
    "retracted",
}


# Correction notices: "Correction to: X", "Erratum", "Publisher Correction: X", "Retraction note: X".
# A notice shares the corrected paper's title, authors and venue, yet is a separate work
# (allenai/scholar#42255). "Retracted:" and "Notice of Retraction:" are left out: publishers prefix
# the retracted article's own title with them. "Correction of X" is an article title.
_NOTICE_PREFIX = r"^(?:(?:publisher|author|authors) )?"
_NOT_ARTICLE_OF = r"(?!(?: of)(?: |$))(?: |$)"
CORRECTION_NOTICE = re.compile(
    _NOTICE_PREFIX
    + r"(?:corrigendum|corrigenda|erratum|errata|correction|corrections|addendum|retraction|expression of concern)"
    + _NOT_ARTICLE_OF
)
# Correction-family notices whose identifiers are their own. Records sharing such a notice's DOI
# or PMID are copies of the notice. Retraction and expression-of-concern titles are left out:
# about one in five such records carries the retracted article's own DOI.
_CORRECTION_FAMILY = re.compile(
    _NOTICE_PREFIX + r"(?:corrigendum|corrigenda|erratum|errata|correction|corrections|addendum)" + _NOT_ARTICLE_OF
)


def is_correction_notice(title: Optional[str]) -> bool:
    """Whether a normalized title is a correction notice's; see CORRECTION_NOTICE."""
    return bool(title) and CORRECTION_NOTICE.match(title) is not None


def marks_notice_identifiers(title: Optional[str]) -> bool:
    """Whether a normalized title shows its record's DOI and PMID belong to a correction notice.

    Only correction-family titles that also name the corrected work ("Correction: X") qualify.
    A bare "Correction" names nothing, and such records sometimes carry the article's own DOI.
    """
    match = _CORRECTION_FAMILY.match(title or "")
    return match is not None and len((title or "").split()) > len(match.group(0).split())


# regex to check if a string is a year
# that starts with 19 or 2 and has 4 digits
YEAR = re.compile(r"19\d\d|20\d\d|20\d\d")


def year_similarity(s1, s2):
    """
    This feature finds all years in both strings
    and checks if they are the same.
    If neither string has years, then it's nan.
    """
    s1_years = YEAR.findall(s1)
    s2_years = YEAR.findall(s2)
    if not s1_years and not s2_years:
        return np.nan
    else:
        return int(s1_years == s2_years)


def numeral_similarity(s1, s2):
    """
    This feature finds all instances of a location in both strings
    where the content is a numeral (1 to 10 and i through x, or years)
    If it exists, the feature is whether the two
    numerals match. If it does not exist, the feature is NaN.

    This feature is tough because numerals appear for many different reasons.
    """
    s1_split = s1.split()
    s1_len = len(s1_split)
    s2_split = s2.split()
    s2_len = len(s2_split)
    both_numerals = [
        (i, a, b)
        for i, (a, b) in enumerate(zip_longest(s1_split, s2_split, fillvalue="PAD"))
        if a in NUMERALS and b in NUMERALS and i > 0
    ]
    # check two conditions:
    # 1. both numerals is preceeded by NUMERAL_PRECEDING_WORDS
    # or 2. a numeral is the last word in the string for one of the two strings
    both_numerals_filtered = [
        a == b
        for i, a, b in both_numerals
        if (
            a != "PAD"
            and b != "PAD"
            and s1_split[i - 1] in NUMERAL_PRECEDING_WORDS
            and s2_split[i - 1] in NUMERAL_PRECEDING_WORDS
        )
        or (i == s1_len - 1 or i == s2_len - 1)
    ]
    if len(both_numerals_filtered) == 0:
        return NUMPY_NAN  # no location with a numeral in both strings at the same position
    else:
        return all(both_numerals_filtered)  # whether all locations where both strings have numerals is a match


def special_publication_word_similarity(s1, s2):
    s1_set = set(s1.split())
    s2_set = set(s2.split())
    s1_special_overlap = s1_set.intersection(SPECIAL_PUBLICATION_WORDS)
    s2_special_overlap = s2_set.intersection(SPECIAL_PUBLICATION_WORDS)
    if len(s1_special_overlap) == 0 and len(s2_special_overlap) == 0:
        return NUMPY_NAN
    else:
        return s1_special_overlap == s2_special_overlap


def prefix_dist_helper(min_word: str, max_word: str) -> float:
    min_len = len(min_word)
    for i in range(min_len, 0, -1):
        if min_word[:i] == max_word[:i]:
            return 1 - (i / min_len)
    return 1.0


def _is_null_scalar(value: object) -> bool:
    """Keep pandas' handling of missing scalars without loading it for text."""
    if isinstance(value, str):
        return False
    if value is None:
        return True
    import pandas as pd

    return bool(pd.isnull(value))


def prefix_dist(string_1: str, string_2: str) -> float:
    if _is_null_scalar(string_1) or _is_null_scalar(string_2):
        return NUMPY_NAN
    if string_1 == string_2:
        return 0.0
    # sometimes there is a small diff in the first
    min_word, max_word = (string_1, string_2) if len(string_1) < len(string_2) else (string_2, string_1)
    return min(prefix_dist_helper(min_word, max_word), prefix_dist_helper(min_word[::-1], max_word[::-1]))


TEXT_FUNCTIONS = [
    (jellyfish.levenshtein_distance, "levenshtein"),
    (prefix_dist, "prefix"),
    (jellyfish.jaro_winkler_similarity, "jaro"),
]


def normalize_text(text: Optional[str], special_case_apostrophes_and_dashes: bool = False) -> str:
    """
    Normalize text.

    Parameters
    ----------
    text: string
        the text to normalize
    special_case_apostrophie: bool
        whether to replace apostrophes with empty strings rather than spaces

    Returns
    -------
    string: the normalized text
    """
    if text is None or len(text) == 0:
        return ""

    # if there is the possibility of latex
    # we can convert it to text
    if "\\" in text or text.count("$") > 1:
        try:
            text = latex_to_text(text)
        # pylatexenc raises KeyError on malformed macros such as "\sqrt[s}" with no argument.
        # Prod failed whole requests on it; keep the raw text instead.
        except (IndexError, KeyError) as e:
            logger.debug(f"Failed to convert latex to text with: {text} and error {e}")
    # LaTeX expansion can introduce non-ASCII characters into an ASCII input.
    if not text.isascii():
        text = unidecode(text)
    norm_text = text.lower()

    if special_case_apostrophes_and_dashes:
        norm_text = norm_text.replace("'", "")
        norm_text = RE_DASHES.sub("", norm_text)

    norm_text = RE_NORMALIZE_WHOLE_NAME.sub(" ", norm_text)
    norm_text = RE_SPACES.sub(" ", norm_text).strip()

    return norm_text


def normalize_venue_name(s: Optional[str]) -> str:
    if s is None or _is_null_scalar(s) or len(s) == 0:
        return ""

    if not s.isascii():
        s = unidecode(s)  # Remove diacritics
    s = s.lower()
    s = RE_DASHES.sub("-", s)  # Normalize dashes
    s = RE_APOSTRAPHE_S.sub(r"\1s", s)
    s = s.translate(REMOVE_PUNC)  # Remove punctuation
    s = RE_SPACES.sub(" ", s).strip()  # Collapse whitespace
    words = s.split(" ")
    s = " ".join(
        WORD_REPLACEMENTS.get(word, word) for word in words
    )  # Replace terms with equivalents, remove stop-words
    s = RE_SPACES.sub(" ", s).strip()  # Collapse whitespace again

    return s


def name_text_features(
    name_1: Optional[str],
    name_2: Optional[str],
    default_val: float = NUMPY_NAN,
) -> List[float]:
    """
    Computes various text similarity features for two names

    Parameters
    ----------
    name_1: string
        the first name
    name_2: string
        the second name
    default_val: float
        the default value to return when one or both of the names is empty

    Returns
    -------
    List[float]: a list of the various similarity scores for the two names
    """
    scores = []
    if name_1 is None or name_2 is None or len(name_1) <= 1 or len(name_2) <= 1:
        return [default_val] * len(TEXT_FUNCTIONS)

    for function, function_name in TEXT_FUNCTIONS:
        score = function(name_1, name_2)
        if function_name in {"levenshtein"}:
            score = score / max(len(name_1), len(name_2))
        scores.append(score)
    return scores


def get_text_ngrams(
    text: Optional[str],
    use_unigrams: bool = False,
    use_bigrams: bool = True,
    stopwords: Optional[Set[str]] = STOPWORDS,
) -> Counter:
    """
    Get character bigrams, trigrams, quadgrams, and optionally unigrams for a piece of text.
    Note: respects word boundaries

    Parameters
    ----------
    text: string
        the text to get ngrams for
    use_unigrams: bool
        whether or not to include unigrams
    stopwords: Set
        The set of stopwords to filter out before computing character ngrams

    Returns
    -------
    Counter: the ngrams present in the text
    """
    if text is None or len(text) == 0:
        return Counter()

    if stopwords is not None:
        text = " ".join([word for word in text.split(" ") if word not in stopwords])

    unigrams = []
    if use_unigrams:
        unigrams = filter(lambda x: " " not in x, text)

    bigrams = []
    if use_bigrams:
        bigrams = map(
            lambda x: "".join(x),
            filter(lambda x: " " not in x, zip(text, text[1:])),
        )

    trigrams = map(
        lambda x: "".join(x),
        filter(lambda x: " " not in x, zip(text, text[1:], text[2:])),
    )

    quadgrams = map(
        lambda x: "".join(x),
        filter(lambda x: " " not in x, zip(text, text[1:], text[2:], text[3:])),
    )
    ngrams = Counter(unigrams) | Counter(bigrams) | Counter(trigrams) | Counter(quadgrams)
    return ngrams


def get_text_ngrams_words(text: Optional[str], stopwords: Optional[Set[str]] = STOPWORDS) -> Counter:
    """
    Get word unigrams, bigrams, and trigrams for a piece of text.

    Parameters
    ----------
    text: string
        the text to get ngrams for
    stopwords: Set
        The set of stopwords to filter out before computing word ngrams

    Returns
    -------
    Counter: the ngrams present in the text
    """
    if text is None or len(text) == 0:
        return Counter()
    if stopwords is not None:
        text_split = [word for word in text.split() if word not in stopwords]
    else:
        text_split = text.split()
    unigrams = Counter(text_split)
    bigrams = map(
        lambda x: " ".join(x),
        zip(text_split, text_split[1:]),
    )
    trigrams = map(
        lambda x: " ".join(x),
        zip(text_split, text_split[1:], text_split[2:]),
    )
    ngrams = unigrams | Counter(bigrams) | Counter(trigrams)
    return ngrams


def counter_jaccard(
    counter_1: Counter,
    counter_2: Counter,
    default_val: float = NUMPY_NAN,
    denominator_max: float = np.inf,
) -> float:
    """
    Computes jaccard overlap between two Counters

    Parameters
    ----------
    counter_1: Counter
        first Counter
    counter_2: Counter
        second Counter
    default_val: float
        the default value to return when one or both of the Counters is empty

    Returns
    -------
    float: the jaccard overlap
    """
    if len(counter_1) == 0 or len(counter_2) == 0:
        return default_val

    intersection_sum = sum((counter_1 & counter_2).values())
    union_sum = sum(counter_1.values()) + sum(counter_2.values()) - intersection_sum
    score = intersection_sum / min(union_sum, denominator_max)
    return min(score, 1)


def diff(value_1: Optional[float], value_2: Optional[float], default_val: float = NUMPY_NAN) -> float:
    """
    Compute absolute difference between two values.

    Parameters
    ----------
    value_1: float
        first value
    value_2: float
        second value
    default_val: float
        the default value to return when one or both of the values is empty

    Returns
    -------
    float: absolute difference
    """
    if value_1 is None or value_2 is None:
        return default_val

    return abs(float(value_1) - float(value_2))
