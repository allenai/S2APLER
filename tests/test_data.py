import subprocess
import sys
import unittest

from s2apler.consts import CLUSTER_SEEDS_LOOKUP
from s2apler.data import PDData


def test_inference_preprocessing_skips_training_imports():
    """Ordinary paper inputs need neither a dataframe nor the training splitter."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from s2apler.data import PDData
from s2apler.text import prefix_dist

data = PDData(
    papers={"1": {"title": "A", "venue": "Venue", "authors": [], "block": "a"}},
    name="example",
    mode="inference",
)
assert data.get_blocks() == {"a": ["1"]}
assert prefix_dist("test", "testing") == 0.0
assert "sklearn" not in sys.modules
assert "pandas" not in sys.modules
""",
        ],
        check=True,
        timeout=60,
    )


class TestData(unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.dataset = PDData(
            "tests/test_dataset/papers.json",
            clusters="tests/test_dataset/clusters.json",
            name="test_dataset",
            balanced_pair_sample=False,
        )

    def test_split_pairs_within_blocks(self):
        # Test random sampling within blocks
        self.dataset.train_pairs_size = 100
        self.dataset.val_pairs_size = 50
        self.dataset.test_pairs_size = 50
        self.dataset.random_seed = 1111
        (
            train_block_dict,
            val_block_dict,
            test_block_dict,
        ) = self.dataset.split_cluster_papers()
        train_pairs, val_pairs, test_pairs = self.dataset.split_pairs(train_block_dict, val_block_dict, test_block_dict)

        assert len(train_pairs) == 100 and len(val_pairs) == 50 and len(test_pairs) == 50
        assert (
            train_pairs[0] == ("1409183546974670848", "1401326657880461312", 0)
            and val_pairs[0] == ("35668499", "212140021", 1)
            and test_pairs[0] == ("65517728", "1458733052", 0)
        )

        # Test adding the all test pairs flag to the test above
        self.dataset.all_test_pairs_flag = True
        train_pairs, val_pairs, test_pairs = self.dataset.split_pairs(train_block_dict, val_block_dict, test_block_dict)
        assert len(train_pairs) == 100, len(val_pairs) == 50 and len(test_pairs) == 72

    def test_initialization(self):
        dataset = PDData(papers={}, name="", mode="inference")
        assert dataset.paper_to_cluster_id is None
        assert dataset.all_test_pairs_flag

    def test_construct_cluster_to_signatures(self):
        cluster_to_signatures = self.dataset.construct_cluster_to_papers(
            {"a": ["20797514", "51804247"], "b": ["7355243", "65911307"]}
        )
        expected_cluster_to_signatures = {
            "PM_51910": ["20797514"],
            "PM_114482": ["51804247"],
            "PM_221928": ["7355243"],
            "PM_146905": ["65911307"],
        }
        assert cluster_to_signatures == expected_cluster_to_signatures


class TestSourceUriConstraint(unittest.TestCase):
    """Same source_uris AND same title -> must-merge, even when pdf_hash differs (e.g. HAL
    serves byte-different PDFs per fetch). The title check guards against URLs that legitimately
    serve multiple papers (proceedings volumes, journal index pages). See allenai/scholar#41863
    and allenai/S2APLER#16."""

    @staticmethod
    def _make_dataset(papers):
        return PDData(papers=papers, name="t", mode="inference", balanced_pair_sample=False)

    def test_shared_source_uri_with_different_pdf_hash_requires_merge(self):
        url = "https://inria.hal.science/hal-01136686/file/chiaroscuro-sigmod-main-hal.pdf"
        dataset = self._make_dataset(
            {
                "1": {
                    "title": "Chiaroscuro",
                    "authors": [],
                    "pdf_hash": "hash_a",
                    "source_uris": [url],
                    "block": "chiaroscuro",
                },
                "2": {
                    "title": "Chiaroscuro",
                    "authors": [],
                    "pdf_hash": "hash_b",
                    "source_uris": [url],
                    "block": "chiaroscuro",
                },
            }
        )
        assert dataset.get_constraint("1", "2") == CLUSTER_SEEDS_LOOKUP["require"]

    def test_disjoint_source_uris_does_not_force_merge(self):
        dataset = self._make_dataset(
            {
                "1": {
                    "title": "A",
                    "authors": [],
                    "source_uris": ["https://example.com/a.pdf"],
                    "block": "a",
                },
                "2": {
                    "title": "A",
                    "authors": [],
                    "source_uris": ["https://example.com/b.pdf"],
                    "block": "a",
                },
            }
        )
        assert dataset.get_constraint("1", "2") is None

    def test_missing_source_uris_does_not_force_merge(self):
        dataset = self._make_dataset(
            {
                "1": {"title": "A", "authors": [], "block": "a"},
                "2": {"title": "A", "authors": [], "source_uris": ["https://example.com/a.pdf"], "block": "a"},
            }
        )
        assert dataset.get_constraint("1", "2") is None

    def test_blank_and_whitespace_source_uris_do_not_force_merge(self):
        for uris_1, uris_2 in [
            ([""], [""]),
            (["   "], ["   "]),
            (["https://example.com/a.pdf", ""], ["https://example.com/b.pdf", ""]),
            (["\t", ""], ["\t"]),
        ]:
            dataset = self._make_dataset(
                {
                    "1": {"title": "A", "authors": [], "source_uris": uris_1, "block": "a"},
                    "2": {"title": "A", "authors": [], "source_uris": uris_2, "block": "a"},
                }
            )
            assert dataset.get_constraint("1", "2") is None

    def test_shared_uri_but_different_titles_does_not_force_merge(self):
        # Models the proceedings/index-page case: one URL serves multiple distinct papers.
        # E.g. http://splc2010.postech.ac.kr/SPLC2010_second_volume.pdf has 51 distinct titles.
        proceedings_url = "https://example.org/proceedings_2010.pdf"
        dataset = self._make_dataset(
            {
                "1": {
                    "title": "First paper in the proceedings volume",
                    "authors": [],
                    "source_uris": [proceedings_url],
                    "block": "first",
                },
                "2": {
                    "title": "Second paper in the proceedings volume",
                    "authors": [],
                    "source_uris": [proceedings_url],
                    "block": "second",
                },
            }
        )
        assert dataset.get_constraint("1", "2") is None

    def test_shared_uri_same_title_but_doi_disagrees_does_not_force_merge(self):
        # The "Front Matter from same publisher" case Sergey raised: each issue's Front Matter
        # has a distinct DOI but identical title and may sit at the same publisher domain URL.
        url = "https://example.org/journal_volume_landing.pdf"
        dataset = self._make_dataset(
            {
                "1": {
                    "title": "Front Matter",
                    "authors": [],
                    "doi": "10.1/issue-2020",
                    "source_uris": [url],
                    "block": "frontmatter",
                },
                "2": {
                    "title": "Front Matter",
                    "authors": [],
                    "doi": "10.1/issue-2021",
                    "source_uris": [url],
                    "block": "frontmatter",
                },
            }
        )
        assert dataset.get_constraint("1", "2") is None

    def test_shared_uri_same_title_but_first_authors_disagree_does_not_force_merge(self):
        # The college-catalog case: one URL serves a directory page; "papers" mined from it
        # share a generic title but have distinct first-author last names per entry.
        url = "https://example.edu/department/catalog.pdf"
        dataset = self._make_dataset(
            {
                "1": {
                    "title": "Linguistics",
                    "authors": [{"first": "Alice", "last": "Smith"}],
                    "source_uris": [url],
                    "block": "linguistics",
                },
                "2": {
                    "title": "Linguistics",
                    "authors": [{"first": "Bob", "last": "Jones"}],
                    "source_uris": [url],
                    "block": "linguistics",
                },
            }
        )
        assert dataset.get_constraint("1", "2") is None

    def test_shared_uri_same_title_with_matching_first_author_force_merges(self):
        # Sanity check that the author guard doesn't over-fire: when both have the same
        # first author last name the URL+title constraint should still trigger.
        url = "https://inria.hal.science/hal-01136686/file/chiaroscuro-sigmod-main-hal.pdf"
        dataset = self._make_dataset(
            {
                "1": {
                    "title": "Chiaroscuro",
                    "authors": [{"first": "Tristan", "last": "Allard"}],
                    "pdf_hash": "hash_a",
                    "source_uris": [url],
                    "block": "chiaroscuro",
                },
                "2": {
                    "title": "Chiaroscuro",
                    "authors": [{"first": "Tristan", "last": "Allard"}],
                    "pdf_hash": "hash_b",
                    "source_uris": [url],
                    "block": "chiaroscuro",
                },
            }
        )
        assert dataset.get_constraint("1", "2") == CLUSTER_SEEDS_LOOKUP["require"]

    def test_doi_match_still_takes_precedence(self):
        dataset = self._make_dataset(
            {
                "1": {
                    "title": "A",
                    "authors": [],
                    "doi": "10.1/x",
                    "source_uris": ["https://example.com/a.pdf"],
                    "block": "a",
                },
                "2": {
                    "title": "A",
                    "authors": [],
                    "doi": "10.1/x",
                    "source_uris": ["https://example.com/b.pdf"],
                    "block": "a",
                },
            }
        )
        assert dataset.get_constraint("1", "2") == CLUSTER_SEEDS_LOOKUP["require"]


class TestArxivIdConstraint(unittest.TestCase):
    """Same arXiv id -> the clusters join after clustering, even when the two records share
    no other hard identifier. The id is a merge key, not a pair constraint: a zero distance
    let the model merge a conference paper with its journal version through one preprint.
    Motivating case: an arXiv-only record (source=ArXiv, source_id=<id>, doi=None) and a DBLP
    record for the same paper (doi=10.48550/arXiv.<id>). S2 does not synthesize the arXiv DOI
    onto arXiv-only records, so without a first-class arXiv-id constraint these fall to the
    fuzzy model and miss on short titles. See allenai/scholar#41736 and allenai/scholar#41735
    (the "Olmo 3" duplicate)."""

    @staticmethod
    def _make_dataset(papers):
        return PDData(papers=papers, name="t", mode="inference", balanced_pair_sample=False)

    def test_arxiv_source_id_and_arxiv_doi_force_merge(self):
        # The Olmo 3 case: ArXiv record (source_id, no doi) vs DBLP record (arXiv DataCite doi).
        dataset = self._make_dataset(
            {
                "1": {"title": "Olmo 3", "authors": [], "source": "ArXiv", "source_id": "2512.13961", "block": "olmo"},
                "2": {
                    "title": "Olmo 3",
                    "authors": [],
                    "source": "DBLP",
                    "doi": "10.48550/arXiv.2512.13961",
                    "block": "olmo",
                },
            }
        )
        assert dataset.id_merge_keys("1") == [("arxiv_id", "2512.13961")]
        assert ("arxiv_id", "2512.13961") in dataset.id_merge_keys("2")
        # The join after clustering applies the id; see tests/test_forced_id_merges.py.
        assert dataset.get_constraint("1", "2") is None

    def test_arxiv_id_normalization_version_and_case(self):
        # Version suffix stripped and case-folded so 'ArXiv.2512.13961' == 'source_id 2512.13961v2'.
        dataset = self._make_dataset(
            {
                "1": {"title": "P", "authors": [], "source": "arxiv", "source_id": "2512.13961v2", "block": "p"},
                "2": {"title": "P", "authors": [], "doi": "10.48550/ARXIV.2512.13961", "block": "p"},
            }
        )
        assert dataset.papers["1"].arxiv_id == dataset.papers["2"].arxiv_id == "2512.13961"

    def test_numeric_arxiv_ids_do_not_crash(self):
        # JSON input can hold numbers. A float has lost its trailing zeros, so it yields no id.
        dataset = self._make_dataset(
            {
                "1": {"title": "P", "authors": [], "source": "ArXiv", "source_id": 2101.1, "block": "p"},
                "2": {"title": "P", "authors": [], "source": "ArXiv", "source_id": 9901001, "block": "p"},
            }
        )
        assert dataset.papers["1"].arxiv_id is None
        assert dataset.papers["2"].arxiv_id == "9901001"

    def test_different_arxiv_ids_do_not_force_merge(self):
        dataset = self._make_dataset(
            {
                "1": {"title": "P", "authors": [], "source": "ArXiv", "source_id": "2512.13961", "block": "p"},
                "2": {"title": "P", "authors": [], "source": "ArXiv", "source_id": "2401.00001", "block": "p"},
            }
        )
        assert dataset.get_constraint("1", "2") is None

    def test_arxiv_id_not_derived_from_dblp_source_id(self):
        # We deliberately do NOT parse the arXiv id out of a DBLP 'journals/corr/abs-...' source_id
        # (dash-vs-dot ambiguity); the DBLP record's arXiv DataCite doi is the reliable signal.
        dataset = self._make_dataset(
            {
                "1": {
                    "title": "P",
                    "authors": [],
                    "source": "DBLP",
                    "source_id": "journals/corr/abs-2512-13961",
                    "block": "p",
                }
            }
        )
        assert dataset.papers["1"].arxiv_id is None

    def test_arxiv_id_is_not_folded_into_doi(self):
        # Guard against the _strong_signals_disagree regression: deriving an arXiv id must not
        # populate `doi`, or a preprint and its published version would look like disagreeing DOIs.
        dataset = self._make_dataset(
            {"1": {"title": "P", "authors": [], "source": "ArXiv", "source_id": "2512.13961", "block": "p"}}
        )
        assert dataset.papers["1"].arxiv_id == "2512.13961"
        assert dataset.papers["1"].doi is None

    def test_arxiv_preprint_and_published_version_can_still_url_merge(self):
        # An arXiv preprint (arxiv_id set, doi=None) and its published version (real journal doi)
        # sharing a URL + title must still merge: the synthetic arXiv identity must not trip
        # _strong_signals_disagree. See allenai/scholar#41863.
        url = "https://example.org/paper.pdf"
        dataset = self._make_dataset(
            {
                "1": {
                    "title": "P",
                    "authors": [],
                    "source": "ArXiv",
                    "source_id": "2512.13961",
                    "source_uris": [url],
                    "block": "p",
                },
                "2": {"title": "P", "authors": [], "doi": "10.1145/realjournal", "source_uris": [url], "block": "p"},
            }
        )
        assert dataset.get_constraint("1", "2") == CLUSTER_SEEDS_LOOKUP["require"]
