import unittest
from itertools import islice

import numpy as np
import pytest

from s2apler.data import PDData
from s2apler.model import Clusterer
from s2apler.featurizer import FeaturizationInfo
import lightgbm as lgb


class ScriptedClassifier:
    def __init__(self, distances):
        self.distances = iter(distances)
        self.batch_sizes = []

    def predict_proba(self, features):
        self.batch_sizes.append(len(features))
        values = np.array(list(islice(self.distances, len(features))))
        assert len(values) == len(features)
        return np.column_stack((values, 1 - values))


def seeded_dataset(**kwargs):
    papers = {key: {"title": "Paper", "authors": [], "block": "b"} for key in "abcdefg"}
    return PDData(
        papers,
        "seeded",
        mode="inference",
        cluster_seeds={"d": {"c": "require"}, "a": {"b": "require"}},
        **kwargs,
    )


def test_incremental_batches_preserve_precision_order_and_strict_threshold():
    below = np.nextafter(0.5, 0.0)
    classifier = ScriptedClassifier([0.25] * 4 + [0.5, 0.5, below, below] + [0.5] * 4)
    clusterer = Clusterer(
        FeaturizationInfo(), classifier, n_jobs=1, batch_size=3, use_default_constraints_as_supervision=False
    )
    clusterer.cluster_model.eps = 0.5
    output = clusterer.predict_incremental(list("efg"), seeded_dataset())
    assert output == {"0": ["d", "c", "e"], "1": ["a", "b", "f"], "2": ["g"]}
    assert clusterer.classifier.batch_sizes == [3, 3, 3, 3]


def test_incremental_altered_seed_splits_then_reassembles():
    dataset = seeded_dataset(altered_cluster_papers=["d"])
    clusterer = Clusterer(FeaturizationInfo(), ScriptedClassifier([0.9, 0.25, 0.95, 0.5, 0.5]), n_jobs=1, batch_size=2)
    output = clusterer.predict_incremental(list("abcde"), dataset)
    assert output == {"0": ["d", "c", "e"], "1": ["a", "b"]}
    assert dataset.cluster_seeds_require == {"d": 0, "c": 0, "a": 1, "b": 1}


def test_incremental_fixed_rows_never_pack_features(monkeypatch):
    dataset = seeded_dataset()
    for paper_id, paper in dataset.papers.items():
        dataset.papers[paper_id] = paper._replace(source_uris=["shared"], doi="10.1/a" if paper_id in "cdef" else None)
    dataset.cluster_seeds_disallow = {("e", "d"), ("a", "f")}
    monkeypatch.setattr("s2apler.model.paper_featurizer", lambda *_: pytest.fail("packed fixed pairs"))
    clusterer = Clusterer(FeaturizationInfo(), None, n_jobs=1, batch_size=3)
    output = clusterer.predict_incremental(list("abcdef"), dataset)
    assert output == {"0": ["d", "c", "f"], "1": ["a", "b", "e"]}


def test_incremental_prediction_uses_revised_disallow_pair():
    dataset = seeded_dataset()
    for paper_id, paper in dataset.papers.items():
        dataset.papers[paper_id] = paper._replace(doi="10.1/shared")
    clusterer = Clusterer(FeaturizationInfo(), None, n_jobs=1)
    dataset.cluster_seeds_disallow.add(("e", "d"))
    assert clusterer.predict_incremental(["e"], dataset) == {"0": ["d", "c"], "1": ["a", "b", "e"]}

    dataset.cluster_seeds_disallow.remove(("e", "d"))
    dataset.cluster_seeds_disallow.add(("e", "a"))
    assert clusterer.predict_incremental(["e"], dataset) == {"0": ["d", "c", "e"], "1": ["a", "b"]}


def test_incremental_blank_source_uris_do_not_force_merge():
    papers = {
        "a": {"title": "Same Title", "authors": [], "block": "b", "source_uris": ["https://example.org/a", ""]},
        "b": {"title": "Same Title", "authors": [], "block": "b", "source_uris": ["   "]},
        "c": {"title": "Same Title", "authors": [], "block": "b", "source_uris": ["https://example.org/c", ""]},
    }
    dataset = PDData(papers, cluster_seeds={"a": {"b": "require"}}, name="inc_blank_uri", mode="inference", n_jobs=1)
    assert dataset.papers["a"].source_uris == ["https://example.org/a"]
    assert dataset.papers["b"].source_uris is None
    assert dataset.papers["c"].source_uris == ["https://example.org/c"]
    clusterer = Clusterer(FeaturizationInfo(), ScriptedClassifier([0.9, 0.9]), n_jobs=1)
    output = clusterer.predict_incremental(list("abc"), dataset)
    assert sorted(sorted(group) for group in output.values()) == [["a", "b"], ["c"]]


class TestClusterer(unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.dataset = PDData(
            "tests/test_dataset/papers.json",
            clusters="tests/test_dataset/clusters.json",
            cluster_seeds={"84177344": {"49188235": "require"}, "214237506": {"217917498": "require"}},
            name="test_dataset",
            balanced_pair_sample=False,
        )

        features_to_use = [
            "year_diff",
            "title_similarity",
        ]

        featurizer_info = FeaturizationInfo(features_to_use=features_to_use)
        np.random.seed(1)
        X_random = np.random.random((10, 8))
        y_random = np.random.randint(0, 8, 10)
        self.clusterer = Clusterer(
            featurizer_info=featurizer_info,
            classifier=lgb.LGBMClassifier(random_state=1, data_random_seed=1, feature_fraction_seed=1).fit(
                X_random, y_random
            ),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )

    def test_predict_incremental(self):
        block_papers = ["49188235", "84177344", "214237506", "217917498", "210102606", "1400649365030178816"]
        output = self.clusterer.predict_incremental(block_papers, self.dataset)
        expected_output = {
            "0": ["84177344", "49188235", "210102606", "1400649365030178816"],
            "1": ["214237506", "217917498"],
        }
        assert output == expected_output

        self.dataset.cluster_seeds_disallow = {("84177344", "210102606"), ("49188235", "1400649365030178816")}
        output = self.clusterer.predict_incremental(block_papers, self.dataset)
        expected_output = {
            "0": ["84177344", "49188235"],
            "1": ["214237506", "217917498", "210102606", "1400649365030178816"],
        }
        assert output == expected_output
