import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest
import yaml

from s2apler.consts import CLUSTER_SEEDS_LOOKUP
from s2apler.data import PDData, _BlockConstraints
from s2apler.native_scorer import NativeLightGBMClassifier
from s2apler.timo.interface import Instance, Prediction, Predictor, PredictorConfig

requires_prod_model = pytest.mark.skipif(
    not os.path.exists("data/prod_model.pickle"), reason="needs the tracked production model"
)

BLOCKS = {"preface", "themicrotubuleplusendtrackingprotei", "cloninganddevelopmentalexpressionof"}


@pytest.fixture(scope="module")
def predictor():
    return Predictor(PredictorConfig(n_jobs=1), "data")


@pytest.fixture(scope="module")
def raw_papers():
    with open("tests/test_dataset/papers.json") as f:
        papers = json.load(f)
    return {key: paper for key, paper in papers.items() if paper["block"] in BLOCKS}


def instance_papers(raw_papers):
    """Converts test-dataset papers to the request schema that Scholar sends."""
    fields = ["title", "abstract", "venue", "journal_name", "year", "doi", "block"]
    return {
        key: {
            **{field: paper.get(field) for field in fields},
            "sourced_paper_id": str(paper["sourced_paper_id"]),
            "authors": [
                {
                    "author_info_first": author["first"],
                    "author_info_middle": " ".join(author["middle"]) or None,
                    "author_info_last": author["last"],
                    "author_info_suffix": author["suffix"],
                }
                for author in paper["authors"]
            ],
        }
        for key, paper in raw_papers.items()
    }


def assert_partition(prediction, paper_ids):
    clustered = [paper_id for cluster in prediction.values() for paper_id in cluster]
    assert sorted(clustered) == sorted(paper_ids)


@requires_prod_model
@pytest.mark.parametrize("n_jobs, threads", [(1, 1), (3, 3), (-1, os.cpu_count() or 1), (0, 1)])
def test_converts_to_the_native_scorer_at_load(n_jobs, threads):
    predictor = Predictor(PredictorConfig(n_jobs=n_jobs), "data")
    scorer = predictor.clusterer._scorer(predictor.clusterer.classifier)
    assert isinstance(scorer, NativeLightGBMClassifier)
    assert scorer.num_threads == threads


@requires_prod_model
def test_predict_one_matches_clustering_the_raw_papers(predictor, raw_papers):
    prediction = predictor.predict_one(Instance(papers=instance_papers(raw_papers)))
    assert isinstance(prediction, Prediction)
    assert_partition(prediction.prediction, raw_papers)
    # The request schema must reach PDData as the training-data format does.
    # PDData replaces the dict's values with preprocessed papers, so give it a copy.
    dataset = PDData(copy.deepcopy(raw_papers), name="raw", mode="inference")
    expected, _ = predictor.clusterer.predict(dataset.get_blocks(), dataset)
    assert prediction.prediction == expected
    # Papers sharing a DOI are always merged.
    cluster_of = {paper_id: key for key, cluster in prediction.prediction.items() for paper_id in cluster}
    by_doi = {}
    for paper_id, paper in raw_papers.items():
        if paper.get("doi"):
            by_doi.setdefault(paper["doi"].lower(), set()).add(cluster_of[paper_id])
    assert all(len(clusters) == 1 for clusters in by_doi.values())


@requires_prod_model
def test_predict_one_with_cluster_seeds_clusters_incrementally(predictor, raw_papers, monkeypatch):
    preface = sorted(key for key, paper in raw_papers.items() if paper["block"] == "preface")
    seeded_a, seeded_b = preface[0], preface[1]
    calls = []
    original = predictor.clusterer.predict_incremental
    monkeypatch.setattr(
        predictor.clusterer,
        "predict_incremental",
        lambda *args: calls.append(args) or original(*args),
    )
    instance = Instance(
        papers=instance_papers(raw_papers),
        cluster_seeds={seeded_a: {seeded_b: "require"}},
    )
    prediction = predictor.predict_one(instance).prediction
    assert len(calls) == 1
    assert_partition(prediction, raw_papers)
    cluster_of = {paper_id: key for key, cluster in prediction.items() for paper_id in cluster}
    assert cluster_of[seeded_a] == cluster_of[seeded_b] == "0"


@requires_prod_model
@pytest.mark.parametrize("reverse", [False, True])
def test_seed_ids_follow_request_order_across_blocks(predictor, reverse):
    # Both seeded blocks number their first seed locally as zero. The request
    # assigns IDs in seed order, even when the blocks are visited in reverse.
    blocks = {"a": "x", "b": "x", "c": "y", "d": "y", "e": "z", "f": "x", "g": "w"}
    papers = {
        key: {"sourced_paper_id": key, "title": None, "authors": [], "block": block} for key, block in blocks.items()
    }
    if reverse:
        papers = dict(reversed(list(papers.items())))
    seeds = {"c": {"d": "require"}, "a": {"b": "require", "g": "require", "f": "disallow"}}
    prediction = predictor.predict_one(Instance(papers=papers, cluster_seeds=seeds)).prediction
    assert_partition(prediction, papers)
    assert set(prediction["0"]) == {"c", "d"}
    assert set(prediction["1"]) == {"a", "b", "g"}
    assert {tuple(prediction["2"]), tuple(prediction["3"])} == {("e",), ("f",)}


@requires_prod_model
def test_missing_seed_group_does_not_renumber_present_seeds(predictor):
    papers = {key: {"sourced_paper_id": key, "block": block} for key, block in (("a", "x"), ("b", "x"), ("c", "y"))}
    seeds = {"missing1": {"missing2": "require"}, "a": {"b": "require"}}
    prediction = predictor.predict_one(Instance(papers=papers, cluster_seeds=seeds)).prediction
    assert_partition(prediction, papers)
    assert set(prediction["1"]) == {"a", "b"}
    assert prediction["2"] == ["c"]


@requires_prod_model
def test_predict_batch_predicts_each_instance(predictor, raw_papers):
    papers = instance_papers(raw_papers)
    one_block = {key: paper for key, paper in papers.items() if paper["block"] == "preface"}
    predictions = predictor.predict_batch([Instance(papers=papers), Instance(papers=one_block)])
    assert len(predictions) == 2
    assert_partition(predictions[1].prediction, one_block)


@pytest.mark.parametrize(
    "uris_1, uris_2, expected",
    [
        (["https://example.org/a.pdf"], ["https://example.org/a.pdf"], CLUSTER_SEEDS_LOOKUP["require"]),
        (
            ["https://example.org/a.pdf", "https://example.org/a.pdf"],
            ["https://example.org/a.pdf"],
            CLUSTER_SEEDS_LOOKUP["require"],
        ),
        (["https://example.org/a.pdf"], ["https://example.org/b.pdf"], None),
        ([""], [""], None),
        (["   "], ["   "], None),
        (["https://example.org/a.pdf", ""], ["https://example.org/b.pdf", ""], None),
        (["https://example.org/a.pdf", "  "], ["https://example.org/a.pdf"], CLUSTER_SEEDS_LOOKUP["require"]),
        ([0], [0], None),
        ([False], [False], None),
        ([None], [None], None),
        (["https://example.org/a.pdf", 0, False], ["https://example.org/b.pdf", 0, False], None),
        ([], [], None),
        (None, None, None),
    ],
)
def test_timo_instance_forwards_source_uris_to_constraints(uris_1, uris_2, expected):
    base = {"title": "A Short Title", "authors": [], "block": "block"}
    raw_payload = json.dumps(
        {
            "papers": {
                "p1": {**base, "sourced_paper_id": "p1", "year": 2010, "source_uris": uris_1},
                "p2": {**base, "sourced_paper_id": "p2", "year": 2020, "source_uris": uris_2},
            }
        }
    )
    instance = Instance.parse_raw(raw_payload)
    dataset = PDData(instance.dict()["papers"], name="timo_uri_check", mode="inference", n_jobs=1)
    assert dataset.get_constraint("p1", "p2") == expected
    block_rules = _BlockConstraints(dataset, ["p1", "p2"])
    value = block_rules.values(np.array([0]), np.array([1]), dont_merge_cluster_seeds=True)[0]
    if expected is None:
        assert value != value  # NaN: unconstrained
    else:
        assert value == expected


@requires_prod_model
def test_predict_one_source_uris_ordinary_and_incremental(predictor):
    shared_url = "https://example.org/papers/sparse-record.pdf"
    base = {"title": "A Short Title", "authors": [], "block": "block"}

    # Ordinary inference: baseline stays separate, shared URI merges, blank/mixed URIs stay separate.
    for extra_1, extra_2, expected_clusters in [
        ({}, {}, 2),
        ({"source_uris": None}, {"source_uris": None}, 2),
        ({"source_uris": []}, {"source_uris": []}, 2),
        ({"source_uris": [""]}, {"source_uris": [""]}, 2),
        ({"source_uris": ["   "]}, {"source_uris": ["   "]}, 2),
        ({"source_uris": [0]}, {"source_uris": [0]}, 2),
        ({"source_uris": [False]}, {"source_uris": [False]}, 2),
        ({"source_uris": ["https://x.org/1", ""]}, {"source_uris": ["https://y.org/2", ""]}, 2),
        ({"source_uris": [shared_url]}, {"source_uris": [shared_url]}, 1),
    ]:
        instance = Instance.parse_raw(
            json.dumps(
                {
                    "papers": {
                        "p1": {**base, "sourced_paper_id": "p1", "year": 2010, **extra_1},
                        "p2": {**base, "sourced_paper_id": "p2", "year": 2020, **extra_2},
                    }
                }
            )
        )
        prediction = predictor.predict_one(instance).prediction
        assert_partition(prediction, ["p1", "p2"])
        assert len(prediction) == expected_clusters

    # Incremental inference: blank/mixed URIs must not merge an unseeded paper into an unrelated seed cluster.
    inc_blank = Instance(
        papers={
            "s1": {**base, "sourced_paper_id": "s1", "year": 2010, "source_uris": ["https://x.org/1", ""]},
            "s2": {**base, "sourced_paper_id": "s2", "year": 2010, "source_uris": [""]},
            "u1": {**base, "sourced_paper_id": "u1", "year": 2020, "source_uris": ["https://y.org/2", ""]},
        },
        cluster_seeds={"s1": {"s2": "require"}},
    )
    inc_blank_pred = predictor.predict_one(inc_blank).prediction
    assert_partition(inc_blank_pred, ["s1", "s2", "u1"])
    assert len(inc_blank_pred) == 2

    inc_shared = Instance(
        papers={
            "s1": {**base, "sourced_paper_id": "s1", "year": 2010, "source_uris": [shared_url]},
            "s2": {**base, "sourced_paper_id": "s2", "year": 2010, "source_uris": [shared_url]},
            "u1": {**base, "sourced_paper_id": "u1", "year": 2020, "source_uris": [shared_url]},
        },
        cluster_seeds={"s1": {"s2": "require"}},
    )
    inc_shared_pred = predictor.predict_one(inc_shared).prediction
    assert_partition(inc_shared_pred, ["s1", "s2", "u1"])
    assert len(inc_shared_pred) == 1


def test_timo_config_does_not_install_rust_toolchain():
    config_path = Path("s2apler/timo/config.yaml")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    for variant_name, variant in config["model_variants"].items():
        assert variant["docker_run_commands"] == [], f"{variant_name} should not install a compiler toolchain"
