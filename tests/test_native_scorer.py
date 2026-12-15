import os
import pickle
import subprocess
import sys

import lightgbm as lgb
import numpy as np
import pytest

from s2apler.native_scorer import NativeLightGBMClassifier, _NativeBatchScorer

PROD_MODEL = "data/prod_model.pickle"


@pytest.fixture(scope="module")
def classifier():
    rng = np.random.default_rng(0)
    X = rng.random((2000, 18))
    X[rng.random(X.shape) < 0.1] = np.nan
    y = (np.nan_to_num(X[:, 0]) + np.nan_to_num(X[:, 3]) > 1).astype(int)
    return lgb.LGBMClassifier(n_estimators=50, num_leaves=104, random_state=0, verbose=-1).fit(X, y)


def rows():
    rng = np.random.default_rng(1)
    X = rng.random((5000, 18))
    X[rng.random(X.shape) < 0.2] = np.nan
    return X


@pytest.mark.parametrize("num_threads", [1, 4])
def test_probabilities_match_lightgbm_exactly(classifier, num_threads):
    native = NativeLightGBMClassifier.from_lgbm(classifier, num_threads=num_threads)
    X = rows()
    assert np.array_equal(native.predict_proba(X), classifier.predict_proba(X))


def test_accepts_float32_and_non_contiguous_rows(classifier):
    native = NativeLightGBMClassifier.from_lgbm(classifier, num_threads=1)
    X = rows()
    assert np.array_equal(native.predict_proba(X[::2]), classifier.predict_proba(X[::2]))
    X32 = X.astype(np.float32)
    assert np.array_equal(native.predict_proba(X32), classifier.predict_proba(X32.astype(np.float64)))


def test_survives_pickling(classifier):
    native = pickle.loads(pickle.dumps(NativeLightGBMClassifier.from_lgbm(classifier, num_threads=2)))
    assert native.num_threads == 2
    assert np.array_equal(native.predict_proba(rows()), classifier.predict_proba(rows()))


def test_rejects_non_binary_classifier():
    rng = np.random.default_rng(0)
    multi = lgb.LGBMClassifier(n_estimators=5, verbose=-1).fit(rng.random((300, 4)), rng.integers(0, 3, 300))
    with pytest.raises(ValueError, match="binary"):
        NativeLightGBMClassifier.from_lgbm(multi, num_threads=1)


def edge_rows(classifier, n_features, seed):
    """Rows at every split threshold and its neighbours, plus NaN, infinities and near-zero values."""
    thresholds = []
    for line in classifier.booster_.model_to_string().splitlines():
        if line.startswith("threshold="):
            thresholds += [float(t) for t in line.split("=", 1)[1].split()]
    thresholds = np.unique(np.array(thresholds))
    near = np.concatenate([thresholds, np.nextafter(thresholds, np.inf), np.nextafter(thresholds, -np.inf)])
    specials = np.array([np.nan, np.inf, -np.inf, 0.0, -0.0, 1e-36, -1e-36, 1e-35, -1e-35, 5e-324, 1e300, -1e300])
    values = np.concatenate([near, specials])
    rng = np.random.default_rng(seed)
    return rng.choice(values, size=(20000, n_features))


def test_matches_lightgbm_on_splits_without_missing_values():
    # Training without NaN gives missing-type-None splits, where LightGBM maps NaN to 0.
    rng = np.random.default_rng(2)
    X = rng.normal(size=(3000, 6))
    y = (X[:, 0] + X[:, 1] * X[:, 2] > 0).astype(int)
    classifier = lgb.LGBMClassifier(n_estimators=40, num_leaves=31, random_state=0, verbose=-1).fit(X, y)
    native = NativeLightGBMClassifier.from_lgbm(classifier, num_threads=2)
    rows = edge_rows(classifier, 6, seed=3)
    assert np.array_equal(native.predict_proba(rows), np.asarray(classifier.predict_proba(rows)))


def test_matches_lightgbm_on_edge_values_with_nan_splits(classifier):
    native = NativeLightGBMClassifier.from_lgbm(classifier, num_threads=2)
    rows = edge_rows(classifier, 18, seed=4)
    assert np.array_equal(native.predict_proba(rows), classifier.predict_proba(rows))


def test_rejects_prediction_time_early_stopping(classifier):
    early = pickle.loads(pickle.dumps(classifier))
    early.set_params(pred_early_stop=True, pred_early_stop_freq=1, pred_early_stop_margin=0.1)
    with pytest.raises(ValueError, match="pred_early_stop"):
        NativeLightGBMClassifier.from_lgbm(early, num_threads=1)


@pytest.mark.parametrize("num_threads", [0, -1])
def test_rejects_non_positive_thread_counts(classifier, num_threads):
    with pytest.raises(ValueError, match="num_threads"):
        NativeLightGBMClassifier.from_lgbm(classifier, num_threads=num_threads)


@pytest.mark.skipif(not os.path.exists(PROD_MODEL), reason="needs the tracked production model")
def test_matches_lightgbm_on_the_production_model():
    from s2apler.model import load_clusterer

    production = load_clusterer(PROD_MODEL).classifier
    native = NativeLightGBMClassifier.from_lgbm(production, num_threads=4)
    rows = edge_rows(production, 18, seed=5)
    assert np.array_equal(native.predict_proba(rows), production.predict_proba(rows))


def test_scoring_classifier_caches_per_fit_and_falls_back(classifier):
    from s2apler.native_scorer import scoring_classifier

    native = scoring_classifier(classifier, num_threads=2)
    assert isinstance(native, NativeLightGBMClassifier)
    assert scoring_classifier(classifier, num_threads=3) is native and native.num_threads == 3
    # A refit makes a new booster, so it must get a new scorer.
    refit = pickle.loads(pickle.dumps(classifier))
    refit.fit(rows()[:500], (np.nan_to_num(rows()[:500, 1]) > 0.5).astype(int))
    assert scoring_classifier(refit, num_threads=1) is not native
    # Models the native booster can't reproduce score with LightGBM itself.
    early = pickle.loads(pickle.dumps(classifier))
    early.set_params(pred_early_stop=True)
    assert scoring_classifier(early, num_threads=1) is early
    plain = object()
    assert scoring_classifier(plain, num_threads=1) is plain


def test_clusterer_distances_match_lightgbm(monkeypatch):
    import s2apler.model as model
    from s2apler.data import PDData
    from s2apler.featurizer import FeaturizationInfo

    dataset = PDData("tests/test_dataset/papers.json", name="test_dataset", mode="inference")
    rng = np.random.default_rng(0)
    lightgbm_model = lgb.LGBMClassifier(n_estimators=30, random_state=0, verbose=-1).fit(
        rng.random((400, 8)), rng.integers(0, 2, 400)
    )
    clusterer = model.Clusterer(
        featurizer_info=FeaturizationInfo(features_to_use=["year_diff", "title_similarity"]),
        classifier=lightgbm_model,
        n_jobs=1,
    )
    blocks = {key: papers for key, papers in dataset.get_blocks().items() if len(papers) > 2}
    native = clusterer.make_distance_matrices(blocks, dataset, disable_tqdm=True)
    monkeypatch.setattr(model, "scoring_classifier", lambda classifier, num_threads: classifier)
    reference = clusterer.make_distance_matrices(blocks, dataset, disable_tqdm=True)
    assert native.keys() == reference.keys()
    for key in native:
        assert np.array_equal(native[key], reference[key])


def test_grouped_rows_match_lightgbm_on_repeated_and_edge_rows(classifier):
    from s2apler.native_scorer import split_thresholds

    assert split_thresholds(classifier.booster_.model_to_string()) is not None
    native = NativeLightGBMClassifier.from_lgbm(classifier, num_threads=2)
    edges = edge_rows(classifier, 18, seed=6)[:500]
    # Many repeats, plus rows that differ only within a bin or the zero window.
    rows = np.vstack([edges, edges[::-1], edges[:50] * (1 + 1e-12), np.where(edges == 0.0, 1e-36, edges)])
    assert np.array_equal(native.predict_proba(rows), classifier.predict_proba(rows))


def test_batch_scorer_reuses_bins_with_bounded_request_local_state(classifier, monkeypatch):
    native = NativeLightGBMClassifier.from_lgbm(classifier, num_threads=1)
    booster = native._booster
    sizes = []

    class CountingBooster:
        def predict_proba_positive(self, features, num_threads):
            sizes.append(len(features))
            return booster.predict_proba_positive(features, num_threads=num_threads)

    monkeypatch.setattr(native, "_booster", CountingBooster())
    scorer = _NativeBatchScorer(native, capacity=2)
    features = np.full((4, 18), np.array([0.0, np.nan, 1.0, 1e-36])[:, None])
    expected = np.asarray(classifier.predict_proba(features))
    for indices in ([0, 1], [1, 3], [2, 1], [0, 2]):
        assert np.array_equal(scorer.predict_proba(features[indices]), expected[indices])
        assert len(scorer.scores) == 2
    assert sizes == [2, 1, 1]
    fresh = _NativeBatchScorer(native, capacity=2)
    assert np.array_equal(fresh.predict_proba(features[[2, 0]]), expected[[2, 0]])
    assert sizes == [2, 1, 1, 2]


def test_batch_scorer_matches_lightgbm_across_evictions(classifier):
    native = NativeLightGBMClassifier.from_lgbm(classifier, num_threads=2)
    scorer = _NativeBatchScorer(native, capacity=31)
    edges = edge_rows(classifier, 18, seed=7)[:400]
    features = np.vstack((edges, edges[::-1], edges[:17]))
    batches = [scorer.predict_proba(features[start : start + 31]) for start in range(0, len(features), 31)]
    assert np.array_equal(np.vstack(batches), classifier.predict_proba(features))


@pytest.mark.parametrize("thresholds", [None, [list(range(256))] + [[] for _ in range(17)]])
def test_batch_scorer_falls_back_without_grouping(classifier, thresholds, monkeypatch):
    native = NativeLightGBMClassifier.from_lgbm(classifier, num_threads=1)
    monkeypatch.setattr(native, "_thresholds", thresholds)
    scorer = _NativeBatchScorer(native, capacity=10)
    features = rows()[:10]
    assert np.array_equal(scorer.predict_proba(features), classifier.predict_proba(features))
    assert scorer.rows is None and not len(scorer.scores)


def test_grouping_turns_off_where_bins_do_not_decide_the_path():
    from s2apler.native_scorer import split_thresholds

    rng = np.random.default_rng(3)
    X = rng.normal(size=(500, 3))
    y = (X[:, 0] > 0).astype(int)
    numerical = lgb.LGBMClassifier(n_estimators=5, verbose=-1).fit(X, y).booster_.model_to_string()
    assert split_thresholds(numerical) is not None
    zero_missing = lgb.LGBMClassifier(n_estimators=5, zero_as_missing=True, verbose=-1).fit(X, y)
    linear = lgb.LGBMClassifier(n_estimators=5, linear_tree=True, verbose=-1).fit(X, y)
    category = rng.integers(0, 4, 500)
    categorical = lgb.LGBMClassifier(n_estimators=5, verbose=-1).fit(
        np.column_stack([X[:, :2], category]), np.isin(category, [1, 3]).astype(int), categorical_feature=[2]
    )
    for model in (zero_missing, linear, categorical):
        assert split_thresholds(model.booster_.model_to_string()) is None


def test_main_thread_import_keeps_native_scorer_safe_across_short_lived_threads():
    """Importing s2apler.timo.interface on the main thread preloads s2and's extension safely."""
    script = "\n".join(
        [
            "from concurrent.futures import ThreadPoolExecutor",
            "import lightgbm as lgb",
            "import numpy as np",
            "import s2apler.timo.interface  # preloads s2and's Rust extension on the main thread",
            "from s2apler.native_scorer import NativeLightGBMClassifier",
            "",
            "rng = np.random.default_rng(0)",
            "X = rng.random((200, 4))",
            "y = (X[:, 0] > 0.5).astype(int)",
            "clf = lgb.LGBMClassifier(n_estimators=5, random_state=0, verbose=-1).fit(X, y)",
            "model_text = clf.booster_.model_to_string()",
            "",
            "def run(n):",
            "    native = NativeLightGBMClassifier(model_text, num_threads=1)",
            "    probs = native.predict_proba(np.zeros((n, 4), dtype=np.float64))",
            "    assert probs.shape == (n, 2)",
            "",
            "for n in (2, 1000, 1000):",
            "    with ThreadPoolExecutor(1) as pool:",
            "        pool.submit(run, n).result()",
        ]
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert result.returncode == 0, f"returncode={result.returncode}\nstdout={result.stdout}\nstderr={result.stderr}"
