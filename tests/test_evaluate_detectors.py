import numpy as np
import pytest

from tqhc2 import detectors, evaluate, features


def test_metrics_on_known_counts():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    p = np.array([.9, .8, .2, .7, .1, .1, .1, .1])
    m = evaluate.metrics(y, p, 0.5)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 4)
    assert m["c2_recall"] == pytest.approx(2 / 3) and m["fpr"] == pytest.approx(1 / 5)
    assert m["macro_f1"] == pytest.approx(((4 / 6) + (8 / 10)) / 2)


def test_threshold_and_single_class_fallback():
    y = np.array([0, 0, 1, 1])
    assert evaluate.choose_threshold(y, np.array([.1, .2, .8, .9])) <= 0.8
    assert evaluate.choose_threshold(np.zeros(4), np.random.rand(4)) == 0.5


def test_tied_thresholds_use_the_middle_not_the_edge():
    y = np.array([0] * 5 + [1] * 5)
    assert evaluate.choose_threshold(y, y.astype(float)) == pytest.approx(0.5)     # all 19 tie
    assert evaluate.choose_threshold(y, np.where(y == 1, 0.9, 0.42)) == pytest.approx(0.7)


def test_attack_success_rate():
    y = np.array([1, 1, 1, 1, 0])
    clean = np.array([1, 1, 1, 0, 0])
    adv = np.array([0, 1, 0, 0, 1])
    assert evaluate.attack_success_rate(y, clean, adv) == pytest.approx(2 / 3)


def test_mcnemar_and_holm():
    y = np.ones(20, int)
    a, b = np.ones(20, int), np.ones(20, int)
    b[:8] = 0
    r = evaluate.mcnemar(y, a, b)
    assert (r["a_only"], r["b_only"]) == (8, 0) and r["p"] == pytest.approx(2 * 0.5 ** 8)
    assert np.allclose(evaluate.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_cluster_bootstrap_ci_brackets_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 600)
    pred = np.where(rng.random(600) < 0.85, y, 1 - y)
    groups = np.repeat(np.arange(12), 50)
    lo, hi = evaluate.cluster_bootstrap_ci(y, pred, groups, 500, 0)
    point = evaluate.macro_f1_from_counts(**evaluate.counts(y, pred))
    assert lo <= point <= hi
    assert np.isnan(evaluate.cluster_bootstrap_ci(y, pred, np.zeros(600), 10)[0])


def test_random_forest_separates_synthetic_c2(binary):
    tr, te = binary[binary.testbed == "B"], binary[binary.testbed == "D"]
    det = detectors.build({"type": "random_forest", "n_estimators": 50}, seed=0)
    det.fit(tr, features.matrix(tr, "core"), tr.y.to_numpy())
    p = det.predict_proba(te, features.matrix(te, "core"))
    assert evaluate.metrics(te.y, p, 0.5)["macro_f1"] > 0.9
    assert det.label == "random_forest"


def test_xgboost_if_installed(binary):
    pytest.importorskip("xgboost")
    det = detectors.build({"type": "xgboost", "n_estimators": 20}, seed=0)
    det.fit(binary, features.matrix(binary, "core"), binary.y.to_numpy())
    assert det.predict_proba(binary, features.matrix(binary, "core")).shape == (len(binary),)


class FakeBackend:
    """Stands in for a Hugging Face model, to test the LLM detector plumbing without a GPU."""
    def __init__(self):
        self.trained_on, self.scored = None, None

    def train(self, texts, y, epochs, bs, lr):
        self.trained_on = (texts, np.asarray(y))

    def score(self, texts, bs):
        self.scored = texts
        return np.array([0.9 if "orig_pkts=4;" in t or "orig_pkts=5;" in t else 0.1 for t in texts])


def test_llm_encoder_trains_on_balanced_serialised_flows(binary):
    be = FakeBackend()
    det = detectors.build({"type": "llm_encoder", "n_per_class": 10, "backend": be, "name": "enc"}, seed=0)
    det.fit(binary, None, binary.y.to_numpy())
    texts, y = be.trained_on
    assert len(texts) == 20 and y.sum() == 10
    assert all(t.startswith("duration=") for t in texts)
    p = det.predict_proba(binary.head(5), None)
    assert p.shape == (5,) and be.scored[0].startswith("duration=")


def test_llm_prompted_uses_k_examples_per_class(binary):
    be = FakeBackend()
    det = detectors.build({"type": "llm_prompted", "shots": 2, "backend": be}, seed=0)
    det.fit(binary, None, binary.y.to_numpy())
    det.predict_proba(binary.head(3), None)
    first = be.scored[0]
    assert first.count("Answer: c2") == 2 and first.count("Answer: benign") == 2
    assert first.rstrip().endswith("Answer:")
