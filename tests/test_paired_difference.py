import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from glaucoma_project.shared.evaluation.compare import paired_auc_difference, paired_difference

Y = np.array([0, 0, 0, 1, 1, 1] * 10)
GROUPS = np.arange(60)  # every image is its own group


def test_auc_comparison_equals_the_general_one_with_auc():
    rng = np.random.default_rng(0)
    a = Y + rng.standard_normal(60)
    b = rng.standard_normal(60)
    general = paired_difference(Y, a, b, GROUPS, roc_auc_score, 100)
    auc = paired_auc_difference(Y, a, b, GROUPS, 100)
    assert auc["difference"] == general["difference"]
    assert auc["ci_low"] == general["ci_low"]
    assert auc["ci_high"] == general["ci_high"]
    assert auc["auc_a"] == general["metric_a"]
    assert auc["auc_b"] == general["metric_b"]


def test_a_better_decision_rule_has_a_positive_balanced_accuracy_difference():
    rng = np.random.default_rng(1)
    good = np.where(rng.random(60) < 0.9, Y, 1 - Y)  # right 90% of the time
    bad = np.where(rng.random(60) < 0.5, Y, 1 - Y)   # a coin flip
    result = paired_difference(Y, good, bad, GROUPS, balanced_accuracy_score, 300)
    assert result["difference"] > 0.2
    assert result["ci_low"] > 0
