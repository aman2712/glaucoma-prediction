import numpy as np
import pytest

from glaucoma_project.shared.evaluation.compare import paired_auc_difference

Y = np.array([0, 0, 0, 1, 1, 1] * 10)
GROUPS = np.arange(60)


def test_identical_scores_have_zero_difference():
    score = np.random.default_rng(0).random(60)
    result = paired_auc_difference(Y, score, score, GROUPS, n_bootstrap=200)
    assert result["difference"] == 0
    assert result["ci_low"] == 0
    assert result["ci_high"] == 0


def test_a_clearly_better_score_has_a_positive_interval():
    rng = np.random.default_rng(1)
    good = Y + 0.3 * rng.standard_normal(60)
    noise = rng.standard_normal(60)
    result = paired_auc_difference(Y, good, noise, GROUPS, n_bootstrap=300)
    assert result["difference"] > 0.3
    assert result["ci_low"] > 0
    assert result["n_groups"] == 60


def test_images_of_one_group_are_drawn_together():
    groups = np.repeat(np.arange(30), 2)  # two images per patient
    a = np.random.default_rng(2).random(60)
    b = np.random.default_rng(3).random(60)
    assert paired_auc_difference(Y, a, b, groups, n_bootstrap=50)["n_groups"] == 30


def test_rejects_one_class_or_one_group():
    with pytest.raises(ValueError):
        paired_auc_difference(np.zeros(6), np.arange(6), np.arange(6), np.arange(6))
    with pytest.raises(ValueError):
        paired_auc_difference(Y, np.arange(60), np.arange(60), np.zeros(60))
