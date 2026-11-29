import numpy as np
import pandas as pd
import pytest

from glaucoma_project.family1_image_classifier.ensemble_test import bootstrap
from glaucoma_project.shared.analysis import probability_ensemble


def make_scores():
    return pd.DataFrame({"image_id": ["a", "b", "c", "d"], "label": [0, 0, 1, 1],
                         "analysis_group": ["a", "b", "c", "d"], "probability": [0.1, 0.3, 0.6, 0.9]})


def test_an_ensemble_of_identical_runs_changes_nothing():
    scores = make_scores()
    result = probability_ensemble([scores, scores.iloc[::-1], scores])
    np.testing.assert_allclose(result.probability, scores.probability, atol=1e-12)


def test_runs_with_different_labels_are_refused():
    scores = make_scores()
    other = scores.copy()
    other.loc[0, "label"] = 1
    with pytest.raises(ValueError):
        probability_ensemble([scores, other])


def test_identical_models_have_zero_difference():
    scores = make_scores()
    intervals, difference = bootstrap({"resnet_reference": scores, "efficientnet": scores}, {"resnet_reference": 0.5, "efficientnet": 0.5}, 9, 30)
    assert len(intervals) == 12  # 2 models x 6 metrics
    assert float(difference.iloc[0].estimate) == 0.0
    assert float(difference.iloc[0].lower_95) == 0.0
    assert float(difference.iloc[0].upper_95) == 0.0
