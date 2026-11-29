import numpy as np
import pandas as pd
import pytest

from glaucoma_project.family3_fusion_measurement.standardise import standardise_within

COLUMNS = ["vcdr", "hcdr"]


def make_table():
    return pd.DataFrame({"group": ["a"] * 4 + ["b"] * 4,
                         "vcdr": [0.2, 0.4, 0.6, 0.8, 0.1, 0.2, 0.3, 0.4],
                         "hcdr": [0.5, 0.5, 0.7, 0.7, 0.3, 0.3, 0.3, 0.9],
                         "label": [0, 0, 1, 1] * 2})


def test_each_group_gets_mean_zero_and_spread_one():
    result = standardise_within(make_table(), COLUMNS, "group")
    for _, rows in result.groupby("group"):
        assert rows.vcdr.mean() == pytest.approx(0)
        assert rows.vcdr.std(ddof=0) == pytest.approx(1)


def test_other_columns_and_the_input_are_not_changed():
    original = make_table()
    result = standardise_within(original, COLUMNS, "group")
    assert result.label.tolist() == original.label.tolist()
    assert original.vcdr.tolist() == make_table().vcdr.tolist()


def test_missing_values_stay_missing_and_are_left_out():
    data = make_table()
    data.loc[0, "vcdr"] = np.nan
    result = standardise_within(data, COLUMNS, "group")
    assert np.isnan(result.loc[0, "vcdr"])
    assert result[result.group == "a"].vcdr.mean() == pytest.approx(0)


def test_a_constant_column_becomes_zero_not_nan():
    result = standardise_within(make_table().assign(hcdr=0.5), COLUMNS, "group")
    assert (result.hcdr == 0).all()
