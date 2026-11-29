import numpy as np
import pandas as pd

from glaucoma_project.baselines.measurements_model.classification.baseline import make_model
from glaucoma_project.baselines.measurements_model.final_evaluation import classification_tables

CONFIG = {"features": ["vcdr", "hcdr", "area_cdr"], "n_bootstrap": 20, "seed": 0}
SOURCES = ["predicted", "expert"]


def fake_measurements(split, source, n=120, suspects=0, seed=0):
    """Made-up ratios where glaucoma eyes have bigger ratios. The first `suspects` rows have no label."""
    rng = np.random.default_rng(seed)
    label = rng.integers(0, 2, n).astype(float)
    label[:suspects] = np.nan
    ratio = 0.5 + 0.2 * np.nan_to_num(label, nan=0.5) + 0.05 * rng.normal(size=n)
    return pd.DataFrame({"image_id": [f"{split}{source}{i}" for i in range(n)], "split": split, "source": source,
                         "binary_label": label, "vcdr": ratio, "hcdr": ratio, "area_cdr": ratio ** 2})


def test_tables_cover_every_test_set_source_and_analysis():
    parts = [fake_measurements("in_domain_test", source) for source in SOURCES]
    parts += [fake_measurements("external_test", source, suspects=10) for source in SOURCES]
    measurements = pd.concat(parts)
    train = fake_measurements("train", "predicted", 200)
    model = make_model(1).fit(train[CONFIG["features"]], train.binary_label)
    frozen = {source: {"model": model, "threshold": 0.5} for source in SOURCES}

    table, scores = classification_tables(measurements, frozen, CONFIG)
    keys = set(zip(table.split, table.source, table.analysis))
    assert ("external_test", "predicted", "suspects counted as glaucoma") in keys
    assert ("in_domain_test", "vcdr only (no model)", "main") in keys
    assert ("in_domain_test", "predicted", "suspects counted as glaucoma") not in keys  # CHAKSU has no suspects here

    main = table[(table.split == "external_test") & (table.source == "predicted") & (table.analysis == "main")]
    assert main.n.iloc[0] == 110  # the 10 suspects are left out
    assert set(main.metric) >= {"auc", "sensitivity", "specificity"}
    assert scores.binary_label.notna().all()
    assert len(scores) == 120 * 2 + 110 * 2
