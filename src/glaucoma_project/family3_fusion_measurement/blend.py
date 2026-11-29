"""The two-step blend (score_blend, robust_blend): logistic regression on an image score and the three ratios."""
from sklearn.metrics import roc_auc_score

from glaucoma_project.baselines.measurements_model.classification.baseline import cross_validated_auc, make_model
from glaucoma_project.shared.analysis import ensemble

RATIOS = ["vcdr", "hcdr", "area_cdr"]
FEATURES = ["image_logit", *RATIOS]


def development_table(logits_by_seed, measurements):
    """One row per development photo: label, group, held-out image logit averaged over the seeds,
    and the three ratios. Fails if the seeds scored different photos."""
    averaged = ensemble(list(logits_by_seed.values()))
    table = averaged.rename(columns={"logit": "image_logit", "label": "binary_label"})
    table = table[["image_id", "binary_label", "analysis_group", "image_logit"]]
    return table.merge(measurements[["image_id", *RATIOS]], on="image_id", how="left", validate="one_to_one")


def choose_regularisation(table, c_grid, n_folds, seed):
    """The C with the best grouped cross-validated AUC (same rule as measurement_baseline)."""
    auc_by_c = {c: cross_validated_auc(make_model(c), table, FEATURES, n_folds, seed) for c in c_grid}
    return float(max(auc_by_c, key=auc_by_c.get))


def fit_blend(table, c):
    return make_model(c).fit(table[FEATURES], table["binary_label"])


def blend_logits(model, table):
    """The blend's score (log-odds). It works for photos with a missing ratio too."""
    return model.decision_function(table[FEATURES])


def development_diagnostic(table, c, n_folds, seed):
    """Before the test sets are opened: the held-out image score alone vs the cross-validated blend."""
    return {"image_only_auc": float(roc_auc_score(table["binary_label"], table["image_logit"])),
            "blend_cv_auc": float(cross_validated_auc(make_model(c), table, FEATURES, n_folds, seed))}
