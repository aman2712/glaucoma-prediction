"""Save the evaluation of the image-only model on one split: tables and figures."""
import pandas as pd

from glaucoma_project.baselines.image_model.plots import plot_diagnostics, plot_errors
from glaucoma_project.shared.evaluation.screening import metric_values

SMALL_CLASS = 10


def evaluation_tables(predictions, threshold):
    """Metrics at 0.5 and at the chosen cutoff, and metrics for each camera at the chosen cutoff.
    A camera with fewer than 10 photos of either class is marked small_class_count."""
    y = predictions.label
    p = predictions.probability
    overall = pd.DataFrame([{"operating_point": "default_0.5", **metric_values(y, p, 0.5)},
                            {"operating_point": "validation_selected", **metric_values(y, p, threshold)}])
    cameras = []
    for camera, group in predictions.groupby("camera"):
        values = metric_values(group.label, group.probability, threshold)
        small = min(values["positives"], values["negatives"]) < SMALL_CLASS
        cameras.append({"camera": camera, "small_class_count": small, **values})
    return overall, pd.DataFrame(cameras)


def save_report(name, predictions, threshold, root, directory):
    """Write <name>_predictions.csv, _metrics.csv, _camera_metrics.csv and two figures.
    Returns the overall metrics."""
    overall, cameras = evaluation_tables(predictions, threshold)
    overall.insert(0, "partition", name)
    predictions.to_csv(directory / f"{name}_predictions.csv", index=False)
    overall.to_csv(directory / f"{name}_metrics.csv", index=False)
    cameras.to_csv(directory / f"{name}_camera_metrics.csv", index=False)
    plot_diagnostics(predictions, threshold, name, directory / f"{name}_curves.png")
    plot_errors(predictions, root, threshold, directory / f"{name}_errors.png")
    return overall
