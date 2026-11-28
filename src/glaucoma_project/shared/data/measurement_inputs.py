"""Cup-to-disc ratios as extra model inputs. Missing values are filled with the training median,
then every column is standardised with the training mean and standard deviation."""
import numpy as np
import pandas as pd


def attach_measurements(rows, measurements, columns):
    """Add the measurement columns to each image row. Every image must have a row in the
    measurement table, and both tables must agree on the label."""
    if measurements.image_id.duplicated().any():
        raise ValueError("Duplicate image IDs in the measurements")
    joined = rows.merge(measurements[["image_id", "binary_label", *columns]], on="image_id", how="left",
                        suffixes=("", "_measured"), validate="one_to_one", indicator=True)
    if (joined["_merge"] != "both").any():
        raise ValueError("Some images have no measurements")
    if (joined.binary_label.astype(int) != joined.binary_label_measured.astype(int)).any():
        raise ValueError("Measurement labels don't match the split labels")
    # tables read as text store a missing value as ""
    joined[columns] = joined[columns].replace("", np.nan).astype(float)
    return joined.drop(columns=["_merge", "binary_label_measured"])


def fit_scaler(train_rows, columns):
    """Median, mean and standard deviation of each column on the training rows, as plain lists."""
    values = train_rows[columns].astype(float)
    median = values.median()
    filled = values.fillna(median)
    return {"columns": list(columns), "median": median.tolist(),
            "mean": filled.mean().tolist(), "std": filled.std(ddof=0).tolist()}


def apply_scaler(rows, scaler):
    columns = scaler["columns"]
    filled = rows[columns].astype(float).fillna(pd.Series(scaler["median"], index=columns))
    scaled = (filled - np.asarray(scaler["mean"])) / np.asarray(scaler["std"])
    return rows.assign(**{column: scaled[column] for column in columns})
