import pandas as pd

from glaucoma_project.baselines.measurements_model.measurements.cdr import measure
from glaucoma_project.baselines.measurements_model.segmentation.predict import predict_masks
from glaucoma_project.shared.data import make_loader

COLUMNS = ["image_id", "dataset", "camera", "binary_label", "analysis_group"]


def measure_split(split, source, model=None, batch_size=8):
    """Measurements for every photo of a split.

    source="expert" measures the expert masks; source="predicted" measures the masks the model
    draws. One row per photo: IDs and label, then vcdr, hcdr, area_cdr, disc_area and cup_area.
    """
    if source not in ("expert", "predicted"):
        raise ValueError(f"source must be 'expert' or 'predicted', got {source!r}")
    loader = make_loader(split, batch_size, training=False)
    rows = []
    for batch in loader:
        if source == "expert":
            masks = batch["mask"]
        else:
            masks = predict_masks(model, batch["image"])
        for image_id, mask in zip(batch["image_id"], masks):
            rows.append({"image_id": image_id, **measure(mask[0].numpy(), mask[1].numpy())})
    table = loader.dataset.table[COLUMNS]
    return table.merge(pd.DataFrame(rows), on="image_id").assign(split=split, source=source)
