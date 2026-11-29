"""One network that outlines the disc and cup and classifies glaucoma from the same photo (multitask)."""
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

from glaucoma_project.baselines.measurements_model.segmentation.losses import DiceBCELoss

SEGMENTATION_LOSS = DiceBCELoss()


def joint_loss(mask_logits, glaucoma_logit, mask, label):
    """measurement_baseline's segmentation loss plus the glaucoma cross-entropy, weighted equally."""
    glaucoma_loss = F.binary_cross_entropy_with_logits(glaucoma_logit.reshape(-1), label)
    return SEGMENTATION_LOSS(mask_logits, mask) + glaucoma_loss


@torch.no_grad()
def predict_logits(model, loader, device):
    """The glaucoma logit and label of every photo in the loader."""
    model.eval()
    frames = []
    for batch in loader:
        _, logit = model(batch["image"].to(device))
        frames.append(pd.DataFrame({"image_id": list(batch["image_id"]),
                                    "label": batch["label"].numpy().astype(int),
                                    "logit": logit.reshape(-1).cpu().numpy()}))
    return pd.concat(frames, ignore_index=True)


def fit_multitask(model, train_loader, validation_loader, run_dir, config, device):
    """Train for config["epochs"] epochs with the joint loss. best.pt keeps the epoch with the highest
    validation AUC of the glaucoma output (the earlier epoch wins a tie). history.csv is written
    every epoch."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    history = []
    best = -1.0
    for epoch in range(1, config["epochs"] + 1):
        start = time.time()
        losses = []
        model.train()
        for batch in train_loader:
            mask_logits, logit = model(batch["image"].to(device))
            loss = joint_loss(mask_logits, logit, batch["mask"].to(device), batch["label"].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        scheduler.step()

        scores = predict_logits(model, validation_loader, device)
        auroc = float(roc_auc_score(scores.label, scores.logit))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "validation_auroc": auroc,
                        "seconds": round(time.time() - start, 1)})
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        if auroc > best:
            best = auroc
            torch.save(model.state_dict(), run_dir / "best.pt")
        print(history[-1], flush=True)
    return pd.DataFrame(history)
