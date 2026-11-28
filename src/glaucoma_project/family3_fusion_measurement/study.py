"""P01: the same CNN with and without the three ratios as extra inputs, 5 seeds each.

Usage (after every run has been trained with baselines.image_model.develop):
  python -m glaucoma_project.family3_fusion_measurement.study job N    prints "config seed" of job N (for the Slurm array)
  python -m glaucoma_project.family3_fusion_measurement.study freeze
  python -m glaucoma_project.family3_fusion_measurement.study score    scores both test sets once with every run
The analysis of the saved scores is in shared/analysis.py.
"""
import argparse
from pathlib import Path

import yaml

from glaucoma_project import COMMON_SPLIT_DIR, PREPARED_ROOT, REPO_ROOT
from glaucoma_project.baselines.image_model.model import restore_model
from glaucoma_project.baselines.image_model.predict import predict_rows
from glaucoma_project.shared.data.classification import check_images
from glaucoma_project.shared.data.common_split import load_common_split
from glaucoma_project.shared.data.measurement_inputs import apply_scaler, attach_measurements
from glaucoma_project.shared.files import read_table
from glaucoma_project.shared.freeze import freeze, read_record
from glaucoma_project.shared.runtime import pick_device

STUDY_CONFIG = REPO_ROOT / "configs" / "p01.yaml"
MANIFEST = REPO_ROOT / "docs" / "frozen_p01.json"
TEST_PARTITIONS = ("in_domain_test", "external_test")


def load_study(path=STUDY_CONFIG):
    return yaml.safe_load(path.read_text())


def run_names(study):
    """{(arm, seed): run folder name} for every run of the study."""
    names = {}
    for arm, config_path in study["arms"].items():
        name = yaml.safe_load((REPO_ROOT / config_path).read_text())["run_name"]
        for seed in study["seeds"]:
            names[arm, seed] = f"{name}_seed{seed}"
    return names


def jobs(study):
    """Every training job as (config path, seed): arm by arm, then seed by seed."""
    return [(config, seed) for config in study["arms"].values() for seed in study["seeds"]]


def freeze_study(study, manifest=MANIFEST):
    """Record the fingerprint of every checkpoint, the measurements and the split. Fails if a run
    is missing, so the whole study is frozen at once."""
    runs_dir = REPO_ROOT / study["runs_dir"]
    files = {}
    for (arm, seed), name in run_names(study).items():
        files[f"{arm}_seed{seed}"] = runs_dir / name / "best.pt"
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Runs not finished: {missing}")
    files["measurements"] = REPO_ROOT / study["measurements"]
    files["common_split"] = COMMON_SPLIT_DIR / "all.csv"
    return freeze(files, {"study": study}, manifest)


def score_test_sets(study, out_dir, manifest=MANIFEST, root=PREPARED_ROOT, device=None, splits_dir=COMMON_SPLIT_DIR):
    """Score both test sets with every frozen run: one <run>_<test set>.csv each (label, group,
    probability, logit). Won't run twice."""
    device = device or pick_device()
    record = read_record(manifest)
    out_dir.mkdir(parents=True)  # fails if it exists: the test sets are scored only once
    partitions = load_common_split(splits_dir)
    measurements = read_table(REPO_ROOT / study["measurements"])
    for (arm, seed), name in run_names(study).items():
        path = REPO_ROOT / record["files"][f"{arm}_seed{seed}"]["path"]
        model, checkpoint = restore_model(path, device)
        config = checkpoint["config"]
        scaler = checkpoint["measurement_scaler"]
        for partition in TEST_PARTITIONS:
            rows = partitions[partition]
            if scaler:  # the combined arm: add the ratios, scaled with the training statistics
                rows = attach_measurements(rows, measurements, scaler["columns"])
                rows = apply_scaler(rows, scaler)
            check_images(root, rows)
            predictions = predict_rows(model, rows, root, config, device)
            predictions.assign(arm=arm, seed=seed).to_csv(out_dir / f"{name}_{partition}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["job", "freeze", "score"])
    parser.add_argument("index", nargs="?", type=int, help="job number (job only)")
    parser.add_argument("--out", type=Path, help="folder for the test scores (score only)")
    args = parser.parse_args()
    settings = load_study()
    if args.action == "job":
        print(*jobs(settings)[args.index])
    elif args.action == "freeze":
        print(freeze_study(settings)["git_commit"])
    else:
        score_test_sets(settings, args.out or REPO_ROOT / settings["runs_dir"] / "final")
