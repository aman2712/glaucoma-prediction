"""Download the trained models from the GitHub release into runs/ and check each file's hash.

The weights are too large for the repository, so they live in the release `model-weights-v1`.
The expected hashes come from the frozen records in docs/records/frozen/, so a downloaded file
is the exact file the results were produced with. Files already in place are not downloaded again.

    make weights
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RELEASE_URL = "https://github.com/aman2712/glaucoma-prediction/releases/download/model-weights-v1/"
RECORDS = ("robust_segmentation.json", "measurement_baseline.json")
# release file name -> where it goes in the repository
FILES = {
    "robust_segmentation_unet.pt": "runs/robust_segmentation/final/best.pt",
    "robust_segmentation_classifier.joblib": "runs/robust_segmentation/final/classifier.joblib",
    "robust_segmentation_test_scores.csv": "runs/robust_segmentation/test/scores.csv",
    "robust_segmentation_test_measurements.csv": "runs/robust_segmentation/test/measurements_test.csv",
    "measurement_baseline_unet.pt": "runs/segmentation/unet_resnet34_common_split/best.pt",
    "measurement_baseline_classifier_predicted.joblib": "runs/classification/common_split/measurement_baseline_predicted.joblib",
    "measurement_baseline_classifier_expert.joblib": "runs/classification/common_split/measurement_baseline_expert.joblib",
    "measurement_baseline_test_scores.csv": "runs/final/common_split/scores.csv",
}
# files that no frozen record lists: the main model's recorded test scores and measurements
OTHER_HASHES = {"runs/robust_segmentation/test/scores.csv":
                "99fe7dbd64945f8a7a5984e3c6f19832e0a4691437a3f6d1182fa0917658a446",
                "runs/robust_segmentation/test/measurements_test.csv":
                "f2eb70cb32ac70bb17b5e65df50c44e7730b3ccad6036f9bcbae03ef8f94447d"}


def expected_hashes():
    """Path -> SHA-256, from the frozen records."""
    hashes = dict(OTHER_HASHES)
    for name in RECORDS:
        record = json.loads((REPO_ROOT / "docs" / "records" / "frozen" / name).read_text())
        hashes.update({entry["path"]: entry["sha256"] for entry in record["files"].values()})
    return hashes


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(asset, target):
    """Download with curl, which uses the computer's own web certificates (Python's own
    downloader often can't on macOS). Into a temporary file first, so a broken download never
    looks finished."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    print(f"  downloading {asset}", flush=True)
    subprocess.run(["curl", "--fail", "--location", "--retry", "3", "--progress-bar",
                    "--output", str(partial), RELEASE_URL + asset], check=True)
    partial.replace(target)


def get_weights():
    hashes = expected_hashes()
    wrong = []
    for asset, relative in FILES.items():
        target = REPO_ROOT / relative
        if target.is_file() and sha256(target) == hashes[relative]:
            continue
        download(asset, target)
        if sha256(target) != hashes[relative]:
            wrong.append(relative)
    if wrong:
        sys.exit(f"These files don't match their expected hashes: {wrong}")
    print(f"Models ready: all {len(FILES)} files are in place and match their expected hashes.")


if __name__ == "__main__":
    get_weights()
