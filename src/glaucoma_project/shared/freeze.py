"""Save a record of a model before it is scored on the test sets: the commit, a fingerprint (SHA-256)
of each file it uses and its settings."""
import hashlib
import json
import subprocess
from pathlib import Path

from glaucoma_project import REPO_ROOT

MANIFEST = REPO_ROOT / "docs" / "frozen_measurement_baseline_original_split.json"


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze(files, settings, manifest=MANIFEST):
    """Write the record. Refuses to overwrite one that already exists."""
    if manifest.exists():
        raise FileExistsError(f"{manifest} already exists: this model is already frozen")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                            text=True, check=True).stdout.strip()
    hashes = {}
    for name, path in files.items():
        hashes[name] = {"path": str(Path(path).relative_to(REPO_ROOT)), "sha256": sha256_file(path)}
    record = {"git_commit": commit, "files": hashes, "settings": settings}
    manifest.write_text(json.dumps(record, indent=2))
    return record


def read_record(manifest=MANIFEST):
    return json.loads(Path(manifest).read_text())
