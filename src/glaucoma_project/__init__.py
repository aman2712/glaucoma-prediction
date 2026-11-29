"""Glaucoma prediction from fundus photographs."""
from pathlib import Path

# src/glaucoma_project/__init__.py -> two folders up is the repository
REPO_ROOT = Path(__file__).resolve().parents[2]
PREPARED_ROOT = REPO_ROOT / "runs" / "prep"
COMMON_SPLIT_DIR = REPO_ROOT / "splits"
RECORDS_DIR = REPO_ROOT / "docs" / "records"  # frozen records and the saved result tables
FROZEN_DIR = RECORDS_DIR / "frozen"
