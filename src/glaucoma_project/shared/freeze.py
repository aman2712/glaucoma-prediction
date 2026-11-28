"""Freeze the final pipeline before test evaluation, and verify it has not changed since."""
import hashlib
import json
import subprocess
from pathlib import Path

from glaucoma_project import REPO_ROOT

MANIFEST = REPO_ROOT / "docs" / "frozen_baseline_a.json"
CODE_PATHS = ["src", "configs"]
REORGANIZATION = REPO_ROOT / "docs" / "reorganization.json"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()


def freeze(files: dict[str, Path], settings: dict, manifest: Path = MANIFEST,
           code_paths: list[str] = CODE_PATHS) -> dict:
    """Record the code version, the hash of each frozen file and the chosen settings. Never overwrites.
    ``code_paths`` are the folders and files whose later change invalidates the freeze (default: all
    of src and configs); they are stored, so ``verify`` checks the same ones."""
    if manifest.exists():
        raise FileExistsError(f"{manifest} already exists: the pipeline is already frozen")
    if _git("status", "--porcelain", "--", *code_paths):
        raise RuntimeError("Commit the frozen code and configs before freezing")
    record = {"git_commit": _git("rev-parse", "HEAD"), "code_paths": list(code_paths),
              "files": {name: {"path": str(Path(p).relative_to(REPO_ROOT)), "sha256": sha256_file(p)}
                        for name, p in files.items()},
              "settings": settings}
    manifest.write_text(json.dumps(record, indent=2))
    return record


def _unchanged(since: str, paths: list[str], until: str | None = None) -> bool:
    """True if ``paths`` are the same at ``until`` (default: the working tree) as at commit ``since``."""
    revisions = [since] if until is None else [since, until]
    return not subprocess.run(["git", "diff", "--quiet", *revisions, "--", *paths], cwd=REPO_ROOT).returncode


def _new_paths(paths: list[str], moves: dict[str, str]) -> list[str]:
    """Where the frozen ``paths`` live after the reorganisation: the new location of every file that
    moved out of each path, plus the path itself if git still tracks files there (``configs/x5.yaml``, ``src``)."""
    out = []
    for path in paths:
        out += [new for old, new in moves.items() if old == path or old.startswith(path.rstrip("/") + "/")]
        if _git("ls-files", "--", path):
            out.append(path)
    return out


def code_unchanged(record: dict) -> bool:
    """True if the frozen code is unchanged. Records frozen before the reorganisation of src/
    (docs/reorganization.json) are checked in two steps: unchanged from the freeze to just before the
    move, and unchanged at their new paths since the reorganisation. The move itself is one commit
    of file moves and import edits that ``git show -M`` displays."""
    paths, frozen = record.get("code_paths", CODE_PATHS), record["git_commit"]
    if not REORGANIZATION.exists():
        return _unchanged(frozen, paths)
    reorganization = json.loads(REORGANIZATION.read_text())
    before = reorganization["before_commit"]
    if subprocess.run(["git", "merge-base", "--is-ancestor", frozen, before], cwd=REPO_ROOT).returncode:
        return _unchanged(frozen, paths)
    after = _git("log", "-1", "--format=%H", "--", str(REORGANIZATION.relative_to(REPO_ROOT)))
    return _unchanged(frozen, paths, before) and _unchanged(after, _new_paths(paths, reorganization["paths"]))


def verify(manifest: Path = MANIFEST) -> dict:
    """Raise unless code and frozen files are exactly as they were when frozen. Returns the manifest."""
    record = json.loads(manifest.read_text())
    if not code_unchanged(record):
        raise RuntimeError("Frozen code or configs changed since the freeze")
    return verify_files(manifest)


def verify_files(manifest: Path = MANIFEST) -> dict:
    """Raise unless every frozen file still has its recorded hash, ignoring the code. For reusing
    a frozen artefact (such as the segmentation weights) from a later experiment. Returns the manifest."""
    record = json.loads(manifest.read_text())
    for name, entry in record["files"].items():
        if sha256_file(REPO_ROOT / entry["path"]) != entry["sha256"]:
            raise RuntimeError(f"Frozen file changed: {name}")
    return record
