import json
import subprocess

import pytest

from glaucoma_project.shared import freeze


def git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A small repository: a frozen file, a later commit, then a reorganisation that moves the file."""
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.email", "test@example.com")
    git(tmp_path, "config", "user.name", "test")
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "model.py").write_text("x = 1\n")
    (tmp_path / "settings.yaml").write_text("a: 1\n")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "freeze")
    frozen = git(tmp_path, "rev-parse", "HEAD")
    (tmp_path / "notes.txt").write_text("unrelated\n")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "later work")
    before = git(tmp_path, "rev-parse", "HEAD")
    (tmp_path / "new").mkdir()
    git(tmp_path, "mv", "old/model.py", "new/model.py")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "reorganization.json").write_text(json.dumps(
        {"before_commit": before, "paths": {"old/model.py": "new/model.py"}}))
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "move")
    monkeypatch.setattr(freeze, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(freeze, "REORGANIZATION", tmp_path / "docs" / "reorganization.json")
    return tmp_path, {"git_commit": frozen, "code_paths": ["old", "settings.yaml"]}


def test_moved_code_still_verifies(repo):
    _, record = repo
    assert freeze.code_unchanged(record)


def test_editing_moved_code_after_the_move_fails(repo):
    root, record = repo
    (root / "new" / "model.py").write_text("x = 2\n")
    assert not freeze.code_unchanged(record)


def test_editing_an_unmoved_frozen_file_fails(repo):
    root, record = repo
    (root / "settings.yaml").write_text("a: 2\n")
    assert not freeze.code_unchanged(record)


def test_change_between_freeze_and_move_fails(tmp_path, monkeypatch):
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.email", "test@example.com")
    git(tmp_path, "config", "user.name", "test")
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "model.py").write_text("x = 1\n")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "freeze")
    frozen = git(tmp_path, "rev-parse", "HEAD")
    (tmp_path / "old" / "model.py").write_text("x = 3\n")
    git(tmp_path, "commit", "-qam", "edit after the freeze")
    before = git(tmp_path, "rev-parse", "HEAD")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "reorganization.json").write_text(json.dumps({"before_commit": before, "paths": {}}))
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "move")
    monkeypatch.setattr(freeze, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(freeze, "REORGANIZATION", tmp_path / "docs" / "reorganization.json")
    assert not freeze.code_unchanged({"git_commit": frozen, "code_paths": ["old"]})


def test_new_paths_follow_moved_files_and_keep_unmoved_ones(repo):
    root, _ = repo
    moves = {"old/model.py": "new/model.py", "old/sub/a.py": "elsewhere/a.py"}
    assert freeze._new_paths(["old", "settings.yaml"], moves) == ["new/model.py", "elsewhere/a.py", "settings.yaml"]
