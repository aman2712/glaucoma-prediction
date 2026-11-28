"""Device, random seeds and a record of what each run ran on."""
import importlib.metadata
import random
import subprocess
import sys

import numpy as np
import torch

from glaucoma_project import REPO_ROOT

PACKAGES = ["torch", "torchvision", "numpy", "pandas", "scikit-learn", "Pillow", "matplotlib"]


def pick_device():
    """Use a CUDA GPU if there is one, then an Apple GPU, then the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed, deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if deterministic:
        # slower, but asks the GPU for repeatable results
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)


def git_commit():
    """The current commit hash, saved with every run."""
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True)
    return result.stdout.strip()


def environment_record(device):
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else None
    versions = {name: importlib.metadata.version(name) for name in PACKAGES}
    return {"git_commit": git_commit(), "device": str(device), "cuda": torch.version.cuda,
            "gpu": gpu, "python": sys.version, "packages": versions}
