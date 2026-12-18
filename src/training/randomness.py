"""Device and RNG initialization shared by the training recipes."""
import random

import numpy as np
import torch


def choose_device(request):
    if request == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if request.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"{request} requested but CUDA is unavailable; no CPU fallback.")
    return request


def set_seed(seed, deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        if torch.backends.cudnn.is_available():
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
