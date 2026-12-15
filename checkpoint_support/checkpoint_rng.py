# rctrl

import random

import numpy as np
import torch


def get_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state().clone(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
    }


def set_rng_state(state):
    cuda_state = state["cuda"]
    if cuda_state is not None:
        if not torch.cuda.is_available() or len(cuda_state) != torch.cuda.device_count():
            raise ValueError("Restoring CUDA random state requires the same number of visible CUDA devices")
        torch.cuda.set_rng_state_all([value.cpu() for value in cuda_state])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
