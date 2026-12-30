"""RNG snapshots containing only weights_only-compatible values."""
import hashlib
import random

import numpy as np
import torch


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_rng(device):
    algorithm, words, pos, gauss, cached = np.random.get_state()
    return {"python": random.getstate(), "torch": torch.get_rng_state(),
            "numpy": (algorithm, words.tolist(), pos, gauss, cached),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def restore_rng(rng, device):
    random.setstate(rng["python"])
    torch.set_rng_state(rng["torch"])
    algorithm, words, pos, gauss, cached = rng["numpy"]
    np.random.set_state((algorithm, np.array(words, dtype=np.uint32), pos, gauss, cached))
    if device.type == "cuda" and rng["cuda"] is not None:
        torch.cuda.set_rng_state(rng["cuda"], device)


def initial_state_hash(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        if not torch.is_tensor(value):
            continue
        h.update(repr((name, tuple(value.shape), str(value.dtype))).encode())
        h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return h.hexdigest()
