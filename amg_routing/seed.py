import os
import random

import numpy as np
import torch


def set_global_seed(seed=None):
    """Set common RNG seeds for reproducible small-scale experiments.

    Args:
        seed: Integer seed. If None, uses the AMG_SEED environment variable,
            defaulting to 1.
    Returns:
        The integer seed used.
    """
    if seed is None:
        seed = int(os.environ.get("AMG_SEED", "1"))
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed



