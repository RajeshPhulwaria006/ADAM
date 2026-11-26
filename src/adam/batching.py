
"""Load encoded token IDs and sample next-token training batches."""
from pathlib import Path

import numpy as np
import torch


def load_token_ids(path: str | Path) -> torch.Tensor:
    """Load the uint16 token IDs written by the Stage 1 pipeline."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Token file not found: {path}")

    ids = np.fromfile(path, dtype=np.uint16)
    if ids.size == 0:
        raise ValueError(f"Token file is empty: {path}")

    # PyTorch models and embedding layers expect integer token IDs.
    return torch.from_numpy(ids.astype(np.int64))


def get_batch(
    data: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample random input and one-token-shifted target sequences."""
    if data.ndim != 1:
        raise ValueError("data must be a one-dimensional token sequence.")
    if batch_size < 1 or block_size < 1:
        raise ValueError("batch_size and block_size must be positive.")
    if data.numel() < block_size + 1:
        raise ValueError(
            f"Need at least {block_size + 1} tokens, "
            f"but received {data.numel()}."
        )

    # Every start must leave room for T inputs plus T shifted targets.
    starts = torch.randint(
        low=0,
        high=data.numel() - block_size,
        size=(batch_size,),
    )

    x = torch.stack([data[i : i + block_size] for i in starts])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in starts])

    return x.to(device), y.to(device)
