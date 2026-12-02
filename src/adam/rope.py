import torch
import torch.nn as nn


class RotaryPositionalEmbedding(nn.Module):
    """Rotary Positional Embedding (RoPE) for query and key vectors."""
    def __init__(self, head_dim: int, base: float = 10000.0):
        super().__init__()

        if head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError("head_dim must be a positive even integer.")

        self.head_dim = head_dim

        inv_freq = 1.0 / (
            base ** (
                torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
            )
        )

        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x, position_ids=None):
        # Supports (B, T, D) and (B, H, T, D).
        if x.ndim not in (3, 4) or x.shape[-1] != self.head_dim:
            raise ValueError("x must have shape (B, T, D) or (B, H, T, D).")

        batch, seq_len = x.shape[0], x.shape[-2]

        if position_ids is None:
            position_ids = torch.arange(seq_len, device=x.device)

        position_ids = position_ids.to(device=x.device, dtype=torch.long)

        if position_ids.ndim == 1:
            if position_ids.shape[0] != seq_len:
                raise ValueError("1D position_ids must match seq_len.")
        elif position_ids.ndim == 2:
            if position_ids.shape != (batch, seq_len):
                raise ValueError("2D position_ids must have shape (B, T).")
        else:
            raise ValueError("position_ids must be 1D or 2D.")

        angles = (
            position_ids.float()[..., None] * self.inv_freq[None, :]
        )

        cos = angles.cos().to(dtype=x.dtype)
        sin = angles.sin().to(dtype=x.dtype)

        if position_ids.ndim == 1:
            # (1, 1, T, D/2) for 4D, (1, T, D/2) for 3D
            cos = cos.unsqueeze(0)
            sin = sin.unsqueeze(0)

            if x.ndim == 4:
                cos = cos.unsqueeze(1)
                sin = sin.unsqueeze(1)
        else:
            # (B, 1, T, D/2) for 4D, (B, T, D/2) for 3D
            if x.ndim == 4:
                cos = cos.unsqueeze(1)
                sin = sin.unsqueeze(1)

        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]

        out_even = x_even * cos - x_odd * sin
        out_odd = x_even * sin + x_odd * cos

        return torch.stack(
            (out_even, out_odd), dim=-1
        ).flatten(-2)