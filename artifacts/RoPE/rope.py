import torch
import torch.nn as nn


class RoPE(nn.Module):
    def __init__(self, head_dim: int, base: float = 10000.0):
        super().__init__()

        if head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError("head_dim must be a positive even integer.")

        self.head_dim = head_dim

        inv_freq = 1.0 / (
            base ** (
                torch.arange(0, head_dim, 2, dtype=torch.float32)
                / head_dim
            )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor | None = None):
        # x: (batch, heads, sequence, head_dim)
        if x.ndim != 4 or x.shape[-1] != self.head_dim:
            raise ValueError("x must have shape (batch, heads, sequence, head_dim).")

        batch, _, seq_len, _ = x.shape

        if position_ids is None:
            position_ids = torch.arange(seq_len, device=x.device)

        position_ids = position_ids.to(device=x.device, dtype=torch.long)

        if position_ids.ndim == 1:
            if position_ids.shape[0] != seq_len:
                raise ValueError("1D position_ids must match seq_len.")
        elif position_ids.ndim == 2:
            if position_ids.shape != (batch, seq_len):
                raise ValueError("2D position_ids must have shape (batch, seq_len).")
        else:
            raise ValueError("position_ids must be 1D or 2D.")

        # Calculate angles in float32 for numerical stability.
        angles = (
            position_ids.to(torch.float32)[..., None] * self.inv_freq[None, :]
        )

        cos = angles.cos().to(x.dtype)
        sin = angles.sin().to(x.dtype)

        if position_ids.ndim == 1:
            cos = cos[None, None, :, :]
            sin = sin[None, None, :, :]
        else:
            cos = cos[:, None, :, :]
            sin = sin[:, None, :, :]

        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]

        out_even = x_even * cos - x_odd * sin
        out_odd = x_even * sin + x_odd * cos

        return torch.stack(
            (out_even, out_odd), dim=-1
        ).flatten(-2)


rope = RoPE(head_dim=8)
x = torch.randn(2, 4, 10, 8)
y = rope(x)

print("Input shape:", x.shape)
print("Output shape:", y.shape)
