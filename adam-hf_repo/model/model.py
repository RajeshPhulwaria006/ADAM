"""A small decoder-only Transformer for ADAM-GPT with RoPE."""
import torch
from torch import nn
from torch.nn import functional as F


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


class SelfAttentionHead(nn.Module):
    """One causal self-attention head with RoPE."""

    def __init__(
        self,
        n_embd: int,
        head_size: int,
        block_size: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        # RoPE is applied to Q and K, not V.
        self.rope = RotaryPositionalEmbedding(head_size)

        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size)),
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        _, T, _ = x.shape

        # Project the input into queries, keys, and values.
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        # Inject positional information into Q and K.
        q = self.rope(q)
        k = self.rope(k)

        # Scaled dot-product attention.
        scores = q @ k.transpose(-2, -1)
        scores = scores * (q.shape[-1] ** -0.5)

        # Preserve causal masking.
        scores = scores.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf"),
        )

        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)

        return weights @ v


class MultiHeadAttention(nn.Module):
    """Several independent causal attention heads."""

    def __init__(
        self,
        n_embd: int,
        num_heads: int,
        block_size: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        if n_embd % num_heads != 0:
            raise ValueError(
                "n_embd must be divisible by num_heads."
            )

        head_size = n_embd // num_heads

        if head_size % 2 != 0:
            raise ValueError(
                "Each attention head must have an even dimension for RoPE."
            )

        self.heads = nn.ModuleList([
            SelfAttentionHead(
                n_embd, head_size, block_size, dropout
            )
            for _ in range(num_heads)
        ])

        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = torch.cat(
            [head(x) for head in self.heads], dim=-1
        )

        return self.dropout(self.proj(x))


class FeedForward(nn.Module):
    """Position-wise feed-forward network."""

    def __init__(self, n_embd: int, dropout: float = 0.1):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    """Pre-LN attention and feed-forward block with residuals."""

    def __init__(
        self,
        n_embd: int,
        num_heads: int,
        block_size: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.attention = MultiHeadAttention(
            n_embd, num_heads, block_size, dropout
        )

        self.feed_forward = FeedForward(n_embd, dropout)

        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.feed_forward(self.ln2(x))
        return x


class TransformerLanguageModel(nn.Module):
    """GPT-style character-level language model using RoPE."""

    def __init__(
        self,
        vocab_size: int,
        block_size: int = 128,
        n_embd: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()

        if vocab_size < 1 or block_size < 1:
            raise ValueError(
                "vocab_size and block_size must be positive."
            )

        if n_embd < 1 or num_heads < 1 or num_layers < 1:
            raise ValueError("Model dimensions must be positive.")

        if n_embd % num_heads != 0:
            raise ValueError(
                "n_embd must be divisible by num_heads."
            )

        if (n_embd // num_heads) % 2 != 0:
            raise ValueError(
                "Attention head dimension must be even for RoPE."
            )

        self.vocab_size = vocab_size
        self.block_size = block_size

        # Token embeddings only. Learned positional embeddings removed.
        self.token_embedding = nn.Embedding(vocab_size, n_embd)

        self.blocks = nn.Sequential(*[
            TransformerBlock(
                n_embd, num_heads, block_size, dropout
            )
            for _ in range(num_layers)
        ])

        self.final_ln = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        if T > self.block_size:
            raise ValueError("Sequence exceeds block_size.")

        if idx.dtype not in (torch.int32, torch.int64):
            raise TypeError("Token IDs must be integer tensors.")

        if torch.any(idx < 0) or torch.any(idx >= self.vocab_size):
            raise ValueError("Token ID outside vocabulary.")

        # No learned positional embedding addition.
        x = self.token_embedding(idx)

        # RoPE is applied to Q and K inside every attention head.
        x = self.blocks(x)

        logits = self.lm_head(self.final_ln(x))

        loss = None

        if targets is not None:
            if targets.shape != idx.shape:
                raise ValueError("targets and idx must have equal shapes.")

            loss = F.cross_entropy(
                logits.reshape(-1, self.vocab_size),
                targets.reshape(-1),
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int):
        """Generate tokens autoregressively from a starting context."""
        was_training = self.training
        self.eval()

        try:
            for _ in range(max_new_tokens):
                context = idx[:, -self.block_size:]

                logits, _ = self(context)
                next_token_logits = logits[:, -1, :]

                probabilities = F.softmax(next_token_logits, dim=-1)

                next_token = torch.multinomial(probabilities, num_samples=1)

                idx = torch.cat((idx, next_token), dim=1)

            return idx
        finally:
            self.train(was_training)
