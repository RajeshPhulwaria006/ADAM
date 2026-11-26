"""A minimal neural bigram language model."""
import torch
from torch import nn
from torch.nn import functional as F


class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        if vocab_size < 1:
            raise ValueError("vocab_size must be positive.")

        # Each current token ID maps to V next-token scores.
        self.token_to_logits = nn.Embedding(vocab_size, vocab_size)
        self.vocab_size = vocab_size

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        idx:     (B, T)
        targets: (B, T), optional

        Returns logits of shape (B, T, V) and optional scalar loss.
        + B - batch size
        + T - sequence length
        + V - vocabulary size
        """
        logits = self.token_to_logits(idx)

        loss = None
        if targets is not None:
            if targets.shape != idx.shape:
                raise ValueError(
                    "targets and idx must have the same shape."
                )

            loss = F.cross_entropy(
                logits.reshape(-1, self.vocab_size),
                targets.reshape(-1),
            )

        return logits, loss
