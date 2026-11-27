"""A small decoder-only Transformer for ADAM-GPT."""
import torch
from torch import nn
from torch.nn import functional as F


class SelfAttentionHead(nn.Module):
    """One causal self-attention head."""
    def __init__(self, n_embd: int, head_size: int, block_size: int,
                 dropout: float = 0.1):
        super().__init__()

        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        _, T, _ = x.shape   # B, T, C = x.shape

        # Compute the key, query, and value matrices for the input x.
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        # Compute the attention scores using the dot product of queries and keys, scaled by the square root of the head size.
        scores = q @ k.transpose(-2, -1)
        scores = scores * (k.shape[-1] ** -0.5)
        scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))

        # Apply the softmax function to obtain attention weights, and then apply dropout for regularization.
        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        return weights @ v


class MultiHeadAttention(nn.Module):
    """Several independent attention heads."""
    def __init__(self, n_embd: int, num_heads: int, block_size: int, dropout: float = 0.1):
        super().__init__()

        if n_embd % num_heads != 0:
            raise ValueError("n_embd must be divisible by num_heads.")

        head_size = n_embd // num_heads
        self.heads = nn.ModuleList([
            # num_heads is the number of attention heads, each with its own parameters
            SelfAttentionHead(n_embd, head_size, block_size, dropout)
            for _ in range(num_heads)
        ])

        # The projection layer combines the outputs of all attention heads back into a single embedding space.
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Concatenate the outputs of all attention heads along the last dimension and apply the projection layer followed by dropout.
        x = torch.cat([head(x) for head in self.heads], dim=-1)
        return self.dropout(self.proj(x))


class FeedForward(nn.Module):
    """Position-wise MLP applied to each token."""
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
    """Attention and feed-forward sublayers with residual paths."""
    def __init__(self, n_embd: int, num_heads: int, block_size: int, dropout: float = 0.1):
        super().__init__()

        self.attention = MultiHeadAttention(
            n_embd, num_heads, block_size, dropout
        )
        self.feed_forward = FeedForward(n_embd, dropout)

        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        # Pre-layer normalization with residual connections.
        x = x + self.attention(self.ln1(x))
        x = x + self.feed_forward(self.ln2(x))
        return x


class TransformerLanguageModel(nn.Module):
    """GPT-style character-level language model."""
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
            raise ValueError("vocab_size and block_size must be positive.")
        if n_embd < 1 or num_heads < 1 or num_layers < 1:
            raise ValueError("Model dimensions must be positive.")
        if n_embd % num_heads != 0:
            raise ValueError("n_embd must be divisible by num_heads.")

        self.vocab_size = vocab_size
        self.block_size = block_size

        # The token embedding layer maps token IDs to dense vectors of size n_embd, while the position embedding layer provides positional information for each token in the sequence.
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)

        # The Transformer consists of multiple layers (num_layers) of TransformerBlock, each containing multi-head self-attention and feed-forward sublayers.
        self.blocks = nn.Sequential(*[
            TransformerBlock(n_embd, num_heads, block_size, dropout)
            for _ in range(num_layers)
        ])

        # The final layer normalization and linear layer (lm_head) are used to produce the final logits for each token in the vocabulary.
        self.final_ln = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape    # B is the batch size, T is the sequence length

        if T > self.block_size:
            raise ValueError("Sequence exceeds block_size.")
        if idx.dtype not in (torch.int32, torch.int64):
            raise TypeError("Token IDs must be integer tensors.")
        if torch.any(idx < 0) or torch.any(idx >= self.vocab_size):
            raise ValueError("Token ID outside vocabulary.")

        positions = torch.arange(T, device=idx.device)
        
        x = self.token_embedding(idx)   # B, T, C = x.shape
        x = x + self.position_embedding(positions)

        # Pass the input through the Transformer blocks and compute the logits for each token in the vocabulary.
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
                # Use only the last block_size tokens as context for generating the next token.
                context = idx[:, -self.block_size:]
                logits, _ = self(context)       # Get the logits for the next token prediction
                next_token_logits = logits[:, -1, :]
                probabilities = F.softmax(next_token_logits, dim=-1)

                # Sample the next token from the probability distribution and append it to the sequence of generated tokens.
                next_token = torch.multinomial(probabilities, num_samples=1)
                idx = torch.cat((idx, next_token), dim=1)

            return idx
        finally:
            self.train(was_training)
