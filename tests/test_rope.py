import pytest
import torch

from adam.transformer import TransformerLanguageModel
from adam.rope import RotaryPositionalEmbedding


def test_rope_preserves_shape():
    rope = RotaryPositionalEmbedding(32)
    x = torch.randn(2, 10, 32)

    assert rope(x).shape == x.shape


def test_rope_preserves_dtype_and_device():
    rope = RotaryPositionalEmbedding(32)
    x = torch.randn(2, 10, 32)

    y = rope(x)

    assert y.dtype == x.dtype
    assert y.device == x.device


def test_rope_is_identity_at_position_zero():
    rope = RotaryPositionalEmbedding(32)
    x = torch.randn(2, 10, 32)

    y = rope(x)

    torch.testing.assert_close(y[:, 0, :], x[:, 0, :])


def test_rope_preserves_vector_norms():
    rope = RotaryPositionalEmbedding(32)
    x = torch.randn(2, 10, 32)

    torch.testing.assert_close(
        rope(x).norm(dim=-1),
        x.norm(dim=-1),
        atol=1e-5,
        rtol=1e-5,
    )


def test_rope_rejects_odd_dimensions():
    with pytest.raises(ValueError):
        RotaryPositionalEmbedding(15)


def test_model_forward_and_loss():
    model = TransformerLanguageModel(
        vocab_size=100,
        block_size=16,
        n_embd=32,
        num_heads=4,
        num_layers=2,
        dropout=0.0,
    )

    idx = torch.randint(0, 100, (2, 12))
    targets = torch.randint(0, 100, (2, 12))

    logits, loss = model(idx, targets)

    assert logits.shape == (2, 12, 100)
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_model_backward_pass():
    model = TransformerLanguageModel(
        vocab_size=100,
        block_size=16,
        n_embd=32,
        num_heads=4,
        num_layers=2,
        dropout=0.0,
    )

    idx = torch.randint(0, 100, (2, 12))
    targets = torch.randint(0, 100, (2, 12))

    _, loss = model(idx, targets)
    loss.backward()

    assert model.token_embedding.weight.grad is not None
    assert model.blocks[0].attention.heads[0].query.weight.grad is not None


def test_model_generation():
    model = TransformerLanguageModel(
        vocab_size=100,
        block_size=8,
        n_embd=32,
        num_heads=4,
        num_layers=2,
        dropout=0.0,
    )

    idx = torch.randint(0, 100, (1, 5))
    generated = model.generate(idx, max_new_tokens=4)

    assert generated.shape == (1, 9)
    assert torch.all(generated >= 0)
    assert torch.all(generated < 100)


def test_position_embedding_is_removed():
    model = TransformerLanguageModel(
        vocab_size=100,
        n_embd=32,
        num_heads=4,
    )

    assert not hasattr(model, "position_embedding")


def test_invalid_sequence_length():
    model = TransformerLanguageModel(
        vocab_size=100,
        block_size=8,
        n_embd=32,
        num_heads=4,
    )

    idx = torch.randint(0, 100, (1, 9))

    with pytest.raises(ValueError):
        model(idx)
