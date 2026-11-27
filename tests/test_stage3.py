
import torch

from adam.transformer import (
    SelfAttentionHead,
    TransformerLanguageModel,
)


def test_transformer_output_shapes_and_loss():
    torch.manual_seed(42)

    model = TransformerLanguageModel(
        vocab_size=65,
        block_size=8,
        n_embd=16,
        num_heads=4,
        num_layers=2,
        dropout=0.0,
    )

    x = torch.randint(0, 65, (2, 8))
    targets = torch.randint(0, 65, (2, 8))

    logits, loss = model(x, targets)

    assert logits.shape == (2, 8, 65)
    assert loss is not None
    assert torch.isfinite(loss)


def test_causal_attention_blocks_future_tokens():
    torch.manual_seed(42)

    head = SelfAttentionHead(
        n_embd=8,
        head_size=8,
        block_size=4,
        dropout=0.0,
    )
    head.eval()

    x1 = torch.randn(1, 4, 8)
    x2 = x1.clone()

    # Change a future token.
    x2[:, 3, :] += 100

    with torch.no_grad():
        out1 = head(x1)
        out2 = head(x2)

    # Earlier positions must not depend on the future token.
    assert torch.allclose(out1[:, :3, :], out2[:, :3, :])


def test_transformer_gradients_are_finite():
    model = TransformerLanguageModel(
        vocab_size=20,
        block_size=8,
        n_embd=16,
        num_heads=4,
        num_layers=2,
        dropout=0.0,
    )

    x = torch.randint(0, 20, (2, 8))
    targets = torch.randint(0, 20, (2, 8))

    _, loss = model(x, targets)
    loss.backward()

    gradients = [
        p.grad for p in model.parameters()
        if p.grad is not None
    ]

    assert gradients
    assert all(torch.isfinite(g).all() for g in gradients)


def test_generation_appends_tokens():
    model = TransformerLanguageModel(
        vocab_size=20,
        block_size=8,
        n_embd=16,
        num_heads=4,
        num_layers=2,
        dropout=0.0,
    )

    start = torch.tensor([[1, 2, 3]])
    generated = model.generate(start, max_new_tokens=4)

    assert generated.shape == (1, 7)
    assert torch.all(generated >= 0)
    assert torch.all(generated < 20)
