import torch

from adam.batching import get_batch, load_token_ids
from adam.bigram import BigramLanguageModel


def test_batch_targets_are_shifted():
    data = torch.tensor([10, 20, 30, 40, 50])

    x, y = get_batch(data, batch_size=2, block_size=3)

    assert x.shape == (2, 3)
    assert y.shape == (2, 3)
    assert torch.equal(y[:, :-1], x[:, 1:])


def test_batch_rejects_too_short_data():
    data = torch.tensor([1, 2, 3])

    try:
        get_batch(data, batch_size=1, block_size=3)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for short data.")


def test_load_token_ids(tmp_path):
    path = tmp_path / "train.bin"
    torch.tensor([1, 2, 3], dtype=torch.uint16).numpy().tofile(path)

    ids = load_token_ids(path)

    assert ids.dtype == torch.int64
    assert ids.tolist() == [1, 2, 3]


def test_bigram_produces_finite_loss_and_gradients():
    torch.manual_seed(42)

    vocab_size = 12
    model = BigramLanguageModel(vocab_size)
    x = torch.tensor([[1, 2, 3], [4, 5, 6]])
    y = torch.tensor([[2, 3, 4], [5, 6, 7]])

    logits, loss = model(x, y)

    assert logits.shape == (2, 3, vocab_size)
    assert loss is not None
    assert torch.isfinite(loss)

    loss.backward()

    assert model.token_to_logits.weight.grad is not None
    assert torch.isfinite(model.token_to_logits.weight.grad).all()
