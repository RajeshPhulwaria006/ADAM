import torch
import pytest
from adam.rope import RoPE


@pytest.fixture
def rope():
    return RoPE(head_dim=8)


def test_output_shape_matches_input(rope):
    """RoPE should change values, not tensor dimensions."""
    x = torch.randn(2, 4, 10, 8)
    y = rope(x)
    assert y.shape == x.shape


def test_output_contains_only_finite_values(rope):
    x = torch.randn(2, 4, 10, 8)
    y = rope(x)
    assert torch.isfinite(y).all()


def test_position_zero_is_identity(rope):
    """At position 0, every rotation angle is 0, so vectors stay unchanged."""
    x = torch.randn(2, 3, 1, 8)
    positions = torch.tensor([0])
    y = rope(x, positions)
    torch.testing.assert_close(y, x, rtol=1e-5, atol=1e-6)


def test_rotation_preserves_vector_norms(rope):
    """A pure rotation preserves each vector's L2 norm."""
    x = torch.randn(2, 4, 10, 8)
    y = rope(x)
    torch.testing.assert_close(
        torch.linalg.vector_norm(y, dim=-1),
        torch.linalg.vector_norm(x, dim=-1),
        rtol=1e-5,
        atol=1e-5,
    )


def test_default_positions_match_explicit_positions(rope):
    x = torch.randn(2, 4, 10, 8)
    default_output = rope(x)
    explicit_output = rope(x, torch.arange(x.shape[2]))
    torch.testing.assert_close(default_output, explicit_output)


def test_batched_positions_are_supported(rope):
    """Each batch item may have its own position IDs."""
    x = torch.randn(2, 3, 5, 8)
    positions = torch.tensor([
        [0, 1, 2, 3, 4],
        [5, 6, 7, 8, 9],
    ])

    y = rope(x, positions)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()

    # Verify batched execution matches processing each example separately.
    y0 = rope(x[0:1], positions[0])
    y1 = rope(x[1:2], positions[1])
    torch.testing.assert_close(y[0:1], y0)
    torch.testing.assert_close(y[1:2], y1)


def test_gradients_flow_to_input(rope):
    x = torch.randn(2, 3, 5, 8, requires_grad=True)
    y = rope(x)
    loss = y.square().mean()
    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("head_dim", [1, 3, 7, 9])
def test_odd_head_dimensions_are_rejected(head_dim):
    with pytest.raises(ValueError):
        RoPE(head_dim=head_dim)


def test_wrong_input_head_dimension_is_rejected():
    rope = RoPE(head_dim=8)
    x = torch.randn(2, 4, 10, 6)
    with pytest.raises(ValueError):
        rope(x)


def test_wrong_number_of_position_ids_is_rejected(rope):
    x = torch.randn(2, 4, 5, 8)
    bad_positions = torch.arange(4)  # sequence length is 5
    with pytest.raises(ValueError):
        rope(x, bad_positions)


def test_invalid_position_id_rank_is_rejected(rope):
    x = torch.randn(2, 4, 5, 8)
    bad_positions = torch.zeros(1, 2, 5, dtype=torch.long)
    with pytest.raises(ValueError):
        rope(x, bad_positions)