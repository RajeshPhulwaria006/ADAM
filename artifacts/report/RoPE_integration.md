
## Checkpoint: RoPE Integration

**Status:** Implemented — testing pending  
**Component:** Positional Encoding / Self-Attention

### Objective

Replace learned absolute positional embeddings with Rotary Positional Embeddings (RoPE), injecting positional information directly into the query and key vectors of self-attention.

### Changes Implemented

- Added a `RotaryPositionalEmbedding` module.
- Applied RoPE to query ($Q$) and key ($K$) vectors inside each `SelfAttentionHead`.
- Removed the learned `position_embedding` layer.
- Preserved token embeddings, causal masking, attention dropout, value aggregation, residual connections, layer normalization, and feed-forward layers.
- Preserved the existing loss calculation and autoregressive generation interfaces.
- Added validation requiring an even attention-head dimension.

### Mathematical Formulation

**1. Standard positional embedding**

Previously, token and position embeddings were added together:

$$
x_t = E_{\text{token}}(t) + E_{\text{position}}(t)
$$

**2. Rotary positional embedding**

RoPE rotates each query and key vector according to its position:

$$
q_t' = R_t q_t, \qquad k_t' = R_t k_t
$$

For each pair of dimensions, the rotation is:

$$
\begin{bmatrix}
x'_{2i} \\
x'_{2i+1}
\end{bmatrix}
=
\begin{bmatrix}
\cos(t\theta_i) & -\sin(t\theta_i) \\
\sin(t\theta_i) & \cos(t\theta_i)
\end{bmatrix}
\begin{bmatrix}
x_{2i} \\
x_{2i+1}
\end{bmatrix}
$$

The frequency for each dimension pair is:

$$
\theta_i = 10000^{-2i/d_h}
$$

where $t$ is the token position, $i$ is the dimension-pair index, and $d_h$ is the attention-head dimension.

**3. Attention computation**

The transformed queries and keys are used in scaled dot-product attention:

$$
\operatorname{Attention}(Q,K,V)
=
\operatorname{softmax}
\left(
\frac{Q'K'^\top}{\sqrt{d_h}} + M
\right)V
$$

Here, $M$ represents the causal attention mask, and $V$ remains unchanged by RoPE.


## Automated Testing

The RoPE integration in ADAM-GPT was tested using `pytest`, with **10 test cases passed**.

| Test category | Validation |
|---|---|
| Output shape | Verifies that RoPE preserves the input tensor dimensions |
| Dtype and device preservation | Confirms that the output retains the input tensor's dtype and device |
| Position-zero behavior | Checks that the first position remains unchanged |
| Norm preservation | Verifies that RoPE preserves vector magnitudes within numerical tolerance |
| Invalid rotary dimensions | Ensures that odd rotary dimensions raise `ValueError` |
| Model forward pass and loss | Validates output logits shape, scalar loss, and finite loss values |
| Backpropagation | Confirms that gradients reach token embeddings and attention query weights |
| Text generation | Checks generated sequence length and valid token ID ranges |
| Removal of learned positional embeddings | Verifies that the model no longer defines `position_embedding` |
| Invalid sequence length | Ensures that sequences exceeding the configured block size raise `ValueError` |

### Test Execution

Run the test suite using:

```bash
uv run -m pytest -v tests/test_rope.py
```

**Test result:** `10 passed`

### Scope and Limitations

These tests validate core rotary positional embedding properties, integration with the Transformer language model, gradient propagation, autoregressive generation, and input validation.

The results demonstrate functional correctness for the tested cases. They do not establish improved training convergence, faster inference, or better language-model quality compared with learned positional embeddings or other positional encoding methods. Such claims require controlled experiments and performance benchmarks.

### Expected Benefits

- Eliminates learned absolute positional embedding parameters.
- Introduces position-dependent rotations into query-key interactions.
- Enables attention scores to encode relative positional relationships.
- Provides a basis for controlled experiments against learned absolute positional embeddings.

### Validation Plan

- [ ] Verify output shapes, dtype, and device.
- [ ] Verify norm preservation and identity at position zero.
- [ ] Test forward propagation, loss calculation, and backward gradients.
- [ ] Test autoregressive generation and sequence-length validation.
- [ ] Run the complete existing test suite.
- [ ] Compare validation loss against the baseline under identical training settings.

### Experimental Configuration

| Parameter | Value |
|---|---|
| Architecture | Decoder-only Transformer |
| Embedding dimension | 128 |
| Attention heads | 4 |
| Head dimension | 32 |
| Transformer layers | 2 |
| Positional encoding | RoPE |
| Reference | [RoFormer paper](https://arxiv.org/abs/2104.09864) |

### Conclusion

RoPE replaces the learned positional embedding mechanism with position-dependent rotations applied to query and key vectors. The implementation preserves the existing model architecture while changing how positional information enters attention.

Its impact on convergence, validation loss, and language-generation quality remains to be established through testing and controlled experiments.
