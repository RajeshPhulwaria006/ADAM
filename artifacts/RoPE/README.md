# Rotary Position Embedding (RoPE) — PyTorch Implementation

A standalone PyTorch implementation of **Rotary Position Embedding (RoPE)**, based on the mathematical formulation introduced in the RoFormer paper. This project explores how positional information can be incorporated into Transformer attention through rotations of query and key vectors.

## 1. Objective

Self-attention processes token representations but does not inherently encode their sequential order. Positional encoding provides information about token positions and relationships.

The objective of this project is to implement RoPE independently, understand its mathematical foundations, and verify its correctness using automated tests.

## 2. Proposed Implementation

The implementation uses a frequency-based rotation mechanism that operates on adjacent pairs of dimensions.

Its main components are:

- **Inverse frequency calculation:** Generates the frequencies used for positional rotations.
- **Position-dependent angles:** Computes rotation angles from token positions and inverse frequencies.
- **Pairwise rotation:** Applies sine and cosine transformations to adjacent vector dimensions.
- **Tensor broadcasting:** Applies rotations efficiently across batches and attention heads.
- **Input validation:** Checks rotary dimensions, tensor shapes, and position ID formats.

The module accepts tensors with shape `(batch, heads, sequence, head_dim)` and preserves the input shape.

RoPE is intended to be applied to the query (Q) and key (K) tensors before calculating attention scores. The value (V) tensor remains unchanged.

## 3. Mathematical Formulation

### Inverse frequencies

For head dimension \(d\), frequency index \(i\), and base \(b\):

$$
\omega_i = \frac{1}{b^{2i/d}}
$$

The default base is \(b = 10000\).

### Position-dependent angles

For token position \(m\):

$$
\theta_{m,i} = m\omega_i
$$

### Rotation of adjacent dimensions

For each pair of dimensions \(x_{2i}\) and \(x_{2i+1}\):

$$
x'_{2i} =
x_{2i}\cos(\theta_{m,i})
-
x_{2i+1}\sin(\theta_{m,i})
$$

$$
x'_{2i+1} =
x_{2i}\sin(\theta_{m,i})
+
x_{2i+1}\cos(\theta_{m,i})
$$

These equations represent a two-dimensional rotation applied independently to each pair of dimensions.

### Integration with self-attention

RoPE transforms the query and key vectors:

$$
Q' = \operatorname{RoPE}(Q)
$$

$$
K' = \operatorname{RoPE}(K)
$$

The attention output is then calculated as:

$$
\operatorname{Attention}(Q',K',V)
=
\operatorname{softmax}
\left(
\frac{Q'K'^\top}{\sqrt{d_k}}
\right)V
$$

Although the rotations depend on absolute token positions, the query-key interaction naturally incorporates relative positional information.

## 4. RoPE vs. Standard Positional Encoding

| Property | Sinusoidal absolute PE | RoPE |
|---|---|---|
| Main operation | Adds positional vectors to token representations | Rotates query and key dimensions |
| Where position is introduced | Input representations | Attention queries and keys |
| Relative position information | Not explicitly represented through the encoding mechanism | Naturally incorporated into query-key interactions |
| Trainable positional parameters | No | No in standard fixed-frequency RoPE |
| Tensor shape | Preserved after addition | Preserved after rotation |

**Important:** This comparison describes the standard sinusoidal absolute positional encoding approach. Other positional encoding methods have different properties.

## 5. Automated Testing

The implementation was tested using `pytest` with **14 test cases passed**.

| Test category | Validation |
|---|---|
| Output shape | Preserves input dimensions |
| Numerical stability | Produces finite outputs |
| Position-zero behavior | Rotation leaves vectors unchanged |
| Norm preservation | Maintains vector magnitudes |
| Default positions | Matches explicitly supplied consecutive positions |
| Batched positions | Supports different position IDs across batch items |
| Gradient flow | Allows gradients to propagate through the operation |
| Invalid rotary dimensions | Rejects odd dimensions |
| Invalid input dimensions | Rejects incompatible head dimensions |
| Invalid position IDs | Rejects incorrect lengths and unsupported ranks |

Run the tests with:

```bash
uv run -m pytest -v tests/test_rope.py
```

**Test result:** `14 passed`

These tests validate core mathematical properties, tensor handling, gradient propagation, and input validation. They do not establish speed improvements or superior language-model performance.

## 6. Research Reference

**Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., & Liu, Y. (2021).**

*RoFormer: Enhanced Transformer with Rotary Position Embedding.*

- Paper: https://arxiv.org/abs/2104.09864
- DOI: https://doi.org/10.48550/arXiv.2104.09864
- Official implementation: https://github.com/ZhuiyiTechnology/roformer

The paper introduces RoPE as a way to encode absolute positions through rotations while incorporating relative positional dependencies into self-attention.

## 7. Conclusion

This project provides a standalone implementation of the core RoPE mechanism and a reproducible set of automated correctness tests.

The implementation follows the standard RoPE formulation; the contribution here is an independent implementation and validation exercise, not a newly proposed positional encoding algorithm.

Future work can compare this implementation against a trusted reference, measure computational performance, and evaluate its effect on model training and long-context generalization under controlled experimental conditions.
