# Stage 3 — Decoder-Only Transformer: Architecture and Case Study

## 1. Overview

Stage 3 of **ADAM (Artificially Designed Autonomous Mind)** implements the neural network architecture required for a small GPT-style language model using PyTorch.

The objective of this stage is to move beyond the simple bigram model implemented in Stage 2 and introduce a Transformer architecture capable of processing sequences of tokens using causal self-attention.

At this stage, ADAM implements the model architecture, not a fully trained conversational AI assistant. Its ability to generate meaningful text depends on the training data, optimization process, and subsequent training stages.

### Objectives

- Implement token and positional embeddings.
- Implement causal self-attention.
- Combine attention heads using multi-head attention.
- Implement a position-wise feed-forward network.
- Add residual connections and layer normalization.
- Stack multiple Transformer blocks.
- Project the final representations into vocabulary logits.
- Verify tensor dimensions and causal masking through tests.

---

## 2. The Problem: Predicting the Next Token

Language modeling can be expressed as a next-token prediction problem.

Given a sequence of tokens:

`The model learns`

the model attempts to predict the next token based on the preceding context.

Mathematically, an autoregressive language model estimates:

\[
P(x_t \mid x_1,x_2,\ldots,x_{t-1})
\]

where:

- \(x_t\) is the token to predict.
- \(x_1,\ldots,x_{t-1}\) represent the preceding tokens.
- \(P\) represents the probability distribution over possible next tokens.

For character-level ADAM, the tokens are individual characters rather than words or subword units.

The model produces a score for every token in the vocabulary. These scores are called **logits**. Applying softmax converts them into probabilities.

---

## 3. Case Study: Bigram Model vs. Transformer

Consider the sequence:

`the cat sat on the`

The model must predict what comes next.

### 3.1 Bigram model

The Stage 2 bigram model predicts the next token using the current token.

For example, when the current token is `e`, the model learns the statistical relationship between `e` and possible following tokens.

Its prediction is approximately:

\[
P(x_t \mid x_{t-1})
\]

The model does not directly condition its prediction on the entire preceding sequence.

### 3.2 Transformer model

The Stage 3 Transformer can use the preceding sequence within its context window.

For example, it processes:

`the cat sat on the`

and can learn relationships between tokens at different positions, subject to what it has learned during training.

Causal self-attention allows each position to use information from earlier positions while preventing access to future positions.

This does not guarantee that the Transformer will always outperform the bigram model. Its advantage depends on the data, training procedure, model capacity, and evaluation task.

### Why retain the bigram model?

The bigram model provides a useful baseline for later experiments.

Both models can be trained on the same dataset and compared using validation loss, generation quality, parameter count, and training time.

---

## 4. Architecture Overview

ADAM uses a **decoder-only Transformer architecture** inspired by the general design of GPT-style language models.

The forward pass follows this structure:

```text
Input Token IDs
      |
      v
Token Embeddings
      |
      +---- Positional Embeddings
      |
      v
Combined Representations
      |
      v
Transformer Block 1
  |               |
  |               +-- Feed-Forward Network
  +-- Causal Multi-Head Self-Attention
      |
      v
Transformer Block 2
      |
      v
Final Layer Normalization
      |
      v
Linear Output Projection
      |
      v
Vocabulary Logits
      |
      v
Optional Cross-Entropy Loss
```

The architecture is configurable. The number of blocks, embedding dimension, attention heads, context length, and dropout can be changed through the model constructor.

### Suggested starting configuration

| Parameter | Value | Purpose |
|---|---:|---|
| Transformer layers | 2 | Number of stacked Transformer blocks |
| Attention heads | 4 | Number of parallel attention mechanisms |
| Embedding dimension | 128 | Size of each token representation |
| Context length | 128 | Maximum sequence length per forward pass |
| Dropout | 0.1 | Regularization during training |

These are starting values, not universal requirements. Smaller settings can be used during CPU-based development and unit testing.

---

## 5. Token Embeddings

Neural networks operate on numerical representations, so token IDs must be converted into vectors.

ADAM uses a learned embedding matrix:

\[
E \in \mathbb{R}^{V \times D}
\]

where:

- \(V\) is the vocabulary size.
- \(D\) is the embedding dimension.

Each token ID selects a corresponding row from this matrix.

For a batch of token IDs shaped:

\[
[B,T]
\]

the embedding layer produces:

\[
[B,T,D]
\]

where:

- \(B\) is the batch size.
- \(T\) is the sequence length.
- \(D\) is the embedding dimension.

The resulting vectors are learned during training. Tokens that appear in similar contexts may develop useful representational relationships, although this is not guaranteed for an untrained model.

---

## 6. Positional Embeddings

Self-attention alone does not inherently encode the order in which tokens appear.

Consider these sequences:

- `the cat chased the dog`
- `the dog chased the cat`

The token relationships differ because the order differs.

ADAM adds learned positional embeddings to token embeddings.

\[
X = E_{\text{token}} + E_{\text{position}}
\]

The token embedding represents token identity, while the positional embedding provides information about its location in the sequence.

Both tensors have compatible dimensions:

\[
[B,T,D]
\]

The combined representation is passed to the Transformer blocks.

The implementation uses learned positional embeddings, rather than sinusoidal positional encodings or rotary positional embeddings.

---

## 7. Causal Self-Attention

Self-attention allows each token representation to gather information from other token positions.

The attention mechanism computes three representations:

- **Query (Q):** what information a position is looking for.
- **Key (K):** what information a position makes available for matching.
- **Value (V):** the information combined using attention weights.

These are learned linear transformations of the input representations.

The scaled dot-product attention operation is:

\[
\operatorname{Attention}(Q,K,V)
=
\operatorname{softmax}
\left(
\frac{QK^\top}{\sqrt{d_k}} + M
\right)V
\]

where:

- \(d_k\) is the key dimension.
- \(M\) is the causal attention mask.

### Why scale the attention scores?

The division by \(\sqrt{d_k}\) helps prevent dot-product scores from becoming excessively large as the key dimension increases. This supports more stable softmax behavior.

### What does the causal mask do?

The mask prevents a token from attending to future positions.

For a sequence of length four, the allowed attention pattern is:

```text
Position       1  2  3  4
Token 1        ✓  ✗  ✗  ✗
Token 2        ✓  ✓  ✗  ✗
Token 3        ✓  ✓  ✓  ✗
Token 4        ✓  ✓  ✓  ✓
```

A position can attend to itself and preceding positions, but not subsequent positions.

In the implementation, disallowed attention scores are replaced with negative infinity before softmax, making their attention probabilities zero.

This is essential for autoregressive training: the prediction at position \(t\) must not use the ground-truth tokens from positions after \(t\).

---

## 8. Multi-Head Attention

A single attention head learns one set of query, key, and value projections.

Multi-head attention combines several independent attention heads.

If the embedding dimension is \(D\) and the number of heads is \(H\), each head uses:

\[
d_{\text{head}} = \frac{D}{H}
\]

For the suggested configuration:

\[
D=128,\qquad H=4
\]

Therefore:

\[
d_{\text{head}}=32
\]

Each head produces a representation with dimension 32 per token. The outputs are concatenated to restore the original embedding dimension of 128.

A final linear projection combines the concatenated representations.

Different heads can learn different relationships, although their learned roles are not predetermined.

---

## 9. Feed-Forward Network

After attention, each Transformer block applies a position-wise feed-forward network.

The ADAM implementation uses:

```text
Input representation
        |
        v
Linear(D, 4D)
        |
        v
ReLU activation
        |
        v
Linear(4D, D)
        |
        v
Dropout
        |
        v
Output representation
```

Mathematically:

\[
\operatorname{FFN}(x)
=
W_2\,\operatorname{ReLU}(W_1x+b_1)+b_2
\]

The intermediate dimension is four times the embedding dimension.

For \(D=128\), the intermediate dimension is 512.

Attention mixes information across sequence positions. The feed-forward network transforms the representation at each position independently, adding further nonlinear modeling capacity.

---

## 10. Residual Connections and Layer Normalization

Deep neural networks can become difficult to optimize without appropriate architectural support.

ADAM uses residual connections and layer normalization in each Transformer block.

The block follows a pre-layer-normalization structure:

\[
x' = x + \operatorname{Attention}(\operatorname{LN}(x))
\]

\[
x_{\text{out}}
=
x' + \operatorname{FFN}(\operatorname{LN}(x'))
\]

where \(\operatorname{LN}\) denotes layer normalization.

### Residual connections

Residual connections add the input of a sublayer to its output.

They provide a direct path through which information and gradients can propagate, helping optimization in deeper networks.

### Layer normalization

Layer normalization normalizes activations across the feature dimension for each token position.

It helps stabilize the distribution of intermediate representations during training.

Together, these mechanisms support the optimization of stacked Transformer blocks.

---

## 11. Stacking Transformer Blocks

A single Transformer block combines:

1. Causal multi-head self-attention.
2. A position-wise feed-forward network.
3. Residual connections.
4. Layer normalization.

ADAM stacks multiple blocks sequentially.

The output of one block becomes the input to the next.

Increasing the number of layers increases model capacity and computation. However, more layers do not automatically produce better results, particularly when training data or compute is limited.

For the initial implementation, two blocks provide a manageable starting point for architecture verification and small experiments.

---

## 12. Output Projection and Vocabulary Logits

After the Transformer blocks, ADAM applies final layer normalization and a linear projection.

\[
\text{Logits} = X_{\text{final}}W+b
\]

The output shape is:

\[
[B,T,V]
\]

Each position produces \(V\) scores, one for every token in the vocabulary.

These scores are logits, not probabilities.

During training, the model compares the logits with the target tokens using cross-entropy loss.

\[
\mathcal{L}
=
-\frac{1}{N}
\sum_{i=1}^{N}
\log P(y_i \mid x_i)
\]

Here, \(N\) represents the number of token predictions included in the loss calculation.

Lower loss indicates that the model assigns higher probability to the observed targets on average. Validation loss is needed to assess generalization beyond the training examples.

---

## 13. Training and Autoregressive Generation

The model supports two related operations.

### Training

During training:

1. A batch of input token sequences is supplied.
2. The model computes logits for every position.
3. Target tokens are supplied separately.
4. Cross-entropy loss measures prediction error.
5. Backpropagation computes gradients.
6. An optimizer updates the parameters.

The dataset pipeline must construct correctly shifted input and target sequences. For example:

```text
Input:   h e l l
Target:  e l l o
```

The model learns to predict the next token at each position.

### Generation

During generation:

1. The model receives an initial context.
2. It computes the logits for the current context.
3. The final position's logits determine the next-token distribution.
4. A token is sampled from that distribution.
5. The generated token is appended to the context.
6. The process repeats.

The implementation limits each forward pass to the most recent `block_size` tokens.

Generation quality depends on the learned parameters and the sampling strategy. An untrained model will generally produce meaningless or near-random output.

---

## 14. Implementation and Testing

The Stage 3 implementation is located in:

```text
src/adam/transformer.py
tests/test_stage3.py
```

The implementation includes:

- `SelfAttentionHead`
- `MultiHeadAttention`
- `FeedForward`
- `TransformerBlock`
- `TransformerLanguageModel`

The tests should verify the following acceptance criteria.

### Output dimensions

For input shape `[B, T]`, the output logits must have shape `[B, T, V]`.

### Causal masking

Changing a future token must not change the outputs at earlier positions when the model is in evaluation mode.

### Finite gradients

A valid loss must support backpropagation and produce finite gradients for trainable parameters.

### Generation

Generation must append the requested number of tokens and keep generated token IDs within the vocabulary range.

Run the tests using:

```bash
uv run pytest -q tests/test_stage3.py
```

Then run the complete test suite:

```bash
uv run pytest -v
```

Passing these tests demonstrates that the checked behaviors work. It does not demonstrate that the model has learned useful language patterns.

---

## 15. Limitations of the Current Model

Stage 3 establishes the architecture, not the intelligence or conversational capability of ADAM.

The current implementation has several limitations:

- It is a character-level language model.
- It has not necessarily been trained on a substantial text corpus.
- It does not automatically follow natural-language instructions.
- It has no built-in retrieval system or external tools.
- It does not guarantee factual accuracy or reasoning ability.
- Its context window is limited by the configured block size.
- Its actual performance depends on the training process, data quality, and model capacity.

The model should therefore be treated as an educational and experimental Transformer implementation, rather than a replacement for a pretrained assistant.

---

## 16. Next Steps

After completing Stage 3, the recommended progression is:

**Stage 4 — Training and evaluation**

Train the Transformer, track training and validation loss, and compare its results with the Stage 2 bigram baseline.

**Stage 5 — Inference and experiments**

Generate text, investigate sampling settings, and evaluate outputs.

**Stage 6 — Instruction tuning**

Explore instruction-response datasets and fine-tuning methods to develop question-answering behavior.

**Stage 7 — Reasoning and alignment experiments**

Evaluate the model on controlled reasoning tasks and investigate methods for improving response quality.

These stages extend the project from architecture implementation toward a trained language model and, eventually, an instruction-following assistant.

---

## Conclusion

Stage 3 implements the central neural network architecture of ADAM: a decoder-only Transformer with token embeddings, learned positional embeddings, causal multi-head self-attention, feed-forward networks, residual connections, layer normalization, and vocabulary projection.

The key milestone is a verified forward pass that maps token IDs shaped `[batch, sequence]` to vocabulary logits shaped `[batch, sequence, vocabulary_size]`, while preserving causal masking.

This provides the foundation for the next stage: training ADAM and measuring its performance against the bigram baseline.
