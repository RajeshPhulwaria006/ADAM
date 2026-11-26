# Stage 2 — Batches and Next-Token Prediction

## 1. Why Does Stage 2 Exist?

A language model learns by predicting what comes next in a sequence.

Before building a Transformer, ADAM needs a way to:
- Prepare training examples from token IDs.
- Teach a model to predict the next token.
- Measure how accurate its predictions are.
- Verify that learning works before adding architectural complexity.

Stage 2 establishes this training foundation using a simple **bigram language model**.

## 2. What Is Next-Token Prediction?

Consider the sentence:

`The cat sat on the mat`

For training, the sequence is shifted by one position:

| Input | Target |
|---|---|
| The | cat |
| cat | sat |
| sat | on |
| on | the |
| the | mat |

The input is what the model receives; the target is what it should predict.

ADAM currently uses character-level tokenization, so actual training sequences contain character IDs rather than whole words.

## 3. What Is a Batch?

A batch is a small collection of training examples processed together.

Instead of training on the entire text at once, ADAM samples fixed-length chunks from the encoded dataset.

For example, if the token sequence is:

`[10, 20, 30, 40, 50]`

A chunk of length three could be:

```text
Input:  [10, 20, 30]
Target: [20, 30, 40]
```

Each input token has a corresponding target one position ahead.

### Why use batches?

- **Memory efficiency:** Process a manageable amount of data at a time.
- **Faster computation:** Process multiple examples together.
- **Repeated learning:** Sample different sections of the training text over multiple steps.

In ADAM, `batching.py` loads token IDs and creates these input-target pairs.

## 4. What Is a Bigram Model?

A bigram model predicts the next token using only the current token.

For example, after seeing `c`, it learns which character is likely to follow it, based on patterns in the training data.

The name *bigram* refers to a pair of consecutive tokens: the current token and the next token.

### What kind of model is it?

ADAM's baseline is a small **neural language model** implemented in PyTorch. It uses an embedding table to map each current token ID to a set of scores for all possible next tokens.

These scores are called logits. The model learns their values during training.

### Why start with a bigram model?

- It is simple enough to understand and debug.
- It provides a working example of next-token prediction.
- It lets us test batches, loss calculation, and parameter updates independently of a Transformer.
- It provides a baseline against which a more advanced model can be compared.

### What are its limitations?

The model considers only the current token when predicting the next one. It cannot directly use a longer history to resolve context.

A Transformer can use a wider preceding context, allowing it to learn more complex patterns.

**The bigram model is a learning baseline, not the final ADAM architecture.**

## 5. What Is Cross-Entropy Loss?

The model produces scores for possible next tokens. Cross-entropy loss measures how well those scores support the correct target.

- Lower loss generally means better next-token predictions on the evaluated examples.
- Higher loss means the model is assigning insufficient probability to the correct answers.
- A finite loss confirms that the calculation produced a valid numerical result.

The loss is used to guide the model's learning.

## 6. How Does the Model Learn?

Training follows four steps:

1. **Forward pass:** The model predicts next-token scores.
2. **Loss calculation:** Compare predictions against the correct targets.
3. **Backpropagation:** Calculate how the model's parameters contributed to the error.
4. **Optimizer update:** Adjust those parameters to reduce future errors.

Repeating these steps helps the model learn patterns from the training text.

## 7. What Does Stage 2 Implement?

| File | Purpose |
|---|---|
| `src/adam/batching.py` | Loads encoded token IDs and samples input-target batches. |
| `src/adam/bigram.py` | Implements the baseline neural bigram model and cross-entropy loss. |
| `tests/test_stage2.py` | Checks batch shifting, input validation, loss, and gradients. |
| `stage2_demo.py` | Connects the dataset, model, and optimizer in a runnable demonstration. |

## 8. How Do We Verify Success?

Run the tests:

```bash
uv run pytest -v
```

Then run the demonstration:

```bash
uv run python stage2_demo.py
```

The Stage 2 checkpoint is reached when:
- Input and target batches have the expected shapes.
- Targets are shifted correctly.
- The model produces finite cross-entropy loss.
- Backpropagation produces finite gradients.
- The demonstration completes successfully.

A decreasing training loss is encouraging, but it does not by itself prove that the model generalizes well.

## 9. Common Questions

**Q: Why not build the Transformer immediately?**

A: Debugging data preparation, training, and attention simultaneously makes problems harder to isolate. The bigram model verifies the basic training pipeline first.

**Q: Is a bigram model a Transformer?**

A: No. This baseline has no attention mechanism or Transformer decoder blocks.

**Q: Does the model memorize the next token?**

A: It learns statistical patterns from training examples. It does not simply store a guaranteed answer for every input.

**Q: Why do inputs and targets have the same length?**

A: Each input position predicts one next token, so every position has a corresponding target.

**Q: What does a finite loss prove?**

A: It confirms that the loss calculation is numerically valid for that batch. It does not prove that the model is accurate or well-trained.

**Q: Why keep the bigram model after Stage 2?**

A: It provides a simple reference point for evaluating whether the later Transformer learns more useful patterns.

## 10. What Comes Next?

**Stage 3 — Transformer Architecture**

ADAM will move beyond current-token-only prediction by introducing token embeddings, positional information, causal self-attention, and Transformer decoder blocks.

The bigram model will remain available as the baseline for future comparisons.

---

**Stage 2 objective:** Build and verify a complete, minimal next-token training pipeline before introducing the Transformer.
