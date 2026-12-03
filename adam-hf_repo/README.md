---
license: cc-by-3.0
library_name: pytorch
tags:
  - gpt
  - transformer
  - pytorch
  - byte-level-bpe
  - tiny-shakespeare
  - text-generation
---

# ADAM GPT

**ADAM (Artificially Designed Autonomous Mind)** is an experimental GPT-style language model built from scratch using PyTorch. It is trained on the Tiny Shakespeare dataset to learn token patterns and generate Shakespeare-inspired text.

This project explores the implementation of Transformer architectures, byte-level BPE tokenization, and autoregressive language modeling.

## Model Architecture

| Configuration | Value |
|---|---|
| Architecture | GPT-style Transformer |
| Framework | PyTorch |
| Embedding dimension | 128 |
| Attention heads | 8 |
| Transformer layers | 12 |
| Head dimension | 16 |
| Dropout | 0.1 |
| Vocabulary size | 1,256 tokens |
| Feed-forward hidden dimension | 512 |
| Total parameters | Approximately 2.70M |
| Training dataset | Tiny Shakespeare |
| Objective | Next-token prediction |

**Parameter count note:** The approximately 2.70M parameter estimate is based on the inspected checkpoint's state dictionary, including 12 Transformer blocks. The exact count -- 2.698 million parameters.

## Tokenizer

ADAM uses a custom **byte-level Byte Pair Encoding (BPE)** tokenizer.

- Encoding: UTF-8
- Base vocabulary: 256 byte values
- BPE merges: 1,000
- Minimum merge frequency: 2
- Final vocabulary size: 1,256 tokens

The tokenizer converts text into subword tokens, allowing the model to process text more efficiently than character-level tokenization.

The matching tokenizer vocabulary and merge rules must be used during inference.

## Training Data

ADAM is trained on the Tiny Shakespeare corpus.

- Training objective: Autoregressive language modeling
- Prediction task: Predict the next token from preceding tokens
- Generation: Autoregressive sampling, one token at a time

The model learns statistical patterns from its training corpus rather than retrieving information from a database.

## How It Works

ADAM processes token IDs through token embeddings and stacked Transformer blocks. Multi-head self-attention helps the model learn relationships between tokens, while feed-forward layers transform the resulting representations.

The final language-model head produces logits over the vocabulary. These logits are converted into a probability distribution to predict the next token.

Generation repeats this process, appending each predicted token to the context.

## Usage

To run ADAM, you need:

1. The trained PyTorch checkpoint.
2. The matching BPE vocabulary and merge rules.
3. The original model implementation with the same architecture configuration.

**Important:** The model architecture used during inference must match the checkpoint. In particular, the checkpoint contains 12 Transformer blocks, 8 attention heads, an embedding dimension of 128, and a vocabulary size of 1,256.

## Limitations

ADAM is an experimental, small-scale language model trained on a limited literary dataset.

- Generated text may be incoherent, grammatically incorrect, or repetitive.
- It is not designed for factual question answering or general-purpose conversation.
- Its learned patterns primarily reflect the training corpus.
- Its performance should not be compared directly with large pretrained language models without accounting for differences in data, compute, and evaluation methods.

## Intended Use

ADAM is intended for educational purposes and experimentation with:

- GPT-style Transformer implementation
- Multi-head self-attention
- Byte-level BPE tokenization
- Autoregressive text generation
- Small-scale language-model training and evaluation

## Project Status

ADAM is an ongoing experiment in building and improving a GPT-style language model from scratch. Future work may explore positional encoding methods, attention optimizations, training improvements, and systematic evaluation.

