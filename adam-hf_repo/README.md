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

ADAM is a small GPT-style language model built from scratch using PyTorch. It is trained on the Tiny Shakespeare dataset to learn text patterns and generate Shakespeare-like text.

## Model Architecture

- **Embedding dimension:** 128
- **Attention heads:** 8
- **Transformer layers:** 6
- **Dropout:** 0.1
- **Vocabulary size:** 1,256 tokens

## Tokenizer

ADAM uses a custom **Byte-Level BPE tokenizer** instead of character-level tokenization.

- Base vocabulary: 256 bytes
- BPE merges: 1,000
- Minimum merge frequency: 2
- Encoding: UTF-8

## How It Works

The model predicts the next token based on the tokens before it, generating text one token at a time.

## Intended Use

This project is for learning and experimenting with Transformer architectures, tokenization, and language-model training. Since it is trained on a small dataset, its generated text may be inconsistent or repetitive.

## Usage

To run the model, you need the trained PyTorch checkpoint, the matching BPE vocabulary and merge rules, and the original ADAM model implementation.

**Note:** This is an experimental language model, not a general-purpose chatbot.