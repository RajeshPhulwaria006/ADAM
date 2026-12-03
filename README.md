<div align="center">
    
<h1>ADAM-GPT</h1>
<h2>Artificially Designed Autonomous Mind</h2>
<p><b>Building a GPT-style language model from the ground up using PyTorch, tokenization, and a transparent training pipeline.</b></p>

[![Hugging Face](https://img.shields.io/badge/🤗-HuggingFace-yellow)](https://huggingface.co/Rajesh15phulwaria/adam-gpt1.5M)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-TinyShakespeare-green)](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)

</div>

---

**ADAM-GPT** is a from-scratch, PyTorch-based GPT-style language model for exploring Transformer architecture and autoregressive text generation.

- **Architecture:** Decoder-only Transformer with causal multi-head self-attention, positional embeddings, feed-forward networks, residual connections, and LayerNorm.
- **Model Parameters:** 2.70M parameters · 12 Transformer layers · 8 attention heads · 128 embedding dimensions.
- **Training Configuration:** Tiny Shakespeare corpus · Word-and-punctuation tokenization · Context length: 32 tokens · Dropout: 0.1.
- **Training & Generation:** AdamW optimizer, cross-entropy loss, gradient clipping, train/validation split, and autoregressive next-token prediction.

>**Project status:** Transformer implementation and initial training completed. ADAM-GPT supports autoregressive next-token prediction using a custom PyTorch Transformer, trained on the Tiny Shakespeare corpus. Next steps include systematic evaluation, training improvements, and controlled experiments.

---

## Table of Contents

- [Vision](#-vision)
- [Project Objectives](#-project-objectives)
- [System Architecture](#-system-architecture)
- [Current Project Structure](#project-structure)
- [Implementation Pipeline](#-implementation-pipeline)
- [Technology Stack](#-technology-stack)
- [Getting Started](#-getting-started)
- [Dataset and Preprocessing](#-dataset-and-preprocessing)
- [Testing and Validation](#-testing-and-validation)
- [Development Roadmap](#-development-roadmap)
- [Research Direction](#-research-direction)
- [Author](#-author)

---

## Vision

ADAM-GPT is an attempt to understand the complete lifecycle of an autoregressive language model by implementing its components incrementally.

The project follows a simple principle:

**Understand the mathematics. Implement the mechanism. Validate the behavior. Scale the experiment.**

The initial experiments use the Tiny Shakespeare corpus as a manageable environment for learning language modeling. The architecture and training pipeline can later be extended to larger datasets and more sophisticated model configurations.

## Project Objectives

- Build a tokenizer and a reproducible text-processing pipeline.
- Understand vocabulary construction and token-to-integer mapping.
- Prepare training and validation datasets for next-token prediction.
- Implement token and positional embeddings.
- Build causal self-attention and multi-head attention.
- Assemble Transformer decoder blocks.
- Train a GPT-style model using PyTorch.
- Evaluate training behavior using loss and validation metrics.
- Generate text autoregressively from a learned probability distribution.
- Investigate model behavior through controlled experiments and ablations.

## System Architecture

The intended end-to-end workflow is:

```mermaid
flowchart TD
    A["Raw Text Corpus"] --> B["Text Cleaning & Preprocessing"]
    B --> C["Vocabulary Construction"]
    C --> D["Tokenizer"]
    D --> E["Token ID Sequence"]
    E --> F["Train / Validation Split"]
    F --> G["Batch Generation"]
    G --> H["Token Embeddings"]
    H --> I["Rotary Positional Embeddings"]
    I --> J["Transformer Decoder Blocks"]
    J --> K["Language Modeling Head"]
    K --> L["Next-Token Logits"]
    L --> M["Cross-Entropy Loss"]
    M --> N["Backpropagation & Optimizer"]
    N --> J
    K --> O["Autoregressive Text Generation"]
```

*This diagram represents the target architecture, not a claim that every component is already implemented.*

### How the pipeline works

1. **Corpus preparation:** Load the source text and prepare it for processing.
2. **Tokenization:** Convert text into discrete token IDs using a vocabulary.
3. **Dataset preparation:** Encode the corpus and separate data for training and validation.
4. **Batching:** Create input sequences and shifted targets for next-token prediction.
5. **Transformer model:** Process token and positional representations using causal self-attention and feed-forward layers.
6. **Training:** Minimize next-token prediction loss using backpropagation and an optimizer.
7. **Generation:** Predict one token at a time, append it to the context, and repeat.

## Project Structure

```text
├── 📁 adam-hf_repo
│   ├── 📁 bpe_tokenizer
│   │   ├── ⚙️ bpe_merges.json
│   │   ├── ⚙️ bpe_tokenizer_config.json
│   │   └── ⚙️ bpe_vocab.json
│   ├── 📁 model
│   │   ├── 🐍 __init__.py
│   │   └── 🐍 model.py
│   ├── 📝 README.md
│   ├── 📄 bpe_trained_md-v2.pt
│   ├── 📄 bpe_trained_md.pt
│   └── 🐍 inference.py
├── 📁 artifacts
│   ├── 📁 RoPE
│   │   ├── 📝 README.md
│   │   └── 🐍 rope.py
│   └── 📁 report
│       └── 📕 tokenizer_report.pdf
├── 📁 src
│   ├── 📁 adam
│   │   ├── 🐍 __init__.py
│   │   ├── 🐍 batching.py
│   │   ├── 🐍 bigram.py
│   │   ├── 🐍 dataset.py
│   │   ├── 🐍 rope.py
│   │   ├── 🐍 tokenizer.py
│   │   └── 🐍 transformer.py
│   ├── 📁 checkpoints
│   ├── 📁 data
│   │   ├── 📁 processed
│   │   └── 📁 raw_data
│   │       └── 📄 tinyshakespeare.txt
│   └── 📁 scripts
│       ├── 🐍 Tinyshakespear_dataTraining.py
│       ├── 🐍 stage1_demo.py
│       ├── 🐍 stage2_demo.py
│       ├── 🐍 stage3_demo.py
│       └── 🐍 train_bpe.py
├── 📁 tests
│   ├── 🐍 test_rope.py
│   ├── 🐍 test_stage2.py
│   ├── 🐍 test_stage3.py
│   └── 🐍 test_tokenizer.py
├── ⚙️ .gitignore
├── 📝 README.md
├── 🐍 bpe_train-data.py
├── 📄 main.ipynb
├── ⚙️ pyproject.toml
└── 📄 uv.lock
```

## Implementation Pipeline

### Stage 1 — Data and tokenization

The initial stage establishes a reliable path from raw text to numerical input.

- Load the Tiny Shakespeare corpus.
- Construct a vocabulary.
- Encode text as integer token IDs.
- Decode token IDs back into text.
- Save processed data and vocabulary metadata.
- Test basic tokenizer invariants.

### Stage 2 — Dataset and batching

The next stage prepares examples for causal language modeling.

Given a sequence of token IDs:

```text
Input:  [12, 45, 78, 23]
Target: [45, 78, 23, 91]
```

Each target token is shifted one position ahead of its corresponding input. The model learns to predict the next token using only the preceding context.

### Stage 3 — Transformer implementation

The planned model components include:

- Token embeddings
- Positional embeddings
- Causal self-attention
- Multi-head attention
- Feed-forward networks
- Residual connections and layer normalization
- Transformer decoder blocks
- Vocabulary projection head

### Stage 4 — Training and evaluation

The training system will progressively include:

- Mini-batch sampling
- Cross-entropy loss
- Gradient computation and optimizer updates
- Training and validation loss tracking
- Checkpoint saving and loading
- Text-generation evaluation

### Stage 5 — Inference and experimentation

Once training works end to end, the project will explore generation settings, context length, model depth, embedding dimensions, and other architectural choices.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| PyTorch | Tensor operations, neural networks, and training |
| NumPy | Numerical and data-processing utilities |
| uv | Dependency and environment management |
| pytest | Automated testing |
| Git and GitHub | Version control and project tracking |

The model is intended to be implemented directly rather than relying on a pretrained GPT model as its core language-modeling engine.

## Getting Started

### Requirements

- Python 3.14 or a compatible version supported by the selected dependencies
- [uv](https://docs.astral.sh/uv/)
- Git
- Sufficient memory and disk space for the dataset and experiments

A GPU is not required for the initial tokenizer and dataset stages. Training larger models may require GPU acceleration or a cloud notebook.

### 1. Clone the repository

```bash
git clone https://github.com/RajeshPhulwaria006/ADAM.git
cd ADAM
```

### 2. Set up the environment

```bash
uv sync
```

This installs the project dependencies and synchronizes the environment with `uv.lock`.

### 3. Run the tests

```bash
uv run pytest -v
```

## Dataset and Preprocessing

The initial corpus is **Tiny Shakespeare**, a compact text dataset commonly used for character-level language-modeling experiments.

The processed dataset currently includes:

- `train.bin` — encoded training sequence
- `val.bin` — encoded validation sequence
- `vocab.json` — vocabulary mapping
- `metadata.json` — dataset and preprocessing metadata

These files form the bridge between raw text and numerical model inputs.

Before training, the preprocessing pipeline should be checked for consistent vocabulary mappings, valid token IDs, and a non-overlapping train/validation split.

## Testing and Validation

Correctness is established incrementally, before scaling model complexity.

Planned validation checks include:

- Tokenizer encode/decode consistency
- Unknown-token and invalid-input handling
- Dataset dimensions and data types
- Input-target alignment for next-token prediction
- Causal masking that prevents access to future tokens
- Finite training and validation losses
- Successful checkpoint reloads
- Reproducible experiments using controlled random seeds

Model quality should be assessed with held-out loss and carefully designed experiments rather than training loss alone.

## Research Direction

ADAM-GPT is intended to grow beyond a basic implementation into an experimental platform for studying language-model behavior.

Potential research directions include:

- Effects of model depth and context length
- Attention mechanisms and positional representations
- Training stability and gradient behavior
- Parameter count versus model performance
- Dataset quality and generalization
- Sampling strategies and generation quality

Experiments will be documented with configurations, metrics, and reproducible procedures wherever possible.

## 📚 References & Research Papers

ADAM-GPT's architecture and implementation are informed by the following foundational research papers:

1. **Attention Is All You Need (2017)** — Vaswani et al.  
   Introduces the Transformer architecture, multi-head attention, and positional encoding.  
   [Read paper](https://arxiv.org/abs/1706.03762)

2. **Improving Language Understanding by Generative Pre-Training (2018)** — Radford et al.  
   Introduces GPT-style generative pretraining using a Transformer decoder and autoregressive language modeling.  
   [Read paper](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)

3. **Language Models are Unsupervised Multitask Learners (2019)** — Radford et al.  
   Presents GPT-2 and explores scaling autoregressive language models for text generation.  
   [Read paper](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)

4. **Layer Normalization (2016)** — Ba, Kiros, and Hinton.  
   Provides the theoretical foundation for LayerNorm, used in Transformer blocks.  
   [Read paper](https://arxiv.org/abs/1607.06450)

5. **RoFormer: Enhanced Transformer with Rotary Position Embedding(2024)** — Su, J., et al.
   ADAM includes an experimental implementation of Rotary Positional Embedding (RoPE), a positional encoding technique that incorporates token-position information by rotating query and key representations in self-attention.
   [Read paper](https://arxiv.org/abs/2104.09864)

### Implementation Note

ADAM-GPT is an independent PyTorch implementation inspired by the foundational ideas in Transformer and GPT research. It is not a pretrained GPT model or a reproduction of the complete original GPT/GPT-2 implementations.

The current implementation uses a decoder-only Transformer with causal self-attention, token and positional embeddings, feed-forward networks, residual connections, and LayerNorm.

**Note:** BERT is not a direct architectural reference for the current implementation because it uses a bidirectional encoder architecture rather than a causal, autoregressive decoder.

## Author

**Rajesh Phulwaria**

BCA student interested in AI/ML engineering, deep learning, and language-model research.

- GitHub: [@RajeshPhulwaria006](https://github.com/RajeshPhulwaria006)
- LinkedIn: [Rajesh Phulwaria](https://www.linkedin.com/in/rajesh-phulwaria-b61093315/)
- Portfolio: [rajeshphulwaria-portfolio.netlify.app](https://rajeshphulwaria-portfolio.netlify.app/)

---

*ADAM-GPT — built to understand language models from the inside out.*
