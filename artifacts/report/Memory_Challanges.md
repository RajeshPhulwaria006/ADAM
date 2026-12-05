# ADAM GPT: Development Challenges and Lessons Learned

## Overview

ADAM is a GPT-style language model being built from scratch. The project
involves developing a custom byte-level Byte-Pair Encoding (BPE)
tokenizer, preparing text data, training a Transformer for next-token
prediction, and saving the model and tokenizer artifacts for later use.

This report records the practical challenges encountered during
tokenizer development and model training, especially memory exhaustion
in the local WSL environment and the decision to use Google Colab for
tokenizer training on larger corpora.

## 1. Custom Byte-Level BPE Tokenizer

The tokenizer starts with 256 base tokens, representing all possible
byte values. During training, it repeatedly counts adjacent token pairs
and merges the most frequent pair, adding a new token for each merge.

The implementation includes: - Pair-frequency counting and merge
application. - UTF-8 byte encoding and decoding. - Encoding text with
learned merge rules. - Saving the vocabulary, ordered merge rules, and
tokenizer configuration as JSON files. - Validation through
encode/decode round-trip tests.

### Challenges

**Repeated computation:** Each merge requires counting adjacent pairs
across the sequences and rebuilding sequences after applying the merge.
Repeating this process thousands of times makes training expensive as
the corpus grows.

**Python memory overhead:** The implementation represents sequences as
Python lists of integer token IDs. These lists can use considerably more
memory than the original text or a compact numeric array.

**Encoding performance:** The current `encode()` implementation
repeatedly scans token sequences to find applicable merges. Encoding a
large corpus in one operation can therefore take substantial time and
create large temporary objects.

**GPU limitations:** Moving parts of the implementation to PyTorch
tensors does not automatically make the whole BPE algorithm fast or
memory-efficient. Pair counting, sequence updates, host-device
synchronization, and storage of all sequences can still be bottlenecks.

## 2. Vocabulary Size and Merge Experiments

The tokenizer was tested with 3,000 merge operations. Starting from 256
byte tokens, this produced a vocabulary of 3,256 tokens.

The training log showed the selected pair frequency decreasing from
64,725 at the first merge to 69 at merge 3,000. Learned tokens included
common fragments, words, spaces, punctuation, and longer text patterns.

This confirmed that the implementation could learn merges, but merge
logs alone do not establish tokenizer quality. Further evaluation should
include: - Encode/decode round-trip correctness, including Unicode. -
Tokens per 1,000 characters or bytes per token. - Compression compared
with the original byte representation. - Validation loss and
generated-text quality after training the language model. - Comparisons
between vocabulary sizes using the same corpus and comparable model
settings.

A larger vocabulary is not automatically better: it can shorten token
sequences, but it also increases the number of token embeddings and
output classes the model must handle.

## 3. Wikipedia Corpus Preparation

A Hugging Face Datasets load returned approximately 6.4 million English
Wikipedia articles, with fields including `id`, `url`, `title`, and
`text`.

The intended workflow is to clean article text, preserve useful titles
and document boundaries, create training and validation splits, and use
the training corpus to learn BPE merges. Validation text should not be
used to train the tokenizer if it is being reserved for evaluation.

The full corpus is much larger than the original Tiny Shakespeare
experiment. Article count alone is not enough to estimate runtime; total
characters or UTF-8 bytes, article lengths, and implementation details
also matter.

Before scaling to the complete corpus, a representative subset should be
used to benchmark runtime and peak memory. The current implementation
should not be assumed to scale linearly.

## 4. Training the Tokenizer in Google Colab

The tokenizer training workload was moved toward Google Colab because
local WSL runs encountered memory exhaustion. Colab provides access to a
separately provisioned runtime and may offer a GPU, depending on
availability and account limits.

The plan is to train the tokenizer in Colab, save its artifacts to
Google Drive, and then reuse those artifacts when training ADAM's
Transformer.

Expected tokenizer artifacts: - `bpe_vocab.json` - `bpe_merges.json` -
`bpe_tokenizer_config.json` - Training metadata describing the corpus
and configuration

**Important:** using a Colab GPU is not, by itself, a guarantee of fast
BPE training. The implementation must actually use GPU operations, and
its memory usage still needs to be controlled. For large-scale training,
incremental pair-count updates or a specialized optimized BPE trainer
may be necessary.

## 5. Local WSL Out-of-Memory Failure

During local development, a Python process stopped without a Python
traceback while running in WSL. The Linux kernel log confirmed that the
OOM killer terminated Python processes.

The captured logs included: - An earlier Python process with
approximately 630 MiB of resident memory. - Another Python process with
approximately 1.32 GiB of resident memory. - WSL reporting around 2.79
GiB total memory in `/proc/meminfo` at the time of a later diagnostic.

These records confirm that memory exhaustion occurred. They do not, by
themselves, prove which exact line caused each kill.

### Likely contributors

The corpus file was reported to be approximately 48 MB. Although that
may appear small, the training script reads the whole file into a Python
string, creates training and validation substrings, encodes each split
into Python token-ID lists, and then creates PyTorch tensors.

The tokenizer's list-based representation and temporary allocations can
use much more memory than the source text. The repeated BPE scans also
increase computation time. Other processes and WSL itself require memory
too.

### Key lesson

A small text file on disk does not imply a small in-memory workload.
Representation overhead and simultaneous copies of data can dominate RAM
usage.

The practical response is to avoid rerunning full workloads blindly,
measure peak memory, process text in manageable chunks, use compact
token-ID storage, and cache encoded data when appropriate.

## 6. Tokenization and Transformer Training Are Separate Stages

The ADAM training script loads an already-trained BPE tokenizer from
JSON artifacts. It then reads the corpus, splits the text sequentially
into training and validation portions, tokenizes both portions, and
trains a Transformer language model to predict the next token.

The script's default model configuration includes: - Embedding
dimension: 128 - Attention heads: 8 - Transformer layers: 12 - Dropout:
0.1 - Context length: 32 - Batch size: 8 - Training steps: 500

These are script defaults, not a guarantee that every run used those
settings.

The script does **not** train the BPE tokenizer: its `--num-merges`
argument is recorded in configuration metadata, but the script loads the
existing vocabulary and merge rules rather than calling
`tokenizer.train()`.

This distinction matters when diagnosing memory use. The local crash
could have occurred during whole-file loading, tokenization, tensor
creation, or another operation. The kernel log confirms an OOM kill, but
does not identify the exact line.

### Further model-training considerations

-   Tokenize data in chunks and avoid keeping redundant representations
    in memory.
-   Save token IDs in a compact format so they do not need to be
    re-encoded for every training run.
-   Ensure chunk boundaries preserve consistent tokenizer behavior.
-   Use checkpoints to avoid losing progress.
-   Confirm that model inputs and targets are on the same device as the
    model.
-   Evaluate both training and validation loss and inspect generated
    samples.
-   Keep tokenizer vocabulary, merge rules, and model configuration
    versioned together.

## 7. Current Lessons and Next Steps

1.  **Train the tokenizer on Colab for larger corpora.** This avoids
    placing the full tokenizer workload on the resource-constrained
    local WSL environment, though Colab memory and runtime limits still
    apply.
2.  **Benchmark before scaling.** Measure corpus bytes, runtime, peak
    RAM, and token counts on a representative subset.
3.  **Optimize BPE training.** Reduce full-corpus recounting and
    rebuilding, or evaluate a specialized BPE trainer if scale is the
    priority.
4.  **Avoid whole-corpus Python lists.** Use chunked processing and
    compact arrays or tensors where appropriate.
5.  **Persist artifacts.** Save vocabulary, ordered merges,
    configuration, metadata, and tokenized data to Google Drive or
    another reliable storage location.
6.  **Validate correctness.** Test round trips across punctuation,
    newlines, numbers, and Unicode before model training.
7.  **Evaluate model quality separately.** A tokenizer that trains
    successfully does not guarantee coherent GPT output; model quality
    depends on data, architecture, training duration, and optimization.
8.  **Use local WSL for development and small tests.** Reserve large
    corpus processing for a suitably provisioned environment.

## Conclusion

Building ADAM has exposed challenges across the full language-model
pipeline: tokenizer algorithm performance, vocabulary design, corpus
preparation, memory representation, GPU utilization, and Transformer
training. The most concrete failure so far was an OOM kill in WSL,
confirmed by the Linux kernel logs.

The resulting workflow is to develop and debug locally on small samples,
train the tokenizer on Google Colab for larger datasets, save reusable
tokenizer artifacts to Drive, and then train and evaluate ADAM's
Transformer with memory-aware data loading. The next major engineering
priority is making BPE training and corpus encoding efficient enough to
scale reliably.
