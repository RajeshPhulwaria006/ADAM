
"""
ADAM-GPT: Byte-Level BPE Tokenizer Training Pipeline

Outputs:
    artifacts/bpe/vocab.json
    artifacts/bpe/merges.json
    artifacts/bpe/tokenizer_config.json
    artifacts/bpe/train.bin       (optional)
    artifacts/bpe/val.bin         (optional)

Usage:
    python scripts/train_bpe.py --input data/tinyshakespeare.txt
    python scripts/train_bpe.py --input data/tinyshakespeare.txt --num-merges 1000
    python scripts/train_bpe.py --input data/tinyshakespeare.txt --encode-dataset

Dependency:
    pip install numpy  # only required for binary datasets
"""

import argparse
import json
import numpy as np
from collections import Counter
from pathlib import Path

from adam.tokenizer import BPETokenizer

parser = argparse.ArgumentParser()

parser.add_argument(
    "--input",
    default="src/data/raw_data/tinyshakespeare.txt",
)

parser.add_argument(
    "--output-dir",
    default="artifacts/bpe",
)

parser.add_argument(
    "--num-merges",
    type=int,
    default=1000,
)

parser.add_argument(
    "--min-frequency",
    type=int,
    default=2,
)

parser.add_argument(
    "--val-ratio",
    type=float,
    default=0.1,
)

parser.add_argument(
    "--encode-dataset",
    action="store_true",
    help="Also generate train.bin and val.bin.",
)

def find_corpus(path):
    path = Path(path).expanduser()

    if path.is_file():
        return path.resolve()

    # Search common ADAM repository locations.
    root = Path(__file__).resolve().parent.parent

    candidates = [
        root / path,
        root / "src" / "data" / "raw_data" / "tinyshakespeare.txt",
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    raise FileNotFoundError(
        f"Cannot find corpus: {path}\n"
        "Pass the correct file using --input."
    )

args = parser.parse_args()

if args.num_merges < 0:
    parser.error("--num-merges must be >= 0")

if args.min_frequency < 1:
    parser.error("--min-frequency must be >= 1")

if not 0 < args.val_ratio < 1:
    parser.error("--val-ratio must be between 0 and 1")

if args.encode_dataset and np is None:
    parser.error(
        "Install NumPy first: pip install numpy"
    )

input_path = find_corpus(args.input)
output_dir = Path(args.output_dir)

text = input_path.read_text(encoding="utf-8")

if len(text) < 2:
    parser.error("Corpus must contain at least two characters.")

# Split before training to avoid validation-data leakage.
split_index = int(len(text) * (1 - args.val_ratio))

train_text = text[:split_index]
val_text = text[split_index:]

print(f"Corpus: {input_path}")
print(f"Characters: {len(text):,}")
print(f"Training characters: {len(train_text):,}")
print(f"Validation characters: {len(val_text):,}")
print(f"Requested merges: {args.num_merges}")

tokenizer = BPETokenizer()

# Learn merges only from the training split.
tokenizer.train(
    [train_text],
    num_merges=args.num_merges,
    min_frequency=args.min_frequency,
)

# Verify lossless encode/decode.
test_samples = [
    "",
    "Hello, ADAM!",
    "To be, or not to be.",
    train_text[:5000],
    val_text[:5000],
]

for sample in test_samples:
    assert tokenizer.decode(tokenizer.encode(sample)) == sample

print("Encode/decode tests: PASSED")

config = {
    "source_file": input_path.name,
    "training_characters": len(train_text),
    "validation_characters": len(val_text),
    "validation_ratio": args.val_ratio,
    "min_frequency": args.min_frequency,
    "split_method": "contiguous_text_split_before_training",
}

tokenizer.save(output_dir, config)

if args.encode_dataset:
    train_ids = tokenizer.encode(train_text)
    val_ids = tokenizer.encode(val_text)

    # uint32 supports the entire configured vocabulary range.
    np.asarray(train_ids, dtype=np.uint32).tofile(
        output_dir / "train.bin"
    )

    np.asarray(val_ids, dtype=np.uint32).tofile(
        output_dir / "val.bin"
    )

    print(f"Training tokens: {len(train_ids):,}")
    print(f"Validation tokens: {len(val_ids):,}")
    print("Binary format: uint32")

print("\nArtifacts generated:")
for filename in [
    "bpe_vocab.json",
    "bpe_merges.json",
    "bpe_tokenizer_config.json",
]:
    print(f"  {output_dir / filename}")

if args.encode_dataset:
    print(f"  {output_dir / 'train.bin'}")
    print(f"  {output_dir / 'val.bin'}")

print(f"\nVocabulary size: {len(tokenizer.vocab)}")

