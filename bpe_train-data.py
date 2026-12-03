"""Train and evaluate ADAM's Transformer on Tiny Shakespeare using custom BPE.

The tokenizer is trained on training text only. Both splits use the
same learned BPE vocabulary and merge rules.
"""
from __future__ import annotations

import argparse
import json
import torch
from pathlib import Path

from adam.transformer import TransformerLanguageModel
from adam.tokenizer import BPETokenizer  # Adjust to your actual module path


ROOT = Path(__file__).resolve().parent
DEFAULT_CORPUS = ROOT / "src" / "data" / "raw_data" / "tinyshakespeare.txt"
DEFAULT_TOKENIZER_DIR = ROOT / "src" / "checkpoints" / "bpe_tokenizer"


def load_bpe_tokenizer(tokenizer_dir: Path) -> BPETokenizer:
    """Restore a trained BPETokenizer from its saved JSON artifacts."""

    vocab_path = tokenizer_dir / "bpe_vocab.json"
    merges_path = tokenizer_dir / "bpe_merges.json"
    config_path = tokenizer_dir / "bpe_tokenizer_config.json"

    for path in (vocab_path, merges_path, config_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing tokenizer artifact: {path}")

    vocab_data = json.loads(vocab_path.read_text(encoding="utf-8"))
    merges_data = json.loads(merges_path.read_text(encoding="utf-8"))
    config = json.loads(config_path.read_text(encoding="utf-8"))

    tokenizer = BPETokenizer()

    # Restore token IDs and exact byte sequences.
    tokenizer.vocab = {
        int(token_id): bytes.fromhex(entry["bytes_hex"])
        for token_id, entry in vocab_data.items()
    }

    # Restore merge rules: (left token ID, right token ID) -> new token ID.
    tokenizer.merges = {
        (int(entry["left"]), int(entry["right"])):
        int(entry["token_id"])
        for entry in merges_data
    }

    # Validate the restored tokenizer before training the model.
    if not tokenizer.vocab:
        raise ValueError("The saved BPE vocabulary is empty.")

    expected_size = config.get("vocab_size")
    if expected_size is not None and len(tokenizer.vocab) != expected_size:
        raise ValueError(
            f"Vocabulary mismatch: config={expected_size}, "
            f"loaded={len(tokenizer.vocab)}"
        )

    if set(tokenizer.vocab) != set(range(len(tokenizer.vocab))):
        raise ValueError("BPE token IDs must be contiguous from 0.")

    print(f"Loaded BPE vocabulary: {len(tokenizer.vocab):,}")
    print(f"Loaded BPE merges: {len(tokenizer.merges):,}")

    return tokenizer


def load_corpus(
        corpus_path: Path,
        tokenizer: BPETokenizer,
    ) -> tuple[torch.Tensor, torch.Tensor]:
    """Split text and encode it using the saved tokenizer."""

    if not corpus_path.is_file():
        raise FileNotFoundError(f"Corpus not found: {corpus_path}")

    text = corpus_path.read_text(encoding="utf-8")

    if len(text) < 100:
        raise ValueError("Corpus is too small.")

    # Preserve the existing 90/10 sequential split.
    split_at = int(len(text) * 0.9)
    train_text = text[:split_at]
    val_text = text[split_at:]

    # No tokenizer training occurs here.
    train_ids = torch.tensor(tokenizer.encode(train_text), dtype=torch.long)
    val_ids = torch.tensor(tokenizer.encode(val_text), dtype=torch.long)

    return train_ids, val_ids


def sample_batch(data, batch_size, block_size, device):
    if data.numel() <= block_size:
        raise ValueError("Dataset is too small for block_size.")

    starts = torch.randint(0, data.numel() - block_size, (batch_size,))

    x = torch.stack(
        [data[s:s + block_size] for s in starts]
    )
    y = torch.stack(
        [data[s + 1:s + block_size + 1] for s in starts]
    )

    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(
    model,
    train_ids,
    val_ids,
    batch_size,
    block_size,
    device,
    batches=8,
):
    """Estimate mean training and validation loss."""

    model.eval()
    results = {}

    for name, data in (
        ("train", train_ids),
        ("val", val_ids),
    ):
        losses = []

        for _ in range(batches):
            x, y = sample_batch(
                data,
                batch_size,
                block_size,
                device,
            )
            _, loss = model(x, y)
            losses.append(loss.item())

        results[name] = sum(losses) / len(losses)

    model.train()
    return results


parser = argparse.ArgumentParser(description=__doc__)

parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
parser.add_argument("--steps", type=int, default=500)
parser.add_argument("--batch-size", type=int, default=8)
parser.add_argument("--block-size", type=int, default=32)
parser.add_argument("--num-merges", type=int, default=1000)
parser.add_argument("--min-frequency", type=int, default=2)
parser.add_argument("--eval-interval", type=int, default=50)
parser.add_argument(
    "--device",
    choices=("cpu", "cuda"),
    default="cpu",
)
parser.add_argument(
    "--tokenizer-dir",
    type=Path,
    default=DEFAULT_TOKENIZER_DIR,
)

args = parser.parse_args()

if (
    args.steps < 1
    or args.batch_size < 1
    or args.block_size < 2
    or args.num_merges < 0
    or args.min_frequency < 1
    or args.eval_interval < 1
):
    parser.error("Invalid training configuration.")

if args.device == "cuda" and not torch.cuda.is_available():
    parser.error("CUDA was requested but is not available.")

torch.manual_seed(42)
device = torch.device(args.device)

# Load existing BPE artifacts.
tokenizer = load_bpe_tokenizer(args.tokenizer_dir)

# Encode the corpus with the loaded tokenizer.
train_ids, val_ids = load_corpus(args.corpus, tokenizer)

if (
    train_ids.numel() <= args.block_size
    or val_ids.numel() <= args.block_size
):
    parser.error("Tokenized dataset is too small for the selected block size.")

vocab_size = len(tokenizer.vocab)

# Keep the existing ADAM Transformer architecture.
model = TransformerLanguageModel(
    vocab_size=vocab_size,
    block_size=args.block_size,
    n_embd=128,
    num_heads=8,
    num_layers=12,
    dropout=0.1,
).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

print("\nADAM Stage 3 — Tiny Shakespeare custom BPE")
print(f"Device: {device}")
print(f"Training tokens: {train_ids.numel():,}")
print(f"Validation tokens: {val_ids.numel():,}")
print(f"BPE vocabulary: {vocab_size:,}")
print(f"BPE merges: {len(tokenizer.merges):,}")
print(f"Context length: {args.block_size}")
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

print("\nTraining next-token prediction...")
model.train()

for step in range(1, args.steps + 1):
    x, y = sample_batch(
        train_ids,
        args.batch_size,
        args.block_size,
        device,
    )

    _, loss = model(x, y)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        1.0,
    )

    optimizer.step()

    if (
        step == 1
        or step % args.eval_interval == 0
        or step == args.steps
    ):
        metrics = estimate_loss(
            model,
            train_ids,
            val_ids,
            args.batch_size,
            args.block_size,
            device,
        )

        print(
            f"step {step:4d}/{args.steps} | "
            f"train loss {metrics['train']:.3f} | "
            f"val loss {metrics['val']:.3f}"
        )

# Predict the most likely next BPE token.
prompt = "to be or not to be "
prompt_ids = tokenizer.encode(prompt)

context = torch.tensor(
    [prompt_ids[-args.block_size:]],
    dtype=torch.long,
    device=device,
)

model.eval()

with torch.no_grad():
    logits, _ = model(context)
    next_id = int(torch.argmax(logits[0, -1]).item())

print(f"\nPrompt: {prompt!r}")
print(f"Top-1 next token ID: {next_id}")
print(f"Top-1 next token bytes: {tokenizer.vocab[next_id]!r}")

# Generate a continuation and decode the complete token sequence.
with torch.no_grad():
    generated = model.generate(
        context,
        max_new_tokens=20,
    )[0].tolist()

generated_text = tokenizer.decode(generated)
print(f"Sample continuation: {generated_text!r}")

# Save model and tokenizer artifacts.
checkpoint_dir = ROOT / "src" / "checkpoints"
checkpoint_dir.mkdir(parents=True, exist_ok=True)
model_dir = ROOT / "adam-hf_repo"
model_dir.mkdir(parents=True, exist_ok=True)

tokenizer_dir = checkpoint_dir / "bpe_tokenizer"
model_tokenizer_dir = model_dir / "bpe_tokenizer"

tokenizer_config = {
    "num_merges_requested": args.num_merges,
    "min_frequency": args.min_frequency,
    "corpus": str(args.corpus),
}

tokenizer.save(tokenizer_dir, tokenizer_config)

checkpoint_path = checkpoint_dir / "bpe_trained_md.pt"
model_path = model_dir / "bpe_trained_md-v2.pt"

# model save in checkpoints
torch.save(
    {
        "model_state_dict": model.state_dict(),
        "config": {
            "vocab_size": vocab_size,
            "block_size": args.block_size,
            "n_embd": 128,
            "num_heads": 8,
            "num_layers": 12,
            "dropout": 0.1,
            "tokenizer_type": "custom_byte_level_bpe",
            "tokenizer_dir": str(tokenizer_dir),
        },
    },
    checkpoint_path,
)
# model save in hf repo
torch.save(
    {
        "model_state_dict": model.state_dict(),
        "config": {
            "vocab_size": vocab_size,
            "block_size": args.block_size,
            "n_embd": 128,
            "num_heads": 8,
            "num_layers": 12,
            "dropout": 0.1,
            "tokenizer_type": "custom_byte_level_bpe",
            "tokenizer_dir": str(model_tokenizer_dir),
        },
    },
    model_path,
)

print(f"\nTokenizer artifacts: {tokenizer_dir.relative_to(ROOT)}")
print(f"Model checkpoint: {checkpoint_path.relative_to(ROOT)}")
print(f"HF Model: {model_path.relative_to(ROOT)}")
