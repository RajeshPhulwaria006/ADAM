"""Train and evaluate ADAM's Transformer on Tiny Shakespeare (word-token demo).

This is a small demonstration, not a production training recipe. It trains a
word/punctuation-token language model from scratch and reports held-out loss.
"""
from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F

from adam.transformer import TransformerLanguageModel


ROOT = Path(__file__).resolve().parent
DEFAULT_CORPUS = ROOT / "src" / "data" / "raw_data" / "tinyshakespeare.txt"
TOKEN_PATTERN = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[0-9]+|[^\w\s]", re.UNICODE)
SPECIAL_UNK = "<unk>"


def tokenize(text: str) -> list[str]:
    """Split text into lowercase words and standalone punctuation tokens."""
    return TOKEN_PATTERN.findall(text.lower())


def load_corpus(path: Path, max_vocab: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, int], dict[int, str]]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Tiny Shakespeare corpus not found: {path}\n"
            "Expected: src/data/raw_data/tinyshakespeare.txt"
        )

    tokens = tokenize(path.read_text(encoding="utf-8"))
    if len(tokens) < 100:
        raise ValueError("Corpus is too small to run this demo.")

    split_at = int(len(tokens) * 0.9)
    train_tokens = tokens[:split_at]
    val_tokens = tokens[split_at:]

    # Build the vocabulary from training data only. Validation-only words map
    # to <unk>, avoiding leakage from validation token frequencies.
    counts = Counter(train_tokens)
    vocab = [SPECIAL_UNK]
    vocab.extend(word for word, _ in counts.most_common(max_vocab - 1))
    stoi = {word: i for i, word in enumerate(vocab)}
    itos = {i: word for word, i in stoi.items()}

    unk_id = stoi[SPECIAL_UNK]
    train_ids = torch.tensor([stoi.get(t, unk_id) for t in train_tokens], dtype=torch.long)
    val_ids = torch.tensor([stoi.get(t, unk_id) for t in val_tokens], dtype=torch.long)
    return train_ids, val_ids, stoi, itos


def sample_batch(data: torch.Tensor, batch_size: int, block_size: int, device: torch.device):
    starts = torch.randint(0, data.numel() - block_size - 1, (batch_size,))
    x = torch.stack([data[s : s + block_size] for s in starts])
    y = torch.stack([data[s + 1 : s + block_size + 1] for s in starts])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, train_ids, val_ids, batch_size, block_size, device, batches=8):
    model.eval()
    results = {}
    for name, data in (("train", train_ids), ("val", val_ids)):
        losses = []
        for _ in range(batches):
            x, y = sample_batch(data, batch_size, block_size, device)
            _, loss = model(x, y)
            losses.append(loss.item())
        results[name] = sum(losses) / len(losses)
    model.train()
    return results


def encode_prompt(prompt: str, stoi: dict[str, int]) -> list[int]:
    tokens = tokenize(prompt)
    if not tokens:
        tokens = ["the"]
    unk_id = stoi[SPECIAL_UNK]
    return [stoi.get(token, unk_id) for token in tokens]


def detokenize(tokens: list[str]) -> str:
    """Join tokens with readable spacing and attach common punctuation."""
    text = " ".join(tokens)
    for punctuation in (".", ",", ";", ":", "!", "?", ")", "]", "}"):
        text = text.replace(" " + punctuation, punctuation)
    for opening in ("(", "[", "{"):
        text = text.replace(opening + " ", opening)
    text = text.replace(" ' ", "'")
    return text


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
parser.add_argument("--steps", type=int, default=200)
parser.add_argument("--batch-size", type=int, default=8)
parser.add_argument("--block-size", type=int, default=32)
parser.add_argument("--max-vocab", type=int, default=8000)
parser.add_argument("--eval-interval", type=int, default=50)
parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
args = parser.parse_args()

if args.steps < 1 or args.batch_size < 1 or args.block_size < 2:
    parser.error("--steps and --batch-size must be positive; --block-size must be >= 2")
if args.device == "cuda" and not torch.cuda.is_available():
    parser.error("CUDA was requested but is not available.")

torch.manual_seed(42)
device = torch.device(args.device)
train_ids, val_ids, stoi, itos = load_corpus(args.corpus, args.max_vocab)

if train_ids.numel() <= args.block_size + 1 or val_ids.numel() <= args.block_size + 1:
    parser.error("Corpus train/validation split is too small for this block size.")

# Small defaults are deliberate for CPU-friendly experimentation.
model = TransformerLanguageModel(
    vocab_size=len(stoi),
    block_size=args.block_size,
    n_embd=64,
    num_heads=4,
    num_layers=2,
    dropout=0.1,
).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

print("ADAM Stage 3 — Tiny Shakespeare word-token demo")
print(f"Device: {device}")
print(f"Train tokens: {train_ids.numel():,} | Validation tokens: {val_ids.numel():,}")
print(f"Vocabulary: {len(stoi):,} | Context length: {args.block_size}")
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
print("Training next-token prediction (word and punctuation tokens)...")

model.train()
for step in range(1, args.steps + 1):
    x, y = sample_batch(train_ids, args.batch_size, args.block_size, device)
    _, loss = model(x, y)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    if step == 1 or step % args.eval_interval == 0 or step == args.steps:
        metrics = estimate_loss(
            model, train_ids, val_ids, args.batch_size,
            args.block_size, device,
        )
        print(
            f"step {step:4d}/{args.steps} | "
            f"train loss {metrics['train']:.3f} | "
            f"val loss {metrics['val']:.3f}"
        )

# Show a top-1 next-token prediction for the last token in a prompt.
prompt = "to be or not to be"
prompt_ids = encode_prompt(prompt, stoi)
context = torch.tensor([prompt_ids[-args.block_size:]], dtype=torch.long, device=device)
model.eval()
with torch.no_grad():
    logits, _ = model(context)
    next_id = int(torch.argmax(logits[0, -1]).item())
print(f"\nPrompt: {prompt!r}")
print(f"Top-1 next token: {itos[next_id]!r}")

# Generate a short continuation. Random sampling is illustrative; this small
# run is not expected to produce polished or semantically reliable text.
with torch.no_grad():
    generated = model.generate(context, max_new_tokens=20)[0].tolist()
words = [itos[token_id] for token_id in generated]
print(f"Sample continuation: {detokenize(words)!r}")

checkpoint_dir = ROOT / "src" / "checkpoints"
checkpoint_dir.mkdir(parents=True, exist_ok=True)
checkpoint_path = checkpoint_dir / "stage3_word_demo.pt"
torch.save(
    {
        "model_state_dict": model.state_dict(),
        "stoi": stoi,
        "itos": itos,
        "config": {
            "vocab_size": len(stoi),
            "block_size": args.block_size,
            "n_embd": 64,
            "num_heads": 4,
            "num_layers": 2,
            "dropout": 0.1,
        },
    },
    checkpoint_path,
)
print(f"Checkpoint saved: {checkpoint_path.relative_to(ROOT)}")
print("\nNote: this demo predicts word/punctuation tokens, not character IDs.")
print("For a meaningful comparison, increase training steps and track validation loss.")
