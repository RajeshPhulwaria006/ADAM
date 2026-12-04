"""Fine-tune an existing ADAM GPT-style model on Tiny Shakespeare.

This script loads a trained checkpoint and continues training its weights.
It does NOT create a new model from random weights or train a new tokenizer.
"""

import argparse
import json
from pathlib import Path

import torch

from adam.transformer import TransformerLanguageModel
from adam.tokenizer import BPETokenizer


ROOT = Path(__file__).resolve().parent

DEFAULT_CORPUS = ROOT / "src" / "data" / "raw_data" / "tinyshakespeare.txt"
DEFAULT_CHECKPOINT = ROOT / "src" / "checkpoints" / "bpe_trained_md.pt"
DEFAULT_TOKENIZER_DIR = ROOT / "src" / "checkpoints" / "bpe_tokenizer"
DEFAULT_OUTPUT = ROOT / "src" / "checkpoints" / "bpe_finetuned.pt"


def load_tokenizer(tokenizer_dir):
    """Load the already-trained BPE tokenizer from its JSON files."""
    vocab_path = tokenizer_dir / "bpe_vocab.json"
    merges_path = tokenizer_dir / "bpe_merges.json"
    config_path = tokenizer_dir / "bpe_tokenizer_config.json"

    for path in (vocab_path, merges_path, config_path):
        if not path.is_file():
            raise FileNotFoundError(f"Tokenizer file not found: {path}")

    vocab_data = json.loads(vocab_path.read_text(encoding="utf-8"))
    merges_data = json.loads(merges_path.read_text(encoding="utf-8"))
    tokenizer_config = json.loads(config_path.read_text(encoding="utf-8"))

    tokenizer = BPETokenizer()
    tokenizer.vocab = {
        int(token_id): bytes.fromhex(item["bytes_hex"])
        for token_id, item in vocab_data.items()
    }
    tokenizer.merges = {
        (int(item["left"]), int(item["right"])): int(item["token_id"])
        for item in merges_data
    }

    expected_size = tokenizer_config.get("vocab_size")
    if expected_size is not None and len(tokenizer.vocab) != expected_size:
        raise ValueError(
            f"Tokenizer vocabulary mismatch: expected {expected_size}, "
            f"loaded {len(tokenizer.vocab)}"
        )

    print(f"Loaded existing BPE tokenizer: {len(tokenizer.vocab):,} tokens")
    return tokenizer


def load_text_data(corpus_path, tokenizer):
    """Use the same 90/10 sequential split and the saved tokenizer."""
    if not corpus_path.is_file():
        raise FileNotFoundError(f"Corpus file not found: {corpus_path}")

    text = corpus_path.read_text(encoding="utf-8")
    if len(text) < 100:
        raise ValueError("The corpus is too small.")

    split_at = int(len(text) * 0.9)
    train_text = text[:split_at]
    val_text = text[split_at:]

    train_ids = torch.tensor(tokenizer.encode(train_text), dtype=torch.long)
    val_ids = torch.tensor(tokenizer.encode(val_text), dtype=torch.long)
    return train_ids, val_ids


def get_batch(data, batch_size, block_size, device):
    """Create input tokens and the next-token targets."""
    if data.numel() <= block_size:
        raise ValueError("Dataset is too small for the selected context length.")

    starts = torch.randint(0, data.numel() - block_size, (batch_size,))
    x = torch.stack([data[start:start + block_size] for start in starts])
    y = torch.stack([data[start + 1:start + block_size + 1] for start in starts])
    return x.to(device), y.to(device)


@torch.no_grad()
def evaluate(model, train_ids, val_ids, batch_size, block_size, device):
    """Estimate loss on a few random batches."""
    model.eval()
    results = {}

    for split_name, data in (("train", train_ids), ("val", val_ids)):
        losses = []
        for _ in range(8):
            x, y = get_batch(data, batch_size, block_size, device)
            _, loss = model(x, y)
            losses.append(loss.item())
        results[split_name] = sum(losses) / len(losses)

    model.train()
    return results


parser = argparse.ArgumentParser(description="Continue training an existing ADAM checkpoint.")
parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
parser.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_TOKENIZER_DIR)
parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
parser.add_argument("--steps", type=int, default=500)
parser.add_argument("--batch-size", type=int, default=8)
parser.add_argument("--learning-rate", type=float, default=3e-4)
parser.add_argument("--eval-interval", type=int, default=50)
parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
args = parser.parse_args()

if args.steps < 1 or args.batch_size < 1:
    parser.error("--steps and --batch-size must be positive.")
if args.learning_rate <= 0 or args.eval_interval < 1:
    parser.error("--learning-rate must be positive and --eval-interval must be positive.")

if args.device == "cuda" and not torch.cuda.is_available():
    parser.error("CUDA was requested, but PyTorch cannot find a CUDA GPU.")

if args.device == "auto":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
else:
    device = torch.device(args.device)

if not args.checkpoint.is_file():
    raise FileNotFoundError(
        f"Pretrained checkpoint not found: {args.checkpoint}\n"
        "Pass its location with --checkpoint."
    )

# Load the pretrained weights and the config saved with them.
# weights_only=False supports checkpoints containing a config dictionary.
checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

if "model_state_dict" not in checkpoint or "config" not in checkpoint:
    raise ValueError(
        "Checkpoint must contain 'model_state_dict' and 'config'."
    )

config = checkpoint["config"]
vocab_size = int(config["vocab_size"])
block_size = int(config["block_size"])
n_embd = int(config["n_embd"])
num_heads = int(config.get("num_heads", config.get("n_head", 8)))
num_layers = int(config.get("num_layers", config.get("n_layer", 6)))
dropout = float(config.get("dropout", 0.1))

tokenizer = load_tokenizer(args.tokenizer_dir)
if len(tokenizer.vocab) != vocab_size:
    raise ValueError(
        f"Checkpoint expects vocabulary size {vocab_size}, but the "
        f"tokenizer has {len(tokenizer.vocab)} tokens. Use the tokenizer "
        "that was used when this checkpoint was trained."
    )

train_ids, val_ids = load_text_data(args.corpus, tokenizer)
if train_ids.numel() <= block_size or val_ids.numel() <= block_size:
    raise ValueError("Tokenized train/validation data is too small for this context length.")

# Build the same architecture, then load its learned weights.
model = TransformerLanguageModel(
    vocab_size=vocab_size,
    block_size=block_size,
    n_embd=n_embd,
    num_heads=num_heads,
    num_layers=num_layers,
    dropout=dropout,
).to(device)
model.load_state_dict(checkpoint["model_state_dict"])

# Fine-tuning uses the loaded weights, not random initialization.
optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

parameter_count = sum(parameter.numel() for parameter in model.parameters())
print("\nADAM — fine-tuning existing checkpoint")
print(f"Checkpoint: {args.checkpoint}")
print(f"Device: {device}")
print(f"Parameters: {parameter_count:,}")
print(f"Vocabulary: {vocab_size:,}")
print(f"Layers: {num_layers} | Embedding size: {n_embd} | Heads: {num_heads}")
print(f"Context length: {block_size} | Dropout: {dropout}")
print(f"Training tokens: {train_ids.numel():,} | Validation tokens: {val_ids.numel():,}")
print(f"Fine-tuning steps: {args.steps} | Learning rate: {args.learning_rate}")
print("\nStarting from the pretrained weights...\n")

model.train()
for step in range(1, args.steps + 1):
    x, y = get_batch(train_ids, args.batch_size, block_size, device)
    _, loss = model(x, y)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    if step == 1 or step % args.eval_interval == 0 or step == args.steps:
        metrics = evaluate(model, train_ids, val_ids, args.batch_size, block_size, device)
        print(
            f"step {step:4d}/{args.steps} | "
            f"train loss {metrics['train']:.3f} | "
            f"val loss {metrics['val']:.3f}"
        )

# Save to a new file so the original pretrained checkpoint stays untouched.
args.output.parent.mkdir(parents=True, exist_ok=True)
saved_config = dict(config)
saved_config["tokenizer_dir"] = str(args.tokenizer_dir)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "config": saved_config,
        "fine_tuned_from": str(args.checkpoint),
        "fine_tuning_steps": args.steps,
        "learning_rate": args.learning_rate,
    },
    args.output,
)
print(f"\nFine-tuned checkpoint saved to: {args.output}")

# Generate a sample using the fine-tuned model.
prompt = """This blue-eyed hag was hither brought with child
And here was left by the sailors. Thou, my slave,
As thou report'st thyself, wast then her servant;
And, for thou wast a spirit too delicate
To act her earthy and abhorr'd commands,
Refusing her grand hests, she did confine thee,
By help of her more potent ministers
And in her most unmitigable rage,
Into a cloven pine; within which rift
Imprison'd thou didst painfully remain
A dozen years; within which space she died
And left thee there; where thou didst vent thy groans
As fast as mill-wheels strike. Then was this island--
Save for the son that she did litter here,
A freckled whelp hag-born--not honour'd with
A human shape."""
prompt_ids = tokenizer.encode(prompt)
context = torch.tensor([prompt_ids[-block_size:]], dtype=torch.long, device=device)

model.eval()
with torch.no_grad():
    generated_ids = model.generate(context, max_new_tokens=20)[0].tolist()

print(f"Sample continuation: {tokenizer.decode(generated_ids)!r}")
