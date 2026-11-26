import torch

from pathlib import Path
from adam.batching import get_batch, load_token_ids
from adam.bigram import BigramLanguageModel
from adam.tokenizer import CharTokenizer


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "src" / "data" / "processed"

# Keep this small for a CPU-friendly first run.
BATCH_SIZE = 16
BLOCK_SIZE = 32
STEPS = 100
LEARNING_RATE = 1e-2

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = CharTokenizer.load(DATA_DIR / "vocab.json")
train_data = load_token_ids(DATA_DIR / "train.bin")
val_data = load_token_ids(DATA_DIR / "val.bin")

model = BigramLanguageModel(tokenizer.vocab_size).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

print(f"Device: {device}")
print(f"Vocabulary size: {tokenizer.vocab_size}")
print(f"Training tokens: {len(train_data):,}")
print(f"Validation tokens: {len(val_data):,}")

# Initial checkpoint: one batch must produce a finite loss.
x, y = get_batch(train_data, BATCH_SIZE, BLOCK_SIZE, device)
logits, loss = model(x, y)

assert logits.shape == (BATCH_SIZE, BLOCK_SIZE, tokenizer.vocab_size)
assert loss is not None and torch.isfinite(loss).item()

print(f"Initial loss: {loss.item():.4f}")

# Train the baseline briefly.
for step in range(STEPS):
    x, y = get_batch(train_data, BATCH_SIZE, BLOCK_SIZE, device)
    _, loss = model(x, y)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    if (step + 1) % 20 == 0:
        print(f"Step {step + 1:3d} | loss: {loss.item():.4f}")

# Evaluate on unseen validation chunks.
model.eval()
with torch.no_grad():
    x, y = get_batch(val_data, BATCH_SIZE, BLOCK_SIZE, device)
    _, val_loss = model(x, y)

assert val_loss is not None and torch.isfinite(val_loss).item()
print(f"Validation loss: {val_loss.item():.4f}")
print("Stage 2 checkpoint passed.")
