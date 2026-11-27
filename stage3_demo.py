import torch
from adam.transformer import TransformerLanguageModel

torch.manual_seed(42)
# Tiny character-level vocabulary for a lightweight CPU demo.
text = "adam learns by predicting the next character. "
vocab = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(vocab)}
itos = {i: ch for ch, i in stoi.items()}

encoded = torch.tensor([[stoi[ch] for ch in text[:16]]], dtype=torch.long)

model = TransformerLanguageModel(
    vocab_size=len(vocab),
    block_size=16,
    n_embd=32,
    num_heads=4,
    num_layers=2,
    dropout=0.0,
)

print("ADAM Stage 3 — Transformer Demo")
print("=" * 36)
print(f"Vocabulary size : {len(vocab)}")
print(f"Input shape     : {tuple(encoded.shape)}")
print(f"Input text      : {''.join(itos[i] for i in encoded[0].tolist())!r}")

# Forward pass: each input position gets a score for every vocabulary token.
model.eval()
with torch.no_grad():
    logits, _ = model(encoded)

print(f"Logits shape    : {tuple(logits.shape)}")
print(
    "Expected shape : "
    f"(batch={encoded.shape[0]}, sequence={encoded.shape[1]}, "
    f"vocabulary={len(vocab)})"
)

# Demonstrate training mechanics with a next-character target.
# Input and target are shifted by one character.
train_input = torch.tensor(
    [[stoi[ch] for ch in text[:16]]], dtype=torch.long
)
train_target = torch.tensor(
    [[stoi[ch] for ch in text[1:17]]], dtype=torch.long
)

model.train()
_, loss = model(train_input, train_target)
print(f"Example loss    : {loss.item():.4f}")

# One optimizer step demonstrates that gradients can update the model.
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
optimizer.zero_grad()
loss.backward()
optimizer.step()
print("Optimizer step  : completed")

# Generation is included to demonstrate the API. Since the model has
# not been meaningfully trained, this output is not expected to be fluent.
model.eval()
with torch.no_grad():
    generated = model.generate(encoded[:, :4], max_new_tokens=20)

generated_text = "".join(itos[i] for i in generated[0].tolist())
print(f"Generated text  : {generated_text!r}")
print()
print("Note: random-looking output is expected. Train on a real text corpus")
print("and evaluate validation loss before judging language-generation quality.")
