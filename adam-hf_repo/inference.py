import torch
import argparse
import json
from pathlib import Path

from model import TransformerLanguageModel


# Paths relative to this script
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "bpe_trained_md-v2.pt"
TOKENIZER_DIR = ROOT / "bpe_tokenizer"


class BPETokenizer:
    """Load and use ADAM's custom byte-level BPE tokenizer."""

    def __init__(self, tokenizer_dir):
        vocab_path = tokenizer_dir / "bpe_vocab.json"
        merges_path = tokenizer_dir / "bpe_merges.json"

        with open(vocab_path, encoding="utf-8") as f:
            vocab_data = json.load(f)

        with open(merges_path, encoding="utf-8") as f:
            merges_data = json.load(f)

        self.vocab = {
            int(token_id): bytes.fromhex(entry["bytes_hex"])
            for token_id, entry in vocab_data.items()
        }

        # (left token ID, right token ID) -> merged token ID
        self.merges = {
            (int(item["left"]), int(item["right"])):
            int(item["token_id"])
            for item in merges_data
        }

        if not self.vocab:
            raise ValueError("The BPE vocabulary is empty.")

        expected_ids = set(range(len(self.vocab)))
        if set(self.vocab) != expected_ids:
            raise ValueError("BPE token IDs must be contiguous from 0.")

        print(f"Loaded BPE vocabulary: {len(self.vocab)} tokens")
        print(f"Loaded BPE merges: {len(self.merges)}")

    def encode(self, text):
        """Convert UTF-8 text into BPE token IDs."""
        tokens = list(text.encode("utf-8"))

        while len(tokens) > 1:
            applicable = [
                (self.merges[pair], pair)
                for pair in zip(tokens, tokens[1:])
                if pair in self.merges
            ]

            if not applicable:
                break

            # Apply the earliest learned applicable merge.
            _, best_pair = min(applicable, key=lambda item: item[0])

            result = []
            i = 0

            while i < len(tokens):
                if (
                    i + 1 < len(tokens)
                    and tokens[i] == best_pair[0]
                    and tokens[i + 1] == best_pair[1]
                ):
                    result.append(self.merges[best_pair])
                    i += 2
                else:
                    result.append(tokens[i])
                    i += 1

            tokens = result

        return tokens

    def decode(self, token_ids):
        """Convert BPE token IDs back into UTF-8 text."""
        try:
            raw_bytes = b"".join(self.vocab[int(i)] for i in token_ids)
        except KeyError as exc:
            raise ValueError(f"Unknown token ID: {exc.args[0]}") from exc

        return raw_bytes.decode("utf-8", errors="replace")


def load_model(device):
    """Load ADAM's architecture, checkpoint and tokenizer."""

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True,
    )

    # Your training script saves both model weights and configuration.
    config = checkpoint.get("config")
    if config is None:
        raise ValueError(
            "Checkpoint has no 'config'. Check its saved format."
        )

    tokenizer = BPETokenizer(TOKENIZER_DIR)

    if len(tokenizer.vocab) != config["vocab_size"]:
        raise ValueError(
            "Tokenizer vocabulary size does not match model configuration."
        )

    model = TransformerLanguageModel(
        vocab_size=config["vocab_size"],
        block_size=config["block_size"],
        n_embd=config["n_embd"],
        num_heads=config["num_heads"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"Loaded ADAM on {device}")
    print(f"Context length: {config['block_size']}")

    return model, tokenizer, config


@torch.inference_mode()
def generate(
    model,
    tokenizer,
    prompt,
    device,
    block_size,
    max_new_tokens=100,
    temperature=0.8,
    top_k=40,
):
    """Generate a continuation one token at a time."""

    token_ids = tokenizer.encode(prompt)

    if not token_ids:
        raise ValueError("Please provide a non-empty prompt.")

    # Keep the complete sequence for decoding, but only feed the
    # most recent block_size tokens into the model.
    sequence = torch.tensor(
        [token_ids],
        dtype=torch.long,
        device=device,
    )

    for _ in range(max_new_tokens):
        context = sequence[:, -block_size:]

        logits, _ = model(context)
        logits = logits[:, -1, :]

        if temperature <= 0:
            # Greedy decoding: always choose the highest-scoring token.
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            logits = logits / temperature

            if top_k > 0:
                k = min(top_k, logits.size(-1))
                threshold = torch.topk(logits, k, dim=-1).values[:, -1:]
                logits = logits.masked_fill(logits < threshold, float("-inf"))

            probabilities = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)

        sequence = torch.cat((sequence, next_token), dim=1)

    return tokenizer.decode(sequence[0].tolist())


parser = argparse.ArgumentParser(description="Generate text with ADAM GPT.")
parser.add_argument(
    "--prompt",
    type=str,
    default="",
    help="Starting text for generation.",
)
parser.add_argument("--max-new-tokens", type=int, default=100)
parser.add_argument(
    "--temperature",
    type=float,
    default=0.8,
    help="Use 0 for greedy decoding; higher values increase randomness.",
)
parser.add_argument(
    "--top-k",
    type=int,
    default=40,
    help="Sample from the top K tokens; use 0 to disable filtering.",
)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

if args.prompt == "":
    parser.error("Please provide a non-empty prompt with --prompt.")
if args.max_new_tokens < 1:
    parser.error("--max-new-tokens must be positive.")
if args.temperature < 0:
    parser.error("--temperature cannot be negative.")
if args.top_k < 0:
    parser.error("--top-k cannot be negative.")

torch.manual_seed(args.seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, tokenizer, config = load_model(device)

result = generate(
    model=model,
    tokenizer=tokenizer,
    prompt=args.prompt,
    device=device,
    block_size=config["block_size"],
    max_new_tokens=args.max_new_tokens,
    temperature=args.temperature,
    top_k=args.top_k,
)

print("\n--- ADAM GPT output ---\n")
print(result)
