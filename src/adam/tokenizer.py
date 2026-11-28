import json
from collections import Counter
from pathlib import Path


class CharTokenizer:
    def __init__(self, vocab):
        self.vocab = vocab
        self.stoi = {ch: i for i, ch in enumerate(vocab)}
        self.itos = {i: ch for i, ch in enumerate(vocab)}

    @classmethod
    def from_text(cls, text):
        if not text:
            raise ValueError("Text cannot be empty.")
        return cls(sorted(set(text)))

    @property
    def vocab_size(self):
        return len(self.vocab)

    def encode(self, text):
        unknown = set(text) - self.stoi.keys()
        if unknown:
            raise ValueError(f"Unknown characters: {unknown}")
        return [self.stoi[ch] for ch in text]

    def decode(self, ids):
        try:
            return "".join(self.itos[i] for i in ids)
        except KeyError as exc:
            raise ValueError(f"Invalid token ID: {exc.args[0]}") from exc

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.vocab, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path):
        vocab = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(vocab)


class BPETokenizer:
    """Byte-Pair Encoding (BPE) tokenizer implementation."""
    def __init__(self):
        # Initial vocabulary = 256 bytes
        self.vocab = {
            i: bytes([i])
            for i in range(256)
        }
        self.merges = {}

    @staticmethod
    def get_pair_counts(sequences):
        """Count occurrences of adjacent byte pairs in the sequences."""
        counts = Counter()
        for sequence in sequences:
            counts.update(zip(sequence, sequence[1:]))
        return counts

    @staticmethod
    def merge_pair(sequence, pair, new_token):
        """Merge a specific byte pair in the sequence into a new token."""
        result = []
        i = 0

        while i < len(sequence):
            if (
                i + 1 < len(sequence)
                and sequence[i] == pair[0]
                and sequence[i + 1] == pair[1]
            ):
                result.append(new_token)
                i += 2
            else:
                result.append(sequence[i])
                i += 1

        return result

    def train(self, corpus, num_merges=1000, min_frequency=2):
        """Train the BPE tokenizer on a given corpus."""
        # Reset tokenizer state for reproducible training.
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.merges = {}

        sequences = [
            list(text.encode("utf-8"))
            for text in corpus
        ]

        next_token_id = 256

        for step in range(num_merges):
            counts = self.get_pair_counts(sequences)

            if not counts:
                break

            # Deterministic tie-breaking.
            best_pair, frequency = min(
                counts.items(),
                key=lambda item: (
                    -item[1],
                    item[0][0],
                    item[0][1],
                ),
            )

            if frequency < min_frequency:
                print(
                    f"Stopping: highest pair frequency "
                    f"is {frequency}."
                )
                break

            new_token = next_token_id
            next_token_id += 1

            self.merges[best_pair] = new_token

            self.vocab[new_token] = (
                self.vocab[best_pair[0]]
                + self.vocab[best_pair[1]]
            )

            sequences = [
                self.merge_pair(
                    sequence,
                    best_pair,
                    new_token,
                )
                for sequence in sequences
            ]

            if (step + 1) % 100 == 0 or step == 0:
                token_text = self.vocab[new_token].decode(
                    "utf-8", errors="replace"
                )
                token_text = token_text.replace("\n", "\\n")

                print(
                    f"Merge {step + 1}/{num_merges} | "
                    f"frequency={frequency} | "
                    f"token={token_text[:30]!r}"
                )

        print(f"Training complete. Vocabulary: {len(self.vocab)}")

    def encode(self, text):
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
            _, best_pair = min(applicable, key=lambda x: x[0])

            tokens = self.merge_pair(
                tokens,
                best_pair,
                self.merges[best_pair],
            )

        return tokens

    def decode(self, token_ids):
        try:
            data = b"".join(
                self.vocab[token_id]
                for token_id in token_ids
            )
        except KeyError as exc:
            raise ValueError(
                f"Unknown token ID: {exc.args[0]}"
            ) from exc

        return data.decode("utf-8", errors="strict")

    def save(self, output_dir, config):
        output_dir.mkdir(parents=True, exist_ok=True)

        # Hex encoding preserves every possible byte sequence.
        vocab_data = {
            str(token_id): {
                "bytes_hex": token_bytes.hex(),
                "text": token_bytes.decode("utf-8", errors="replace"),
            }
            for token_id, token_bytes in sorted(self.vocab.items())
        }

        # List order explicitly records merge training order.
        merges_data = [
            {
                "left": pair[0],
                "right": pair[1],
                "token_id": token_id,
            }
            for pair, token_id in sorted(
                self.merges.items(),
                key=lambda item: item[1],
            )
        ]

        config_data = {
            "tokenizer_type": "byte_level_bpe",
            "base_vocab_size": 256,
            "vocab_size": len(self.vocab),
            "num_merges": len(self.merges),
            "byte_encoding": "UTF-8",
            "vocab_byte_format": "hex",
            **config,
        }

        (output_dir / "bpe_vocab.json").write_text(
            json.dumps(vocab_data, indent=2),
            encoding="utf-8",
        )

        (output_dir / "bpe_merges.json").write_text(
            json.dumps(merges_data, indent=2),
            encoding="utf-8",
        )

        (output_dir / "bpe_tokenizer_config.json").write_text(
            json.dumps(config_data, indent=2),
            encoding="utf-8",
        )
