"""
task1_text_generation/dataset.py
Data loading and pre-processing for the text generation task.

Dataset: WikiText-2  (loaded via HuggingFace `datasets`)
  – A clean, tokenised Wikipedia corpus widely used for language modelling.

Pipeline:
  1. Download WikiText-2 (train / validation / test splits).
  2. Build a vocabulary of the top-K most frequent tokens.
  3. Numericalize all tokens.
  4. Batchify into fixed-length sequences for BPTT training.
"""

from collections import Counter
from typing import Dict, List, Tuple

import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset

from config import PAD_TOKEN, UNK_TOKEN


# ─────────────────────────────────────────────────────────────
# Vocabulary
# ─────────────────────────────────────────────────────────────

class Vocabulary:
    """Maps tokens <-> integer indices."""

    def __init__(self, max_size: int = 10_000):
        self.max_size = max_size
        self.token2idx: Dict[str, int] = {}
        self.idx2token: Dict[int, str] = {}
        self._pad_idx = 0
        self._unk_idx = 1

    def build(self, token_lists: List[List[str]]) -> None:
        """
        Build vocabulary from a list of token sequences.

        Args:
            token_lists: list of tokenised sentences / paragraphs.
        """
        counter: Counter = Counter()
        for tokens in token_lists:
            counter.update(tokens)

        # Reserve indices 0 and 1 for <pad> and <unk>
        self.token2idx = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        for token, _ in counter.most_common(self.max_size - 2):
            self.token2idx[token] = len(self.token2idx)

        self.idx2token = {idx: tok for tok, idx in self.token2idx.items()}

    def encode(self, tokens: List[str]) -> List[int]:
        return [self.token2idx.get(t, self._unk_idx) for t in tokens]

    def decode(self, indices: List[int]) -> List[str]:
        return [self.idx2token.get(i, UNK_TOKEN) for i in indices]

    def __len__(self) -> int:
        return len(self.token2idx)

    @property
    def pad_idx(self) -> int:
        return self._pad_idx

    @property
    def unk_idx(self) -> int:
        return self._unk_idx


# ─────────────────────────────────────────────────────────────
# Helper: tokenise a raw WikiText string
# ─────────────────────────────────────────────────────────────

def _tokenise(text: str) -> List[str]:
    """
    Simple whitespace tokeniser.  WikiText-2 is already tokenised with
    spaces around punctuation, so this is sufficient.
    """
    return text.lower().split()


def _flatten_tokens(hf_split) -> List[str]:
    """Concatenate all rows of a HuggingFace dataset split into one token list."""
    tokens: List[str] = []
    for row in hf_split:
        line = row["text"].strip()
        if line:
            tokens.extend(_tokenise(line))
    return tokens


# ─────────────────────────────────────────────────────────────
# Batchified dataset (for BPTT)
# ─────────────────────────────────────────────────────────────

class BPTTDataset(Dataset):
    """
    Splits a long token sequence into (input, target) pairs of fixed length
    for Backpropagation Through Time (BPTT).

    Given a sequence  [w0, w1, w2, …, wN]  and seq_len = 3:
      inputs  = [[w0, w1, w2], [w3, w4, w5], …]
      targets = [[w1, w2, w3], [w4, w5, w6], …]  (shifted by 1)
    """

    def __init__(self, token_ids: List[int], seq_len: int = 30):
        self.seq_len = seq_len
        # Trim to a multiple of seq_len for clean batching
        total = (len(token_ids) // seq_len) * seq_len + 1
        self.data = torch.tensor(token_ids[:total], dtype=torch.long)

    def __len__(self) -> int:
        return (len(self.data) - 1) // self.seq_len

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.seq_len
        end   = start + self.seq_len
        x = self.data[start:end]
        y = self.data[start + 1:end + 1]
        return x, y


# ─────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────

def load_wikitext2(
    vocab_size: int = 10_000,
    seq_len:    int = 30,
    batch_size: int = 64,
) -> Tuple[DataLoader, DataLoader, DataLoader, Vocabulary]:
    """
    Download WikiText-2, build vocabulary, and return DataLoaders.

    Args:
        vocab_size : maximum vocabulary size.
        seq_len    : BPTT sequence length.
        batch_size : mini-batch size.

    Returns:
        (train_loader, val_loader, test_loader, vocab)
    """
    print("[dataset] Downloading WikiText-2 …")
    raw = load_dataset("wikitext", "wikitext-2-raw-v1")

    # Build vocabulary from training set
    train_tokens = _flatten_tokens(raw["train"])
    vocab = Vocabulary(max_size=vocab_size)
    vocab.build([train_tokens])
    print(f"[dataset] Vocabulary size: {len(vocab)}")

    def _make_loader(split_name: str, shuffle: bool) -> DataLoader:
        tokens   = _flatten_tokens(raw[split_name])
        ids      = vocab.encode(tokens)
        dataset  = BPTTDataset(ids, seq_len)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=True)

    train_loader = _make_loader("train",      shuffle=True)
    val_loader   = _make_loader("validation", shuffle=False)
    test_loader  = _make_loader("test",       shuffle=False)

    return train_loader, val_loader, test_loader, vocab
