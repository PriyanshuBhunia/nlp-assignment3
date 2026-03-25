"""
task2_translation/dataset.py
Data loading and pre-processing for the machine translation task.

Dataset: opus_books (English → German) loaded via HuggingFace `datasets`.
  – A clean parallel corpus of literary books; small enough to train quickly
    while being non-trivial (≈ 50 k sentence pairs used here).
  – Easily swappable for Multi30K or WMT by changing load_dataset() call.

Pipeline:
  1. Load parallel sentence pairs.
  2. Simple whitespace / punctuation tokenisation.
  3. Build independent source (EN) and target (DE) vocabularies.
  4. Pad & batch pairs into DataLoaders with collate_fn.
"""

import re
from collections import Counter
from typing import Dict, List, Tuple

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset

from config import PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN


# ─────────────────────────────────────────────────────────────
# Tokenisation
# ─────────────────────────────────────────────────────────────

_PUNCT = re.compile(r"([.,!?;:\"'()\[\]{}])")

def tokenise(text: str) -> List[str]:
    """
    Lightweight tokeniser: lowercase, isolate punctuation, split on spaces.
    Works for both English and German without a language-specific library.
    """
    text = text.lower()
    text = _PUNCT.sub(r" \1 ", text)
    return text.split()


# ─────────────────────────────────────────────────────────────
# Vocabulary
# ─────────────────────────────────────────────────────────────

class Vocabulary:
    """
    Bidirectional token ↔ index mapping.
    Four reserved tokens: <pad>=0, <unk>=1, <sos>=2, <eos>=3.
    """
    RESERVED = [PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN]
    PAD_IDX, UNK_IDX, SOS_IDX, EOS_IDX = 0, 1, 2, 3

    def __init__(self, min_freq: int = 2):
        self.min_freq   = min_freq
        self.token2idx: Dict[str, int] = {}
        self.idx2token: Dict[int, str] = {}

    def build(self, token_lists: List[List[str]]) -> None:
        counter: Counter = Counter()
        for tokens in token_lists:
            counter.update(tokens)

        self.token2idx = {t: i for i, t in enumerate(self.RESERVED)}
        for token, freq in counter.items():
            if freq >= self.min_freq:
                self.token2idx[token] = len(self.token2idx)

        self.idx2token = {i: t for t, i in self.token2idx.items()}

    def encode(self, tokens: List[str], add_sos: bool = False, add_eos: bool = False) -> List[int]:
        ids = [self.token2idx.get(t, self.UNK_IDX) for t in tokens]
        if add_sos:
            ids = [self.SOS_IDX] + ids
        if add_eos:
            ids = ids + [self.EOS_IDX]
        return ids

    def decode(self, indices: List[int], skip_special: bool = True) -> str:
        special = {self.PAD_IDX, self.SOS_IDX, self.EOS_IDX}
        tokens  = []
        for i in indices:
            if skip_special and i in special:
                continue
            tokens.append(self.idx2token.get(i, UNK_TOKEN))
        return " ".join(tokens)

    def __len__(self) -> int:
        return len(self.token2idx)


# ─────────────────────────────────────────────────────────────
# Dataset class
# ─────────────────────────────────────────────────────────────

class TranslationDataset(Dataset):
    """
    Holds numericalized (src, tgt) pairs.

    Args:
        pairs    : list of (src_token_list, tgt_token_list).
        src_vocab: source Vocabulary.
        tgt_vocab: target Vocabulary.
        max_len  : maximum sequence length (longer sentences are discarded).
    """

    def __init__(
        self,
        pairs:     List[Tuple[List[str], List[str]]],
        src_vocab: Vocabulary,
        tgt_vocab: Vocabulary,
        max_len:   int = 50,
    ):
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.samples   = []

        for src_tokens, tgt_tokens in pairs:
            if len(src_tokens) > max_len or len(tgt_tokens) > max_len:
                continue
            src_ids = src_vocab.encode(src_tokens)
            tgt_ids = tgt_vocab.encode(tgt_tokens, add_sos=True, add_eos=True)
            self.samples.append((
                torch.tensor(src_ids, dtype=torch.long),
                torch.tensor(tgt_ids, dtype=torch.long),
            ))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.samples[idx]


# ─────────────────────────────────────────────────────────────
# Collate function (padding)
# ─────────────────────────────────────────────────────────────

def collate_fn(batch):
    """
    Pad a list of (src_tensor, tgt_tensor) pairs to the same length,
    sorting by descending source length for pack_padded_sequence
    compatibility.
    """
    batch.sort(key=lambda x: len(x[0]), reverse=True)
    src_tensors, tgt_tensors = zip(*batch)

    src_padded = pad_sequence(src_tensors, batch_first=False, padding_value=Vocabulary.PAD_IDX)
    tgt_padded = pad_sequence(tgt_tensors, batch_first=False, padding_value=Vocabulary.PAD_IDX)
    src_lengths = torch.tensor([len(s) for s in src_tensors], dtype=torch.long)

    return src_padded, tgt_padded, src_lengths


# ─────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────

def load_translation_data(
    max_samples: int  = 50_000,
    max_len:     int  = 50,
    batch_size:  int  = 128,
    min_freq:    int  = 2,
) -> Tuple[DataLoader, DataLoader, DataLoader, Vocabulary, Vocabulary]:
    """
    Load the opus_books EN→DE dataset and return DataLoaders + vocabularies.

    Args:
        max_samples : cap on the number of training examples.
        max_len     : maximum sequence length.
        batch_size  : mini-batch size.
        min_freq    : minimum token frequency for vocabulary inclusion.

    Returns:
        (train_loader, val_loader, test_loader, src_vocab, tgt_vocab)
    """
    print("[dataset] Downloading opus_books EN-DE …")
    raw = load_dataset("opus_books", lang1="en", lang2="de", trust_remote_code=True)

    # opus_books has only one split; we create our own train/val/test split
    all_pairs = []
    for row in raw["train"]:
        en = tokenise(row["translation"]["en"])
        de = tokenise(row["translation"]["de"])
        if 2 <= len(en) <= max_len and 2 <= len(de) <= max_len:
            all_pairs.append((en, de))
        if len(all_pairs) >= max_samples:
            break

    # 80 / 10 / 10 split
    n         = len(all_pairs)
    n_train   = int(0.80 * n)
    n_val     = int(0.10 * n)
    train_pairs = all_pairs[:n_train]
    val_pairs   = all_pairs[n_train:n_train + n_val]
    test_pairs  = all_pairs[n_train + n_val:]
    print(f"[dataset] Pairs – train: {len(train_pairs)}, val: {len(val_pairs)}, test: {len(test_pairs)}")

    # Build vocabularies on training set
    src_vocab = Vocabulary(min_freq=min_freq)
    tgt_vocab = Vocabulary(min_freq=min_freq)
    src_vocab.build([p[0] for p in train_pairs])
    tgt_vocab.build([p[1] for p in train_pairs])
    print(f"[dataset] Vocab – src: {len(src_vocab)}, tgt: {len(tgt_vocab)}")

    def _make_loader(pairs, shuffle: bool) -> DataLoader:
        ds = TranslationDataset(pairs, src_vocab, tgt_vocab, max_len)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                          collate_fn=collate_fn, drop_last=False)

    train_loader = _make_loader(train_pairs, shuffle=True)
    val_loader   = _make_loader(val_pairs,   shuffle=False)
    test_loader  = _make_loader(test_pairs,  shuffle=False)

    return train_loader, val_loader, test_loader, src_vocab, tgt_vocab
