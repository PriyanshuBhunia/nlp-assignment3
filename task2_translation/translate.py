"""
task2_translation/translate.py
Greedy-decoding inference and BLEU evaluation for the translation model.

Usage:
    python -m task2_translation.translate \
        --ckpt checkpoints/task2/task2_lstm_onehot.pt \
        --sentence "the cat sat on the mat"
"""

import argparse
import os
import sys

import torch
import torch.nn.functional as F
from typing import List

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from task2_translation.dataset import Vocabulary, tokenise
from task2_translation.model   import build_seq2seq
from utils.metrics             import bleu_score, sentence_bleu
from config                    import TASK2_CONFIG


# ─────────────────────────────────────────────────────────────
# Greedy / beam decoding
# ─────────────────────────────────────────────────────────────

@torch.no_grad()
def greedy_translate(
    model,
    src_sentence: str,
    src_vocab:    Vocabulary,
    tgt_vocab:    Vocabulary,
    max_len:      int  = 50,
    device:       torch.device = torch.device("cpu"),
) -> str:
    """
    Translate a single sentence using greedy decoding.

    Args:
        model       : trained Seq2Seq model.
        src_sentence: source language sentence string.
        src_vocab   : source Vocabulary.
        tgt_vocab   : target Vocabulary.
        max_len     : maximum output length.
        device      : torch device.

    Returns:
        Translated sentence string (target language).
    """
    model.eval()

    tokens  = tokenise(src_sentence)
    src_ids = src_vocab.encode(tokens)
    if not src_ids:
        return "<empty>"

    src_tensor = torch.tensor(src_ids, dtype=torch.long, device=device).unsqueeze(1)  # (S, 1)

    # Encode
    encoder_outputs, hidden = model.encoder(src_tensor)

    if hasattr(hidden, "__len__") and isinstance(hidden, tuple):
        # LSTM
        hidden = (hidden[0].repeat(model.decoder.rnn.num_layers, 1, 1),
                  hidden[1].repeat(model.decoder.rnn.num_layers, 1, 1))
    else:
        # GRU
        hidden = hidden.repeat(model.decoder.rnn.num_layers, 1, 1)

    # Decode
    dec_input   = torch.tensor([[tgt_vocab.SOS_IDX]], dtype=torch.long, device=device)  # (1, 1)
    output_ids  = []

    for _ in range(max_len):
        pred, hidden, _ = model.decoder(dec_input, hidden, encoder_outputs)
        next_id = pred.argmax(dim=-1).item()

        if next_id == tgt_vocab.EOS_IDX:
            break
        output_ids.append(next_id)
        dec_input = torch.tensor([[next_id]], dtype=torch.long, device=device)

    return tgt_vocab.decode(output_ids, skip_special=True)


# ─────────────────────────────────────────────────────────────
# Corpus-level BLEU evaluation
# ─────────────────────────────────────────────────────────────

def evaluate_bleu(
    model,
    loader,
    src_vocab:   Vocabulary,
    tgt_vocab:   Vocabulary,
    device:      torch.device,
    max_batches: int = 0,
) -> float:
    """
    Compute corpus BLEU over a DataLoader.

    Args:
        model       : trained Seq2Seq model.
        loader      : DataLoader yielding (src, tgt, src_lengths) batches.
        src_vocab   : source Vocabulary.
        tgt_vocab   : target Vocabulary.
        device      : torch device.
        max_batches : evaluate only first N batches (0 = all).

    Returns:
        BLEU score (0–100).
    """
    hypotheses : List[str] = []
    references : List[str] = []

    for batch_idx, (src, tgt, _) in enumerate(loader):
        if max_batches and batch_idx >= max_batches:
            break

        src = src.to(device)
        batch_size = src.size(1)

        for i in range(batch_size):
            # Decode source
            src_i    = src[:, i:i+1]
            ref_ids  = tgt[:, i].tolist()
            ref_str  = tgt_vocab.decode(ref_ids, skip_special=True)

            # Translate
            hyp_str = _greedy_single(model, src_i, tgt_vocab, device)

            hypotheses.append(hyp_str)
            references.append(ref_str)

    return bleu_score(hypotheses, references)


@torch.no_grad()
def _greedy_single(model, src_tensor: torch.Tensor, tgt_vocab: Vocabulary,
                   device: torch.device, max_len: int = 50) -> str:
    """Greedy decode a single (S,1) source tensor."""
    model.eval()
    encoder_outputs, hidden = model.encoder(src_tensor)

    if isinstance(hidden, tuple):
        hidden = (hidden[0].repeat(model.decoder.rnn.num_layers, 1, 1),
                  hidden[1].repeat(model.decoder.rnn.num_layers, 1, 1))
    else:
        hidden = hidden.repeat(model.decoder.rnn.num_layers, 1, 1)

    dec_input = torch.tensor([[tgt_vocab.SOS_IDX]], dtype=torch.long, device=device)
    output_ids: List[int] = []

    for _ in range(max_len):
        pred, hidden, _ = model.decoder(dec_input, hidden, encoder_outputs)
        next_id = pred.argmax(dim=-1).item()
        if next_id == tgt_vocab.EOS_IDX:
            break
        output_ids.append(next_id)
        dec_input = torch.tensor([[next_id]], dtype=torch.long, device=device)

    return tgt_vocab.decode(output_ids, skip_special=True)


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def load_model_from_checkpoint(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device)

    src_vocab = Vocabulary()
    src_vocab.token2idx = ckpt["src_vocab"]
    src_vocab.idx2token = {i: t for t, i in ckpt["src_vocab"].items()}

    tgt_vocab = Vocabulary()
    tgt_vocab.token2idx = ckpt["tgt_vocab"]
    tgt_vocab.idx2token = {i: t for t, i in ckpt["tgt_vocab"].items()}

    cfg = ckpt["cfg"]
    model = build_seq2seq(
        arch           = ckpt["arch"],
        embedding_type = "onehot",   # weights baked in
        src_vocab      = ckpt["src_vocab"],
        tgt_vocab      = ckpt["tgt_vocab"],
        emb_dim        = cfg["embedding_dim"],
        hidden_dim     = cfg["hidden_dim"],
        num_layers     = cfg["num_layers"],
        dropout        = 0.0,
        src_pad_idx    = src_vocab.PAD_IDX,
        tgt_pad_idx    = tgt_vocab.PAD_IDX,
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, src_vocab, tgt_vocab


def main():
    parser = argparse.ArgumentParser(description="Translate with a trained Seq2Seq model")
    parser.add_argument("--ckpt",     required=True)
    parser.add_argument("--sentence", required=True, help="Source sentence to translate")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, src_vocab, tgt_vocab = load_model_from_checkpoint(args.ckpt, device)

    translation = greedy_translate(
        model, args.sentence, src_vocab, tgt_vocab, device=device
    )
    print(f"\nSource     : {args.sentence}")
    print(f"Translation: {translation}\n")


if __name__ == "__main__":
    main()
