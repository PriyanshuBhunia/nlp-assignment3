"""
task1_text_generation/generate.py
Text generation / sequence completion using a trained language model.

Two decoding strategies are provided:
  • greedy   – always pick the highest-probability next token.
  • sampling – sample from the softmax distribution with temperature τ.
               Temperature τ < 1 makes the distribution sharper (more
               deterministic); τ > 1 makes it flatter (more diverse).

Usage:
    python -m task1_text_generation.generate \
        --ckpt checkpoints/task1/task1_lstm_onehot.pt \
        --prompt "to be or not to be" \
        --words 50 \
        --strategy sampling \
        --temperature 0.8
"""

import argparse
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from config import TASK1_CONFIG, GLOVE_MODEL_KEY
from task1_text_generation.dataset import Vocabulary, _tokenise
from task1_text_generation.model   import build_language_model


def load_model_from_checkpoint(ckpt_path: str, device: torch.device):
    """
    Restore a trained language model from a checkpoint file.

    Returns:
        (model, vocab)
    """
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg            = ckpt["cfg"]
    arch           = ckpt["arch"]
    embedding_type = ckpt["embedding_type"]
    token2idx      = ckpt["vocab"]

    # Rebuild a Vocabulary from saved token2idx
    vocab = Vocabulary()
    vocab.token2idx = token2idx
    vocab.idx2token = {i: t for t, i in token2idx.items()}

    # Pre-trained embeddings are saved as weights – no need to re-download
    model = build_language_model(
        arch           = arch,
        embedding_type = "onehot",      # weights already baked-in
        vocab          = token2idx,
        embedding_dim  = cfg["embedding_dim"],
        hidden_dim     = cfg["hidden_dim"],
        num_layers     = cfg["num_layers"],
        dropout        = 0.0,           # no dropout during inference
        pad_idx        = vocab.pad_idx,
        glove_model    = None,
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model, vocab


@torch.no_grad()
def generate_text(
    model,
    vocab:       Vocabulary,
    prompt:      str,
    num_words:   int  = 50,
    strategy:    str  = "sampling",
    temperature: float = 1.0,
    top_k:       int  = 0,
    device:      torch.device = torch.device("cpu"),
) -> str:
    """
    Generate text continuing from a prompt string.

    Args:
        model       : trained language model.
        vocab       : vocabulary object.
        prompt      : seed text string.
        num_words   : number of new tokens to generate.
        strategy    : 'greedy' or 'sampling'.
        temperature : softmax temperature (only used for 'sampling').
        top_k       : if > 0, restrict sampling to top-k tokens.
        device      : torch device.

    Returns:
        Generated string (prompt + continuation).
    """
    # Encode prompt
    tokens  = _tokenise(prompt)
    ids     = vocab.encode(tokens)
    if not ids:
        ids = [vocab.unk_idx]

    # Warm-up the hidden state over the prompt tokens
    hidden  = model.init_hidden(1, device)
    input_t = torch.tensor([[ids[0]]], dtype=torch.long, device=device)  # (1,1)

    for t_idx in range(1, len(ids)):
        _, hidden = model(input_t, hidden)
        input_t = torch.tensor([[ids[t_idx]]], dtype=torch.long, device=device)

    # Generate new tokens
    generated = list(tokens)
    for _ in range(num_words):
        logits, hidden = model(input_t, hidden)     # logits: (1, V)
        logits = logits[-1:] / temperature           # apply temperature

        if top_k > 0:
            # Zero out all logits below the top-k threshold
            values, _ = torch.topk(logits, top_k)
            min_val    = values[:, -1].unsqueeze(1)
            logits     = logits.masked_fill(logits < min_val, float("-inf"))

        if strategy == "greedy":
            next_id = logits.argmax(dim=-1).item()
        else:  # sampling
            probs   = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1).item()

        next_token = vocab.idx2token.get(next_id, "<unk>")
        generated.append(next_token)
        input_t = torch.tensor([[next_id]], dtype=torch.long, device=device)

    return " ".join(generated)


# ─────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Generate text with a trained language model")
    parser.add_argument("--ckpt",        required=True,
                        help="Path to checkpoint .pt file")
    parser.add_argument("--prompt",      default="the quick brown",
                        help="Seed text for generation")
    parser.add_argument("--words",       type=int,   default=50,
                        help="Number of new words to generate")
    parser.add_argument("--strategy",    choices=["greedy", "sampling"], default="sampling")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k",       type=int,   default=40)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab = load_model_from_checkpoint(args.ckpt, device)

    print(f"\nPrompt: "{args.prompt}"\n")
    text = generate_text(
        model, vocab,
        prompt=args.prompt,
        num_words=args.words,
        strategy=args.strategy,
        temperature=args.temperature,
        top_k=args.top_k,
        device=device,
    )
    print("Generated text:")
    print("─" * 60)
    print(text)
    print("─" * 60)


if __name__ == "__main__":
    main()
