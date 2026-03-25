"""
task1_text_generation/train.py
Training and evaluation loop for the text generation language model.

Usage:
    python -m task1_text_generation.train \
        --arch lstm \
        --embedding onehot \
        --epochs 20

    python -m task1_text_generation.train \
        --arch gru \
        --embedding pretrained \
        --epochs 20
"""

import argparse
import os
import sys
import time
import math

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from config import TASK1_CONFIG, GLOVE_MODEL_KEY, GLOVE_DIM
from task1_text_generation.dataset import load_wikitext2
from task1_text_generation.model  import build_language_model
from utils.metrics import perplexity_from_loss


# ─────────────────────────────────────────────────────────────
# One training epoch
# ─────────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, criterion, clip, device):
    model.train()
    total_loss = 0.0
    hidden = None
    batch_size_ref = None

    for x, y in loader:
        x, y = x.t().to(device), y.t().to(device)   # (S, B)
        batch_size = x.size(1)

        # Re-initialise hidden state if batch size changes (last batch)
        if hidden is None or batch_size_ref != batch_size:
            hidden = model.init_hidden(batch_size, device)
            batch_size_ref = batch_size
        else:
            hidden = model.detach_hidden(hidden)

        optimizer.zero_grad()
        logits, hidden = model(x, hidden)            # logits: (S*B, V)
        loss = criterion(logits, y.reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


# ─────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────

def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    hidden = None
    batch_size_ref = None

    with torch.no_grad():
        for x, y in loader:
            x, y = x.t().to(device), y.t().to(device)
            batch_size = x.size(1)

            if hidden is None or batch_size_ref != batch_size:
                hidden = model.init_hidden(batch_size, device)
                batch_size_ref = batch_size
            else:
                hidden = model.detach_hidden(hidden)

            logits, hidden = model(x, hidden)
            loss = criterion(logits, y.reshape(-1))
            total_loss += loss.item()

    return total_loss / len(loader)


# ─────────────────────────────────────────────────────────────
# Main training procedure
# ─────────────────────────────────────────────────────────────

def run_training(arch: str, embedding_type: str, cfg: dict, save_dir: str = "checkpoints"):
    """
    Full training pipeline for one (architecture, embedding) combination.

    Args:
        arch           : 'lstm' or 'gru'.
        embedding_type : 'onehot' or 'pretrained'.
        cfg            : hyperparameter dictionary (from config.py).
        save_dir       : directory for saving model checkpoints.

    Returns:
        Dictionary with training history and final test perplexity.
    """
    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  Task 1 | arch={arch} | embedding={embedding_type} | device={device}")
    print(f"{'='*60}\n")

    # ── Data ──────────────────────────────────────────────────
    train_loader, val_loader, test_loader, vocab = load_wikitext2(
        vocab_size=cfg["vocab_size"],
        seq_len   =cfg["seq_len"],
        batch_size=cfg["batch_size"],
    )

    # ── Pre-trained embeddings (if needed) ───────────────────
    glove_model = None
    if embedding_type == "pretrained":
        from utils.embeddings import load_glove_model
        glove_model = load_glove_model(GLOVE_MODEL_KEY)

    # ── Model ─────────────────────────────────────────────────
    model = build_language_model(
        arch           = arch,
        embedding_type = embedding_type,
        vocab          = vocab.token2idx,
        embedding_dim  = cfg["embedding_dim"],
        hidden_dim     = cfg["hidden_dim"],
        num_layers     = cfg["num_layers"],
        dropout        = cfg["dropout"],
        pad_idx        = vocab.pad_idx,
        glove_model    = glove_model,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {total_params:,}")

    # ── Optimiser & Loss ──────────────────────────────────────
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, verbose=True
    )
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)

    # ── Training loop ─────────────────────────────────────────
    history = {"train_ppl": [], "val_ppl": []}
    best_val_loss = float("inf")
    os.makedirs(save_dir, exist_ok=True)
    ckpt_path = os.path.join(save_dir, f"task1_{arch}_{embedding_type}.pt")

    for epoch in range(1, cfg["num_epochs"] + 1):
        t0 = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, criterion,
                                  cfg["clip"], device)
        val_loss   = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        train_ppl = perplexity_from_loss(train_loss)
        val_ppl   = perplexity_from_loss(val_loss)
        history["train_ppl"].append(train_ppl)
        history["val_ppl"].append(val_ppl)

        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:3d}/{cfg['num_epochs']} | "
            f"Train Loss: {train_loss:.4f} (PPL {train_ppl:.1f}) | "
            f"Val Loss: {val_loss:.4f} (PPL {val_ppl:.1f}) | "
            f"Time: {elapsed:.1f}s"
        )

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({"model_state": model.state_dict(),
                        "vocab": vocab.token2idx,
                        "cfg": cfg,
                        "arch": arch,
                        "embedding_type": embedding_type}, ckpt_path)

    # ── Test evaluation ───────────────────────────────────────
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    test_loss = evaluate(model, test_loader, criterion, device)
    test_ppl  = perplexity_from_loss(test_loss)
    print(f"\n>>> Test Perplexity ({arch}, {embedding_type}): {test_ppl:.2f}\n")

    # ── Plot learning curves ──────────────────────────────────
    _plot_curves(history, arch, embedding_type, save_dir)

    return {"history": history, "test_ppl": test_ppl, "ckpt_path": ckpt_path}


def _plot_curves(history: dict, arch: str, emb_type: str, save_dir: str):
    epochs = range(1, len(history["train_ppl"]) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_ppl"], label="Train PPL")
    plt.plot(epochs, history["val_ppl"],   label="Val PPL")
    plt.xlabel("Epoch")
    plt.ylabel("Perplexity")
    plt.title(f"Task 1 – {arch.upper()} + {emb_type} embeddings")
    plt.legend()
    plt.tight_layout()
    path = os.path.join(save_dir, f"task1_{arch}_{emb_type}_curves.png")
    plt.savefig(path)
    plt.close()
    print(f"[plot] Saved learning curves to {path}")


# ─────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train Task 1 language model")
    parser.add_argument("--arch",      choices=["lstm", "gru"],                default="lstm")
    parser.add_argument("--embedding", choices=["onehot", "pretrained"],       default="onehot")
    parser.add_argument("--epochs",    type=int, default=TASK1_CONFIG["num_epochs"])
    parser.add_argument("--save_dir",  default="checkpoints/task1")
    args = parser.parse_args()

    cfg = dict(TASK1_CONFIG)
    cfg["num_epochs"] = args.epochs

    run_training(args.arch, args.embedding, cfg, args.save_dir)


if __name__ == "__main__":
    main()
