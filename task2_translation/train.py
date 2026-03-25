"""
task2_translation/train.py
Training loop for the Seq2Seq machine translation model.

Usage:
    python -m task2_translation.train --arch lstm --embedding onehot
    python -m task2_translation.train --arch gru  --embedding pretrained
"""

import argparse
import os
import sys
import time

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from config import TASK2_CONFIG, GLOVE_MODEL_KEY
from task2_translation.dataset   import load_translation_data
from task2_translation.model     import build_seq2seq
from task2_translation.translate import evaluate_bleu
from utils.metrics               import bleu_score


# ─────────────────────────────────────────────────────────────
# One training epoch
# ─────────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, criterion, clip, tf_ratio, device):
    model.train()
    total_loss = 0.0

    for src, tgt, src_lengths in loader:
        src, tgt = src.to(device), tgt.to(device)

        optimizer.zero_grad()
        output = model(src, tgt, teacher_forcing_ratio=tf_ratio)
        # output: (tgt_len-1, B, V)  |  tgt[1:]: (tgt_len-1, B)
        V = output.size(-1)
        loss = criterion(output.reshape(-1, V), tgt[1:].reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


# ─────────────────────────────────────────────────────────────
# Evaluation (loss)
# ─────────────────────────────────────────────────────────────

def evaluate_loss(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for src, tgt, src_lengths in loader:
            src, tgt = src.to(device), tgt.to(device)
            output = model(src, tgt, teacher_forcing_ratio=0.0)
            V = output.size(-1)
            loss = criterion(output.reshape(-1, V), tgt[1:].reshape(-1))
            total_loss += loss.item()
    return total_loss / len(loader)


# ─────────────────────────────────────────────────────────────
# Main training procedure
# ─────────────────────────────────────────────────────────────

def run_training(arch: str, embedding_type: str, cfg: dict, save_dir: str = "checkpoints/task2"):
    """
    Full training pipeline for one (architecture, embedding) combination.

    Args:
        arch           : 'lstm' or 'gru'.
        embedding_type : 'onehot' or 'pretrained'.
        cfg            : hyperparameter dictionary.
        save_dir       : directory for saving model checkpoints.

    Returns:
        Dictionary with training history and final BLEU score.
    """
    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  Task 2 | arch={arch} | embedding={embedding_type} | device={device}")
    print(f"{'='*60}\n")

    # ── Data ──────────────────────────────────────────────────
    train_loader, val_loader, test_loader, src_vocab, tgt_vocab = load_translation_data(
        max_len   =cfg["max_src_len"],
        batch_size=cfg["batch_size"],
    )

    # ── Pre-trained embeddings ────────────────────────────────
    glove_model = None
    if embedding_type == "pretrained":
        from utils.embeddings import load_glove_model
        glove_model = load_glove_model(GLOVE_MODEL_KEY)

    # ── Model ─────────────────────────────────────────────────
    model = build_seq2seq(
        arch           = arch,
        embedding_type = embedding_type,
        src_vocab      = src_vocab.token2idx,
        tgt_vocab      = tgt_vocab.token2idx,
        emb_dim        = cfg["embedding_dim"],
        hidden_dim     = cfg["hidden_dim"],
        num_layers     = cfg["num_layers"],
        dropout        = cfg["dropout"],
        src_pad_idx    = src_vocab.PAD_IDX,
        tgt_pad_idx    = tgt_vocab.PAD_IDX,
        glove_model    = glove_model,
    ).to(device)

    # Xavier initialisation
    for name, param in model.named_parameters():
        if "embedding" not in name and param.dim() > 1:
            nn.init.xavier_uniform_(param)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {total_params:,}")

    # ── Optimiser & Loss ──────────────────────────────────────
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, verbose=True
    )
    criterion = nn.CrossEntropyLoss(ignore_index=tgt_vocab.PAD_IDX)

    # ── Training loop ─────────────────────────────────────────
    history = {"train_loss": [], "val_loss": [], "val_bleu": []}
    best_val_loss = float("inf")
    os.makedirs(save_dir, exist_ok=True)
    ckpt_path = os.path.join(save_dir, f"task2_{arch}_{embedding_type}.pt")

    for epoch in range(1, cfg["num_epochs"] + 1):
        t0 = time.time()

        train_loss = train_epoch(model, train_loader, optimizer, criterion,
                                  cfg["clip"], cfg["teacher_forcing"], device)
        val_loss   = evaluate_loss(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        # Compute BLEU every 5 epochs to save time
        val_bleu = 0.0
        if epoch % 5 == 0 or epoch == cfg["num_epochs"]:
            val_bleu = evaluate_bleu(model, val_loader, src_vocab, tgt_vocab, device,
                                     max_batches=50)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_bleu"].append(val_bleu)

        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:3d}/{cfg['num_epochs']} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val BLEU: {val_bleu:.2f} | "
            f"Time: {elapsed:.1f}s"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "model_state":  model.state_dict(),
                "src_vocab":    src_vocab.token2idx,
                "tgt_vocab":    tgt_vocab.token2idx,
                "cfg":          cfg,
                "arch":         arch,
                "embedding_type": embedding_type,
            }, ckpt_path)

    # ── Test BLEU ─────────────────────────────────────────────
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    test_bleu = evaluate_bleu(model, test_loader, src_vocab, tgt_vocab, device)
    print(f"\n>>> Test BLEU ({arch}, {embedding_type}): {test_bleu:.2f}\n")

    # ── Plot ──────────────────────────────────────────────────
    _plot_curves(history, arch, embedding_type, save_dir)

    return {"history": history, "test_bleu": test_bleu, "ckpt_path": ckpt_path}


def _plot_curves(history: dict, arch: str, emb_type: str, save_dir: str):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(epochs, history["train_loss"], label="Train Loss")
    ax1.plot(epochs, history["val_loss"],   label="Val Loss")
    ax1.set_title(f"Task 2 Loss – {arch.upper()} + {emb_type}")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.legend()

    non_zero_bleu = [(e, b) for e, b in zip(epochs, history["val_bleu"]) if b > 0]
    if non_zero_bleu:
        ep_b, bl_b = zip(*non_zero_bleu)
        ax2.plot(ep_b, bl_b, marker="o", label="Val BLEU")
        ax2.set_title(f"Task 2 BLEU – {arch.upper()} + {emb_type}")
        ax2.set_xlabel("Epoch"); ax2.set_ylabel("BLEU"); ax2.legend()

    plt.tight_layout()
    path = os.path.join(save_dir, f"task2_{arch}_{emb_type}_curves.png")
    plt.savefig(path)
    plt.close()
    print(f"[plot] Saved curves to {path}")


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train Task 2 Seq2Seq model")
    parser.add_argument("--arch",      choices=["lstm", "gru"],          default="lstm")
    parser.add_argument("--embedding", choices=["onehot", "pretrained"], default="onehot")
    parser.add_argument("--epochs",    type=int, default=TASK2_CONFIG["num_epochs"])
    parser.add_argument("--save_dir",  default="checkpoints/task2")
    args = parser.parse_args()

    cfg = dict(TASK2_CONFIG)
    cfg["num_epochs"] = args.epochs

    run_training(args.arch, args.embedding, cfg, args.save_dir)


if __name__ == "__main__":
    main()
