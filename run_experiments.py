"""
run_experiments.py
Master script that trains all four (arch × embedding) combinations for
both tasks and prints a comparison table of results.

Usage:
    python run_experiments.py                   # all 8 runs
    python run_experiments.py --task 1          # Task 1 only
    python run_experiments.py --task 2          # Task 2 only
    python run_experiments.py --task 1 --epochs 5  # quick test

Results are saved to:
  checkpoints/task1/  –  model .pt files + learning-curve plots
  checkpoints/task2/  –  model .pt files + learning-curve plots
  results_summary.txt –  comparison table
"""

import argparse
import sys

from config import TASK1_CONFIG, TASK2_CONFIG


def run_task1(epochs: int):
    from task1_text_generation.train import run_training

    cfg = dict(TASK1_CONFIG)
    cfg["num_epochs"] = epochs

    combos = [
        ("lstm", "onehot"),
        ("lstm", "pretrained"),
        ("gru",  "onehot"),
        ("gru",  "pretrained"),
    ]

    results = {}
    for arch, emb in combos:
        key = f"t1_{arch}_{emb}"
        res = run_training(arch, emb, cfg, save_dir="checkpoints/task1")
        results[key] = res["test_ppl"]

    print("\n" + "="*55)
    print(" Task 1 – Text Generation  |  Test Perplexity (↓)")
    print("="*55)
    print(f"{'Model':<30} {'Test PPL':>12}")
    print("-"*55)
    for (arch, emb), (k, v) in zip(combos, results.items()):
        print(f"{arch.upper():<8} + {emb:<16} {v:>12.2f}")
    print("="*55)
    return results


def run_task2(epochs: int):
    from task2_translation.train import run_training

    cfg = dict(TASK2_CONFIG)
    cfg["num_epochs"] = epochs

    combos = [
        ("lstm", "onehot"),
        ("lstm", "pretrained"),
        ("gru",  "onehot"),
        ("gru",  "pretrained"),
    ]

    results = {}
    for arch, emb in combos:
        key = f"t2_{arch}_{emb}"
        res = run_training(arch, emb, cfg, save_dir="checkpoints/task2")
        results[key] = res["test_bleu"]

    print("\n" + "="*55)
    print(" Task 2 – Machine Translation  |  Test BLEU (↑)")
    print("="*55)
    print(f"{'Model':<30} {'Test BLEU':>12}")
    print("-"*55)
    for (arch, emb), (k, v) in zip(combos, results.items()):
        print(f"{arch.upper():<8} + {emb:<16} {v:>12.2f}")
    print("="*55)
    return results


def main():
    parser = argparse.ArgumentParser(description="Run all NLP experiments")
    parser.add_argument("--task",   type=int, choices=[1, 2], default=None,
                        help="Which task to run (default: both)")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override number of training epochs")
    args = parser.parse_args()

    t1_epochs = args.epochs or TASK1_CONFIG["num_epochs"]
    t2_epochs = args.epochs or TASK2_CONFIG["num_epochs"]

    all_results = {}

    if args.task in (None, 1):
        t1_res = run_task1(t1_epochs)
        all_results.update(t1_res)

    if args.task in (None, 2):
        t2_res = run_task2(t2_epochs)
        all_results.update(t2_res)

    # Save summary
    with open("results_summary.txt", "w") as f:
        f.write("NLP Assignment 3 – Results Summary\n")
        f.write("="*55 + "\n")
        for k, v in all_results.items():
            f.write(f"{k}: {v:.4f}\n")
    print("\n[✓] Results saved to results_summary.txt")


if __name__ == "__main__":
    main()
