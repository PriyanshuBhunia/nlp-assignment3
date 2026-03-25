"""
utils/metrics.py
Evaluation metrics used across both tasks.

  • perplexity  – language-model quality for Task 1
  • bleu_score  – translation quality for Task 2
"""

import math
from typing import List

import sacrebleu


# ─────────────────────────────────────────────────────────────
# Task 1 – Perplexity
# ─────────────────────────────────────────────────────────────

def perplexity_from_loss(avg_cross_entropy_loss: float) -> float:
    """
    Convert average per-token cross-entropy loss to perplexity.

    Perplexity = exp(H)  where H is the average negative log-likelihood.

    Args:
        avg_cross_entropy_loss: mean cross-entropy loss over a dataset split.

    Returns:
        Perplexity value (lower is better).
    """
    return math.exp(avg_cross_entropy_loss)


# ─────────────────────────────────────────────────────────────
# Task 2 – BLEU Score
# ─────────────────────────────────────────────────────────────

def bleu_score(
    hypotheses: List[str],
    references: List[str],
    tokenize: str = "13a",
) -> float:
    """
    Compute corpus-level BLEU score using sacrebleu.

    Args:
        hypotheses: list of translated sentences (one per example).
        references : list of reference sentences (one per example).
        tokenize   : sacrebleu tokenisation scheme ('13a', 'intl', 'char', …).

    Returns:
        BLEU score as a float between 0 and 100.
    """
    if not hypotheses or not references:
        return 0.0

    result = sacrebleu.corpus_bleu(hypotheses, [references], tokenize=tokenize)
    return result.score


def sentence_bleu(hypothesis: str, reference: str) -> float:
    """
    Compute sentence-level BLEU for a single hypothesis / reference pair.

    Args:
        hypothesis: translated sentence.
        reference : reference sentence.

    Returns:
        Sentence BLEU score (0–100).
    """
    result = sacrebleu.sentence_bleu(hypothesis, [reference])
    return result.score
