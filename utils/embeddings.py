"""
utils/embeddings.py
Utilities for loading pre-trained GloVe embeddings and building
embedding matrices aligned to a given vocabulary.

Two embedding strategies are supported throughout this project:
  1. "onehot"    – A trainable nn.Embedding initialised from scratch
                   (random uniform, equivalent to learning one-hot style
                    dense projections from scratch).
  2. "pretrained" – Embedding matrix initialised with GloVe 100-d vectors
                    downloaded via gensim; out-of-vocabulary words fall back
                    to random initialisation.
"""

import numpy as np
import torch
import torch.nn as nn

# ── Lazy gensim import so the file can be imported even without the library ──
_gensim_api = None

def _get_gensim_api():
    global _gensim_api
    if _gensim_api is None:
        import gensim.downloader as api
        _gensim_api = api
    return _gensim_api


# ─────────────────────────────────────────────────────────────
# Pre-trained GloVe helpers
# ─────────────────────────────────────────────────────────────

def load_glove_model(model_key: str = "glove-wiki-gigaword-100"):
    """
    Download (once) and return the gensim KeyedVectors for GloVe.

    Args:
        model_key: gensim model identifier, e.g. 'glove-wiki-gigaword-100'.

    Returns:
        gensim.models.KeyedVectors
    """
    api = _get_gensim_api()
    print(f"[embeddings] Loading pre-trained model: {model_key} …")
    model = api.load(model_key)
    print(f"[embeddings] Loaded {len(model)} vectors of dimension {model.vector_size}.")
    return model


def build_pretrained_embedding_matrix(
    vocab: dict,
    glove_model,
    embedding_dim: int = 100,
    pad_idx: int = 0,
) -> np.ndarray:
    """
    Build an (|vocab| × embedding_dim) numpy matrix where row i contains
    the GloVe vector for vocab token i, or a random vector if OOV.

    Args:
        vocab       : {token: idx} mapping (idx 0 is assumed to be <pad>).
        glove_model : gensim KeyedVectors.
        embedding_dim: dimensionality of the GloVe vectors.
        pad_idx     : index of the padding token (kept as zeros).

    Returns:
        numpy array of shape (vocab_size, embedding_dim).
    """
    vocab_size = len(vocab)
    matrix = np.random.uniform(-0.1, 0.1, (vocab_size, embedding_dim))
    matrix[pad_idx] = 0.0  # padding row stays zero

    found = 0
    for token, idx in vocab.items():
        if token in glove_model:
            matrix[idx] = glove_model[token]
            found += 1

    coverage = found / max(vocab_size - 1, 1) * 100
    print(f"[embeddings] GloVe coverage: {found}/{vocab_size} tokens ({coverage:.1f}%).")
    return matrix


def create_pretrained_embedding_layer(
    vocab: dict,
    glove_model,
    embedding_dim: int = 100,
    pad_idx: int = 0,
    freeze: bool = False,
) -> nn.Embedding:
    """
    Create a PyTorch nn.Embedding pre-filled with GloVe weights.

    Args:
        vocab         : {token: idx} mapping.
        glove_model   : gensim KeyedVectors.
        embedding_dim : vector size.
        pad_idx       : padding index (padding_idx in nn.Embedding).
        freeze        : if True the weights are not updated during training.

    Returns:
        nn.Embedding with pre-trained weights.
    """
    matrix = build_pretrained_embedding_matrix(vocab, glove_model, embedding_dim, pad_idx)
    tensor = torch.FloatTensor(matrix)
    embedding = nn.Embedding(
        num_embeddings=len(vocab),
        embedding_dim=embedding_dim,
        padding_idx=pad_idx,
        _weight=tensor,
    )
    embedding.weight.requires_grad = not freeze
    return embedding


# ─────────────────────────────────────────────────────────────
# Trainable (one-hot style) embedding helpers
# ─────────────────────────────────────────────────────────────

def create_trainable_embedding_layer(
    vocab_size: int,
    embedding_dim: int,
    pad_idx: int = 0,
) -> nn.Embedding:
    """
    Create a randomly initialised trainable nn.Embedding layer.

    This is equivalent to learning dense projections from scratch –
    sometimes called 'one-hot' embeddings in the context of NLP courses
    because the underlying representation is not pre-seeded with semantic
    knowledge.

    Args:
        vocab_size    : number of tokens in the vocabulary.
        embedding_dim : size of each embedding vector.
        pad_idx       : padding index.

    Returns:
        nn.Embedding with random initialisation.
    """
    embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
    nn.init.uniform_(embedding.weight, -0.1, 0.1)
    embedding.weight.data[pad_idx].zero_()
    return embedding


# ─────────────────────────────────────────────────────────────
# Convenience factory used by model constructors
# ─────────────────────────────────────────────────────────────

def get_embedding_layer(
    embedding_type: str,
    vocab: dict,
    embedding_dim: int,
    pad_idx: int = 0,
    glove_model=None,
    freeze_pretrained: bool = False,
) -> nn.Embedding:
    """
    Factory that returns the correct nn.Embedding layer.

    Args:
        embedding_type   : 'onehot' or 'pretrained'.
        vocab            : {token: idx} mapping.
        embedding_dim    : embedding dimensionality.
        pad_idx          : padding token index.
        glove_model      : gensim KeyedVectors (required when pretrained).
        freeze_pretrained: whether to freeze pre-trained weights.

    Returns:
        nn.Embedding
    """
    if embedding_type == "pretrained":
        if glove_model is None:
            raise ValueError("glove_model must be provided for embedding_type='pretrained'.")
        return create_pretrained_embedding_layer(
            vocab, glove_model, embedding_dim, pad_idx, freeze=freeze_pretrained
        )
    elif embedding_type == "onehot":
        return create_trainable_embedding_layer(len(vocab), embedding_dim, pad_idx)
    else:
        raise ValueError(f"Unknown embedding_type: '{embedding_type}'. Choose 'onehot' or 'pretrained'.")
