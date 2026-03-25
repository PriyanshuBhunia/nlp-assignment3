"""
task1_text_generation/model.py
Neural language models for text generation.

Two architectures are provided:
  • LSTMLanguageModel  – uses an LSTM recurrent layer.
  • GRULanguageModel   – uses a GRU recurrent layer.

Both architectures share the same interface and support the two embedding
strategies defined in utils/embeddings.py  ('onehot' | 'pretrained').

Architecture (for each model):
  Embedding  →  Dropout  →  RNN (2 layers)  →  Dropout  →  Linear  →  logits

The weight-tying trick  (Press & Wolf 2017) ties the input embedding matrix
to the output projection matrix, which often improves perplexity.
"""

import torch
import torch.nn as nn
from torch import Tensor
from typing import Optional, Tuple

from utils.embeddings import get_embedding_layer


class _BaseLanguageModel(nn.Module):
    """
    Internal base class shared by LSTM and GRU language models.
    Subclasses only need to define self.rnn and call super().__init__().
    """

    def __init__(
        self,
        vocab_size:     int,
        embedding_dim:  int,
        hidden_dim:     int,
        num_layers:     int,
        dropout:        float,
        pad_idx:        int,
        tie_weights:    bool = True,
    ):
        super().__init__()
        self.vocab_size    = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim    = hidden_dim
        self.num_layers    = num_layers

        # Embedding + dropout
        self.embedding     = None          # set by subclass or set_embedding()
        self.emb_dropout   = nn.Dropout(dropout)

        # Output projection
        self.fc_out        = nn.Linear(hidden_dim, vocab_size)
        self.out_dropout   = nn.Dropout(dropout)

        # Weight tying (only when embedding_dim == hidden_dim)
        self._tie_weights  = tie_weights and (embedding_dim == hidden_dim)

    def set_embedding(self, embedding: nn.Embedding) -> None:
        """Attach an embedding layer and optionally tie weights."""
        self.embedding = embedding
        if self._tie_weights:
            # Tie: output projection weight  ←→  embedding weight
            self.fc_out.weight = self.embedding.weight

    def _forward_body(self, src: Tensor, hidden) -> Tuple[Tensor, object]:
        """
        Shared forward logic: embed → RNN → project.

        Args:
            src    : (seq_len, batch_size) token indices.
            hidden : initial hidden state from self.rnn.

        Returns:
            logits  : (seq_len * batch_size, vocab_size)
            hidden  : updated hidden state
        """
        # src: (seq_len, batch)
        emb = self.emb_dropout(self.embedding(src))             # (S, B, E)
        output, hidden = self.rnn(emb, hidden)                  # (S, B, H)
        output = self.out_dropout(output)
        logits = self.fc_out(output.reshape(-1, self.hidden_dim))   # (S*B, V)
        return logits, hidden

    def init_hidden(self, batch_size: int, device: torch.device):
        """Return zero initial hidden state for the RNN."""
        raise NotImplementedError

    def forward(self, src: Tensor, hidden) -> Tuple[Tensor, object]:
        raise NotImplementedError

    def detach_hidden(self, hidden):
        """Detach hidden state from the computational graph (for BPTT)."""
        raise NotImplementedError


# ─────────────────────────────────────────────────────────────
# LSTM Language Model
# ─────────────────────────────────────────────────────────────

class LSTMLanguageModel(_BaseLanguageModel):
    """
    Word-level language model using a multi-layer LSTM.

    Args:
        vocab_size    : size of the vocabulary (output dimension).
        embedding_dim : input embedding size.
        hidden_dim    : LSTM hidden size.
        num_layers    : number of stacked LSTM layers.
        dropout       : dropout probability applied to embeddings and output.
        pad_idx       : padding token index.
        tie_weights   : tie input embedding and output projection weights.
    """

    def __init__(
        self,
        vocab_size:    int,
        embedding_dim: int,
        hidden_dim:    int,
        num_layers:    int  = 2,
        dropout:       float = 0.5,
        pad_idx:       int  = 0,
        tie_weights:   bool = True,
    ):
        super().__init__(vocab_size, embedding_dim, hidden_dim,
                         num_layers, dropout, pad_idx, tie_weights)
        self.rnn = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=False,
        )

    def init_hidden(
        self, batch_size: int, device: torch.device
    ) -> Tuple[Tensor, Tensor]:
        weight = next(self.parameters())
        h0 = weight.new_zeros(self.num_layers, batch_size, self.hidden_dim)
        c0 = weight.new_zeros(self.num_layers, batch_size, self.hidden_dim)
        return h0.to(device), c0.to(device)

    def forward(
        self, src: Tensor, hidden: Tuple[Tensor, Tensor]
    ) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        return self._forward_body(src, hidden)

    def detach_hidden(
        self, hidden: Tuple[Tensor, Tensor]
    ) -> Tuple[Tensor, Tensor]:
        return (hidden[0].detach(), hidden[1].detach())


# ─────────────────────────────────────────────────────────────
# GRU Language Model
# ─────────────────────────────────────────────────────────────

class GRULanguageModel(_BaseLanguageModel):
    """
    Word-level language model using a multi-layer GRU.

    GRU is simpler than LSTM (no separate cell state) and often trains
    faster with comparable perplexity on smaller datasets.

    Args: same as LSTMLanguageModel.
    """

    def __init__(
        self,
        vocab_size:    int,
        embedding_dim: int,
        hidden_dim:    int,
        num_layers:    int  = 2,
        dropout:       float = 0.5,
        pad_idx:       int  = 0,
        tie_weights:   bool = True,
    ):
        super().__init__(vocab_size, embedding_dim, hidden_dim,
                         num_layers, dropout, pad_idx, tie_weights)
        self.rnn = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=False,
        )

    def init_hidden(self, batch_size: int, device: torch.device) -> Tensor:
        weight = next(self.parameters())
        return weight.new_zeros(self.num_layers, batch_size, self.hidden_dim).to(device)

    def forward(self, src: Tensor, hidden: Tensor) -> Tuple[Tensor, Tensor]:
        return self._forward_body(src, hidden)

    def detach_hidden(self, hidden: Tensor) -> Tensor:
        return hidden.detach()


# ─────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────

def build_language_model(
    arch:           str,          # 'lstm' | 'gru'
    embedding_type: str,          # 'onehot' | 'pretrained'
    vocab:          dict,
    embedding_dim:  int,
    hidden_dim:     int,
    num_layers:     int,
    dropout:        float,
    pad_idx:        int  = 0,
    glove_model     = None,
    freeze_pretrained: bool = False,
) -> _BaseLanguageModel:
    """
    Build and return a language model with the specified architecture
    and embedding type.

    Args:
        arch           : 'lstm' or 'gru'.
        embedding_type : 'onehot' or 'pretrained'.
        vocab          : {token: idx} mapping.
        embedding_dim  : size of word embeddings.
        hidden_dim     : RNN hidden state size.
        num_layers     : number of RNN layers.
        dropout        : dropout probability.
        pad_idx        : padding token index.
        glove_model    : gensim KeyedVectors (required for 'pretrained').
        freeze_pretrained: whether to freeze pre-trained weights.

    Returns:
        Initialised language model (not yet moved to device).
    """
    vocab_size = len(vocab)

    if arch == "lstm":
        model = LSTMLanguageModel(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            pad_idx=pad_idx,
        )
    elif arch == "gru":
        model = GRULanguageModel(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            pad_idx=pad_idx,
        )
    else:
        raise ValueError(f"Unknown architecture: '{arch}'. Choose 'lstm' or 'gru'.")

    # Attach embedding layer
    emb_layer = get_embedding_layer(
        embedding_type=embedding_type,
        vocab=vocab,
        embedding_dim=embedding_dim,
        pad_idx=pad_idx,
        glove_model=glove_model,
        freeze_pretrained=freeze_pretrained,
    )
    model.set_embedding(emb_layer)

    return model
