"""
task2_translation/model.py
Sequence-to-Sequence models for neural machine translation.

Two complete Seq2Seq architectures are implemented:
  • Seq2SeqLSTM – encoder and decoder both use LSTM cells.
  • Seq2SeqGRU  – encoder and decoder both use GRU cells.

Both share the same Bahdanau (additive) attention mechanism and the
same inference interface, enabling a clean side-by-side comparison.

Architecture:
  Encoder:
    Embedding  →  Bidirectional-RNN  →  (hidden, cell)  →  projection

  Attention:
    score(s_t, h_i) = v · tanh(W_s · s_t + W_h · h_i)
    α = softmax(scores)
    context = Σ α_i · h_i

  Decoder (one step):
    [embedding(y_{t-1}) ; context]  →  RNN  →  fc  →  log-probs
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Tuple

from utils.embeddings import get_embedding_layer


# ─────────────────────────────────────────────────────────────
# Bahdanau Attention
# ─────────────────────────────────────────────────────────────

class BahdanauAttention(nn.Module):
    """
    Additive (Bahdanau) attention mechanism.

    score(s, h) = v · tanh(W_s·s + W_h·h)

    Args:
        decoder_hidden_dim: dimensionality of the decoder hidden state.
        encoder_hidden_dim: dimensionality of each encoder hidden state
                            (= 2 × enc_hidden_dim when bidirectional).
    """

    def __init__(self, decoder_hidden_dim: int, encoder_hidden_dim: int):
        super().__init__()
        self.W_s = nn.Linear(decoder_hidden_dim, decoder_hidden_dim, bias=False)
        self.W_h = nn.Linear(encoder_hidden_dim,  decoder_hidden_dim, bias=False)
        self.v   = nn.Linear(decoder_hidden_dim,  1,                  bias=False)

    def forward(self, decoder_state: Tensor, encoder_outputs: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Args:
            decoder_state  : (batch, dec_hidden) – current decoder hidden state.
            encoder_outputs: (src_len, batch, enc_hidden) – all encoder hidden states.

        Returns:
            context  : (batch, enc_hidden) – weighted sum of encoder outputs.
            attn_w   : (batch, src_len)    – attention weights.
        """
        src_len = encoder_outputs.size(0)

        # Expand decoder state to match src_len
        s = self.W_s(decoder_state).unsqueeze(1)                          # (B, 1, D)
        h = self.W_h(encoder_outputs.permute(1, 0, 2))                    # (B, S, D)

        energy = self.v(torch.tanh(s + h)).squeeze(2)                     # (B, S)
        attn_w = F.softmax(energy, dim=1)                                  # (B, S)

        context = torch.bmm(attn_w.unsqueeze(1), encoder_outputs.permute(1, 0, 2))
        context = context.squeeze(1)                                       # (B, enc_H)

        return context, attn_w


# ─────────────────────────────────────────────────────────────
# LSTM Seq2Seq
# ─────────────────────────────────────────────────────────────

class LSTMEncoder(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, hidden_dim: int,
                 num_layers: int, dropout: float, pad_idx: int):
        super().__init__()
        self.embedding = None          # set later via set_embedding()
        self.rnn = nn.LSTM(
            emb_dim, hidden_dim, num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=False, bidirectional=True,
        )
        # Project bidirectional hidden / cell back to hidden_dim
        self.proj_h = nn.Linear(hidden_dim * 2, hidden_dim)
        self.proj_c = nn.Linear(hidden_dim * 2, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim

    def set_embedding(self, emb: nn.Embedding):
        self.embedding = emb

    def forward(self, src: Tensor) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        # src: (S, B)
        emb = self.dropout(self.embedding(src))                   # (S, B, E)
        outputs, (h, c) = self.rnn(emb)                           # outputs: (S, B, 2H)
        # Merge forward + backward for each layer
        h_merged = self._merge_bidirectional(h)                   # (layers, B, H)
        c_merged = self._merge_bidirectional(c)
        h_merged = torch.tanh(self.proj_h(
            torch.cat([h_merged[-2], h_merged[-1]], dim=1)
        )).unsqueeze(0)
        c_merged = torch.tanh(self.proj_c(
            torch.cat([c_merged[-2], c_merged[-1]], dim=1)
        )).unsqueeze(0)
        return outputs, (h_merged, c_merged)

    def _merge_bidirectional(self, state: Tensor) -> Tensor:
        # state: (num_layers * 2, B, H)
        return state.view(self.num_layers, 2, -1, self.hidden_dim)


class LSTMDecoder(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, hidden_dim: int,
                 enc_hidden_dim: int, num_layers: int, dropout: float, pad_idx: int):
        super().__init__()
        self.embedding = None
        self.attention  = BahdanauAttention(hidden_dim, enc_hidden_dim * 2)
        self.rnn = nn.LSTM(
            emb_dim + enc_hidden_dim * 2, hidden_dim, num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=False,
        )
        self.fc_out  = nn.Linear(hidden_dim + enc_hidden_dim * 2 + emb_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def set_embedding(self, emb: nn.Embedding):
        self.embedding = emb

    def forward(
        self, tgt: Tensor, hidden: Tuple[Tensor, Tensor], encoder_outputs: Tensor
    ) -> Tuple[Tensor, Tuple[Tensor, Tensor], Tensor]:
        # tgt: (1, B) – single time step
        emb       = self.dropout(self.embedding(tgt))              # (1, B, E)
        h_top     = hidden[0][-1]                                  # (B, H)
        context, attn_w = self.attention(h_top, encoder_outputs)  # (B, 2H), (B, S)
        rnn_input = torch.cat([emb, context.unsqueeze(0)], dim=2) # (1, B, E+2H)
        output, hidden = self.rnn(rnn_input, hidden)               # (1, B, H)
        pred = self.fc_out(
            torch.cat([output.squeeze(0), context, emb.squeeze(0)], dim=1)
        )                                                           # (B, V)
        return pred, hidden, attn_w


class Seq2SeqLSTM(nn.Module):
    """
    LSTM-based encoder–decoder translation model with Bahdanau attention.

    Args:
        src_vocab_size : source vocabulary size.
        tgt_vocab_size : target vocabulary size.
        emb_dim        : embedding dimensionality (shared for enc/dec).
        hidden_dim     : LSTM hidden state size.
        num_layers     : number of LSTM layers.
        dropout        : dropout probability.
        src_pad_idx    : source padding index.
        tgt_pad_idx    : target padding index.
    """

    def __init__(
        self,
        src_vocab_size: int, tgt_vocab_size: int,
        emb_dim: int, hidden_dim: int, num_layers: int, dropout: float,
        src_pad_idx: int = 0, tgt_pad_idx: int = 0,
    ):
        super().__init__()
        self.encoder = LSTMEncoder(src_vocab_size, emb_dim, hidden_dim,
                                   num_layers, dropout, src_pad_idx)
        self.decoder = LSTMDecoder(tgt_vocab_size, emb_dim, hidden_dim,
                                   hidden_dim, num_layers, dropout, tgt_pad_idx)
        self.tgt_pad_idx = tgt_pad_idx

    def set_embeddings(self, src_emb: nn.Embedding, tgt_emb: nn.Embedding):
        self.encoder.set_embedding(src_emb)
        self.decoder.set_embedding(tgt_emb)

    def forward(
        self, src: Tensor, tgt: Tensor, teacher_forcing_ratio: float = 0.5
    ) -> Tensor:
        """
        Args:
            src                  : (src_len, batch)
            tgt                  : (tgt_len, batch)
            teacher_forcing_ratio: probability of using ground-truth token.

        Returns:
            outputs: (tgt_len - 1, batch, tgt_vocab_size)
        """
        tgt_len, batch_size = tgt.shape
        tgt_vocab_size      = self.decoder.fc_out.out_features

        encoder_outputs, hidden = self.encoder(src)

        # Expand hidden/cell to match decoder layers if needed
        hidden = (hidden[0].repeat(self.decoder.rnn.num_layers, 1, 1),
                  hidden[1].repeat(self.decoder.rnn.num_layers, 1, 1))

        outputs = torch.zeros(tgt_len - 1, batch_size, tgt_vocab_size,
                               device=src.device)
        dec_input = tgt[0:1]  # <sos>

        for t in range(1, tgt_len):
            pred, hidden, _ = self.decoder(dec_input, hidden, encoder_outputs)
            outputs[t - 1]  = pred
            use_tf    = torch.rand(1).item() < teacher_forcing_ratio
            dec_input = tgt[t:t+1] if use_tf else pred.argmax(1, keepdim=True).t()[:1]

        return outputs


# ─────────────────────────────────────────────────────────────
# GRU Seq2Seq  (mirrors LSTM but simpler hidden state)
# ─────────────────────────────────────────────────────────────

class GRUEncoder(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, hidden_dim: int,
                 num_layers: int, dropout: float, pad_idx: int):
        super().__init__()
        self.embedding  = None
        self.rnn = nn.GRU(
            emb_dim, hidden_dim, num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=False, bidirectional=True,
        )
        self.proj_h  = nn.Linear(hidden_dim * 2, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.num_layers  = num_layers
        self.hidden_dim  = hidden_dim

    def set_embedding(self, emb: nn.Embedding):
        self.embedding = emb

    def forward(self, src: Tensor) -> Tuple[Tensor, Tensor]:
        emb = self.dropout(self.embedding(src))
        outputs, h = self.rnn(emb)                                # (S, B, 2H)
        h_merged = torch.tanh(self.proj_h(
            torch.cat([h[-2], h[-1]], dim=1)
        )).unsqueeze(0)                                           # (1, B, H)
        return outputs, h_merged


class GRUDecoder(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, hidden_dim: int,
                 enc_hidden_dim: int, num_layers: int, dropout: float, pad_idx: int):
        super().__init__()
        self.embedding  = None
        self.attention   = BahdanauAttention(hidden_dim, enc_hidden_dim * 2)
        self.rnn = nn.GRU(
            emb_dim + enc_hidden_dim * 2, hidden_dim, num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=False,
        )
        self.fc_out  = nn.Linear(hidden_dim + enc_hidden_dim * 2 + emb_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def set_embedding(self, emb: nn.Embedding):
        self.embedding = emb

    def forward(self, tgt: Tensor, hidden: Tensor, encoder_outputs: Tensor):
        emb     = self.dropout(self.embedding(tgt))
        h_top   = hidden[-1]
        context, attn_w = self.attention(h_top, encoder_outputs)
        rnn_in  = torch.cat([emb, context.unsqueeze(0)], dim=2)
        output, hidden = self.rnn(rnn_in, hidden)
        pred = self.fc_out(
            torch.cat([output.squeeze(0), context, emb.squeeze(0)], dim=1)
        )
        return pred, hidden, attn_w


class Seq2SeqGRU(nn.Module):
    """
    GRU-based encoder–decoder translation model with Bahdanau attention.

    Args: same as Seq2SeqLSTM.
    """

    def __init__(
        self,
        src_vocab_size: int, tgt_vocab_size: int,
        emb_dim: int, hidden_dim: int, num_layers: int, dropout: float,
        src_pad_idx: int = 0, tgt_pad_idx: int = 0,
    ):
        super().__init__()
        self.encoder = GRUEncoder(src_vocab_size, emb_dim, hidden_dim,
                                   num_layers, dropout, src_pad_idx)
        self.decoder = GRUDecoder(tgt_vocab_size, emb_dim, hidden_dim,
                                   hidden_dim, num_layers, dropout, tgt_pad_idx)
        self.tgt_pad_idx = tgt_pad_idx

    def set_embeddings(self, src_emb: nn.Embedding, tgt_emb: nn.Embedding):
        self.encoder.set_embedding(src_emb)
        self.decoder.set_embedding(tgt_emb)

    def forward(self, src: Tensor, tgt: Tensor, teacher_forcing_ratio: float = 0.5) -> Tensor:
        tgt_len, batch_size = tgt.shape
        tgt_vocab_size = self.decoder.fc_out.out_features

        encoder_outputs, hidden = self.encoder(src)
        hidden = hidden.repeat(self.decoder.rnn.num_layers, 1, 1)

        outputs   = torch.zeros(tgt_len - 1, batch_size, tgt_vocab_size, device=src.device)
        dec_input = tgt[0:1]

        for t in range(1, tgt_len):
            pred, hidden, _ = self.decoder(dec_input, hidden, encoder_outputs)
            outputs[t - 1]  = pred
            use_tf    = torch.rand(1).item() < teacher_forcing_ratio
            dec_input = tgt[t:t+1] if use_tf else pred.argmax(1, keepdim=True).t()[:1]

        return outputs


# ─────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────

def build_seq2seq(
    arch:          str,
    embedding_type: str,
    src_vocab:     dict,
    tgt_vocab:     dict,
    emb_dim:       int,
    hidden_dim:    int,
    num_layers:    int,
    dropout:       float,
    src_pad_idx:   int = 0,
    tgt_pad_idx:   int = 0,
    glove_model    = None,
    freeze_pretrained: bool = False,
):
    """
    Build a complete Seq2Seq model with the specified architecture and
    embedding type.

    Args:
        arch           : 'lstm' or 'gru'.
        embedding_type : 'onehot' or 'pretrained'.
        src_vocab      : {token: idx} for source language.
        tgt_vocab      : {token: idx} for target language.
        emb_dim        : embedding size.
        hidden_dim     : RNN hidden size.
        num_layers     : number of RNN layers.
        dropout        : dropout probability.
        src_pad_idx    : source pad index.
        tgt_pad_idx    : target pad index.
        glove_model    : gensim KeyedVectors (required for 'pretrained').
        freeze_pretrained: freeze pre-trained weights.

    Returns:
        Initialised Seq2Seq model.
    """
    src_vocab_size = len(src_vocab)
    tgt_vocab_size = len(tgt_vocab)

    if arch == "lstm":
        model = Seq2SeqLSTM(
            src_vocab_size, tgt_vocab_size, emb_dim, hidden_dim,
            num_layers, dropout, src_pad_idx, tgt_pad_idx,
        )
    elif arch == "gru":
        model = Seq2SeqGRU(
            src_vocab_size, tgt_vocab_size, emb_dim, hidden_dim,
            num_layers, dropout, src_pad_idx, tgt_pad_idx,
        )
    else:
        raise ValueError(f"Unknown architecture: '{arch}'. Choose 'lstm' or 'gru'.")

    # Build embedding layers
    src_emb = get_embedding_layer(
        embedding_type, src_vocab, emb_dim, src_pad_idx, glove_model, freeze_pretrained
    )
    tgt_emb = get_embedding_layer(
        embedding_type, tgt_vocab, emb_dim, tgt_pad_idx, glove_model, freeze_pretrained
    )
    model.set_embeddings(src_emb, tgt_emb)

    return model
