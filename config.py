"""
config.py
Shared hyperparameter configuration for Assignment 3 NLP.
"""

# ─────────────────────────────────────────────
# Task 1 – Text Generation (Language Modelling)
# ─────────────────────────────────────────────
TASK1_CONFIG = {
    "seq_len"        : 30,       # BPTT sequence length
    "batch_size"     : 64,
    "embedding_dim"  : 100,      # must match GloVe dim when using pre-trained
    "hidden_dim"     : 256,
    "num_layers"     : 2,
    "dropout"        : 0.5,
    "learning_rate"  : 1e-3,
    "num_epochs"     : 20,
    "clip"           : 5.0,      # gradient clipping threshold
    "vocab_size"     : 10_000,   # keep top-k tokens
    "seed"           : 42,
}

# ─────────────────────────────────────────────
# Task 2 – Machine Translation (Seq2Seq)
# ─────────────────────────────────────────────
TASK2_CONFIG = {
    "max_src_len"    : 50,
    "max_tgt_len"    : 50,
    "batch_size"     : 128,
    "embedding_dim"  : 256,
    "hidden_dim"     : 512,
    "num_layers"     : 2,
    "dropout"        : 0.5,
    "learning_rate"  : 5e-4,
    "num_epochs"     : 30,
    "clip"           : 1.0,
    "teacher_forcing": 0.5,      # probability of using teacher forcing
    "beam_size"      : 4,
    "seed"           : 42,
}

# ─────────────────────────────────────────────
# Pre-trained Embeddings
# ─────────────────────────────────────────────
# gensim model key used in utils/embeddings.py
GLOVE_MODEL_KEY  = "glove-wiki-gigaword-100"   # 100-d GloVe, ~130 MB download
GLOVE_DIM        = 100

# Special tokens
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
SOS_TOKEN = "<sos>"
EOS_TOKEN = "<eos>"
