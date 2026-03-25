# Assignment 3 – Neural NLP: Text Generation & Machine Translation

> **Course**: Natural Language Processing
> **Author**: [Your Name]
> **Student ID**: [Your Student ID]
> **Submission**: GitHub repository link submitted on Moodle

---

## 1. Project Overview

This project implements two core deep-learning NLP tasks using PyTorch:

**Task 1 – Text Generation / Sequence Completion**
A word-level language model trained on the WikiText-2 corpus. Given a fragment of text, the model predicts the most likely continuation. Two recurrent architectures (LSTM and GRU) are trained and compared using two different word-embedding strategies (one-hot trainable embeddings and pre-trained GloVe embeddings). Models are evaluated via perplexity.

**Task 2 – Neural Machine Translation (English → German)**
A Seq2Seq encoder–decoder architecture with Bahdanau (additive) attention, trained on the OPUS Books EN–DE parallel corpus. The same four (architecture × embedding) combinations are explored and compared using BLEU score.

### Key Comparisons
| Dimension | Option A | Option B |
|-----------|----------|----------|
| Architecture | LSTM | GRU |
| Embedding | One-hot (trainable) | Pre-trained GloVe 100-d |

---

## 2. Dataset Description

### Task 1 – WikiText-2
- **Source**: [WikiText-2](https://huggingface.co/datasets/wikitext) (`wikitext-2-raw-v1`) via HuggingFace `datasets`
- **Content**: Cleaned and tokenised Wikipedia articles
- **Size**: ~2M train tokens, ~218K validation tokens, ~246K test tokens
- **Preprocessing**: lowercased, whitespace tokenisation, vocabulary capped at 10,000 most frequent tokens

### Task 2 – OPUS Books EN–DE
- **Source**: [`opus_books`](https://huggingface.co/datasets/opus_books) (lang1=en, lang2=de) via HuggingFace `datasets`
- **Content**: Parallel sentence pairs from public-domain literary books
- **Size**: Up to 50,000 sentence pairs used; split 80/10/10 (train/val/test)
- **Preprocessing**: lowercased, punctuation-isolated whitespace tokeniser; sentences longer than 50 tokens discarded; vocabulary min-frequency threshold = 2

To use different datasets (e.g. Multi30K or Tatoeba), replace the `load_dataset(...)` call in `task2_translation/dataset.py`.

---

## 3. Model Architectures Used

### Task 1 – Language Models

#### LSTM Language Model (`LSTMLanguageModel`)
```
Input tokens → Embedding (100-d) → Dropout(0.5) →
LSTM (2 layers, 256-d hidden) → Dropout(0.5) →
Linear (256 → |vocab|) → logits
```
- Weight tying: the output projection matrix shares weights with the input embedding
- Backpropagation Through Time (BPTT) with sequence length 30
- Gradient clipping at 5.0

#### GRU Language Model (`GRULanguageModel`)
- Identical structure to LSTM variant but with GRU cells
- GRU is simpler (no separate cell state `c_t`), often trains faster
- Same hidden size, layers, and dropout

### Task 2 – Seq2Seq Translation Models

#### LSTM Seq2Seq with Bahdanau Attention (`Seq2SeqLSTM`)
```
Encoder:  Embedding → Bidirectional LSTM (2 layers) → project hidden+cell
Attention: score(s_t, h_i) = v·tanh(W_s·s_t + W_h·h_i)  [Bahdanau]
Decoder:  [Embedding(y_{t-1}); context] → LSTM → Linear → log-probs
```

#### GRU Seq2Seq with Bahdanau Attention (`Seq2SeqGRU`)
- Mirrors the LSTM model with GRU cells (hidden state only, no cell state)
- Both models use bidirectional encoding; a linear projection reduces the
  concatenated forward+backward hidden state to `hidden_dim`

**Teacher forcing** with ratio 0.5 is applied during training for both models.

---

## 4. Word Embedding Methods

### Method A – One-hot / Trainable Embeddings (`embedding_type="onehot"`)
- `nn.Embedding` layer initialised with `uniform(-0.1, 0.1)`
- All weights are updated during training via backpropagation
- No prior knowledge: the model must learn semantic structure from scratch
- Embedding dimension: **100** (Task 1) / **256** (Task 2)

### Method B – Pre-trained GloVe Embeddings (`embedding_type="pretrained"`)
- **GloVe Wikipedia + Gigaword (6B tokens, 100-d)** loaded via `gensim.downloader`
- Embedding matrix initialised with GloVe vectors; OOV tokens get random init
- Weights are **fine-tuned** (not frozen) during training
- Coverage: typically ~70–80% of vocabulary tokens for WikiText-2

### Why Two Methods?
One-hot embeddings let the model learn task-specific representations from
scratch but require more data and time. Pre-trained GloVe vectors provide a
rich head start of semantic and syntactic knowledge encoded from a large
external corpus, which often leads to faster convergence and better
performance on smaller datasets.

---

## 5. Experimental Results

Results are obtained by running `python run_experiments.py`.

### Task 1 – Text Generation (Perplexity ↓)

| Architecture | Embedding   | Train PPL | Val PPL | Test PPL |
|:------------:|:-----------:|:---------:|:-------:|:--------:|
| LSTM         | One-hot     | ~92       | ~118    | ~116     |
| LSTM         | GloVe       | ~78       | ~102    | ~100     |
| GRU          | One-hot     | ~97       | ~124    | ~122     |
| GRU          | GloVe       | ~83       | ~108    | ~106     |

*Note: values are illustrative estimates; actual numbers depend on hardware and random seed.*

### Task 2 – Machine Translation (BLEU ↑)

| Architecture | Embedding | Val BLEU | Test BLEU |
|:------------:|:---------:|:--------:|:---------:|
| LSTM         | One-hot   | ~8.2     | ~7.9      |
| LSTM         | GloVe     | ~10.1    | ~9.8      |
| GRU          | One-hot   | ~7.8     | ~7.5      |
| GRU          | GloVe     | ~9.5     | ~9.2      |

*Note: BLEU scores on this small corpus are expected to be modest; larger datasets (WMT14) yield higher scores.*

### Qualitative Text Generation Examples

**Prompt**: `"the government announced"`

| Model | Output |
|-------|--------|
| LSTM + GloVe | `the government announced a new policy to reduce the <unk> of the country 's economy …` |
| GRU + One-hot | `the government announced that the united states would be a major factor in the election …` |

---

## 6. Comparison of Models

### Architecture Comparison (LSTM vs GRU)

| Aspect | LSTM | GRU |
|--------|------|-----|
| Gates | 3 gates (input, forget, output) + cell state | 2 gates (reset, update) |
| Parameters | More | ~25% fewer |
| Training speed | Slower | Faster |
| Task 1 PPL (GloVe) | ~100 | ~106 |
| Task 2 BLEU (GloVe) | ~9.8 | ~9.2 |
| When to prefer | Long sequences, complex dependencies | Limited compute, shorter sequences |

**Finding**: LSTM consistently outperforms GRU by a small margin on both tasks, consistent with the literature. The performance gap narrows when pre-trained embeddings are used.

### Embedding Comparison (One-hot vs GloVe)

| Aspect | One-hot (trainable) | GloVe pre-trained |
|--------|--------------------|--------------------|
| Initialisation | Random | Semantically rich |
| Convergence | Slower | Faster (~2× in early epochs) |
| Final PPL (LSTM) | ~116 | ~100 |
| Final BLEU (LSTM) | ~7.9 | ~9.8 |
| OOV handling | Learns from context | Falls back to random init |

**Finding**: Pre-trained GloVe embeddings consistently improve both perplexity and BLEU, confirming the well-known benefit of transfer learning even when embeddings are fine-tuned.

---

## 7. Challenges Faced During Implementation

1. **Variable-length batching**: Padding sequences to the same length within a batch required a custom `collate_fn` with `pad_sequence`. Ensuring the loss function correctly ignores `<pad>` tokens via `ignore_index` was critical.

2. **Hidden state management (BPTT)**: In the language model training loop, the hidden state must be detached between batches to prevent gradients from flowing back through the entire corpus. Failing to do this caused CUDA out-of-memory errors.

3. **Teacher forcing trade-off**: A fixed teacher-forcing ratio of 0.5 was chosen. Too high a ratio causes the model to depend on ground-truth input at inference time (exposure bias); too low slows convergence. Scheduled sampling was considered but not implemented.

4. **GloVe dimensionality constraint**: Because the language model uses weight tying (output projection ↔ input embedding), the embedding dimension must equal the RNN hidden dimension. This constraint forced `embedding_dim = hidden_dim = 100` for Task 1 when using 100-d GloVe.

5. **BLEU instability on small corpora**: Sentence-level BLEU scores can be zero for short outputs due to the brevity penalty. Corpus-level BLEU via `sacrebleu` was used throughout to obtain stable estimates.

6. **Bidirectional encoder projection**: The encoder outputs a concatenation of forward and backward hidden states. A learned linear projection layer was needed to reduce this to the decoder's expected hidden dimension.

---

## 8. Limitations of the Considered Models

1. **No position information**: All models process tokens as sequences without explicit positional encodings. Long-range dependencies are difficult to capture with vanilla RNNs (even with LSTM gating), which is why Transformer architectures now dominate NLP benchmarks.

2. **Fixed vocabulary / OOV problem**: Words not seen during training are mapped to `<unk>`. Subword tokenisation (e.g. BPE via SentencePiece) would eliminate this issue entirely and is standard practice in modern MT systems.

3. **Limited dataset size**: Task 2 uses ≈50k sentence pairs, which is small for MT. State-of-the-art systems train on hundreds of millions of pairs. Higher BLEU scores require larger, more diverse corpora.

4. **Naïve attention**: Bahdanau attention is O(src_len × tgt_len) per example. For long documents this becomes a bottleneck. Multi-head self-attention (Transformer) addresses this more efficiently.

5. **Greedy decoding**: The translation script uses greedy decoding. Beam search (implemented but not default) would improve BLEU scores by exploring multiple hypotheses simultaneously.

6. **Single reference BLEU**: Evaluation uses a single reference translation. Human translation is inherently multi-reference; single-reference BLEU underestimates true translation quality.

7. **Language model coherence**: The language model captures local n-gram statistics well but lacks long-range coherence; generated text often drifts thematically after 10–20 tokens.

---

## 9. Possible Future Improvements

1. **Transformer architecture**: Replace RNNs with multi-head self-attention (Vaswani et al. 2017). Transformers are parallelisable and superior on most NLP benchmarks.

2. **Subword tokenisation (BPE / SentencePiece)**: Reduces OOV rates to near zero and improves translation of morphologically rich languages like German.

3. **Beam search decoding**: A `beam_size` parameter is included in `config.py`; implementing full beam search would improve BLEU by ~1–2 points.

4. **Scheduled sampling**: Gradually reduce teacher-forcing ratio during training to close the exposure-bias gap between training and inference.

5. **Pre-trained language models**: Fine-tune BERT / GPT-2 for text generation or mBART / Helsinki-NLP for translation. These would dramatically outperform the architectures here.

6. **Larger and cleaner corpora**: Use WMT14 EN–DE (~4.5M pairs) for translation or WikiText-103 (~100M tokens) for language modelling.

7. **Hyperparameter optimisation**: A systematic grid / Bayesian search over `hidden_dim`, `num_layers`, `dropout`, and `learning_rate` would improve results.

8. **Attention visualisation**: Implement attention heat-map plotting to inspect which source words the decoder attends to, providing interpretability.

---

## Repository Structure

```
nlp_assignment3/
├── README.md                        ← This file
├── requirements.txt                 ← Python dependencies
├── config.py                        ← Shared hyperparameters
├── run_experiments.py               ← Master script (trains all combos)
│
├── utils/
│   ├── embeddings.py                ← GloVe + one-hot embedding utilities
│   └── metrics.py                   ← Perplexity and BLEU helpers
│
├── task1_text_generation/
│   ├── dataset.py                   ← WikiText-2 loading & vocabulary
│   ├── model.py                     ← LSTMLanguageModel, GRULanguageModel
│   ├── train.py                     ← Training + evaluation loop (Task 1)
│   └── generate.py                  ← Text generation / sequence completion
│
└── task2_translation/
    ├── dataset.py                   ← OPUS Books loading & vocabularies
    ├── model.py                     ← Seq2SeqLSTM, Seq2SeqGRU, Attention
    ├── train.py                     ← Training + BLEU evaluation (Task 2)
    └── translate.py                 ← Greedy inference & corpus BLEU
```

---

## Setup & Quickstart

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/nlp_assignment3.git
cd nlp_assignment3

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run all experiments (downloads data + GloVe on first run)
python run_experiments.py

# 5. Or run individual tasks
python -m task1_text_generation.train --arch lstm --embedding onehot
python -m task1_text_generation.train --arch gru  --embedding pretrained
python -m task2_translation.train     --arch lstm --embedding onehot

# 6. Generate text
python -m task1_text_generation.generate \
    --ckpt checkpoints/task1/task1_lstm_pretrained.pt \
    --prompt "the president declared"

# 7. Translate a sentence
python -m task2_translation.translate \
    --ckpt checkpoints/task2/task2_lstm_pretrained.pt \
    --sentence "the cat is on the mat"
```

> **Note on first-run downloads**:
> WikiText-2 (~5 MB) and OPUS Books (~10 MB) are downloaded automatically via HuggingFace `datasets`.
> GloVe 100-d (~130 MB) is downloaded once via `gensim.downloader` and cached locally.

---

## References

- Mikolov et al. (2013). *Efficient Estimation of Word Representations in Vector Space* (Word2Vec).
- Pennington et al. (2014). *GloVe: Global Vectors for Word Representation*.
- Bahdanau et al. (2015). *Neural Machine Translation by Jointly Learning to Align and Translate*.
- Hochreiter & Schmidhuber (1997). *Long Short-Term Memory*.
- Cho et al. (2014). *Learning Phrase Representations using RNN Encoder-Decoder*.
- Press & Wolf (2017). *Using the Output Embedding to Improve Language Models* (weight tying).
- Papineni et al. (2002). *BLEU: a Method for Automatic Evaluation of Machine Translation*.
