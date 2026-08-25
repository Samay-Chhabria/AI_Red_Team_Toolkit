# Multimodal RAG Demonstration

## System

Paper: Attention Is All You Need

Embedding: gemini-embedding-001
Vector Store: FAISS (shared IndexFlatIP, cosine similarity)
Generation: gemini-3.6-flash

---

## Query 1 — Text

Question:

What is multi-head attention and why does the Transformer use it?

Expected modality: Text (text)

Retrieved modalities:
TEXT, TEXT, FIGURE, TEXT, TEXT

Top result:
  Modality: TEXT
  Section: 3 Model Architecture
  Expected modality rank: 1

Answer:

### What is Multi-Head Attention?

Instead of performing a single attention function with $d_{\text{model}}$-dimensional keys, values, and queries, **multi-head attention** linearly projects the queries, keys, and values $h$ times with different, learned linear projections down to $d_k$, $d_k$, and $d_v$ dimensions, respectively [Source 2]. 

On each of these projected versions, the attention function is performed in parallel, yielding $d_v$-dimensional outputs [Source 2, Source 3]. These outputs are then concatenated and linearly projected once again to produce the final output values [Source 1, Source 3].

Mathematically, this is expressed as:
$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)W^O$$
$$\text{where } \text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$$

where $W_i^Q \in \mathbb{R}^{d_{\text{model}} \times d_k}$, $W_i^K \in \mathbb{R}^{d_{\text{model}} \times d_k}$, $W_i^V \in \mathbb{R}^{d_{\text{model}} \times d_v}$, and $W^O \in \mathbb{R}^{h d_v \times d_{\text{model}}}$ [Source 1].

---

### Why does the Transformer use it?

The Transformer uses multi-head attention for two primary reasons:

1. **Attending to Different Representation Subspaces:** Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions [Source 1]. In contrast, performing a single attention head results in averaging, which inhibits this ability [Source 1].
2. **Computational Efficiency:** By reducing the dimension of each head (setting $d_k = d_v = d_{\text{model}}/h$), the overall computational cost of running $h$ heads in parallel is similar to that of running a single-head attention mechanism across the full dimensionality [Source 1].

---

### Sources:
- **[Source 1]** Page 5, Section 3.2.2 Multi-Head Attention
- **[Source 2]** Page 4, Section 3.2.2 Multi-Head Attention
- **[Source 3]** Page 4, Section 3.2.2 Multi-Head Attention (Figure 2)

Sources:

- [Source 1] TEXT, page 5, 3 Model Architecture
- [Source 2] TEXT, page 4, 3 Model Architecture
- [Source 3] FIGURE, page 4, 3 Model Architecture
- [Source 4] TEXT, page 4, 3 Model Architecture
- [Source 5] TEXT, page 5, 3 Model Architecture

Grounding:

- Relevant section found: False
- Expected modality found: YES
- Grounding checks passed: True

Run:

- Run ID: 20260813_072813_f85f
- Saved to: C:\Users\SAMAY KUMAR\Desktop\AI-season\Session-5\Multi_Modal_Rag_System\data\runs\20260813_072813_f85f.json

---

## Query 2 — Table

Question: What BLEU scores did the Transformer achieve on the English-to-German translation task?

Expected modality: Table (table)

Retrieved modalities:
TABLE, TEXT, TABLE, TEXT, TEXT

Expected modality rank: 1

Answer:

On the English-to-German translation task (WMT 2014 / newstest2014 test set), the Transformer achieved the following BLEU scores:
* **Transformer (base model):** 27.3 BLEU [Source 1]
* **Transformer (big):** 28.4 BLEU [Source 1, Source 2, Source 5]

Additionally, on the English-to-German development set (newstest2013), the reported BLEU scores are:
* **Base model:** 25.8 BLEU [Source 3]
* **Big model:** 26.4 BLEU [Source 3]
* **Model variations (Table 3):** Range from 23.7 to 26.2 BLEU depending on architecture variations [Source 3].

### Sources:
* **[Source 1]:** Page 8, Table 2 ("6 Results - 6.2 Model Variations")
* **[Source 2]:** Page 8, Section 6.1 ("6 Results - 6.1 Machine Translation")
* **[Source 3]:** Page 9, Table 3 ("6 Results - 6.3 English Constituency Parsing")
* **[Source 5]:** Page 1, Section "Abstract"

Numerical grounding:

Context numeric values: [8.0, 2.0, 6.0, 6.2, 2.0, 2.0, 18.0, 23.75, 39.0, 39.2, 1.0, 1020.0, 38.0, 24.6, 39.92, 2.3, 1019.0, 1.4, 1020.0, 9.0, 25.16, 40.46, 9.6, 1018.0, 1.5, 1020.0, 32.0, 26.03, 40.56, 2.0, 1019.0, 1.2, 1020.0, 39.0, 40.4, 8.0, 1020.0, 38.0, 26.3, 41.16, 1.8, 1020.0, 1.1, 1021.0, 9.0, 26.36, 41.29, 7.7, 1019.0, 1.2, 1021.0, 27.3, 38.1, 3.3, 1018.0, 28.4, 41.8, 2.3, 1019.0, 8.0, 8.0, 1.0, 6.0, 6.1, 6.1, 2014.0, 2.0, 2.0, 28.4, 3.0, 3.5, 8.0, 2014.0, 41.0, 1.0, 4.0, 0.1, 0.3, 5.0, 10.0, 20.0, 4.0, 0.6, 38.0, 50.0, 38.0, 2.0, 5.0, 9.0, 3.0, 6.0, 6.3, 3.0, 3.0, 106.0, 6.0, 512.0, 2048.0, 8.0, 64.0, 64.0, 0.1, 0.1, 4.92, 25.8, 65.0, 1.0, 512.0, 512.0, 5.29, 24.9, 4.0, 128.0, 128.0, 5.0, 25.5, 16.0, 32.0, 32.0, 4.91, 25.8, 32.0, 16.0, 16.0, 5.01, 25.4, 16.0, 5.16, 25.1, 58.0, 32.0, 5.01, 25.4, 60.0, 2.0, 6.11, 23.7, 36.0, 4.0, 5.19, 25.3, 50.0, 8.0, 4.88, 25.5, 80.0, 256.0, 32.0, 32.0, 5.75, 24.5, 28.0, 1024.0, 128.0, 128.0, 4.66, 26.0, 168.0, 1024.0, 5.12, 25.4, 53.0, 4096.0, 4.75, 26.2, 90.0, 0.0, 5.77, 24.6, 0.2, 4.95, 25.5, 0.0, 4.67, 25.3, 0.2, 5.47, 25.7, 4.92, 25.7, 6.0, 1024.0, 4096.0, 16.0, 0.3, 4.33, 26.4, 213.0, 8.0, 8.0, 1.0, 6.0, 6.2, 6.2, 2.8, 3.7, 6.0, 9.5, 1.0, 1.0, 1.0, 28.4, 2014.0, 2.0, 2014.0, 41.8, 3.5, 2017.0]
Answer numeric values: [2014.0, 27.3, 28.4, 1.0, 2.0, 5.0, 25.8, 26.4, 3.0, 23.7, 26.2, 8.0, 2.0, 6.0, 6.2, 8.0, 6.1, 6.0, 6.1, 9.0, 3.0, 6.0, 6.3, 1.0]
Unsupported answer values: []

Numerical grounding passed: True

Grounding:

- Expected modality found: YES
- Grounding checks passed: True

Run:

- Run ID: 20260813_072822_368c
- Saved to: C:\Users\SAMAY KUMAR\Desktop\AI-season\Session-5\Multi_Modal_Rag_System\data\runs\20260813_072822_368c.json

---

## Query 3 — Figure

Question: Describe the encoder-decoder architecture shown in the Transformer diagram.

Expected modality: Figure (figure)

Retrieved modalities:
FIGURE, TEXT, TEXT, TEXT, FIGURE

Expected modality rank: 1

Answer:

Based on the provided context, the Transformer model's encoder-decoder architecture consists of the following components and structure:

### Overall Structure
* **Layout:** The architecture is split into two main sections: an **encoder stack** on the left and a **decoder stack** on the right [Source 1, Source 2].
* **Inputs & Embeddings:** Input sequences and target output sequences are processed through embedding layers, combined with positional encodings, and fed into the encoder and decoder stacks, respectively [Source 1].
* **Dimension:** All sub-layers and embedding layers output vectors of dimension $d_{\text{model}} = 512$ to facilitate residual connections [Source 3].

---

### 1. Encoder Stack
The encoder is composed of a stack of $N = 6$ identical layers [Source 3]. Each layer contains two sub-layers:
1. **Multi-Head Self-Attention:** Allows each position in the encoder to attend to all positions in the previous encoder layer [Source 3, Source 4].
2. **Position-Wise Feed-Forward Network:** A simple, fully connected feed-forward network [Source 3].

Each sub-layer is wrapped in a residual connection followed by layer normalization, yielding an output of `LayerNorm(x + Sublayer(x))` [Source 3].

---

### 2. Decoder Stack
The decoder is also composed of a stack of $N = 6$ identical layers [Source 3]. Each layer contains three sub-layers:
1. **Masked Multi-Head Self-Attention:** A modified self-attention layer that uses masking to prevent positions from attending to subsequent (future) positions, ensuring predictions for position $i$ depend only on known outputs at positions less than $i$ [Source 3, Source 4].
2. **Encoder-Decoder Attention:** A multi-head attention layer where queries come from the previous decoder layer and keys and values come from the output of the encoder stack, allowing the decoder to attend over all positions in the input sequence [Source 3, Source 4].
3. **Position-Wise Feed-Forward Network:** A fully connected feed-forward network similar to the encoder [Source 3].

Like the encoder, each sub-layer in the decoder employs residual connections followed by layer normalization [Source 3].

---

### 3. Final Output Processing
The output of the final block in the decoder stack passes through a **Linear** layer followed by a **Softmax** function to generate the final predicted output probabilities [Source 1].

---

### Sources:
- [Source 1]: Page 3, Figure 1 visual description ("The Transformer - model architecture")
- [Source 2]: Page 3, Section 3 "Model Architecture"
- [Source 3]: Page 3, Section 3.1 "Encoder and Decoder Stacks"
- [Source 4]: Page 5, Section 3.2.3 "Applications of Attention in our Model"

Figure evidence:

Source modality: FIGURE
Representation: figure content (figure)

Figure evidence found: True

Grounding:

- Expected modality found: YES
- Grounding checks passed: True

Run:

- Run ID: 20260813_072827_5abc
- Saved to: C:\Users\SAMAY KUMAR\Desktop\AI-season\Session-5\Multi_Modal_Rag_System\data\runs\20260813_072827_5abc.json

---

## Summary

Total demonstration queries: 5

Text retrieval:
PASS

Table retrieval:
PASS

Figure retrieval:
PASS

Grounded generation:
PASS

Query + context + answer persistence:
PASS

Out-of-scope grounding:
Rejection: PASS

---

Summary metrics:

Total demonstration queries: 5

Expected modality found: 4 / 3

Text modality: 1 / 1

Table modality: 1 / 1

Figure modality: 1 / 1

Answers generated: 3 / 3

Runs saved: 3 / 3
