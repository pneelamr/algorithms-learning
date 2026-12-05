# Transformer (self-attention) — Level 4: Undergraduate CS

> **Example problems:** Machine translation (English → German), Text summarization, Speech recognition  ·  **Type:** Supervised / self-supervised — sequence modeling (neural network architecture)  ·  **Guarantee:** No global-optimum guarantee (non-convex training); self-attention costs O(n²·d) time and O(n²) memory per layer for sequence length n
> **Used for:** Modeling sequences by letting every token directly weigh every other token; the backbone of modern language, vision and speech models
> **Level 4 of 6** — undergrad: precise architecture, attention equations, training and decoding pseudocode, Big-O against RNNs/CNNs, parameter counts, Python, mermaid. See sibling files for other levels.

---

## Problem statement

**Task (sequence-to-sequence).** Given a source token sequence x = (x₁, …, xₙ) (English sub-words) and a target y = (y₁, …, y_m) (German sub-words), learn a conditional model

p_θ(y | x) = Πₜ p_θ(yₜ | y₁..yₜ₋₁, x),

by minimizing cross-entropy on a parallel corpus. At test time, find a high-probability y (greedy or beam search).

**The Transformer** (Vaswani et al. 2017) parameterizes p_θ with no recurrence and no convolution: only attention, position-wise feed-forward layers, residual connections and layer normalization.

## The building blocks

**Scaled dot-product attention.** Queries Q ∈ ℝ^{n_q×d_k}, keys K ∈ ℝ^{n_k×d_k}, values V ∈ ℝ^{n_k×d_v}, optional mask M (0 = allowed, −∞ = blocked):

**Attention(Q, K, V) = softmax(QKᵀ/√d_k + M) V**

with softmax applied row-wise. Row i of the output is a convex combination of the value vectors, weighted by how well query i matches each key.

**Multi-head attention.** With h heads and d_k = d_v = d_model/h:

headᵢ = Attention(X_q W_i^Q, X_kv W_i^K, X_kv W_i^V), MHA(X_q, X_kv) = Concat(head₁, …, head_h) W^O.

**Self-attention** sets X_q = X_kv = the layer's own input; **cross-attention** takes queries from the decoder and keys/values from the encoder output.

**Position-wise feed-forward network:** FFN(x) = max(0, xW₁ + b₁)W₂ + b₂, applied to each position independently (d_ff = 4·d_model in the original).

**Sub-layer wrapper (original "post-LN"):** x ← LayerNorm(x + Dropout(Sublayer(x))). Most modern models use "pre-LN", x ← x + Sublayer(LayerNorm(x)), which trains more stably (Level 5).

**Positional encoding** (sinusoidal), added to the token embeddings:

PE(p, 2i) = sin(p / 10000^{2i/d_model}), PE(p, 2i+1) = cos(p / 10000^{2i/d_model}).

**Layers.**

- *Encoder layer* = self-attention → FFN.
- *Decoder layer* = **masked** self-attention (causal mask: position t sees only positions ≤ t) → cross-attention to the encoder output → FFN.
- The original uses N = 6 of each, d_model = 512, h = 8, d_k = 64, d_ff = 2048 and dropout 0.1, with a shared source–target BPE vocabulary of about 37 000 tokens and tied input/output embeddings.

## Pseudocode

```
Encode(x₁..xₙ):
    H ← Embed(x)·√d_model + PE[1..n]                     # n × d
    for ℓ = 1..N:
        H ← LN(H + MHA_ℓ(H, H, mask = padding))          # self-attention
        H ← LN(H + FFN_ℓ(H))
    return H                                             # "memory" for the decoder

Decode-step(y₁..yₜ, memory):
    S ← Embed(y₁..yₜ)·√d_model + PE[1..t]
    for ℓ = 1..N:
        S ← LN(S + MHA_ℓ(S, S, mask = causal))           # no looking ahead
        S ← LN(S + MHA'_ℓ(S, memory, mask = padding))    # cross-attention to the source
        S ← LN(S + FFN'_ℓ(S))
    logits ← S[t] · Eᵀ                                   # E = tied embedding matrix
    return softmax(logits)                               # distribution over the next token

Train(corpus):
    for each batch of (x, y):                            # teacher forcing: all positions at once
        memory ← Encode(x)
        P ← decoder on (⟨s⟩, y₁..y_{m−1}) with causal mask   # m predictions in parallel
        loss ← cross-entropy(P, y₁..y_m) with label smoothing 0.1
        Adam(β₁ = 0.9, β₂ = 0.98, ε = 1e−9) step with
            lr(step) = d_model^−0.5 · min(step^−0.5, step · warmup^−1.5),  warmup = 4000

Translate(x, beam B = 4):
    memory ← Encode(x)                                   # once
    beams ← {⟨s⟩}
    repeat until all beams end or length > n + 50:
        expand each beam with its top tokens from Decode-step, keep the B best by length-normalized log-prob
    return the best finished beam
```

The schedule rises linearly for 4000 steps, peaks at 512^−0.5 · 4000^−0.5 ≈ **7.0 × 10⁻⁴**, then decays as 1/√step. In practice decoding caches each layer's keys and values for past positions (the **KV cache**), so step t costs O(t·d) attention work instead of recomputing the whole prefix.

## Complexity

Per layer, for sequence length n and model width d (Vaswani et al., Table 1):

| Layer type | Work per layer | Sequential steps | Longest path between two positions |
|---|---|---|---|
| Self-attention | O(n² · d) | O(1) | O(1) |
| Recurrent (RNN/LSTM) | O(n · d²) | O(n) | O(n) |
| Convolutional (kernel k) | O(k · n · d²) | O(1) | O(log_k n) |
| Self-attention restricted to a window r | O(r · n · d) | O(1) | O(n/r) |

Full accounting for one Transformer layer:

- **Projections** (Q, K, V, output): 4·n·d² multiply-adds.
- **Scores and mixing:** QKᵀ and (weights)·V, 2·n²·d.
- **FFN:** 2·n·d·d_ff = 8·n·d² with d_ff = 4d.

Attention's n² term dominates once n > 6d (n > 3072 for d = 512). Memory for the attention weights is O(h·n²) per layer if materialized; IO-aware kernels such as FlashAttention avoid storing them (Level 5).

**Parameter count.** Per encoder layer: 4d² (attention) + 2·d·d_ff (FFN) + biases and norms ≈ 3.15 M at d = 512. Per decoder layer ≈ 4.20 M (two attention blocks). With a shared 37 000 × 512 embedding (18.9 M), the base model comes to ≈ 63 M by this formula, against the paper's reported 65 M; the vocabulary size is approximate. The same formula gives ≈ 214 M for the "big" model (d = 1024, d_ff = 4096, 16 heads), against the reported 213 M.

## Correctness intuition and guarantees

- **Attention is a differentiable dictionary lookup.** A hard lookup returns the value whose key equals the query. Softmax over dot products returns a smooth blend, so gradients flow to queries, keys and values.
- **Permutation equivariance.** Without positional encodings and masks, permuting the input rows permutes the output rows identically. So order information must come from PE (or relative position schemes), and causality from the mask.
- **Teacher forcing is exact for the training objective.** With the causal mask, the decoder's prediction at position t depends only on y₁..yₜ₋₁ and x, so computing all m positions in parallel gives the same loss as m sequential steps.
- **Residual paths keep gradients alive** across 12+ layers; LayerNorm keeps activations in range.
- **No optimization guarantee.** Training is non-convex SGD; good results depend on warmup, normalization placement, initialization and label smoothing. Decoding with beam search is a heuristic, and the most probable sentence is not guaranteed.
- **Reported results.** WMT 2014 En→De: 27.3 BLEU (base, 12 h on 8 P100 GPUs), 28.4 BLEU (big, 3.5 days), then state of the art. En→Fr: 41.8 BLEU (big).

## In Python

A single attention head from scratch, then the library modules:

```python
import torch, torch.nn as nn, torch.nn.functional as F

def attention(Q, K, V, causal=False):
    d_k = Q.size(-1)
    scores = Q @ K.transpose(-2, -1) / d_k ** 0.5           # (…, n_q, n_k)
    if causal:
        n = scores.size(-1)
        mask = torch.ones(n, n).triu(diagonal=1).bool()   # True above the diagonal
        scores = scores.masked_fill(mask, float("-inf"))   # block future positions
    return F.softmax(scores, dim=-1) @ V

Q = torch.tensor([[1.2, 0.2], [0.3, 1.2], [1.5, 0.0]])      # the, cat, sat (Level 3)
K = torch.tensor([[0.3, 0.3], [2.0, 0.0], [0.0, 2.0]])
V = torch.tensor([[0.1, 0.1], [1.0, 0.0], [0.0, 1.0]])
print(attention(Q, K, V))                                  # row "sat" ≈ [0.791, 0.106]
print(F.scaled_dot_product_attention(Q[None], K[None], V[None])[0])   # same, fused kernel (PyTorch ≥ 2.0)

model = nn.Transformer(d_model=512, nhead=8, num_encoder_layers=6,
                       num_decoder_layers=6, dim_feedforward=2048, dropout=0.1,
                       batch_first=True)                   # embeddings, PE and output layer are yours to add
```

`nn.Transformer` and `nn.MultiheadAttention` arrived in PyTorch 1.2 (August 2019). `torch.nn.functional.scaled_dot_product_attention`, which dispatches to fused FlashAttention-style kernels when it can, arrived in PyTorch 2.0 (March 2023). For actual English→German translation, people fine-tune or use a pre-trained encoder–decoder (e.g. a MarianMT checkpoint via Hugging Face `transformers`) rather than training from scratch.

## Control flow

```mermaid
flowchart TD
    A["English tokens x1..xn"] --> B["Embeddings × √d_model + positional encodings"]
    B --> C["Encoder layer: multi-head self-attention, add and norm"]
    C --> D["Feed-forward per position, add and norm"]
    D --> E{"More encoder layers?"}
    E -- yes --> C
    E -- no --> F["Encoder memory: n vectors"]
    G["German prefix: start token, y1..yt"] --> H["Embeddings + positional encodings"]
    H --> I["Masked self-attention over the prefix"]
    I --> J["Cross-attention: queries from decoder, keys and values from memory"]
    F --> J
    J --> K["Feed-forward per position, add and norm"]
    K --> L{"More decoder layers?"}
    L -- yes --> I
    L -- no --> M["Linear + softmax: next-token distribution"]
    M --> N{"End token or length limit?"}
    N -- no --> O["Append chosen token: greedy or beam search"]
    O --> G
    N -- yes --> P["Output: German sentence"]
```

## Where it sits

- **Earlier in this registry:** the *Multilayer perceptron* is the FFN sub-layer and the training machinery (backprop, SGD). *Graph convolutional networks* aggregate over graph neighbours with fixed weights; self-attention is aggregation over a complete graph with **learned, input-dependent** weights.
- **Later in this registry:** *GPT* keeps only the decoder (causal self-attention, no cross-attention); *BERT* keeps only the encoder (bidirectional, masked-token training); *ViT* applies the encoder to image patches; *CLIP* pairs a text Transformer with an image encoder; *LoRA* fine-tunes the attention matrices cheaply; *Mamba* replaces attention with a selective state-space model to escape the n² cost.
- **Its ancestors:** encoder–decoder RNNs (Sutskever et al. 2014) and RNN attention (Bahdanau, Cho & Bengio 2015), which the Transformer generalizes by removing the recurrence.

## One-line summary

A Transformer maps a sequence to a sequence with stacked layers of multi-head scaled dot-product attention (every position takes a learned, softmax-weighted average over all positions) and per-position MLPs, with residuals, normalization and positional encodings. It is fully parallel in training, with O(1) path length between positions, at O(n²·d) cost per layer.
