# Transformer (self-attention) — Level 5: Graduate

> **Example problems:** Machine translation (English → German), Text summarization, Speech recognition  ·  **Type:** Supervised / self-supervised — sequence modeling (neural network architecture)  ·  **Guarantee:** No global-optimum guarantee (non-convex training); self-attention costs O(n²·d) time and O(n²) memory per layer for sequence length n
> **Used for:** Modeling sequences by letting every token directly weigh every other token; the backbone of modern language, vision and speech models
> **Level 5 of 6** — graduate: formal definitions, equivariance, the √d_k and softmax-Jacobian argument, expressivity and its limits, rank collapse, normalization and optimization, IO-aware attention, edge cases. See sibling files for other levels.

---

## 1. Formal definitions

A sequence is a matrix X ∈ ℝⁿˣᵈ (row i = token i). For one head with W^Q, W^K ∈ ℝᵈˣᵈᵏ, W^V ∈ ℝᵈˣᵈᵛ, define

A(X) = softmax_row( X W^Q (X W^K)ᵀ / √d_k + M ) ∈ ℝⁿˣⁿ, Att(X) = A(X) · X W^V,

where M ∈ {0, −∞}ⁿˣⁿ encodes the mask (causal: Mᵢⱼ = −∞ iff j > i). A is row-stochastic: every row lies in the simplex Δⁿ⁻¹. Multi-head attention concatenates h heads and applies W^O ∈ ℝ^{h·dᵥ × d}. A **pre-LN block** is

X ← X + MHA(LN(X)), X ← X + FFN(LN(X)),

and a Transformer is a composition of such blocks between an embedding (plus positional information) and a read-out. The encoder–decoder model of Vaswani et al. adds cross-attention: the same Att with queries from the decoder stream and keys/values from the encoder output.

## 2. Symmetry: permutation equivariance

**Proposition.** Without positional information and with M = 0, every block is permutation-equivariant: for any permutation matrix P, Block(PX) = P·Block(X).

*Proof.* Row-wise maps (LN, FFN, the projections) commute with row permutations. For attention, (PXW^Q)(PXW^K)ᵀ = P(XW^Q W^Kᵀ Xᵀ)Pᵀ. Row-wise softmax commutes with conjugation by P, because it permutes the entries within each row and permutes the rows. So A(PX) = P A(X) Pᵀ, and Att(PX) = P A(X) Pᵀ P X W^V = P·Att(X). ∎

Consequences: (i) order must be injected (absolute sinusoidal or learned embeddings, relative biases, rotary embeddings); (ii) a Transformer without positions is a natural **set** model, whose permutation-invariant read-out (e.g. mean-pooling) gives a set function; (iii) the causal mask breaks equivariance and, in decoder-only models, itself leaks some positional information.

## 3. Paradigm: content-based addressing as kernel smoothing

Row i of Att is Σⱼ κ(qᵢ, kⱼ) vⱼ / Σⱼ κ(qᵢ, kⱼ) with κ(q, k) = exp(qᵀk/√d_k): a **Nadaraya–Watson kernel smoother** with a learned, asymmetric exponential kernel (Tsai et al. 2019). Two other views are useful:

- **Message passing on a complete graph** with input-dependent edge weights. GCN-style layers fix the weights by the graph; attention learns them per input. Masks restrict the graph (causal, local, sparse).
- **The residual stream** (Elhage et al. 2021): each block reads from and writes additively to a shared d-dimensional stream. Attention heads move information *between* positions; MLPs transform it *within* a position.

Training is plain maximum likelihood with SGD-type optimizers; the design choice is to make the computation graph shallow in sequence length (O(1) path) and wide in parallelism.

## 4. Why divide by √d_k: variance and the softmax Jacobian

If q, k ∈ ℝᵈᵏ have independent entries with mean 0 and variance 1, then E[qᵀk] = 0 and Var[qᵀk] = Σᵢ Var(qᵢkᵢ) = d_k. A Monte Carlo check with d_k = 64 gives a standard deviation of 8.01. Dividing by √d_k restores unit variance at initialization.

Why that matters: for a = softmax(s), the Jacobian is

∂a/∂s = diag(a) − aaᵀ.

If one logit dominates by a margin Δ, then a → eₖ, every entry of the Jacobian is O(e^{−Δ}), and gradients through the attention weights vanish. Scores of spread √d_k ≈ 8 drive softmax into that saturated regime at initialization (Level 3: weights 0.99966 / 0.00034 / 10⁻⁷). Scaling keeps the entropy of A away from 0 early in training, so W^Q and W^K receive useful gradient. Some later models instead normalize q and k ("QK-norm") or learn the temperature.

## 5. Expressivity and its limits

- **Universal approximation.** With positional encodings, Transformers are universal approximators of continuous sequence-to-sequence functions on compact domains, and without them of continuous permutation-equivariant functions (Yun, Bhojanapalli, Rawat, Reddi & Kumar, ICLR 2020). The construction uses many layers and is not efficient.
- **Turing completeness** holds with *arbitrary-precision* arithmetic and hard attention, given unbounded decoding steps (Pérez, Marinković & Barceló, ICLR 2019; JMLR 2021).
- **Fixed-depth limits.** Hahn (TACL 2020) shows that soft- and hard-attention Transformers of fixed size cannot robustly compute PARITY or recognize Dyck-2 as length grows (for soft attention, the output's sensitivity to any single input symbol must shrink). Merrill & Sabharwal (TACL 2023) place log-precision Transformers inside uniform TC⁰. So, unless TC⁰ = NC¹, they cannot solve some sequential problems in one forward pass, e.g. composing many permutations.
- **Chain of thought** raises the ceiling: with a number of intermediate decoding steps polynomial in n, decoder-only Transformers can simulate polynomial-time computation (Merrill & Sabharwal, ICLR 2024; Feng et al., NeurIPS 2023). *(These results depend on precision and attention-type assumptions; the exact statements differ between papers.)*

## 6. Depth without skip connections: rank collapse

Dong, Cordonnier & Loukas (ICML 2021) show that **pure** self-attention, with no residuals and no MLPs, converges doubly exponentially in depth to a rank-1 matrix: every token's representation becomes the same. Residual connections prevent it, and MLPs (through their Lipschitz constants) slow it. That gives one theoretical reason why the "add" in "add & norm" is essential, and why very deep Transformers need careful initialization. A related failure is attention entropy collapse (Zhai et al., ICML 2023), where attention becomes nearly one-hot during training and destabilizes it.

## 7. Normalization placement and optimization

- **Post-LN** (original): x ← LN(x + F(x)). At initialization the expected gradient of the parameters near the output is large (Xiong et al., ICML 2020), so a learning-rate **warmup** is necessary. The 4000-step warmup in the original schedule is not cosmetic.
- **Pre-LN:** x ← x + F(LN(x)). Gradients are well-behaved at initialization, and training is stable without (or with short) warmup. It is standard in GPT-style models, sometimes with a final LN. The cost: the residual stream's norm grows with depth, and the last layers can contribute less (Liu et al., EMNLP 2020, analyse the post-LN/pre-LN trade-off and propose Admin initialization).
- **Adam with β₂ = 0.98, label smoothing 0.1:** label smoothing raises perplexity but improved BLEU in the original paper. It acts as a regularizer against over-confident softmax outputs.
- **Exposure bias.** Teacher forcing trains on gold prefixes, but inference conditions on model prefixes. Scheduled sampling and sequence-level training address this, with mixed results.

## 8. Complexity, derived

For a decoder-only model with N non-embedding parameters, L layers, context length n and width d:

- **Forward FLOPs per token** ≈ 2N + 2·L·n·d. The first term is the matmuls (each parameter is used once in a multiply-add); the second is the QKᵀ and AV products (Kaplan et al. 2020). Training ≈ 3× forward, so about 6N FLOPs per token when n ≪ 12d.
- **Activation memory** per sequence: O(L·n·d) for the stream, plus O(L·h·n²) if attention matrices are materialized for the backward pass.
- **KV cache** for generation: 2·L·n·d numbers per sequence (keys and values for every layer and past position). At 16 bits, with L = 32, d = 4096 and n = 8192, that's 2 × 32 × 8192 × 4096 × 2 bytes ≈ **4.3 GB**. Multi-query and grouped-query attention cut it by sharing K, V across heads.
- **Lower bound for exact attention.** Assuming the Strong Exponential Time Hypothesis, exact self-attention needs time quadratic in n (Keles, Wijewardena & Hegde, ALT 2023). Alman & Song (NeurIPS 2023) show that subquadratic *approximate* attention is possible when the entries of Q and K are bounded by o(√log n), and SETH-hard otherwise.

## 9. IO-aware exact attention

Standard attention writes S = QKᵀ (n × n) to GPU high-bandwidth memory (HBM), reads it back for softmax, and writes it again: Θ(nd + n²) HBM accesses. **FlashAttention** (Dao, Fu, Ermon, Rudra & Ré, NeurIPS 2022) tiles Q, K, V into on-chip SRAM blocks and uses an **online softmax** (Milakov & Gimelshein 2018), so S is never materialized. That takes Θ(n²d²/M) HBM accesses for SRAM size M; the paper proves no exact algorithm can do asymptotically better for all M in [d, nd]. The arithmetic is unchanged; the speed-up comes from memory traffic. The backward pass recomputes S from the stored row-wise log-sum-exp instead of storing A.

## 10. One pre-LN decoder block during generation

```mermaid
flowchart LR
    X["Residual stream at new position t"] --> N1["LayerNorm"]
    N1 --> P["Project to q_t, k_t, v_t"]
    P --> C["Append k_t, v_t to the KV cache: positions 1..t"]
    C --> S["Scores q_t · k_j / √d_k for j ≤ t"]
    S --> SM["Softmax over j: causal by construction"]
    SM --> AV["Weighted sum of cached values"]
    AV --> O["Output projection W_O"]
    O --> R1["Add to residual stream"]
    X --> R1
    R1 --> N2["LayerNorm"]
    N2 --> F["FFN: expand to 4d, nonlinearity, project back"]
    F --> R2["Add to residual stream"]
    R1 --> R2
    R2 --> NX["Next block, or read-out to next-token logits"]
```

## 11. Annotated pseudocode: attention with an online softmax

```
FlashAttentionForward(Q, K, V ∈ ℝⁿˣᵈ, block sizes B_r, B_c):
    for each query block Qᵢ (B_r rows), loaded into fast memory:
        m ← −∞ (B_r),  ℓ ← 0 (B_r),  O ← 0 (B_r × d)         # running max, normalizer, numerator
        for each key/value block (Kⱼ, Vⱼ) (B_c rows):
            S ← Qᵢ Kⱼᵀ / √d                                  # B_r × B_c tile; never written to HBM
            if causal: set entries with key index > query index to −∞
                       (skip tiles entirely above the diagonal: about half the work)
            m_new ← max(m, rowmax(S))                        # new running max per row
            P ← exp(S − m_new)                               # exponents ≤ 0: no overflow
            c ← exp(m − m_new)                               # rescales what was accumulated so far
            ℓ ← c·ℓ + rowsum(P)
            O ← c·O + P Vⱼ
            m ← m_new
        Oᵢ ← O / ℓ                                           # exact softmax(QKᵀ/√d)V for these rows
        Lᵢ ← m + log ℓ                                       # log-sum-exp, saved for the backward pass
```

Invariant after processing blocks 1..j: O/ℓ equals the softmax-weighted average over keys in blocks 1..j, and m is their maximum score. Exactness follows because rescaling by exp(m − m_new) converts every earlier term to the new reference maximum. A pure-Python check against direct softmax on random 7 × 3 inputs agrees to 1e−16.

## 12. Edge cases

- **Fully masked rows** (a padding query, or a sequence of only padding) give softmax over all −∞, which is NaN. Use a large finite negative, or zero out such rows explicitly.
- **Low precision.** In fp16, QKᵀ can overflow before scaling; scale Q first, or use bf16. Always subtract the row max before exponentiating.
- **Length generalization.** Sinusoidal PE extrapolates poorly in practice; learned absolute PE can't extrapolate at all. Relative schemes (T5 biases, ALiBi, RoPE with scaling) behave better but not perfectly.
- **Search vs model errors in translation.** Larger beams can *lower* BLEU (Koehn & Knowles 2017). Exact MAP search often returns the empty string (Stahlberg & Byrne 2019): the model, not the search, is miscalibrated toward short outputs, hence length normalization.
- **Attention sinks.** Trained models often park attention mass on the first token or delimiters. Removing those tokens from a sliding window degrades generation unless they are kept (Xiao et al., ICLR 2024).
- **Tokenization artifacts.** BPE splits rare words. Copying names and numbers across languages relies on attention to sub-word pieces, a common source of translation errors.

## 13. Synthesis

A Transformer layer is a learned, input-dependent averaging operator (row-stochastic A) interleaved with per-token MLPs, wrapped in residual connections. Its symmetry is permutation equivariance, broken deliberately by positions and masks. Its scaling choices (√d_k, normalization placement, warmup) exist to keep the softmax and the residual stream in a trainable regime. Its expressive power is broad in the limit but bounded at fixed depth and precision (TC⁰), which chain of thought partly lifts. Its cost is quadratic in length, provably so for exact attention under SETH, so practical progress has come from IO-aware exact kernels and from KV-cache and memory engineering rather than from beating n².
