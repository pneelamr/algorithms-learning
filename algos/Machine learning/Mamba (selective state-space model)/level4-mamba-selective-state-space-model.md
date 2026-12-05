# Mamba (selective state-space model) — Level 4: Undergraduate CS

> **Example problems:** Long-context language modeling, DNA sequence modeling, Audio waveform modeling  ·  **Type:** Self-supervised / supervised — sequence modeling (state-space architecture)  ·  **Guarantee:** No global-optimum guarantee; O(n) time in sequence length with a fixed-size state per step (parallel scan during training), versus attention's O(n²)
> **Used for:** Linear-time sequence modeling for long contexts, as an alternative to attention
> **Level 4 of 6** — undergrad: SSMs and discretization, the selection mechanism, the Mamba block, pseudocode, Big-O, Python, mermaid. See sibling files for other levels.

---

## Problem statement

**Sequence modeling.** Map an input sequence x₁, …, x_L ∈ ℝᴰ to outputs y₁, …, y_L ∈ ℝᴰ **causally** (yₜ may depend only on x≤ₜ). For long-context language modeling the outputs feed a softmax over the vocabulary and the model is trained to predict token t + 1 with cross-entropy, as for GPT.

A Transformer layer computes yₜ from all of x≤ₜ through attention: O(L²D) time per layer, and a cache of O(tD) keys and values when generating token t. **Mamba** (Gu & Dao 2023) replaces attention with a **selective state-space model**: a recurrence with a fixed-size state whose parameters depend on the current input. That gives O(LD) time and an O(D) state per layer (for fixed state size N), with training parallelized by a scan.

## From state-space models to selection

**Continuous SSM.** For one input channel, a latent state h(t) ∈ ℝᴺ evolves as

h′(t) = A h(t) + B x(t),  y(t) = C h(t),

with A ∈ ℝᴺˣᴺ, B ∈ ℝᴺˣ¹ and C ∈ ℝ¹ˣᴺ. Mamba runs D such SSMs in parallel, one per channel, each with a **diagonal** A (N numbers) and state size N = 16 by default.

**Discretization** with step size Δ > 0 (zero-order hold, ZOH):

Ā = exp(ΔA),  B̄ = (ΔA)⁻¹(exp(ΔA) − I) · ΔB,

hₜ = Ā hₜ₋₁ + B̄ xₜ,  yₜ = C hₜ.

The official kernels and the Hugging Face port use ZOH for A but the simpler B̄ = ΔB, a first-order approximation of the ZOH formula.

**S4: linear time-invariant (LTI).** If Δ, A, B and C are the same at every step, unrolling gives yₜ = Σₖ C Āᵏ B̄ xₜ₋ₖ, a **convolution** with kernel K̄ = (CB̄, CĀB̄, …, CĀᴸ⁻¹B̄). S4 (Gu, Goel & Ré 2022) trains with FFT convolutions in O(L log L) and generates with the recurrence. But the kernel is the same whatever the input, so the model **cannot choose** what to store based on content.

**S6: selection.** Mamba makes three parameters functions of the input at each position:

- Bₜ = Linear_N(xₜ),  Cₜ = Linear_N(xₜ),
- Δₜ = softplus(bias + Linear_D(Linear_R(xₜ))), a low-rank projection with R = ⌈D/16⌉,
- A stays an input-independent parameter, but Āₜ = exp(ΔₜA) still varies with t through Δₜ.

The system is now **time-varying**, so the convolution trick is gone. Mamba computes the recurrence directly, with a hardware-aware **parallel scan**.

## The Mamba block

The layer stacks one homogeneous block (no separate MLP block), with expansion factor E = 2, inner width D_in = E·D:

1. **in_proj:** D → 2·D_in, split into a main branch u and a gate branch z.
2. **Causal depthwise conv1d** on u (kernel width 4), then SiLU.
3. **Selective SSM** on u, giving y (per-channel Δₜ; Bₜ and Cₜ shared across channels).
4. **Gate:** y ⊙ SiLU(z).
5. **out_proj:** D_in → D.
6. Pre-norm (RMSNorm) and a residual connection around the whole block.

Most parameters (3·E·D²) sit in the two projections. **Mamba-130M** check: D = 768, D_in = 1,536, N = 16, R = 48, 24 blocks, vocabulary 50,280 with tied input/output embeddings. Per block: in_proj 2,359,296 + out_proj 1,179,648 + x_proj (to Δ, B, C) 122,880 + dt_proj 75,264 + A 24,576 + skip D 1,536 + conv 7,680 + norm 768 = 3,771,648. Times 24, plus the embedding (38,615,040) and a final norm (768), gives **129,135,360**, exactly the parameter count of the released `state-spaces/mamba-130m-hf` checkpoint.

## Pseudocode

```
SelectiveSSM(u ∈ ℝ^{L×D_in}; params A_log ∈ ℝ^{D_in×N}, W_x, W_dt, b_dt, D_skip):
    A ← −exp(A_log)                          # strictly negative, diagonal per channel
    (dt_low, B, C) ← split(u W_x)             # widths R, N, N   (B, C: L×N, shared by channels)
    Δ ← softplus(dt_low W_dt + b_dt)          # L × D_in, positive
    h ← 0  (D_in × N)
    for t = 1..L:                             # done as a parallel scan in training
        Ā ← exp(Δ[t] ⊗ A)                     # D_in × N, entries in (0, 1)
        h ← Ā ⊙ h + (Δ[t] ⊗ B[t]) ⊙ u[t]       # B̄ = ΔB (first-order), broadcast over N
        y[t] ← h · C[t] + D_skip ⊙ u[t]        # read out: contract over N
    return y

MambaBlock(x ∈ ℝ^{L×D}):
    r ← x
    (u, z) ← split(RMSNorm(x) W_in)           # each L × D_in
    u ← SiLU(CausalConv1d_k4(u))
    y ← SelectiveSSM(u) ⊙ SiLU(z)
    return r + y W_out

Generate one token (recurrent mode), per layer:
    keep conv buffer (last 3 inputs, D_in each) and SSM state h (D_in × N)
    update both with the new position in O(D·D_in + D_in·N) time
```

## Complexity

B = batch, L = length, D = model width, D_in = 2D, N = state size (16).

| Quantity | Mamba layer | Attention layer |
|---|---|---|
| Training time | O(B·L·D²) projections + O(B·L·D_in·N) scan | O(B·L·D²) projections + O(B·L²·D) attention |
| Training activation memory | O(B·L·D_in) with recomputation (states not stored) | O(B·L·D) with FlashAttention |
| Scan depth (parallel steps) | O(log L) | — |
| Generation, time per token | O(D² + D_in·N), constant in t | O(D² + t·D), grows with t |
| Generation, cache size | O(D_in·N), constant | O(t·D), grows with t |

Materializing Ā and B̄ for every position would need O(B·L·D_in·N) memory, N = 16 times more than the input. Mamba's fused kernel avoids this: it loads Δ, A, B and C from GPU main memory (HBM) into on-chip SRAM, discretizes and scans there, writes only y back, and recomputes the states in the backward pass. The paper reports this gives the same memory footprint as an optimized Transformer with FlashAttention.

## Correctness intuition

1. **Stability.** A = −exp(A_log) < 0 and Δ > 0, so every entry of Ā = exp(ΔA) lies in (0, 1). The recurrence is a contraction and the state can't blow up, however long the sequence.
2. **Selection is gating.** With N = 1, A = −1 and B = 1, the update is hₜ = (1 − gₜ)hₜ₋₁ + gₜxₜ with gₜ = σ(Linear(xₜ)) (the paper's Theorem 1, using the ZOH formula for B̄). Large Δ resets the state to the current input; small Δ keeps the state and ignores the input. Level 3 ran this by hand.
3. **The scan computes the same thing.** Each step is an affine map h ↦ aₜh + bₜ. Composition of affine maps is associative, so a parallel prefix scan returns exactly the sequential states, up to floating-point reassociation.
4. **Why LTI fails and selection works.** An LTI kernel weights position t − k by the same C Āᵏ B̄ whatever the tokens are, so it can't skip filler or retrieve by content. On the paper's selective-copying task, the S4 layer reached 18.3% and the S6 layer 97.0% in the same architecture.

## Guarantees and results

- **Computational:** O(L) time and O(1) state (in L) per layer, exact recurrence semantics, parallel training. These are guarantees.
- **Statistical:** none. It's a deep non-convex model trained by SGD, like a Transformer.
- **Empirical (Gu & Dao 2023):** Mamba-3B outperforms Transformers of the same size and matches Transformers twice its size, in pretraining perplexity and downstream evaluations. It has 4–5× higher generation throughput than a similar-size Transformer. On induction heads, trained at length 256, it extrapolates to about 1M tokens (4000× longer). DNA (human genome) and audio results improve with context up to million-length sequences.

## In Python

```python
from transformers import AutoTokenizer, MambaForCausalLM

tok = AutoTokenizer.from_pretrained("state-spaces/mamba-130m-hf")
model = MambaForCausalLM.from_pretrained("state-spaces/mamba-130m-hf")
print(sum(p.numel() for p in model.parameters()))   # 129135360 (input/output embeddings are tied)

ids = tok("My code is 7. Um, so, anyway, my code is", return_tensors="pt").input_ids
out = model.generate(ids, max_new_tokens=5)          # recurrent mode: constant work per new token
print(tok.decode(out[0]))
```

A single block from the authors' package (needs an NVIDIA GPU for the fused CUDA kernels):

```python
import torch
from mamba_ssm import Mamba

block = Mamba(d_model=768, d_state=16, d_conv=4, expand=2).to("cuda")
x = torch.randn(2, 4096, 768, device="cuda")
y = block(x)   # shape (2, 4096, 768)
```

**Versions.** The paper appeared on arXiv on Dec 1, 2023. `mamba-ssm` 1.0.1 reached PyPI on Dec 4, 2023, with its companion `causal-conv1d` 1.0.0 on Dec 3. `mamba-ssm` 2.0.0 (Jun 3, 2024) added the Mamba-2 block, and 2.3.2.post1 (May 9, 2026) is the first release whose `__init__` also exports a `Mamba3` module. In Hugging Face `transformers`, `MambaForCausalLM` first shipped in 4.39.0 (Mar 21, 2024). The `-hf` checkpoints were created on the Hub on Mar 6, 2024. Without the CUDA kernels, `transformers` falls back to a slower PyTorch path; for training, `MambaConfig(use_mambapy=True)` switches that fallback from the naive loop to the pure-PyTorch parallel scan of the mamba.py project. Defaults in both libraries: state size 16, conv width 4, expand 2, dt rank ⌈D/16⌉.

## Control flow

```mermaid
flowchart TD
    A["Tokens → embeddings x (L × D)"] --> B["RMSNorm, then in_proj to 2·D_in"]
    B --> C["Main branch u"]
    B --> Z["Gate branch z"]
    C --> D["Causal depthwise conv1d (width 4), SiLU"]
    D --> E["From u: Δ = softplus(low-rank linear), B = linear, C = linear"]
    E --> F["Discretize: Ā = exp(ΔA), B̄ = ΔB"]
    F --> G{"Training or generating?"}
    G -- training --> H["Fused parallel scan over all L positions in SRAM"]
    G -- generating --> I["One recurrent step: h = Ā·h + B̄·u, using cached h"]
    H --> J["y = C·h + D_skip·u"]
    I --> J
    Z --> K["SiLU(z)"]
    J --> L["y ⊙ SiLU(z), out_proj, add residual"]
    K --> L
    L --> M{"More layers?"}
    M -- yes --> B
    M -- no --> N["Final norm, tied LM head, next-token softmax"]
```

## Where it sits

- **In this registry:** *Transformer (self-attention)* and *GPT* are what Mamba replaces: same training objective, different sequence mixer. *Hidden Markov models (Baum–Welch)* share the form of a linear recurrence over a latent state (the HMM forward pass), though Mamba isn't probabilistic. *Vision Transformer (ViT)* has Mamba counterparts that scan image patches (Vision Mamba, VMamba).
- **Ancestors:** classical linear state-space models and Kalman filters; gated RNNs (LSTM, GRU), whose gates Δ generalizes; HiPPO and S4, which made long-range SSMs trainable.
- **Siblings:** linear attention, RWKV, RetNet, gated linear attention and xLSTM, all recurrent-in-inference, parallel-in-training models. Mamba-2 shows that a restricted selective SSM is a form of masked linear attention (Level 6).

## One-line summary

Mamba is a stack of gated blocks whose sequence mixer is a diagonal state-space recurrence with input-dependent step size Δ and input-dependent B and C. Selection lets it keep or discard each token based on content, and a fused, recomputing parallel scan trains it in O(L), while generation costs the same per token at position 10 or 1,000,000.
