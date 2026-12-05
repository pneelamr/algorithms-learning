# Mamba (selective state-space model) — Level 5: Graduate

> **Example problems:** Long-context language modeling, DNA sequence modeling, Audio waveform modeling  ·  **Type:** Self-supervised / supervised — sequence modeling (state-space architecture)  ·  **Guarantee:** No global-optimum guarantee; O(n) time in sequence length with a fixed-size state per step (parallel scan during training), versus attention's O(n²)
> **Used for:** Linear-time sequence modeling for long contexts, as an alternative to attention
> **Level 5 of 6** — graduate: discretization, the gating theorem, the semiseparable-matrix view and SSD, parallel-scan and IO analysis, expressivity limits, edge cases, numerics. See sibling files for other levels.

---

## 1. Setup and notation

Input u ∈ ℝ^{L×D} (after the block's input projection and convolution; D here is the inner width). For each channel d = 1..D, an SSM with state hₜ⁽ᵈ⁾ ∈ ℝᴺ runs

hₜ⁽ᵈ⁾ = Āₜ⁽ᵈ⁾ hₜ₋₁⁽ᵈ⁾ + B̄ₜ⁽ᵈ⁾ uₜ⁽ᵈ⁾,  yₜ⁽ᵈ⁾ = Cₜᵀ hₜ⁽ᵈ⁾ + D_skip⁽ᵈ⁾ uₜ⁽ᵈ⁾,

with diagonal A⁽ᵈ⁾ = −diag(exp(A_log⁽ᵈ⁾)) ≺ 0 and selection functions

Bₜ = W_B uₜ ∈ ℝᴺ, Cₜ = W_C uₜ ∈ ℝᴺ (shared over channels),  Δₜ⁽ᵈ⁾ = softplus(b_Δ⁽ᵈ⁾ + (W_Δ↑ W_Δ↓ uₜ)⁽ᵈ⁾), with W_Δ↓ of rank R.

Āₜ = exp(Δₜ A) and B̄ₜ come from discretization (§2). Everything except the recurrence itself is position-wise.

## 2. Discretization and the meaning of Δ

**Zero-order hold.** Hold u constant on [t, t + Δ]. The linear ODE h′ = Ah + Bu has the exact solution

h(t + Δ) = e^{ΔA} h(t) + (∫₀^Δ e^{sA} ds) B u = e^{ΔA} h(t) + A⁻¹(e^{ΔA} − I) B u,

so Ā = exp(ΔA) and B̄ = (ΔA)⁻¹(exp(ΔA) − I) ΔB. For diagonal A everything is elementwise: Āₙ = e^{Δaₙ} and B̄ₙ = (e^{Δaₙ} − 1)/aₙ · Bₙ.

**First-order B̄.** The reference kernels use B̄ = ΔB, the first Taylor term of the ZOH expression: (e^{Δa} − 1)/a = Δ + Δ²a/2 + O(Δ³). The two agree for small |Δa| and differ for large Δ. ZOH's B̄ saturates at −Bₙ/aₙ, while ΔB grows linearly, so "reset" in the reference implementation also amplifies the written input. *The paper's theory (and Theorem 1 below) uses ZOH; the released code uses the first-order form for B̄ and exact exponentials for Ā.*

**Limits.** Since aₙ < 0 and Δ > 0, every Āₙ ∈ (0, 1).

- Δ → 0: Ā → 1 and B̄ → 0. The step ignores the input and preserves the state.
- Δ → ∞: Ā → 0. The step forgets the state and is dominated by the current input (a reset).

Δ is the time-step of the underlying continuous system: selecting Δ per token chooses how much "time" each token is allowed to occupy.

## 3. Theorem 1: selection generalizes gating

**Theorem (Gu & Dao 2023).** With N = 1, A = −1, B = 1, ZOH discretization and Δₜ = softplus(Linear(uₜ)), the recurrence is

hₜ = (1 − gₜ) hₜ₋₁ + gₜ uₜ,  gₜ = σ(Linear(uₜ)).

*Proof.* Let z = Linear(uₜ). Then e^{−Δₜ} = e^{−log(1 + e^z)} = 1/(1 + e^z) = σ(−z) = 1 − σ(z). So Ā = 1 − gₜ, and B̄ = (ΔA)⁻¹(e^{ΔA} − 1)Δ = 1 − e^{−Δ} = gₜ. ∎

This is a GRU-style convex-combination gate. It is why the paper chose softplus for Δ and why Δ is computed from a projection of the input broadcast across channels: the same token should be kept or ignored coherently.

## 4. The matrix view: semiseparable operators and SSD

Unroll the recurrence (one channel, h₀ = 0):

yₜ = Σ_{s≤t} Cₜᵀ (Āₜ Āₜ₋₁ ⋯ Ā_{s+1}) B̄ₛ uₛ  ⇒  y = M u,  M_{ts} = Cₜᵀ (Π_{k=s+1}^{t} Āₖ) B̄ₛ for s ≤ t, and 0 above the diagonal.

**Definition (Dao & Gu 2024).** A lower-triangular M is **N-semiseparable** if every submatrix contained in its lower-triangular part has rank ≤ N. M above is N-semiseparable: any such block factors through the N-dimensional state at the block boundary.

- **LTI (S4):** M_{ts} depends only on t − s, so M is Toeplitz and y = K̄ ∗ u is a convolution (FFT, O(L log L)).
- **Selective (Mamba):** M is semiseparable but not Toeplitz, so convolutions are out and the recurrence or scan is needed.
- **Causal linear attention:** M = (QKᵀ) ⊙ 𝟙[s ≤ t], also low-rank below the diagonal.
- **Mamba-2 / SSD:** restrict Āₜ = aₜ I (scalar times identity). Then M = 𝓛 ⊙ (C Bᵀ) with 𝓛_{ts} = aₜ ⋯ a_{s+1}, i.e. **masked linear attention** with C ↔ Q, B ↔ K, u ↔ V and an input-dependent decay mask 𝓛. This is the "structured state space duality". The same operator has a linear-time recurrent form and a quadratic attention-like form. The SSD algorithm splits the sequence into chunks of length Q: the quadratic form inside each chunk (matrix multiplies, which run on tensor cores) and the recurrence across chunk boundaries. The paper reports it is 2–8× faster than Mamba's scan and allows state sizes of 64–256 (the `mamba_ssm` Mamba-2 default is N = 128, head dimension 64, chunk 256).

## 5. Parallel scan

Each step is the affine map fₜ(h) = āₜ ⊙ h + b̄ₜ (elementwise, since A is diagonal), with b̄ₜ = B̄ₜ uₜ. Represent fₜ by the pair (āₜ, b̄ₜ) and define

(a₂, b₂) • (a₁, b₁) = (a₂ ⊙ a₁, a₂ ⊙ b₁ + b₂),  the pair for f₂ ∘ f₁.

**Associativity.** Function composition is associative, and • is composition written in coordinates. Directly:

((a₃, b₃) • (a₂, b₂)) • (a₁, b₁) = (a₃a₂a₁, a₃a₂b₁ + a₃b₂ + b₃) = (a₃, b₃) • ((a₂, b₂) • (a₁, b₁)).

So hₜ = second component of (fₜ • ⋯ • f₁) applied to h₀, and all prefixes come from one **prefix scan**. Blelloch's work-efficient scan uses O(L) applications of • in O(log L) parallel depth (an up-sweep and a down-sweep). In practice, GPU kernels scan sequentially within a thread's chunk and in parallel across chunks and channels.

## 6. Hardware-aware algorithm and IO complexity

The arithmetic is cheap. The bottleneck is memory traffic between GPU HBM and on-chip SRAM.

- **Naive:** materialize Ā and B̄ of shape (B, L, D, N) in HBM, then scan. IO is Θ(BLDN) reads and writes, N = 16 times the size of the input.
- **Fused (Mamba):** read Δ, u (B·L·D values), B, C (B·L·N each) and A (D·N) into SRAM; discretize, scan and contract with C there; write only y (B·L·D). IO is O(BLD + BLN + DN), a factor ≈ N less.
- **Backward:** don't store the (B, L, D, N) states; recompute them from the same inputs during the backward pass (classic recomputation). Activation memory matches an optimized Transformer with FlashAttention.

Reported effect: the fused scan is up to 20–40× faster than a standard PyTorch scan and faster than FlashAttention-2 beyond length 2K. The 4–5× generation throughput gain mostly comes from having no KV cache, which allows much larger batches.

## 7. Expressivity and its limits

- **Content-based selection is necessary.** An LTI kernel weights position t − k identically for all inputs, so it can't solve selective copying or induction heads beyond what fixed positional patterns allow. Selection fixes this empirically (S4 18.3% vs S6 97.0% on selective copying), and Mamba extrapolates induction heads from length 2⁸ to 2²⁰.
- **Fixed state means bounded memory.** With S state numbers of b bits, at most 2^{Sb} distinct summaries of the past exist, so exactly copying an arbitrary string of length L over alphabet V needs Sb ≥ L log₂ V. Jelassi et al. (2024) make this precise for generalized SSMs and prove that a two-layer Transformer can copy strings of exponential length. Empirically, Transformers learn copying faster and generalize it to longer strings.
- **Associative recall scales with state size.** Zoology (Arora et al. 2023) shows that gated-convolution and recurrent models need state growing with the number of key–value pairs to solve multi-query associative recall. Arora et al. (2024) frame this as a **recall–throughput trade-off**: smaller state means faster generation but worse recall.
- **State tracking.** Merrill, Petty & Sabharwal (2024) show that SSMs such as Mamba, like Transformers, are in (uniform) TC⁰ at fixed depth and precision, so they can't express inherently sequential state tracking such as composing permutations (the S₅ word problem), despite being recurrent. Grazzi et al. (2025) show that Mamba's restriction Āₜ ∈ (0, 1) is the culprit for parity-type tasks; allowing eigenvalues in (−1, 1) recovers them. *These are fixed-precision, fixed-depth results; they bound what a single forward pass can express, not what training finds.*

## 8. Edge cases and practicalities

- **Initialization.** A uses S4D-Real: aₙ = −(n + 1), so the reference code's A_log = log(1..N). The Δ bias is set to softplus⁻¹(Δ₀) with Δ₀ drawn log-uniformly from [0.001, 0.1] (floored at 10⁻⁴), so initial memory horizons 1/(Δ|a|) span several orders of magnitude.
- **Precision.** Keep A_log, Δ and the scan state in fp32 (the reference code keeps A_log in fp32 and the HF config defaults to residuals in fp32); exp(ΔA) of large negative arguments underflows harmlessly to 0. A_log and the D skip are excluded from weight decay.
- **Packed sequences.** The state flows across document boundaries in a packed batch unless it's reset. Training code needs per-document resets (or separate sequences), or one document leaks into the next.
- **Padding.** With left-padding for batched generation, pad tokens pass through the recurrence and perturb the state unless they're masked (Δ forced small or inputs zeroed).
- **Bidirectional tasks.** The scan is causal. Encoders (DNA, vision) run a second scan in reverse (Caduceus; Vision Mamba).
- **Length extrapolation for language.** Synthetic tasks extrapolate well, but language-model perplexity beyond the training length isn't guaranteed. Learned Δ ranges set an effective receptive field. *Work such as DeciMamba (Ben-Kish et al. 2024) reports degradation beyond training length and proposes fixes; the picture is still forming.*
- **Real vs complex A.** Real diagonal A is the default and works for text and DNA. Complex A (the S4D-Lin initialization) helped on continuous signals such as audio in the paper's ablations: selection hurts somewhat on smooth signals, where LTI SSMs excel.
- **Conv and skip terms.** The width-4 causal convolution supplies cheap local context before selection. D_skip ⊙ u is a residual path inside the SSM.

## 9. Complexity derivation

Per token and layer, with model width D, inner width D_in = 2D, state N and Δ rank R:

- in_proj 2·D·2D_in = 8D², out_proj 2·D_in·D = 4D², x_proj 2·D_in·(R + 2N), dt_proj 2·R·D_in: **≈ 12D² FLOPs** for D ≫ N, R;
- conv: 2·4·D_in; discretize + scan + readout: about 10·D_in·N FLOPs, i.e. **O(D·N)**;
- total O(D² + DN) per token: linear in L for a sequence, constant per generated token.

A Transformer layer has about 24D² projection and MLP FLOPs per token plus 4tD for attention at position t. Two Mamba layers carry roughly the parameters of one Transformer layer (Mamba-130M has 24 layers where the comparable 125M Transformer has 12), so per-token FLOPs match up to the attention term, and the attention term is what grows. Training: O(B·L·(D² + DN)) work, O(log L) depth for the scan, O(B·L·D) activation memory with recomputation. Generation state: O(D·N + D·k_conv) per layer, versus O(t·D) for a KV cache.

## 10. The equivalent views

```mermaid
flowchart LR
    A["Continuous ODE: h' = A h + B u"] -->|"ZOH with step Δ"| B["Recurrence: h_t = Ā_t h_(t-1) + B̄_t u_t"]
    B -->|"unroll"| C["y = M u, M lower-triangular N-semiseparable"]
    C -->|"Δ, B, C constant"| D["Toeplitz M: convolution (S4, FFT)"]
    C -->|"A_t = a_t I"| E["Masked linear attention: (C Bᵀ) ⊙ decay mask (Mamba-2 SSD)"]
    B -->|"pairs (Ā, B̄u) compose associatively"| F["Parallel prefix scan: O(L) work, O(log L) depth"]
    B -->|"N = 1, A = -1, B = 1"| G["Gated RNN: h = (1 - g) h + g u, g = σ(z)"]
```

## 11. Annotated pseudocode: fused selective scan

```
FusedSelectiveScan(u, Δ_raw, A_log, B, C, D_skip; chunk length Q):
    # inputs in HBM: u, Δ_raw: (L, D)   B, C: (L, N)   A_log: (D, N)
    # one thread block per (batch, group of channels); everything below lives in SRAM/registers
    A ← −exp(A_log)                                  # fp32
    h ← 0  (channels × N)
    for chunk c = 1..⌈L/Q⌉:
        load u, Δ_raw, B, C for positions in c       # O(Q·(D + N)) reads: no (L, D, N) tensor in HBM
        Δ ← softplus(Δ_raw + b_Δ)                    # fused with the load
        for t in chunk (scan: sequential per thread, parallel across threads via the • operator):
            ā ← exp(Δ[t] ⊗ A)                         # (channels × N), each entry in (0, 1)
            h ← ā ⊙ h + (Δ[t] ⊗ B[t]) · u[t]           # B̄ = ΔB, then add
            y[t] ← h · C[t] + D_skip ⊙ u[t]           # contract over N right away
        write y for chunk c to HBM                     # O(Q·D) writes
        save h at chunk boundary (optional, small)    # lets backward restart per chunk
    return y

Backward: reload the same inputs, recompute h chunk by chunk from the saved boundary states,
and accumulate gradients for u, Δ, A, B, C, D_skip. The (L, D, N) states are never stored.
```

## 12. Synthesis

Mamba is a diagonal linear recurrence whose step size, input map and readout are chosen per token. The ZOH view explains Δ as time-step and Theorem 1 shows that selection is gating. Unrolled, the layer is an N-semiseparable matrix: Toeplitz in the LTI case (convolution), masked linear attention in the scalar-A case (Mamba-2's duality), and computable in O(L) work and O(log L) depth because affine maps compose associatively. The engineering contribution is to scan in SRAM and recompute in the backward pass, so the N-times-larger state never touches HBM. The price of a fixed-size state is information-theoretic: exact copying and many-item associative recall need memory that grows with what must be recalled. That is why the frontier (Level 6) is about larger states, better transition structure and hybrids with attention.
