# Mamba (selective state-space model) — Level 6: Researcher / frontier

> **Example problems:** Long-context language modeling, DNA sequence modeling, Audio waveform modeling  ·  **Type:** Self-supervised / supervised — sequence modeling (state-space architecture)  ·  **Guarantee:** No global-optimum guarantee; O(n) time in sequence length with a fixed-size state per step (parallel scan during training), versus attention's O(n²)
> **Used for:** Linear-time sequence modeling for long contexts, as an alternative to attention
> **Level 6 of 6** — researcher: lineage, the linear-recurrence family, hybrids, expressivity theory, applications beyond text, Mamba-2 and Mamba-3, open problems, references, related problems. See sibling files for other levels.

---

## 1. Position: one point in a family of linear recurrences

Mamba (Gu & Dao, arXiv Dec 2023; published at COLM 2024) came out of the structured state-space line: HiPPO's online polynomial projections (Gu et al. 2020), LSSL (2021), S4's diagonal-plus-low-rank parameterization (Gu, Goel & Ré 2022), diagonal simplifications (DSS, Gupta et al. 2022; S4D, Gu et al. 2022), S5's parallel scan (Smith, Warrington & Linderman 2023), and H3 and Hyena, which brought SSMs and long convolutions close to attention on language (Fu et al. 2023; Poli et al. 2023). Its one new idea, input-dependent Δ, B and C, plus a kernel that made that idea fast, closed most of the remaining language-modeling gap at small to medium scale.

In parallel, the linear-attention line (Katharopoulos et al. 2020) and gated linear RNNs (RWKV, RetNet, LRU, Griffin) converged on the same object: a recurrence Sₜ = (transition)ₜ · Sₜ₋₁ + (write)ₜ that is parallel in training and constant-memory in inference. The research questions since 2024 are which transition structure, how big a state, and how much attention to keep.

**Map of the field.**

```mermaid
flowchart TD
    HIPPO["HiPPO 2020: online memory via orthogonal polynomials"] --> S4["S4 2022: structured A, LTI, FFT convolution"]
    S4 --> DIAG["DSS, S4D 2022: diagonal A"]
    DIAG --> S5["S5 2023: MIMO SSM with parallel scan"]
    S4 --> H3["H3, Hyena 2023: SSMs and long convolutions for language"]
    S5 --> MAMBA["Mamba 2023: selective Δ, B, C plus hardware-aware scan"]
    H3 --> MAMBA
    LA["Linear attention 2020"] --> GATED["RetNet, RWKV, GLA 2023-24: decaying or gated linear attention"]
    MAMBA --> M2["Mamba-2 2024: SSD duality, scalar-times-identity A"]
    GATED --> M2
    GATED --> DELTA["DeltaNet 2024, Gated DeltaNet 2025: delta-rule transitions"]
    M2 --> DELTA
    MAMBA --> HYB["Hybrids: Jamba, Zamba, Samba 2024; NVIDIA Mamba-2-Hybrid 2024"]
    MAMBA --> APP["Vision Mamba, VMamba, Caduceus (DNA) 2024"]
    MAMBA --> THEORY["Limits: copying and recall 2023-24, state tracking 2024-25"]
    M2 --> M3["Mamba-3 (2025-26): complex-valued updates, MIMO"]
```

## 2. The linear-recurrence family

Write the state as a matrix Sₜ (for Mamba-2 and linear attention, keys × values per head). Most recent models update it as Sₜ = Gₜ ⊙ Sₜ₋₁ + vₜkₜᵀ or a variant:

| Model | Year | Transition per step | Data-dependent transition? | State per head or channel |
|---|---|---|---|---|
| S4 / S4D | 2022 | fixed structured or diagonal A | no (LTI) | N |
| RetNet | 2023 | fixed scalar decay γ | no | key dim × value dim |
| Mamba | 2023 | diagonal exp(ΔₜA), one Δ per channel | yes, via Δₜ | N (16) per channel |
| GLA | 2024 | diagonal gate on the key dimension | yes | key dim × value dim |
| Mamba-2 | 2024 | scalar aₜ times identity | yes | N (64–256) × head dim |
| Griffin / Hawk (RG-LRU) | 2024 | diagonal gated linear recurrence | yes | width |
| xLSTM (mLSTM) | 2024 | scalar exponential forget gate, matrix memory | yes | key dim × value dim |
| DeltaNet | 2024 | I − βₜkₜkₜᵀ (generalized Householder) | yes, non-diagonal | key dim × value dim |
| Gated DeltaNet | 2025 | αₜ(I − βₜkₜkₜᵀ) | yes, non-diagonal | key dim × value dim |

**Two axes matter.** (i) **State size**: Mamba-1's N = 16 per channel was small, and Mamba-2's SSD made N = 64–256 cheap by casting the work as matrix multiplies. (ii) **Transition structure**: diagonal positive decays (Mamba) only forget. The delta rule (Schlag, Irie & Schmidhuber 2021; parallelized by Yang et al. 2024) can *overwrite* a key's stored value, which helps associative recall and, with negative eigenvalues, state tracking. Yang, Kautz & Hatamizadeh's Gated DeltaNet (ICLR 2025) combines Mamba-2-style gating with the delta rule and reports gains over both.

**Test-time-training view.** The delta rule is one step of online gradient descent on a regression loss ‖Skₜ − vₜ‖². TTT layers (Sun et al. 2024) and Titans (Behrouz et al. 2025) push this further, with the state as the parameters of a small model updated by gradient steps at inference. *This reframing is recent and its practical advantages at scale are not yet settled.*

## 3. Hybrids: how much attention to keep

Pure SSM language models trail Transformers on tasks that need precise retrieval from long context (§4). Interleaving a few attention layers recovers most of the gap:

- **Jamba** (Lieber et al. 2024, AI21): Mamba and attention layers at about a 7:1 ratio, with mixture-of-experts MLPs, and a 256K context.
- **Zamba** (Zyphra 2024): a Mamba backbone with one shared attention block applied periodically.
- **Samba** (Ren et al. 2024): Mamba layers interleaved with sliding-window attention.
- **NVIDIA's controlled study** (Waleffe et al. 2024): at 8B parameters and the same training data, a Mamba-2-Hybrid with a small fraction of attention layers (about 7%) matched or beat the Transformer baseline on standard tasks, while pure Mamba/Mamba-2 lagged on in-context-learning and recall-heavy tasks such as five-shot MMLU and phone-book lookup. *The exact margins are from that report and depend on its training setup.*
- **Pure SSMs at scale** exist too: Falcon Mamba 7B (TII 2024) and Codestral Mamba (Mistral 2024).
- **Distillation** converts pretrained Transformers into SSM or hybrid students, reusing attention weights to initialize the recurrent layers (Wang et al. 2024, "The Mamba in the Llama"; Bick et al. 2024, MOHAWK).

*Industry adoption since 2025 includes several large hybrid models that mix full attention with Mamba-2 or delta-rule layers at roughly 1:3 to 1:7 ratios. Specific model names and ratios are not verified here and change quickly.*

## 4. Theory: what a fixed state can and can't do

- **Copying.** Jelassi et al. (2024) prove that a two-layer Transformer can copy strings of length exponential in its size, while any generalized SSM with a fixed-size state fails once the string's information content exceeds the state. Experiments match: Transformers learn copying faster and generalize to longer strings.
- **Associative recall.** Zoology (Arora et al. 2023) identifies multi-query associative recall as the task separating attention from gated convolutions and recurrences, with the needed state growing with the number of pairs. Based (Arora et al. 2024) formalizes a **recall–throughput trade-off** and lower bounds for recurrent models.
- **State tracking.** Merrill, Petty & Sabharwal (2024) show that Mamba-style SSMs, like Transformers, lie in TC⁰ at fixed precision and depth, so they can't solve NC¹-complete problems such as composing permutations in S₅, "the illusion of state". Grazzi et al. (2025) trace parity-type failures to transition eigenvalues confined to [0, 1) and show that allowing negative eigenvalues (in Mamba or DeltaNet) fixes them. Sarrof, Veitsman & Hahn (2024) characterize which formal languages such SSMs can and can't recognize.
- **Approximation.** Cirone et al. (2024) analyze selective SSMs with rough-path theory: input-dependent (selective) gating lets a linear recurrence approximate a much larger class of path functionals than LTI recurrences can. *The connection to trained models' behaviour is still loose.*
- **In-context learning.** Mamba can learn simple function classes in context (several 2024 studies), though usually less sample-efficiently than Transformers on retrieval-style tasks.
- **Hidden attention.** Because M (Level 5 §4) is an explicit lower-triangular operator, Mamba's token-to-token influence can be read off and visualized like attention maps (Ali, Zimerman & Wolf 2024).

## 5. Beyond text

- **Vision.** Vision Mamba (Zhu et al. 2024) and VMamba (Liu et al. 2024) scan image patches in several directions. MambaOut (Yu & Wang 2024) argues that for ImageNet classification, which is neither long-sequence nor autoregressive, the SSM isn't needed and a gated-CNN baseline does as well. *The vision results remain debated.*
- **Genomics.** Mamba's million-length DNA results led to Caduceus (Schiff et al. 2024), which adds bidirectionality and reverse-complement equivariance. HyenaDNA (Nguyen et al. 2023) was the long-convolution predecessor.
- **Audio and signals.** SaShiMi (Goel et al. 2022) used S4 for raw waveforms. The Mamba paper found selection less helpful on smooth continuous signals, where LTI SSMs are already strong (the "continuous–discrete spectrum").
- **Elsewhere:** time series, point clouds, graphs and offline RL have all received Mamba variants. Quality varies, and many report modest gains over well-tuned baselines.

## 6. Mamba-2 and Mamba-3

- **Mamba-2** (Dao & Gu, ICML 2024): scalar-times-identity A, multi-head structure, B and C produced in parallel with x (attention-like Q, K, V projections), and the SSD chunked algorithm using tensor-core matmuls. It is 2–8× faster than Mamba-1's scan, with state sizes up to 256.
- **Mamba-3**: the `mamba-ssm` package's 2.3.2.post1 release (May 2026) is the first to export a `Mamba3` module. Its code applies rotary-style angles to the state update (a `rope_fraction` parameter), which corresponds to complex-valued transitions, and has an optional multi-input multi-output mode (`is_mimo`, `mimo_rank`). *The accompanying paper's details (a trapezoidal discretization replacing ZOH, its benchmark claims and its venue) are not verified here.*

## 7. Open problems

1. **Minimal attention.** How much attention (how many layers, what window) does a hybrid need to match a Transformer on long-context retrieval? Lower bounds say pure fixed-state models can't do exact recall at scale. The best placement and ratio are empirical.
2. **Expressive yet parallel transitions.** Non-diagonal (delta-rule) and negative-eigenvalue transitions buy recall and state tracking but complicate the scan. What is the most expressive transition class that still trains in near-linear time on matrix-multiply hardware?
3. **Length generalization.** Synthetic tasks extrapolate far beyond training length, but language perplexity doesn't reliably. How should Δ ranges or state normalization be set or adapted for contexts far beyond training?
4. **Scaling laws at the frontier.** Most controlled SSM-vs-Transformer comparisons stop around 8B parameters. Do the exponents match at 100B+, and does the recall gap close with state size?
5. **Inference systems.** Prefix caching, speculative decoding and beam search assume you can rewind a KV cache. With a recurrent state, rewinding requires checkpointing states. Efficient designs for these are still being worked out, especially for hybrids.
6. **Quantization and precision.** The scan's long products of decays are sensitive to precision. Robust low-bit SSM inference is less mature than for Transformers.
7. **Interpretability.** Tools built for attention heads don't transfer directly to recurrent states. What do individual state dimensions store, and when do they get overwritten?
8. **Unifying theory.** SSMs, linear attention, delta rules and test-time training are each special cases of "online regression into a fixed-size memory". A theory that predicts which loss, gate and state size suit which task is missing.

## 8. References (seminal → modern)

- Kalman, R. E. (1960). *A new approach to linear filtering and prediction problems.* (State-space models.)
- Blelloch, G. (1990). *Prefix sums and their applications.*
- Hochreiter, S. & Schmidhuber, J. (1997). *Long short-term memory.*
- Gu, A., Dao, T., Ermon, S., Rudra, A. & Ré, C. (2020). *HiPPO: recurrent memory with optimal polynomial projections.*
- Katharopoulos, A., Vyas, A., Pappas, N. & Fleuret, F. (2020). *Transformers are RNNs: fast autoregressive Transformers with linear attention.*
- Gu, A., Goel, K. & Ré, C. (2022). *Efficiently modeling long sequences with structured state spaces.* (S4.)
- Gu, A., Gupta, A., Goel, K. & Ré, C. (2022). *On the parameterization and initialization of diagonal state space models.* (S4D.)
- Smith, J., Warrington, A. & Linderman, S. (2023). *Simplified state space layers for sequence modeling.* (S5.)
- Fu, D. et al. (2023). *Hungry Hungry Hippos: towards language modeling with state space models.* (H3.)
- Poli, M. et al. (2023). *Hyena hierarchy: towards larger convolutional language models.*
- Orvieto, A. et al. (2023). *Resurrecting recurrent neural networks for long sequences.* (LRU.)
- Gu, A. & Dao, T. (2023). *Mamba: linear-time sequence modeling with selective state spaces.*
- Arora, S. et al. (2023). *Zoology: measuring and improving recall in efficient language models.*
- Dao, T. & Gu, A. (2024). *Transformers are SSMs: generalized models and efficient algorithms through structured state space duality.* (Mamba-2.)
- Yang, S. et al. (2024). *Gated linear attention Transformers with hardware-efficient training.* (GLA.)
- Yang, S. et al. (2024). *Parallelizing linear Transformers with the delta rule over sequence length.* (DeltaNet.)
- Yang, S., Kautz, J. & Hatamizadeh, A. (2025). *Gated delta networks: improving Mamba2 with delta rule.*
- De, S. et al. (2024). *Griffin: mixing gated linear recurrences with local attention for efficient language models.*
- Beck, M. et al. (2024). *xLSTM: extended long short-term memory.*
- Lieber, O. et al. (2024). *Jamba: a hybrid Transformer–Mamba language model.*
- Waleffe, R. et al. (2024). *An empirical study of Mamba-based language models.*
- Jelassi, S., Brandfonbrener, D., Kakade, S. & Malach, E. (2024). *Repeat after me: Transformers are better than state space models at copying.*
- Arora, S. et al. (2024). *Simple linear attention language models balance the recall–throughput tradeoff.* (Based.)
- Merrill, W., Petty, J. & Sabharwal, A. (2024). *The illusion of state in state-space models.*
- Grazzi, R. et al. (2025). *Unlocking state-tracking in linear RNNs through negative eigenvalues.*
- Wang, J. et al. (2024). *The Mamba in the Llama: distilling and accelerating hybrid models.*
- Zhu, L. et al. (2024). *Vision Mamba: efficient visual representation learning with bidirectional state space model.*
- Schiff, Y. et al. (2024). *Caduceus: bi-directional equivariant long-range DNA sequence modeling.*

## 9. Links to related problems

- **In this registry (machine learning):**
  - *Transformer (self-attention)* and *Generative pre-trained transformer (GPT):* the baseline Mamba replaces; Mamba-2 shows that a restricted SSM is masked linear attention.
  - *Hidden Markov models (Baum–Welch):* the HMM forward pass is a linear recurrence on a latent vector with a fixed transition matrix; Mamba's recurrence is input-dependent and not probabilistic.
  - *Vision Transformer (ViT):* Vision Mamba and VMamba are its patch-scanning counterparts.
  - *Multilayer perceptron (backpropagation):* Mamba's backward pass recomputes states instead of storing them, a memory-for-compute trade familiar from activation checkpointing.
  - *Low-rank adaptation (LoRA):* Mamba's Δ projection is itself low-rank (rank ⌈D/16⌉), and LoRA-style fine-tuning applies to its in/out projections.
  - *Principal component analysis (PCA):* the semiseparable view says every off-diagonal block of Mamba's mixing matrix has rank ≤ N, a structured low-rank operator.
- **Outside the registry:** Kalman filtering and linear dynamical systems, LSTM/GRU gating, parallel prefix sums, fast-weight programmers and the delta rule, convolutional sequence models (WaveNet, Hyena), and structured matrices (Toeplitz, semiseparable, low-displacement-rank).

*Uncertainty flags:* Mamba's venue (COLM 2024) and the Mamba-3 paper details are stated from memory; the `Mamba3` module itself was checked in the `mamba-ssm` 2.3.2.post1 source. Hybrid-model ratios and margins (§3) come from the cited reports and vary with setup. The expressivity results (§4) are for fixed precision and depth and say nothing about what training finds. Vision results (§5) are contested. Industry adoption claims are deliberately general.
