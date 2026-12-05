# Low-rank adaptation (LoRA) — Level 5: Graduate

> **Example problems:** Fine-tuning a language model for a new task, Customizing an image generator to a style, Serving many task-specific adapters on one base model  ·  **Type:** Supervised — parameter-efficient fine-tuning  ·  **Guarantee:** No global-optimum guarantee; trains r·(d+k) parameters per adapted d×k weight instead of d·k; no extra inference latency once the update is merged (W + BA)
> **Used for:** Fine-tuning large pretrained models cheaply by learning a small low-rank update to frozen weights
> **Level 5 of 6** — graduate: the factored parameterization and its symmetries, induced gradient dynamics, scaling (α/r vs α/√r, LoRA+), expressivity and approximation, intrinsic-dimension evidence, memory derivation, edge cases, serving. See sibling files for other levels.

---

## 1. Formal setup

Let 𝒲 = {W₀^(ℓ)} be the frozen pretrained weights of the layers chosen for adaptation, with W₀ ∈ ℝ^(d×k). LoRA reparameterizes each as

W(B, A) = W₀ + s · BA,  B ∈ ℝ^(d×r), A ∈ ℝ^(r×k), s = α/r,

and minimizes the task loss ℒ(W(B, A)) over Θ = {(B^(ℓ), A^(ℓ))}. Write G = ∇_W ℒ ∈ ℝ^(d×k) for the gradient with respect to the *effective* weight.

**Image of the parameterization.** {BA} = ℳ_≤r, the set of d × k matrices of rank at most r: a non-convex algebraic variety that is a smooth manifold of dimension r(d + k − r) at points of exact rank r.

**Symmetry.** BA = (BG)(G⁻¹A) for any G ∈ GL(r), so the r(d + k) parameters overcount the r(d + k − r)-dimensional manifold by r². Gradient descent is not invariant to this symmetry: the *balance* between ‖B‖ and ‖A‖ affects the dynamics (Section 3).

## 2. Chain rule and induced dynamics

∂ℒ/∂B = s · G Aᵀ,  ∂ℒ/∂A = s · Bᵀ G.

One gradient-descent step with learning rate η changes the effective update ΔW = sBA by

ΔW⁺ − ΔW = s[(B − ηsGAᵀ)(A − ηsBᵀG) − BA] = −η s² (BBᵀG + GAᵀA) + η² s³ GAᵀBᵀG.

BBᵀ and AᵀA are positive semidefinite with ranges col(B) and row(A), so to first order the step is −η s² (BBᵀG + GAᵀA). So LoRA is **preconditioned gradient descent on ΔW, restricted to the column space of B and the row space of A**.

- **At initialization** (B = 0, A random): ΔW⁺ = −η s² G AᵀA. The first step is the full gradient projected onto a **random r-dimensional subspace of input space**, the row space of A. With A Gaussian (entries of variance σ²) and k ≫ r, AᵀA ≈ kσ² times the orthogonal projector onto row(A), so the first step is a random sketch of G.
- **Thereafter** both factors rotate: the row space of A drifts toward the dominant right singular vectors of the accumulated gradients, and col(B) toward the left ones. LoRA is thus a form of online low-rank approximation of the full fine-tuning trajectory, but not the truncated SVD of the full fine-tuning update.
- **Balance.** Gradient flow on sBA conserves the r × r matrix BᵀB − AAᵀ, a standard result for two-layer linear factorizations. Starting from B = 0 gives the imbalance −AAᵀ, which persists, so the factors stay unbalanced unless weight decay or step-size asymmetry corrects it.

## 3. Scaling: α/r, α/√r and LoRA+

- **The paper's choice.** s = α/r with α fixed. Adam moves each entry of A and B by roughly η per step whatever the gradient's scale, so multiplying s by a constant mostly rescales how fast ΔW moves, like changing the learning rate (with the initialization scaled to match). The paper therefore sets α to the first r it tries and doesn't tune it.
- **Rank stabilization (rsLoRA;** Kalajdzievski 2023). Analyzing the infinite-width, large-r limit, the paper proves that s = α/r makes learning collapse as r grows (relative to rank-stable scaling, the adapter's effect shrinks by a factor 1/√r), and that **s = α/√r** keeps the forward activations and the learning dynamics rank-stable. This makes larger r actually useful for a compute/quality trade-off. `peft` exposes it as `use_rslora`.
- **Asymmetric learning rates (LoRA+;** Hayou, Ghosh & Yu 2024). With width d → ∞ and standard initialization, a shared learning rate for A and B cannot achieve efficient feature learning; B should use a larger rate, η_B = λ η_A with λ ≫ 1. They report 1–2% improvements and up to about 2× faster fine-tuning at the same cost.

## 4. Expressivity and approximation

**Single layer.** If the task-optimal update ΔW* has rank ≤ r, LoRA can represent it exactly. Otherwise, by **Eckart–Young–Mirsky** (see the PCA entry, Level 5), the best rank-r approximation in Frobenius or spectral norm is the truncated SVD, with error (Σ_{i>r} σᵢ(ΔW*)²)^{1/2}. LoRA's gap to full fine-tuning is controlled by the singular-value tail of the full update, *if* training finds the best rank-r point, which isn't guaranteed.

**Whole networks (Zeng & Lee 2024).** For fully connected networks, LoRA can adapt any model f to exactly represent any *smaller* target model f̄ if the LoRA rank ≥ (width of f) × (depth of f̄)/(depth of f); they quantify the error below that threshold. For Transformers, rank (embedding size)/2 suffices to adapt a model to any target of the same size. These are worst-case representational statements; practical ranks are far smaller.

**Optimization (Jang, Lee & Lee 2024).** In the NTK (lazy) regime with N training points, full fine-tuning admits a solution of rank r ≲ √N; LoRA with r ≳ √N has **no spurious local minima**, so gradient descent finds a low-rank solution, and that solution generalizes. Malladi et al. (2023) give evidence that prompt-based fine-tuning of language models often *is* in a kernel-like regime, which makes this result relevant. *Outside the kernel regime, no comparable guarantee is known.*

## 5. Why low rank works: the evidence

- **Intrinsic dimension.** Li et al. (2018) define the intrinsic dimension of a task as the smallest random subspace in which training reaches 90% of full performance. Aghajanyan, Zettlemoyer & Gupta (2021) find it is tiny for pretrained language models: optimizing **200 parameters**, randomly projected into the full space, reaches 90% of full fine-tuning on MRPC with RoBERTa. Larger and longer-pretrained models have *lower* intrinsic dimension.
- **Rank ablations (Hu et al. 2021).** On GPT-3 with W_q and W_v adapted, r = 1 matches r = 64 on WikiSQL and MultiNLI.
- **Subspace analysis.** With φ(A₁, A₂, i, j) = ‖U_{A₁}^(i)ᵀ U_{A₂}^(j)‖_F² / min(i, j) (a normalized Grassmann similarity of top singular subspaces), the top singular direction of ΔW_v at r = 8 and at r = 64 overlap with similarity > 0.5, while the remaining directions look like noise. Two random seeds at r = 64 share a few top directions.
- **Amplification.** At layer 48 of GPT-3 with r = 4, ‖ΔW_q‖_F = 6.91 while the projection of W_q onto ΔW_q's top-r singular directions has norm 0.32: an amplification factor of about **21.5**. ΔW correlates with W more than a random matrix does, but it amplifies directions that W does *not* emphasize: task-relevant features learned in pre-training but left weak.

**Counter-evidence.** Biderman et al. (2024) compare LoRA with full fine-tuning on code and math, with both instruction tuning (about 100K pairs) and continued pre-training (20B tokens). LoRA **substantially underperforms** full fine-tuning in standard low-rank settings but **forgets less** of the source domain, more than weight decay or dropout achieve. Full fine-tuning's updates have rank **10–100× higher** than typical LoRA configurations. Shuttleworth et al. (2024) find LoRA-tuned weights acquire **intruder dimensions**, new high-ranking singular vectors absent under full fine-tuning, and that these cause much of LoRA's (localized) forgetting. *Low rank is an excellent prior for adapting behaviour and style; it is a poor one for injecting large amounts of new knowledge.*

## 6. Memory derivation

For a model with P frozen parameters stored in b_w bytes each, P_L LoRA parameters, activation memory M_act and mixed-precision AdamW:

M_LoRA ≈ b_w P + 16 P_L + M_act,  M_full ≈ 16 P + M_act.

With P_L / P ≈ 10⁻³ to 10⁻², the optimizer term vanishes and memory is dominated by the frozen weights and activations. On GPT-3 the paper measured 1.2 TB → 350 GB. **QLoRA** (Dettmers et al. 2023) attacks the remaining b_w P term: frozen weights in 4-bit NormalFloat (NF4) with double-quantized block constants (about 0.37 bits per parameter saved, roughly 3 GB on a 65B model), computation in bf16, and paged optimizer states. That takes a 65B model from over 780 GB (16-bit fine-tuning) to under 48 GB, on one GPU, without measurable loss against 16-bit fine-tuning on their benchmarks. Activation memory then dominates; gradient checkpointing trades it for recomputation.

## 7. Edge cases

- **Both factors at zero:** stationary forever (∂/∂A = s BᵀG = 0 and ∂/∂B = s G Aᵀ = 0). Exactly one factor must be zero to start at W₀; both nonzero (PiSSA, LoftQ) is fine if W₀ is adjusted to compensate.
- **Weight decay on A, B** shrinks ΔW toward 0, that is, toward the base model: a built-in regularizer toward pre-trained behaviour, but it also interacts with the GL(r) symmetry (it favours balanced factors).
- **Merging into a quantized base:** W₀ + sBA rarely lands on the quantization grid; re-quantizing adds error. Keep adapters unmerged on quantized bases, or use quantization-aware initialization (LoftQ).
- **Merging precision:** merging in bf16 adds rounding error of order ε_bf16·‖W₀‖; unmerging later does not exactly recover W₀. Store the base separately.
- **Adapter composition:** adding two adapters (ΔW₁ + ΔW₂) is exact algebraically, but the behaviours interfere because both were trained against W₀ alone; learned mixing (LoraHub) or task arithmetic partially helps.
- **Non-linear targets:** LoRA applies to any linear map, including embeddings (where `loralib` initializes the roles of A and B the other way round) and convolutions (as low-rank kernels).
- **Dropout on the LoRA path:** applied to x before A in the reference code; it regularizes the adapter only, not the frozen path.
- **Rank larger than needed:** usually harmless with α/√r scaling, wasteful with α/r because learning slows.

## 8. Practical optimizations

- **Training:** freeze and cast the base to bf16 or 4/8-bit; enable gradient checkpointing; fuse the two thin matmuls; with very short adapters, the LoRA branch is memory-bound, so batching tokens matters more than FLOPs.
- **Serving one task:** merge, then serve the plain model.
- **Serving many tasks:** keep one base and batch requests with different adapters. **Punica** (Chen et al. 2023) adds a segmented-gather matrix-vector (SGMV) kernel that batches different adapters in one launch, reporting 12× higher throughput than state-of-the-art serving systems. **S-LoRA** (Sheng et al. 2023) keeps adapters in host memory, pages them into a unified GPU pool shared with the KV cache, and serves **thousands** of adapters on one GPU with up to 4× higher throughput than naive approaches.
- **Even fewer parameters:** VeRA shares one frozen random pair (A, B) across layers and learns only scaling vectors; LoRA-FA freezes A and trains B.

## 9. Adapter lifecycle

```mermaid
flowchart TD
    S0["Start"] --> I["Initialized: A random, B = 0, so ΔW = 0"]
    I -->|"freeze W0; optimize A and B"| T["Training: each step moves ΔW within col(B) and row(A)"]
    T -->|"next minibatch"| T
    T -->|"export"| SV["Saved adapter: A and B, megabytes"]
    SV -->|"merge"| M["Merged: W = W0 + (α/r) B A, zero extra latency"]
    M -->|"unmerge: subtract (α/r) B A"| SV
    SV -->|"load into a shared pool"| MT["Multi-tenant serving: one W0, batched requests across adapters"]
    MT -->|"evict from GPU pool"| SV
```

## 10. Annotated pseudocode

```
class LoRALinear:
    init(W0 ∈ ℝ^(d×k), r, α, p_drop, rs = false):
        self.W0 ← W0 (frozen, possibly 4-bit with dequantize-on-the-fly)
        self.A  ← kaiming_uniform(r × k)          # random row space = first-step sketch of G
        self.B  ← zeros(d × r)                    # ΔW = 0: start exactly at the pretrained model
        self.s  ← α/√r if rs else α/r             # rsLoRA keeps update scale rank-stable
        self.merged ← false

    forward(X ∈ ℝ^(n×k)):
        Y ← X · dequant(W0)ᵀ                       # frozen path: no weight gradient is stored
        if not merged:
            Z ← dropout(X, p_drop) · Aᵀ           # n × r: the r "read" directions
            Y ← Y + s · Z · Bᵀ                     # n × d: the r "write" directions
        return Y                                  # backward: dL/dX flows through W0 and the LoRA path

    merge():   assert not quantized(W0);  W0 ← W0 + s·B·A;  merged ← true

MULTI_ADAPTER_FORWARD(X, adapter_id per row, {(A_t, B_t)}):
    Y ← X · W0ᵀ                                    # one shared dense GEMM for the whole batch
    for each adapter t present in the batch:       # SGMV kernels fuse this loop into one launch
        rows ← indices with adapter_id = t
        Y[rows] += s_t · (X[rows] A_tᵀ) B_tᵀ
    return Y
```

## 11. Synthesis

LoRA restricts the fine-tuning update of each linear map to the variety of rank-≤r matrices, parameterized redundantly as sBA. Its gradient dynamics are preconditioned descent within col(B) × row(A), starting from a random-subspace sketch of the full gradient. Empirically, task adaptation of pretrained models has low intrinsic dimension, so small r suffices for behaviour and style, and theory confirms benign landscapes in the kernel regime and full representational power at large r. Where tasks need many new directions (new domains, continued pre-training), the low-rank prior costs accuracy but buys less forgetting. The engineering payoff is the same in every case: trainable state scales with r(d + k), checkpoints shrink by orders of magnitude, and merged inference is free.
