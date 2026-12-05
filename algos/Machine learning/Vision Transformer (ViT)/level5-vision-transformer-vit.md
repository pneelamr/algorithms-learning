# Vision Transformer (ViT) — Level 5: Graduate

> **Example problems:** Image classification (ImageNet), Medical image classification, Backbone for detection and segmentation  ·  **Type:** Supervised — image classification (transformer architecture)  ·  **Guarantee:** No global-optimum guarantee; attention costs O(N²·d) for N = HW/P² patches; weaker built-in assumptions than CNNs, so it needs large-scale pretraining to match them (Dosovitskiy et al. 2021)
> **Used for:** Applying a standard transformer to images by treating fixed-size patches as tokens
> **Level 5 of 6** — graduate: formal model, symmetry and expressivity results, the inductive-bias / data trade-off, positional encodings, training stability, complexity, edge cases, optimizations. See sibling files for other levels.

---

## 1. Formal model

An image is x ∈ ℝ^(H×W×C). Fix P | H, W and let N = HW/P². The **patch operator** Π : ℝ^(H×W×C) → ℝ^(N×P²C) reads non-overlapping P × P × C blocks in raster order. With parameters θ = (E, b_E, x_cls, E_pos, {blocks}, head):

- **Embedding:** Z⁰ = [x_clsᵀ; Π(x)E + 1b_Eᵀ] + E_pos ∈ ℝ^((N+1)×D).
- **Attention head:** A(Z) = softmax(ZW_Q (ZW_K)ᵀ / √d_h) ZW_V, with W_Q, W_K, W_V ∈ ℝ^(D×d_h); the softmax is row-wise. **MSA**(Z) = [A₁(Z) ‖ … ‖ A_h(Z)] W_O.
- **Pre-LN block:** Z′ = Z + MSA(LN(Z)); B(Z) = Z′ + MLP(LN(Z′)), with MLP(u) = W₂ GELU(W₁u + b₁) + b₂ applied row-wise.
- **Classifier:** f_θ(x) = softmax(W_head LN(Zᴸ)₀ + b_head), where Zᴸ = B_L ∘ … ∘ B_1(Z⁰).

Training minimizes the empirical risk (1/n) Σᵢ −log f_θ(xᵢ)_{yᵢ} plus weight decay, a non-convex problem solved by Adam/AdamW; there is no global-optimality guarantee. In the paper, pre-training on multi-label JFT uses a sigmoid cross-entropy and an MLP head; fine-tuning uses a zero-initialized linear head.

## 2. Symmetries: what the architecture forces

Let S_N act on the N patch rows (the class-token row stays fixed).

**Proposition 1 (permutation equivariance).** If E_pos = 0, then for every permutation σ, Bℓ(σZ) = σBℓ(Z) for every block, hence (Zᴸ)₀ and f_θ are **invariant** to σ.

*Proof.* LN, the MLP and the residual adds act row-wise, so they commute with row permutations. For attention, (σZ)W_Q(σZ W_K)ᵀ = σ(ZW_QW_KᵀZᵀ)σᵀ; the row-wise softmax commutes with simultaneous row/column permutation, and multiplying by σZW_V gives σA(Z). The class-token row is fixed by σ and its attention weights are a permuted list of the same values, so its output is unchanged. ∎

So without positions, ViT computes a symmetric function of the multiset of patches: the "bag of patches". Level 3 constructs two images with identical patch multisets and different labels, which no such model can separate. Learned E_pos breaks the symmetry; nothing in the architecture ties E_pos to the 2-D grid, but trained embeddings show clear row/column structure.

**Translation.** A CNN with global pooling is (up to boundary effects) invariant to shifts of the input. ViT with absolute E_pos is not even equivariant to shifts by whole patches, because a shifted patch meets a different position vector. Translation invariance must be *learned* from data and augmentation (random crops). Relative position biases (Swin) restore equivariance to patch-multiple shifts within the attention computation.

## 3. Expressivity: attention can be convolution

**Theorem (Cordonnier, Loukas & Jaggi 2020).** A multi-head self-attention layer with N_h heads of dimension D_h, output dimension D_out and a relative positional encoding of dimension D_p ≥ 3 can express any convolutional layer with kernel size √N_h × √N_h and min(D_h, D_out) output channels.

*Construction.* Use a quadratic relative encoding so that head k's attention logit is −α‖δ − Δ_k‖² + const for the relative offset δ between query and key pixel. As α → ∞, head k attends to exactly the pixel at offset Δ_k (a hard one-hot), so the N_h heads gather the N_h kernel taps, and W_O applies the per-tap channel mixing. ∎

So a sufficiently wide MSA layer *contains* convolution as a special case, and the paper found that trained attention layers on pixels do learn grid-like local patterns. The practical gap between ViTs and CNNs is therefore not about expressivity but about **inductive bias**: which functions are easy to reach with limited data and gradient descent. ViT does not use relative encodings by default, so the theorem shows what attention *can* express, not what plain ViT is pushed toward.

## 4. The inductive-bias / data trade-off

ViT replaces architectural priors (locality, weight sharing over space) with data. The empirical evidence, from the original paper's controlled experiments (ImageNet top-1 after fine-tuning at 384):

| Pre-training set | ViT-B/16 | ViT-L/16 | ViT-H/14 |
|---|---|---|---|
| ImageNet-1k (1.3M) | 77.9 | 76.5 | — |
| ImageNet-21k (14M) | 84.0 | 85.2 | 85.1 |
| JFT-300M (303M) | 84.2 | 87.1 | 88.0 |

Three later results sharpen the picture:

- **Augmentation substitutes for data.** DeiT (Touvron et al. 2021) trains ViT-B on ImageNet-1k alone to 81.8% with RandAugment, Mixup/CutMix, random erasing, stochastic depth and repeated augmentation, plus 83.4% with a distillation token learning from a CNN teacher. "How to train your ViT?" (Steiner et al. 2022) quantifies it: the right augmentation and regularization roughly match a **10× larger dataset**, at about the same compute.
- **Self-supervision substitutes for labels.** MAE (He et al. 2022) masks 75% of patches, encodes only the visible 25%, reconstructs pixels with a light decoder, and reaches 87.8% with ViT-H using ImageNet-1k only.
- **Scaling is smooth.** Zhai et al. (2022) fit saturating power laws of error versus compute, and their two-billion-parameter ViT-G/14 reaches 90.45% top-1.

*Theory status.* Sample-complexity separations between attention and convolution exist for stylized data models (for example, results showing that ViTs can provably learn patch-association structure; Jelassi, Sander & Li 2022). They do not yet explain the real-data crossover point. *Treat these as suggestive, not as a quantitative theory.*

## 5. Positional encodings and resolution change

- **Learned 1-D (default).** E_pos ∈ ℝ^((N+1)×D), random at initialization. The paper's ablation (ViT-B/16, ImageNet 5-shot linear accuracy): none 61.4, 1-D 64.2, 2-D factorized 64.0, relative 64.0. Any positional information matters (+2.8); its form barely does, because learned 1-D embeddings discover 2-D topology on their own.
- **Fixed 2-D sin-cos.** Used by MAE and many later ViTs; parameter-free and well defined at any grid size.
- **Relative bias (Swin), conditional encodings from a depthwise convolution (CPVT), 2-D rotary embeddings.** These trade absolute position for translation-friendly behaviour and better extrapolation to new resolutions.

**Resolution change.** Fine-tuning at H′ > H with the same P gives a grid of (H′/P) × (W′/P). The patch rows of E_pos are reshaped to an (H/P) × (W/P) × D tensor, resized (bilinear or bicubic), flattened back, and the class-token row is kept. This, along with patch extraction itself, is the only place where 2-D structure is injected by hand. Extrapolation is imperfect, so a short fine-tune at the new resolution is standard. FixRes (Touvron et al. 2019) explains why training at a lower resolution than testing helps in the first place: random-resized-crop augmentation makes objects look larger at training time than at test time.

## 6. Training stability

- **Pre-LN** (LayerNorm inside the residual branch) keeps the residual stream's gradient path close to identity; with it, warmup (10k steps in the paper) and gradient clipping are enough at ViT-B/L scale.
- **Sharp minima.** Chen, Hsieh & Gong (2022) report that ViTs trained from scratch on ImageNet converge to much sharper regions than ResNets, and that sharpness-aware minimization (SAM) closes much of the gap without pre-training or strong augmentation.
- **Attention-logit growth.** At 8B parameters, ViT-22B (Dehghani et al. 2023) observed attention logits growing beyond 50,000 in magnitude, giving one-hot attention and divergence. Applying LayerNorm to queries and keys (**QK-norm**) fixed it. That model also uses parallel attention/MLP branches and drops QKV biases for hardware efficiency.
- **High-norm artifact tokens.** Large, well-trained ViTs repurpose some low-information background patches as global scratch space; these tokens have very high norms and spoil attention maps. Appending a few learnable **register** tokens gives the model dedicated scratch space and removes the artifacts (Darcet et al. 2024).

## 7. Complexity derivation

Per block, with N′ = N + 1 tokens:

- QKV and output projections: 4N′D² multiply-adds.
- Scores QKᵀ: N′²D across all heads (each head N′²d_h); the weighted sum AV: another N′²D.
- MLP: 2 · N′ · D · 4D = 8N′D².
- **Total:** 12N′D² + 2N′²D multiply-adds per block; parameters 12D² + 13D per block (weights 4D² + 8D², biases 4D + 5D, LayerNorms 4D).

Since N′ ∝ HW/P², the attention term scales as (HW)²/P⁴·D, and it exceeds the dense term once N′ > 6D. Memory: naïve attention materializes h·N′² scores per layer for backpropagation. **FlashAttention** (Dao et al. 2022) computes exact attention in tiles with an online softmax, cutting activation memory to O(N′D) and HBM traffic substantially; time stays Θ(N′²D).

**ViT-B/16 at 224:** about 17.6 G multiply-adds and 86.6M parameters. At 384: about 55.5 G. Swin-B at 384 is reported at 47.0 G FLOPs against 55.4 G for ViT-B/16 (the Swin paper's accounting).

## 8. Edge cases

- **H or W not divisible by P:** resize, crop or pad. Non-square images and native aspect ratios are handled by sequence packing with masks (NaViT; Dehghani et al. 2023).
- **A different patch size at inference:** the patch embedding E is tied to P. FlexiViT (Beyer et al. 2023) trains with random patch sizes, resizing E (with a pseudo-inverse-based resize) so one model serves many compute budgets.
- **Small datasets** (medical imaging, a few thousand images): train from scratch only with heavy augmentation or SAM; better, start from a large pre-trained checkpoint, possibly with parameter-efficient fine-tuning (LoRA, later in this list).
- **Class token vs global average pooling:** equivalent in accuracy, but they need different learning rates (the original paper's initial GAP attempt "performed very poorly" until the learning rate was retuned).
- **Dense prediction** (detection, segmentation): a single-scale N-token output lacks the feature pyramid that detectors expect. Options are hierarchical ViTs (Swin) or a plain ViT with a simple pyramid built from its last map (ViTDet; Li et al. 2022).
- **Interpreting attention maps:** raw attention weights from a single layer are not faithful explanations; attention rollout and gradient-based methods help, and register tokens (Section 6) remove a common artifact.

## 9. Practical optimizations

- **Compute:** mixed precision (bf16), FlashAttention, fused MLP kernels, and sequence packing.
- **Token reduction:** ToMe (Bolya et al. 2023) merges similar tokens between blocks, increasing throughput about 2× for large models with a small accuracy drop and without retraining. Patch dropout during pre-training (as in FLIP for CLIP) cuts cost roughly in proportion to the drop rate.
- **Regularization for supervised training on ImageNet-1k:** stochastic depth, Mixup/CutMix, RandAugment, label smoothing, EMA weights, and AdamW with weight decay 0.05–0.3.
- **Fine-tuning:** layer-wise learning-rate decay (lower rates for early blocks) is standard for self-supervised checkpoints (BEiT, MAE).
- **Higher resolution at the end:** fine-tune for a few epochs at 384 or 512 with interpolated positions (Section 5).

## 10. Block and training structure

```mermaid
flowchart TD
    X["Image x: H × W × C"] --> P["Patchify: N = HW/P² patches"]
    P --> E["Linear embed E; prepend x_cls; add E_pos"]
    E --> LN1["LN"]
    LN1 --> MSA["MSA: h heads, softmax(QKᵀ/√d_h)V"]
    MSA --> R1["Add residual"]
    E --> R1
    R1 --> LN2["LN"]
    LN2 --> MLP["MLP: D → 4D → D, GELU"]
    MLP --> R2["Add residual"]
    R1 --> R2
    R2 --> Q{"More blocks?"}
    Q -- yes --> LN1
    Q -- no --> H["LN on class-token row → linear head → softmax"]
    H --> T{"Stage"}
    T -->|"pre-train (JFT / 21k)"| PT["MLP head; Adam; batch 4096; wd 0.1"]
    T -->|"fine-tune (target task)"| FT["Zero-init linear head; SGD momentum; higher resolution; interpolate E_pos"]
```

## 11. Annotated pseudocode: block and resolution transfer

```
VIT_BLOCK(Z ∈ ℝ^(N′×D)):
    U ← LN(Z)                                  # pre-LN: normalize per token, learned gain/bias
    for k in 1..h:                             # heads run in parallel; d_h = D/h
        Q_k, K_k, V_k ← U W_Q^k, U W_K^k, U W_V^k
        S_k ← Q_k K_kᵀ / √d_h                  # N′ × N′ logits; QK-norm would LN Q_k, K_k first
        A_k ← row_softmax(S_k) V_k             # no mask: every token sees every token
    Z ← Z + concat(A_1..A_h) W_O              # residual keeps an identity path
    Z ← Z + MLP(LN(Z))                         # row-wise; 2/3 of the block's FLOPs at N′ ≪ 6D
    return Z

TRANSFER_POS(E_pos ∈ ℝ^((1+g·g)×D), new grid g′):
    cls, grid ← E_pos[0], reshape(E_pos[1:], g × g × D)
    grid′ ← bicubic_resize(grid, g′ × g′)      # the only hand-injected 2-D prior besides patchify
    return concat(cls, reshape(grid′, g′²× D))  # then fine-tune briefly at the new resolution
```

## 12. Synthesis

ViT is a Transformer encoder applied to the patch sequence Π(x). Without position embeddings it is provably a symmetric function of the patch multiset; with relative encodings and enough heads it can represent any convolution. Its performance is therefore governed by inductive bias versus data. Below about 10⁷ labelled images it needs augmentation, distillation, sharpness-aware optimization or self-supervised pre-training; above about 10⁸ it scales smoothly and passes CNNs at lower compute. The quadratic term 2N²D is secondary at ImageNet resolution and dominant for dense, high-resolution tasks, which is where hierarchical and windowed variants (Level 6) come in.
