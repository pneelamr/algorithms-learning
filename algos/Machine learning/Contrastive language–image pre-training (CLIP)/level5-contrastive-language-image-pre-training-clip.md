# Contrastive language–image pre-training (CLIP) — Level 5: Graduate

> **Example problems:** Zero-shot image classification, Text-to-image search, Guiding and filtering image generators  ·  **Type:** Self-supervised — contrastive representation learning (image–text)  ·  **Guarantee:** No global-optimum guarantee; the symmetric InfoNCE loss over a batch of N pairs costs O(N²·d), and log N minus the loss lower-bounds the image–text mutual information (van den Oord et al. 2018)
> **Used for:** Learning a shared embedding space for images and text from captioned images, enabling zero-shot classification and search
> **Level 5 of 6** — graduate: InfoNCE as a mutual-information bound, alignment and uniformity, gradients and temperature, the zero-shot classifier as a hypernetwork, the modality gap, edge cases, distributed training. See sibling files for other levels.

---

## 1. Setup and notation

Let (X, T) ~ p be an image–text pair with marginals p(x), p(t). Encoders u = u_θ(x) and v = v_φ(t) map to the unit sphere S^(d−1), and the **critic** is f(x, t) = ⟨u(x), v(t)⟩/τ with τ > 0 learned. A batch {(xᵢ, tᵢ)}, i = 1…N, is drawn i.i.d. from p; the off-diagonal pairs (xᵢ, tⱼ), i ≠ j, are then distributed as p(x)p(t). The logits are Lᵢⱼ = f(xᵢ, tⱼ). Define the row-softmax Rᵢⱼ = e^{Lᵢⱼ}/Σₖ e^{Lᵢₖ} and the column-softmax Cᵢⱼ = e^{Lᵢⱼ}/Σₖ e^{Lₖⱼ}. Then

ℒ_I→T = −(1/N) Σᵢ log Rᵢᵢ,  ℒ_T→I = −(1/N) Σⱼ log Cⱼⱼ,  ℒ = ½(ℒ_I→T + ℒ_T→I).

## 2. InfoNCE lower-bounds mutual information

**Proposition (van den Oord, Li & Vinyals 2018; made rigorous by Poole et al. 2019).** For any critic f,

I(X; T) ≥ log N − 𝔼[ℒ_I→T],

and symmetrically for ℒ_T→I, hence for their average.

*Proof sketch.* Fix the image x with its positive t₁ ~ p(t | x), and add negatives t₂, …, t_N ~ p(t) drawn independently. The extra texts are independent of everything else, so I(X; T₁) = I(X; T₁, …, T_N). Apply the Nguyen–Wainwright–Jordan variational bound I(A; B) ≥ 𝔼_{p(a,b)}[h] − e^{−1} 𝔼_{p(a)p(b)}[e^h] with the critic

h = 1 + g, g = log( e^{f(x, t₁)} / ((1/N) Σⱼ e^{f(x, tⱼ)}) ).

Under the product of marginals the N texts are exchangeable, so 𝔼[e^g] is the same whichever index is called "first"; the N versions sum to N, hence 𝔼[e^g] = 1. The bound becomes I ≥ 1 + 𝔼[g] − 1 = 𝔼[g] = log N + 𝔼[log R₁₁] = log N − 𝔼[ℒ_I→T]. ∎

The Bayes view explains when the bound is tight: guessing which of the N texts is the positive has posterior rₖ / Σⱼ rⱼ with r(x, t) = p(t | x)/p(t), so the loss is minimized by f = log r + c(x), the pointwise mutual information up to a per-image constant.

**Consequences.**

- **Saturation.** Since Rᵢᵢ ≤ 1, ℒ ≥ 0, so the bound can never certify more than **log N** nats. With N = 32,768 that's 10.4 nats; with N = 256 it's 5.5. Large batches are what let the objective keep rewarding finer image–text dependence.
- **The bound is loose and biased** for large true MI (Poole et al. 2019; McAllester & Stratos 2020 show that any distribution-free high-confidence lower bound on MI needs a sample size exponential in the MI). Treat log N − ℒ as a training signal, not an MI estimator.
- **CLIP's critic is restricted.** A cosine with temperature cannot represent an arbitrary log r(x, t); the optimum is the best *bilinear-on-the-sphere* approximation of PMI.

## 3. Alignment and uniformity

**Theorem (Wang & Isola 2020, adapted to two encoders).** As N → ∞ with τ fixed,

ℒ_I→T − log N → −(1/τ) 𝔼_{(x,t)~p}⟨u(x), v(t)⟩ + 𝔼_{x~p(x)} log 𝔼_{t′~p(t)} e^{⟨u(x), v(t′)⟩/τ}.

- The first term is **alignment**: matched pairs should point the same way.
- The second is **uniformity**: for each image, the text embeddings of *random* captions should be spread out so that no direction collects much mass. When perfectly aligned encoders exist, it is minimized by the uniform distribution on S^(d−1).

This explains the Level 3 observation that the dog photo's similarity with its own caption fell while the loss improved: the uniformity term rewarded pushing the hard negative away more than the alignment term penalized the small loss of alignment.

## 4. Gradients, hard negatives and temperature

With Lᵢⱼ = ⟨uᵢ, vⱼ⟩/τ,

∂ℒ/∂Lᵢⱼ = (1/2N)(Rᵢⱼ + Cᵢⱼ − 2δᵢⱼ),

∂ℒ/∂uᵢ = (1/τ) Σⱼ ∂ℒ/∂Lᵢⱼ · vⱼ (then projected onto the tangent space of the sphere by the normalization's Jacobian, I − uᵢuᵢᵀ, scaled by 1/‖ũᵢ‖).

- **Negatives are weighted by their softmax probability**, so the gradient concentrates on hard negatives, and the concentration grows as τ shrinks: τ is a **hardness knob** (Wang & Liu 2021). Too small and training becomes unstable and over-focused on false negatives; too large and it can't separate near-duplicates.
- **Learning τ.** CLIP optimizes log(1/τ) directly, initialized at log(1/0.07) ≈ 2.66 and clipped at log 100 ≈ 4.61. ∂ℒ/∂log(1/τ) = (1/2N) Σᵢⱼ (Rᵢⱼ + Cᵢⱼ − 2δᵢⱼ)Lᵢⱼ: positive-pair logits pull the scale up, negatives that are already well separated (Rᵢⱼ ≈ 0) contribute nothing. In practice the scale climbs to the cap.
- **Batch-size dependence.** Each row's softmax denominator has N − 1 negatives, so gradients depend on N. Changing N changes the effective temperature and the hardness of the sampled negatives; this is why CLIP-style recipes don't transfer cleanly across batch sizes.

## 5. Zero-shot classification as a hypernetwork

Given class prompts, the text tower outputs w_k = v(prompt_k), and prediction is softmax_k(⟨u, w_k⟩/τ): multinomial logistic regression with unit-norm features and weights, no bias. The text encoder is a **hypernetwork** that writes the weights.

- **Prompt ensembling** averages templates in embedding space, w_k ∝ Σ_m v(template_m(class_k)). It's a linear-classifier ensemble at the cost of one classifier; the paper reports +3.5 points from 80 ImageNet templates on top of +1.3 from "A photo of a {label}."
- **Zero-shot vs few-shot.** On the same features, zero-shot CLIP matches the average of a **4-shot** linear probe and nearly matches the best 16-shot probes across public models, because text specifies the concept directly while 1–4 examples underdetermine it.
- **Priors and calibration.** Zero-shot logits carry no class prior; when test-time class frequencies are skewed, a bias correction (estimated label shift or a small calibration set) helps. The learned τ is tuned for training-time batches, not for K-way test-time calibration.
- **Linear probe on top.** Fitting logistic regression on frozen u(x) raised ImageNet accuracy from 76.2% to 85.4%, while reducing average accuracy under natural distribution shift (Section 7).

## 6. Geometry: the modality gap

Liang et al. (2022) show that in CLIP the image and text embeddings occupy **two separated cones** on the sphere. Two causes:

- **The cone effect at initialization.** Deep networks with random weights map inputs into a narrow cone, and two independently initialized towers land in different cones.
- **Contrastive optimization preserves the gap.** Training keeps the two modalities apart by a distance that depends on the temperature, so it doesn't close on its own.

Shifting the embeddings to shrink or widen the gap measurably changes zero-shot accuracy and fairness metrics. Practical consequence: image–image or text–text similarities live on a different scale than image–text similarities, which matters when mixing modalities in one index or using CLIP image embeddings as "text" conditions.

## 7. What drives CLIP's robustness?

Zero-shot CLIP reduces the ImageNet → natural-shift accuracy gap by up to 75%. Fang et al. (2022) varied training set size, training distribution, language supervision at training time and at test time, and the contrastive loss in controlled experiments. Their finding: the **diversity of the training distribution** is the main cause; the other factors contribute little. This reframes CLIP's robustness as a data property rather than a property of language supervision itself.

## 8. Design paradigm and lineage

- **Noise-contrastive estimation** (Gutmann & Hyvärinen 2010) → **CPC/InfoNCE** (van den Oord et al. 2018) → **N-pair loss** in metric learning (Sohn 2016) → **SimCLR** (Chen et al. 2020, two views of one image) → **ConVIRT** (Zhang et al. 2020, medical images and reports). CLIP is a simplified ConVIRT with about three orders of magnitude more training data: linear rather than nonlinear projections, no text augmentation, random-crop as the only image augmentation, and a learned temperature.
- **Dual encoder vs cross-encoder.** CLIP's late-interaction design (one dot product per pair) makes retrieval over billions of items an approximate-nearest-neighbour problem. Cross-attention models (UNITER, BLIP's matching head) score pairs more accurately but cost one full forward pass per pair.

## 9. Edge cases

- **False negatives.** Near-duplicate captions or images in a batch become negatives. With web data this is common ("a photo of a dog"), and its effect grows with N; label smoothing, soft targets, or deduplication mitigate it.
- **Truncated text.** CLIP's text encoder caps captions at 76 BPE tokens (the released models have 77 positions, including the start and end markers); longer captions are cut, and anything past the cap never reaches the [EOS] readout.
- **Compositionality.** Contrastive retrieval on web data can be solved without word order, so CLIP-like models often behave like **bags of words**: they fail to distinguish "a horse eating grass" from "grass eating a horse" (Yuksekgonul et al. 2023). Composition-aware hard negatives help.
- **Typographic attacks.** Rendered text in images can override visual content (Goh et al. 2021).
- **Evaluation contamination.** The paper's duplicate detector found a median 2.2% (mean 3.2%) overlap with downstream test sets; accuracy rarely moved by more than 0.1 points.
- **Language coverage.** The original CLIP is English-only; multilingual successors (for example SigLIP 2) retrain the text tower on multilingual data.

## 10. Practical optimizations

- **Sharded loss.** Each worker computes its local rows and columns against all-gathered embeddings. Memory per worker is O((N/G) · N) logits instead of O(N²); the all-gather's backward pass routes gradients to the owning worker.
- **Memory for huge batches on few GPUs.** GradCache (Gao et al. 2021) computes the loss on detached embeddings first, then backpropagates encoder by encoder in chunks, giving exact large-batch gradients with small-batch memory.
- **Cheaper encoders.** Mixed precision, gradient checkpointing, half-precision Adam moments (used in CLIP). FLIP (Li et al. 2023) drops 50–75% of image patches during training, fitting more pairs per step and per second.
- **Sigmoid loss.** SigLIP (Zhai et al. 2023) replaces the two softmaxes with independent binary logistic losses on all N² pairs, using a learned bias. No global normalization is needed, so it chunks naturally across devices and performs better at small batch sizes. Gains saturate around a batch of 32k.
- **Locked-image tuning.** LiT (Zhai et al. 2022) freezes a strong pre-trained image tower and trains only the text tower contrastively: 85.2% zero-shot ImageNet with ViT-g/14, and far cheaper training.

## 11. Distributed loss computation

```mermaid
flowchart TD
    A["Worker g holds n = N/G pairs"] --> B["Local encoders: U_g, V_g (n × d, unit rows)"]
    B --> C["All-gather: every worker receives U and V (N × d)"]
    C --> D["Local image rows: U_g Vᵀ / τ  →  n × N logits"]
    C --> E["Local text rows: V_g Uᵀ / τ  →  n × N logits"]
    D --> F["Row cross-entropy with targets = global indices of local pairs"]
    E --> G["Row cross-entropy (equals the column loss of the full matrix)"]
    F --> H["Sum local losses; all-reduce to the global mean"]
    G --> H
    H --> I["Backward: gradients reach U, V; all-gather backward sends each slice to its owner"]
    I --> J["Encoder backward on local data; all-reduce parameter gradients; optimizer step"]
```

## 12. Annotated pseudocode: sharded CLIP loss and the sigmoid variant

```
CLIP_LOSS_SHARDED(local images x, local texts t, worker g of G):
    U_g ← normalize(W_i · f(x))                # n × d, n = N/G
    V_g ← normalize(W_t · g(t))
    U, V ← all_gather(U_g), all_gather(V_g)    # N × d; backward = reduce-scatter of grads
    s ← min(exp(logit_scale), 100)              # 1/τ, clipped as in CLIP
    idx ← g·n + arange(n)                       # global positions of the local positives
    L_img ← s · U_g Vᵀ                          # n × N  (only n/N of the full matrix)
    L_txt ← s · V_g Uᵀ                          # n × N  (rows of the transposed matrix)
    loss ← ½ [ CE(L_img, idx) + CE(L_txt, idx) ] # CE = mean over local rows
    return all_reduce_mean(loss)                # identical to the unsharded loss

SIGLIP_LOSS(U, V, s, b):                        # Zhai et al. 2023
    Z ← s · U Vᵀ + b                            # learned bias b (initialized negative)
    Y ← 2·I − 1                                 # +1 on the diagonal, −1 elsewhere
    return −(1/N) Σᵢⱼ log σ(Yᵢⱼ Zᵢⱼ)             # no softmax: each pair is its own binary problem
```

## 13. Complexity derivation

Per step: encoders N(F_I + F_T); logits N²d multiply-adds; softmax and cross-entropy O(N²). Communication for the sharded loss: an all-gather of 2Nd floats per step, which is negligible next to parameter all-reduces. With N = 32,768, d = 768 and ViT-L/14 encoders (about 81 + 6.6 G multiply-adds per pair), the logit matrix is about 0.03% of the forward compute. Zero-shot inference is F_I + O(Kd) per image after a one-off K · #templates · F_T. Text → image retrieval is F_T plus a maximum-inner-product search, which is sublinear in the gallery size with graph or quantization indexes.

## 14. Synthesis

CLIP is noise-contrastive estimation between two modalities, with batch-mates as negatives. The loss is a cross-entropy whose optimum (for an unconstrained critic) is the pointwise mutual information, so log N − ℒ lower-bounds I(X; T) and saturates at log N, which is why batches are huge. Asymptotically, the loss splits into alignment and uniformity on the sphere; the temperature sets how hard the negatives are. The text tower doubles as a hypernetwork for linear classifiers. Its weaknesses (bag-of-words behaviour, the modality gap, false negatives, typographic attacks) all follow from what a dot-product retrieval objective over web captions does and does not require the model to learn.
