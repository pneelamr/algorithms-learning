# Vision Transformer (ViT) — Level 4: Undergraduate CS

> **Example problems:** Image classification (ImageNet), Medical image classification, Backbone for detection and segmentation  ·  **Type:** Supervised — image classification (transformer architecture)  ·  **Guarantee:** No global-optimum guarantee; attention costs O(N²·d) for N = HW/P² patches; weaker built-in assumptions than CNNs, so it needs large-scale pretraining to match them (Dosovitskiy et al. 2021)
> **Used for:** Applying a standard transformer to images by treating fixed-size patches as tokens
> **Level 4 of 6** — undergrad: precise statement, the forward equations, pre-train/fine-tune pseudocode, Big-O and parameter counts, inductive bias, Python, mermaid. See sibling files for other levels.

---

## Problem statement

**Task.** Image classification: given a training set {(xᵢ, yᵢ)} with images xᵢ ∈ ℝ^(H×W×C) and labels yᵢ ∈ {1, …, K}, learn f_θ : ℝ^(H×W×C) → Δ^(K−1) (a probability vector over K classes) that minimizes the expected cross-entropy −log f_θ(x)_y on new images. On ImageNet-1k: H = W = 224, C = 3, K = 1000, about 1.28 M training images.

**Model (Dosovitskiy et al. 2021).** Fix a patch size P with P dividing H and W, a width D, a depth L and a head count h.

1. **Patchify.** Reshape x into N = HW/P² flattened patches x_p¹, …, x_pᴺ ∈ ℝ^(P²C), in raster order.
2. **Embed.** z₀ = [x_class; x_p¹E; x_p²E; …; x_pᴺE] + E_pos, with E ∈ ℝ^((P²C)×D) (plus a bias), a learned class token x_class ∈ ℝᴰ, and learned position embeddings E_pos ∈ ℝ^((N+1)×D).
3. **Encode** (pre-LN Transformer encoder), for ℓ = 1…L:
   - z′_ℓ = MSA(LN(z_{ℓ−1})) + z_{ℓ−1}
   - z_ℓ = MLP(LN(z′_ℓ)) + z′_ℓ, where MLP(u) = W₂ GELU(W₁u + b₁) + b₂ with hidden width 4D.
4. **Read out.** y = LN(z_L⁰), the final state of the class token; logits = W_head y + b_head.

MSA is multi-head scaled dot-product self-attention, exactly as in the Transformer entry: per head, softmax(QKᵀ/√d_h)V with d_h = D/h, no causal mask.

**Two-stage protocol.** Pre-train on a large labelled set (ImageNet-21k or JFT-300M in the paper) with an MLP head, then **fine-tune**: drop the head, attach a zero-initialized D × K linear layer, and usually fine-tune at higher resolution (384) with the same P, so N grows and E_pos is 2-D interpolated.

| Model | Layers L | Width D | MLP width | Heads | Parameters |
|---|---|---|---|---|---|
| ViT-Base | 12 | 768 | 3072 | 12 | 86M |
| ViT-Large | 24 | 1024 | 4096 | 16 | 307M |
| ViT-Huge | 32 | 1280 | 5120 | 16 | 632M |

Names give the patch size: ViT-L/16 is ViT-Large with 16 × 16 patches.

## Pseudocode

```
VIT_FORWARD(x ∈ ℝ^(H×W×C)):
    patches ← reshape x into N = HW/P² rows of length P²·C     # raster order
    tokens  ← patches · E + b_E                               # N × D  (= a P×P conv with stride P)
    z ← concat(x_class, tokens) + E_pos                        # (N+1) × D
    for ℓ in 1..L:
        z ← z + MSA_ℓ(LN(z))                                   # global mixing across tokens
        z ← z + MLP_ℓ(LN(z))                                   # per-token, shared weights
    return W_head · LN(z[0]) + b_head                          # logits from the class token

PRETRAIN(big dataset, K_pre classes):
    initialize θ randomly; E_pos random (no 2-D structure given)
    Adam(β₁ = 0.9, β₂ = 0.999), batch 4096, weight decay 0.1,
    10k-step linear warmup then linear or cosine decay
    minimize cross-entropy (sigmoid cross-entropy for multi-label JFT)

FINETUNE(θ_pre, target dataset, K classes, resolution H′):
    replace head with a zero-initialized D × K linear layer
    if H′ ≠ H:   E_pos[1:] ← bilinear_resize(E_pos[1:] as an (H/P)×(W/P) grid, to (H′/P)×(W′/P))
    SGD(momentum 0.9), batch 512, cosine decay, no weight decay, gradient clipping at norm 1
```

Inference is VIT_FORWARD followed by argmax over the logits.

## Complexity

Let N be the number of patches, D the width and L the depth. Per layer:

| Component | Time (multiply-adds) | Memory for activations |
|---|---|---|
| Patch embedding (once) | N · P²C · D | N · D |
| Q, K, V and output projections | 4 N D² | N · D |
| Attention scores and weighted sum | 2 N² D | h · N² (score matrices) |
| MLP (D → 4D → D) | 8 N D² | 4 N D |
| **Layer total** | **12 N D² + 2 N² D** | O(N D + h N²) |

**Whole model:** O(L(N D² + N² D)) time, and 12 L D² + O(N D) parameters (the D² term dominates).

**ViT-B/16 at 224 × 224:** N + 1 = 197 tokens, so 12 × (12 · 197 · 768² + 2 · 197² · 768) ≈ 17.4 G, plus 0.1 G for the patch embedding: about **17.6 G multiply-adds** per image. At 384 × 384 (577 tokens) it's about **55.5 G**, roughly 3.2 times more, even though the pixel count only grew 2.9 times: the N² term is starting to matter.

**Which term dominates?** The attention term 2N²D overtakes the projection and MLP term 12ND² when N > 6D. For ViT-B that's N > 4,608 tokens, an image of about 1,086 × 1,086 at P = 16. At standard resolutions a ViT spends most of its compute in the dense layers, *not* in attention. The quadratic cost bites for high-resolution inputs (detection, segmentation, medical slides) or small patches.

**Parameter count for ViT-B/16, ImageNet head:** patch embedding 768 · 768 + 768 = 590,592; class token 768; positions 197 · 768 = 151,296; 12 layers × 7,087,872 = 85,054,464; final LN 1,536; head 768 · 1000 + 1000 = 769,000. Total **86,567,656**, which the paper rounds to 86M.

## Correctness intuition (what the design guarantees)

There is no optimality guarantee: training is non-convex SGD/Adam on a deep network. What the architecture *does* guarantee:

- **Permutation equivariance without positions.** Without E_pos, permuting the patch tokens permutes the encoder's outputs the same way, and the class token's output is unchanged. So the classifier is a function of the *multiset* of patches: a "bag of patches". Position embeddings are the only source of layout information (see the Level 3 toy, where removing them turns 86.5% into 50%).
- **Patch embedding is a convolution.** x_pE is exactly a convolution with kernel P × P, stride P and D output channels. ViT does have one convolutional layer; it just doesn't stack them.
- **Global receptive field from layer 1.** Every output depends on every input patch after one attention layer. A CNN's receptive field grows by a few pixels per layer.
- **Readout is a learned weighted pool.** The class token attends to patches through all L layers, so its final state is a data-dependent summary. The paper found that global average pooling of patch tokens works equally well once its learning rate is tuned separately.
- **Zero-initialized head on fine-tuning.** The new head starts with all-zero logits (uniform predictions), so the first gradient steps aren't dominated by a random head fighting the pre-trained features.

## Inductive bias: CNN vs ViT

| Property | CNN (e.g. ResNet) | ViT |
|---|---|---|
| Locality | Built into every layer (small kernels) | Only in patchification and the per-token MLP |
| Translation equivariance | Built in (weight sharing over positions) | Only for shifts by whole patches, and only with matching position embeddings |
| 2-D neighbourhood structure | Built in | Learned from data (E_pos starts random) |
| Receptive field | Grows with depth | Whole image from layer 1 |
| Sample efficiency on ImageNet-1k only | High | Low without heavy augmentation (77.9% for ViT-B/16 in the original recipe) |
| Scaling with data and model size | Saturates earlier | Keeps improving through 300M images |

The paper's summary: convolutional inductive bias helps on small datasets, but at large scale "learning the relevant patterns directly from data is sufficient, even beneficial."

## In Python

```python
from transformers import pipeline

clf = pipeline("image-classification", model="google/vit-base-patch16-224")
print(clf("photo.jpg", top_k=3))     # [{'label': ..., 'score': ...}, ...] over the 1,000 ImageNet classes
```

Or with `timm`, which also gives the raw model for fine-tuning:

```python
import timm, torch

model = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=10)  # pre-trained backbone, new 10-way head
cfg = timm.data.resolve_model_data_config(model)
transform = timm.data.create_transform(**cfg)                                       # resize 224, normalize
logits = model(transform(img).unsqueeze(0))                                          # img: a PIL image
print(sum(p.numel() for p in model.parameters()))                                    # ≈ 85.8M with a 10-way head
```

**Versions.** `timm` (PyTorch Image Models, on PyPI since June 2019) added `vision_transformer.py` in 0.3.0 (Oct 30, 2020), eight days after the paper appeared on arXiv (Oct 22, 2020). Hugging Face `transformers` added ViT in 4.5.0 (Apr 6, 2021). `google/vit-base-patch16-224` is ViT-B/16 pre-trained on ImageNet-21k and fine-tuned on ImageNet-1k at 224; its 1,000 labels include `flagpole, flagstaff` and `balance beam, beam`, the two classes of the Level 3 toy.

## Control flow

```mermaid
flowchart TD
    A["Image: H × W × C"] --> B["Cut into N = HW/P² patches of P × P × C"]
    B --> C["Flatten each patch and multiply by E: N tokens of width D"]
    C --> D["Prepend class token; add position embeddings E_pos"]
    D --> E["ℓ = 1"]
    E --> F["z = z + MSA(LN(z)): every token attends to every token"]
    F --> G["z = z + MLP(LN(z)): per-token two-layer network"]
    G --> H{"ℓ < L?"}
    H -- yes --> I["ℓ = ℓ + 1"]
    I --> F
    H -- no --> J["y = LN(class token state)"]
    J --> K["Logits = linear head(y); softmax over K classes"]
    K --> L{"Training?"}
    L -- yes --> M["Cross-entropy loss; backprop; Adam or SGD step"]
    L -- no --> N["Predict argmax"]
```

## Where it sits

- **Transformer (self-attention)**, earlier in this registry, supplies every block of the encoder unchanged; ViT's contribution is the input side (patches, positions, class token) and the evidence that scale substitutes for convolutional priors.
- **BERT** is the direct template: an encoder-only Transformer with a prepended classification token. Masked-patch pre-training (BEiT, MAE; Level 6) is BERT's masked-language-model idea transplanted to images.
- **CLIP**, next in this list, uses a ViT as its image encoder; **LoRA** is a standard way to fine-tune large ViTs cheaply.
- **Denoising diffusion probabilistic models**: later diffusion models swap the U-Net for a ViT-style backbone on latent patches (DiT, Peebles & Xie 2023).

## One-line summary

ViT turns an image into a sequence of N = HW/P² linearly embedded patches plus a class token and learned position embeddings, runs an unmodified Transformer encoder over it in O(L(ND² + N²D)), and classifies from the class token. It has few built-in image priors, so it needs large-scale pre-training or heavy augmentation, and with it, it matches or beats CNNs at lower training cost.
