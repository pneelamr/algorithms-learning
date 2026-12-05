# Contrastive language–image pre-training (CLIP) — Level 4: Undergraduate CS

> **Example problems:** Zero-shot image classification, Text-to-image search, Guiding and filtering image generators  ·  **Type:** Self-supervised — contrastive representation learning (image–text)  ·  **Guarantee:** No global-optimum guarantee; the symmetric InfoNCE loss over a batch of N pairs costs O(N²·d), and log N minus the loss lower-bounds the image–text mutual information (van den Oord et al. 2018)
> **Used for:** Learning a shared embedding space for images and text from captioned images, enabling zero-shot classification and search
> **Level 4 of 6** — undergrad: precise statement, the symmetric contrastive loss, training and zero-shot pseudocode, Big-O, why it works, results, Python, mermaid. See sibling files for other levels.

---

## Problem statement

**Input.** A dataset of M paired examples {(xᵢ, tᵢ)}, i = 1…M, with xᵢ an image and tᵢ its accompanying text. For CLIP, M = 400 million pairs scraped from the web (the "WIT" dataset), with no class labels.

**Model.**

- An image encoder f_θ (a ResNet or ViT) and a text encoder g_φ (a Transformer), producing feature vectors.
- Linear projections W_I, W_T into a shared d-dimensional space (d = 512 or 768), followed by L2 normalization: uᵢ = W_I f_θ(xᵢ) / ‖·‖ and vᵢ = W_T g_φ(tᵢ) / ‖·‖.
- A learnable scalar temperature τ, parameterized as a log-scale: logits use 1/τ = exp(s), initialized to 1/0.07 and clipped at 100.

**Objective.** For a minibatch of N pairs, form the N × N logit matrix Lᵢⱼ = ⟨uᵢ, vⱼ⟩ / τ. The loss is the average of two N-way cross-entropies, one across each row (image → text) and one down each column (text → image), with the matched pairs on the diagonal as the correct classes:

ℒ = ½ [ (1/N) Σᵢ −log( e^{Lᵢᵢ} / Σⱼ e^{Lᵢⱼ} ) + (1/N) Σⱼ −log( e^{Lⱼⱼ} / Σᵢ e^{Lᵢⱼ} ) ].

Each term is an **InfoNCE** loss (van den Oord, Li & Vinyals 2018); the other N − 1 items in the batch act as negatives.

**Zero-shot classification.** Given class names c₁…c_K, build prompts such as "a photo of a {c_k}.", encode them to unit vectors w_k (averaging several templates and renormalizing if desired), and predict argmax_k ⟨u(x), w_k⟩. This is multinomial logistic regression with L2-normalized inputs and weights, no bias and temperature scaling, whose weights are *written by the text encoder* instead of learned from labelled images.

**Retrieval.** Rank a gallery of images by ⟨u, v(query)⟩ (text → image search), or captions by ⟨u(image), v⟩.

## Pseudocode

The CLIP paper's own numpy-style core:

```
# I[n, h, w, c] minibatch of images; T[n, l] minibatch of tokenized texts
I_f = image_encoder(I)                          # [n, d_i]
T_f = text_encoder(T)                           # [n, d_t]
I_e = l2_normalize(I_f @ W_i, axis=1)           # [n, d_e]
T_e = l2_normalize(T_f @ W_t, axis=1)           # [n, d_e]
logits = (I_e @ T_e.T) * exp(t)                 # [n, n], t = learned log inverse temperature
labels = arange(n)                              # the diagonal is correct
loss_i = cross_entropy(logits, labels, axis=0)
loss_t = cross_entropy(logits, labels, axis=1)
loss   = (loss_i + loss_t) / 2
```

Training and zero-shot use around it:

```
TRAIN_CLIP(pairs, steps):
    for step in 1..steps:
        (I, T) ← sample n pairs                 # n = 32,768 in the paper
        loss ← core above
        backprop into θ, φ, W_i, W_t, t
        AdamW step; cosine learning-rate schedule
        t ← min(t, log 100)                     # clip the logit scale

BUILD_ZERO_SHOT_CLASSIFIER(class_names, templates):
    for each class k:
        E ← [ l2_normalize(W_t · text_encoder(tpl.format(class_names[k]))) for tpl in templates ]
        w_k ← l2_normalize(mean(E))             # ensemble in embedding space: one vector per class
    return W = [w_1 … w_K]                       # computed once, cached

PREDICT(x, W):
    u ← l2_normalize(W_i · image_encoder(x))
    p ← softmax(exp(t) · Wᵀu)                    # K probabilities
    return argmax p
```

## Complexity

Let N be the batch size, d the embedding width, F_I and F_T the forward costs of the two encoders, and K the number of classes.

| Step | Time | Memory |
|---|---|---|
| Encode a batch | N · (F_I + F_T) | encoder activations |
| Logit matrix I_e T_eᵀ | O(N² d) | O(N²) logits |
| Two softmax cross-entropies | O(N²) | O(N²) |
| Build a zero-shot classifier (once) | K · (#templates) · F_T | O(K d) |
| Classify one image | F_I + O(K d) | O(K d) |
| Text → image search over G images | one F_T + O(G d) (or sublinear with an ANN index such as HNSW) | O(G d) |

**The quadratic term is small in practice.** For CLIP ViT-L/14 at 224 × 224, the image encoder costs about 81 G multiply-adds per image and the 12-layer text encoder about 6.6 G per caption. A batch of 32,768 then needs about 2.9 × 10¹⁵ multiply-adds in the encoders against 32,768² × 768 ≈ 8.2 × 10¹¹ for the logit matrix: **0.03%**. The quadratic part that bites is *memory*: a full 32,768 × 32,768 fp32 logit matrix is 4.3 GB. CLIP **shards** it: each GPU computes only its local rows (local batch × N) against all-gathered text embeddings, and vice versa. With 256 GPUs that's 128 × 32,768 logits, about 16.8 MB per GPU.

## Why it works (correctness intuition)

- **It's classification with batch-defined classes.** Each row is an N-way classification problem whose "classes" are the N captions in the batch. The paper describes each step as training on a freshly sampled dataset with **32,768 classes** defined by natural language and 1 example per class.
- **The optimum encodes dependence.** If the score ⟨u, v⟩/τ could be any function, InfoNCE would be minimized by log p(t | x)/p(t) + const, the pointwise mutual information. Hence log N − ℒ ≤ I(X; T) (proof sketch at Level 5). A lower loss means the embeddings capture more of what images and captions share.
- **Normalization plus temperature.** Unit vectors make similarity a cosine in [−1, 1]; 1/τ stretches that range so softmax can be confident. Learning τ removes a sensitive hyperparameter; clipping at 100 prevents instability.
- **Symmetry.** The image→text loss trains u to discriminate captions; the text→image loss trains v to discriminate images. Averaging both makes both encoders useful for retrieval in either direction.
- **Contrast beats generation for this goal.** CLIP's ablation: predicting caption words with a Transformer language model learned ImageNet zero-shot recognition 3× slower than predicting a bag-of-words, and the contrastive objective was another 4× more efficient. It only has to decide *which* caption fits, not reproduce it.

## Guarantees and results

- **No optimality guarantee:** non-convex training of two deep networks. The MI bound is a statement about the loss value, not about reaching any particular optimum.
- **Zero-shot ImageNet top-1** (with prompt ensembling), from the paper: RN50 59.6%, ViT-B/32 63.2%, ViT-B/16 68.6%, ViT-L/14 75.3%, ViT-L/14@336px **76.2%**. The last matches the original supervised ResNet-50 without using any of ImageNet's 1.28M labelled images.
- **Versus supervised features:** zero-shot CLIP beats a linear classifier fitted on ResNet-50 features on 16 of 27 datasets. A linear probe on CLIP's own features reaches 85.4% on ImageNet.
- **Robustness:** across 7 natural distribution shifts of ImageNet (sketches, renditions, ObjectNet, …), zero-shot CLIP shrinks the gap between ImageNet accuracy and shifted accuracy by up to 75%. Fitting a classifier on ImageNet raises ImageNet accuracy by 9.2 points but *slightly lowers* average accuracy under shift.
- **Known weak spots:** counting (CLEVR), satellite imagery, tumour patches, traffic-sign subtleties, and handwritten digits (88% on MNIST for the best model).

## In Python

```python
from PIL import Image
import torch
from transformers import CLIPModel, CLIPProcessor

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
proc  = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

labels  = ["dog", "cat", "car", "bird"]
prompts = [f"a photo of a {c}." for c in labels]
inputs  = proc(text=prompts, images=Image.open("photo.jpg"), return_tensors="pt", padding=True)
with torch.no_grad():
    out = model(**inputs)
probs = out.logits_per_image.softmax(dim=-1)    # logits = exp(logit_scale) · cosine; scale ≈ 100 after training
print(dict(zip(labels, probs[0].tolist())))
```

The one-liner is `pipeline("zero-shot-image-classification", model="openai/clip-vit-base-patch32")(image, candidate_labels=labels)`; its default template is `"This is a photo of {}."`.

**Versions.** OpenAI's `openai/CLIP` GitHub repository was created in December 2020 (the paper reached arXiv on Feb 26, 2021); it's installed from GitHub, not PyPI. Hugging Face `transformers` added CLIP in 4.6.0 (May 12, 2021). The open re-implementation `open_clip` (repository created July 2021) first reached PyPI as `open_clip_torch` 0.2.0 on Apr 4, 2022; it trains and hosts models on the open LAION datasets.

## Control flow

```mermaid
flowchart TD
    A["Sample N image–text pairs"] --> B["Image encoder → project → L2-normalize: u_1..u_N"]
    A --> C["Text encoder → project → L2-normalize: v_1..v_N"]
    B --> D["Logits L = U Vᵀ · exp(t): N × N"]
    C --> D
    D --> E["Row-wise cross-entropy: image → text"]
    D --> F["Column-wise cross-entropy: text → image"]
    E --> G["Loss = average of both"]
    F --> G
    G --> H["Backprop into both encoders, projections and t; clip exp(t) ≤ 100"]
    H --> I{"Training done?"}
    I -- no --> A
    I -- yes --> J["Zero-shot: encode prompts 'a photo of a CLASS' once"]
    J --> K["Encode new image; cosine with every class vector"]
    K --> L["Softmax over classes; predict the best match"]
```

## Where it sits

- **Vision Transformer (ViT)**, just before this entry, is CLIP's best image encoder; CLIP's ViT models were about 3× more compute-efficient than its ResNets in the paper's linear-probe study.
- **Transformer (self-attention)** and **GPT** supply the text encoder (a GPT-2-style masked Transformer whose final [EOS] state is the text feature).
- **Logistic regression**: zero-shot CLIP *is* a temperature-scaled multinomial logistic regression whose weights come from text.
- **Hierarchical navigable small world graphs (HNSW)**: the standard way to search hundreds of millions of CLIP embeddings.
- **Denoising diffusion probabilistic models**: text-to-image diffusion models condition on CLIP-style text encoders, and unCLIP/DALL·E 2 generates images from CLIP image embeddings.
- **LoRA**, next in this list, is a common way to fine-tune CLIP or the generators it guides.

## One-line summary

CLIP trains an image encoder and a text encoder so that matched image–caption pairs have high cosine similarity relative to all other pairs in a huge batch (a symmetric InfoNCE loss, O(N²d) per batch but dominated by encoder cost). Any set of class names then becomes a classifier by encoding sentences like "a photo of a {class}", with 76.2% zero-shot ImageNet accuracy and much better robustness to distribution shift than supervised models.
