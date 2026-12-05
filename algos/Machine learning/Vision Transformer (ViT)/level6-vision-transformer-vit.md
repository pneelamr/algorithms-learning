# Vision Transformer (ViT) — Level 6: Researcher / frontier

> **Example problems:** Image classification (ImageNet), Medical image classification, Backbone for detection and segmentation  ·  **Type:** Supervised — image classification (transformer architecture)  ·  **Guarantee:** No global-optimum guarantee; attention costs O(N²·d) for N = HW/P² patches; weaker built-in assumptions than CNNs, so it needs large-scale pretraining to match them (Dosovitskiy et al. 2021)
> **Used for:** Applying a standard transformer to images by treating fixed-size patches as tokens
> **Level 6 of 6** — researcher: training without giant labelled sets, hierarchical and efficient variants, scaling, the CNN-vs-ViT debate, theory, open problems, references, related problems. See sibling files for other levels.

---

## 1. Position: from a provocation to the default backbone

"An image is worth 16x16 words" (Dosovitskiy et al., arXiv Oct 2020; ICLR 2021) was deliberately minimal: an unmodified Transformer encoder on linearly embedded patches. Its claim was empirical: with ≥ 10⁸ labelled pre-training images, the missing convolutional priors stop mattering, and ViT-H/14 matched the best CNNs (88.55% ImageNet top-1) at about a fifth of the pre-training compute. Within three years the ViT family had become the default image encoder in self-supervised learning, vision–language models (CLIP and its successors), segmentation foundation models, and diffusion backbones. Current research sits on five fronts:

- making ViTs work **without** huge labelled datasets;
- restoring **multi-scale structure** and **sub-quadratic cost** for dense, high-resolution tasks;
- **scaling** laws and stability at billions of parameters;
- whether attention is actually necessary (the **ConvNet rebuttals**);
- a **theory** of when weak inductive bias plus data beats strong bias.

**Map of the field.**

```mermaid
flowchart TD
    V["ViT 2020: patches + learned positions + class token"]
    V --> D["Data-efficient supervised: DeiT 2021, AugReg 2022, SAM-trained ViTs"]
    V --> S["Self-supervised: DINO 2021, BEiT 2022, MAE 2022, iBOT, DINOv2, I-JEPA 2023"]
    V --> L["Language supervision: CLIP 2021, ALIGN, LiT, SigLIP 2023"]
    V --> H["Hierarchical / local: Swin 2021, PVT, MViT, CvT, CoAtNet, MaxViT"]
    V --> P["Plain-backbone dense tasks: ViTDet 2022, SAM 2023"]
    V --> SC["Scaling: ViT-G 2022, ViT-22B 2023 (QK-norm, parallel blocks)"]
    V --> F["Flexible inputs: FlexiViT, NaViT 2023; registers 2024"]
    V --> E["Efficiency: token merging, pruning, FlashAttention; state-space vision models"]
    H --> C["ConvNet rebuttal: ConvNeXt 2022, NFNets at scale 2023"]
    V --> G["Generative backbones: DiT 2023 for latent diffusion"]
```

## 2. Training without giant labelled datasets

- **Supervised, data-efficient.** DeiT (Touvron et al. 2021) reaches 81.8% (ViT-B, ImageNet-1k only, about 53 hours on 8 GPUs) and 83.4% with a *distillation token* trained against a RegNet teacher's hard labels; the authors found a CNN teacher works better than a Transformer teacher. AugReg (Steiner et al. 2022) systematizes the recipe and finds that augmentation plus regularization is worth about a 10× larger dataset at equal compute. Training with sharpness-aware minimization also closes much of the gap (Chen, Hsieh & Gong 2022).
- **Self-distillation.** DINO (Caron et al. 2021) trains a student to match a momentum teacher across crops with centering and sharpening. Its self-attention maps segment objects without any labels. iBOT adds masked-token self-distillation; DINOv2 (Oquab et al. 2024) scales this to a curated 142M-image set and gives general frozen features for depth, segmentation and retrieval.
- **Masked image modelling.** BEiT (Bao et al. 2022) predicts discrete visual tokens for masked patches, BERT-style. MAE (He et al. 2022) reconstructs raw pixels of 75%-masked images with an encoder that sees only visible patches. That gives a 3× or greater pre-training speed-up, and ViT-H reaches 87.8% from ImageNet-1k alone. I-JEPA (Assran et al. 2023) predicts *representations* of masked regions instead of pixels.
- **Language supervision.** CLIP (next in this registry) trains a ViT image encoder contrastively against captions. Its descendants (ALIGN, LiT, SigLIP) supply the vision encoders of most multimodal language models.

*Open tension:* reconstruction objectives (MAE) give the best fine-tuning results but weaker frozen features; discriminative and self-distillation objectives (DINOv2, CLIP) give strong frozen features. A unified account of *which* invariances each objective learns is missing.

## 3. Multi-scale structure and sub-quadratic cost

Plain ViT has one resolution (stride P) and Θ(N²) attention, which is awkward for detection and segmentation at 1024² pixels and above.

- **Hierarchical windowed attention.** Swin (Liu et al. 2021) computes attention inside fixed M × M windows (cost linear in image size), shifts windows between blocks for cross-window flow, and merges patches to build a 4-stage pyramid. It reported 87.3% ImageNet top-1 (22k pre-training), 58.7 box AP on COCO and 53.5 mIoU on ADE20K. Related designs: PVT (spatial-reduction attention), MViT (pooling attention), CvT and CoAtNet (convolution + attention hybrids), MaxViT (block + grid attention).
- **Plain backbones can still work.** ViTDet (Li et al. 2022) keeps a non-hierarchical ViT, uses mostly windowed attention with a few global blocks, and builds a simple feature pyramid from the last map. With MAE pre-training it is competitive with hierarchical backbones. SAM (Kirillov et al. 2023) uses exactly this kind of MAE-pre-trained ViT-H as its image encoder.
- **Token reduction.** Dynamic pruning (DynamicViT), merging (ToMe, Bolya et al. 2023; roughly 2× throughput on large models with a 0.2–0.3 point accuracy drop, without retraining), and adaptive computation.
- **Exact attention, better memory.** FlashAttention (Dao et al. 2022) leaves Θ(N²D) time but removes the N² memory term, which makes long patch sequences (gigapixel pathology, video) feasible in combination with hierarchy (for example HIPT; Chen et al. 2022).
- **State-space alternatives.** Vision Mamba (Zhu et al. 2024) and VMamba (Liu et al. 2024) replace attention with selective scans over patch sequences in linear time. Their accuracy and efficiency relative to well-tuned ViTs at scale are still debated (see *Mamba* later in this registry).

## 4. Scaling and stability

- **Scaling laws.** Zhai et al. (2022) trained 5M to 2B-parameter ViTs on up to 3B images and fit saturating power laws of error versus compute. ViT-G/14 reached 90.45% top-1 and 84.86% with only 10 examples per class (linear few-shot). Bigger models are more sample-efficient.
- **ViT-22B** (Dehghani et al. 2023): attention logits grew past 50,000 in magnitude at 8B parameters, causing one-hot attention and divergence. QK-LayerNorm fixed it; parallel attention/MLP blocks and bias-free projections raised hardware utilization. A frozen ViT-22B reaches 89.5% ImageNet linear-probe accuracy.
- **Variable inputs.** FlexiViT (Beyer et al. 2023) randomizes the patch size during training so one model trades accuracy for compute at inference. NaViT (Dehghani et al. 2023) packs images of native aspect ratio and resolution into one sequence with masking, improving training efficiency and robustness.
- **Register tokens.** Large ViTs (supervised, CLIP and DINOv2 alike) develop high-norm "artifact" tokens on background patches that store global information. Adding a few input-independent register tokens removes them and improves dense-prediction features (Darcet et al. 2024).

## 5. The ConvNet rebuttal: is it attention or the recipe?

- **ConvNeXt** (Liu et al. 2022) modernizes a ResNet step by step with ViT-era choices: patchify stem, large depthwise kernels, inverted bottlenecks, LayerNorm, GELU, fewer activations, AdamW and the DeiT augmentation recipe. The pure ConvNet reaches 87.8% ImageNet top-1 and beats Swin on COCO and ADE20K.
- **NFNets at JFT-4B scale** (Smith, Brock, Berrada & De 2023) report that ConvNets follow similar compute–accuracy scaling to ViTs when given comparable data and compute.
- **Representational studies.** ViTs keep more uniform representations across depth, carry spatial information to the top, and use global attention early (Raghu et al. 2021). They are reported to be more shape-biased and more robust to occlusion and patch drops than CNNs (Naseer et al. 2021). *Robustness comparisons are sensitive to training recipe and data, and controlled studies reach mixed conclusions.*

The current consensus is that **scale, data and the training recipe** explain most of the 2020 gap. Attention's practical advantages are **architectural uniformity** with language models, easy multimodal token mixing, **masking-friendliness** (MAE-style dropping of tokens is free for a Transformer but awkward for convolutions), and mature kernels. *This is a community reading, not a theorem.*

## 6. Theory frontier

- **Expressivity.** With relative positional encodings and N_h heads, an MSA layer can express any √N_h × √N_h convolution (Cordonnier, Loukas & Jaggi 2020). Transformers are universal approximators of permutation-equivariant sequence-to-sequence functions (Yun et al. 2020), and of arbitrary ones once positional encodings are added.
- **Inductive bias and sample complexity.** Stylized models show ViTs can learn spatially structured patch associations by gradient descent (Jelassi, Sander & Li 2022), and that locality priors reduce sample complexity on local tasks. There is no theory that predicts the empirical data threshold (about 10⁷–10⁸ images) at which ViTs overtake CNNs.
- **Optimization.** Why do ViTs need warmup, find sharper minima from scratch, and suffer attention-logit growth at scale? Partial explanations exist (rank collapse of attention, entropy collapse, the role of LayerNorm placement), but none is predictive.
- **What the class token computes.** Mechanistic work on ViTs lags behind language models. The registers phenomenon shows that models allocate global computation to arbitrary tokens.

## 7. Open problems

1. **The data/bias crossover.** A predictive theory of when weak inductive bias plus data beats built-in equivariance, as a function of dataset size, task locality and model size.
2. **Positional encodings that extrapolate.** Absolute embeddings interpolate poorly to new resolutions and aspect ratios. Is there a canonical 2-D encoding (rotary, relative, conditional) that is translation-friendly, resolution-free and as accurate as learned ones?
3. **Sub-quadratic attention without accuracy loss** for dense, high-resolution and video inputs, competitive with windowed, global or hybrid designs at equal compute.
4. **Unifying pre-training objectives.** Reconstruction (MAE), self-distillation (DINO), prediction in latent space (JEPA) and language supervision (CLIP) learn different invariances. Which combination gives one encoder that is best both frozen and fine-tuned?
5. **Robustness and calibration.** Do ViTs' shape bias and occlusion robustness persist under controlled comparisons, and can certified robustness use the patch structure (for example, against adversarial patches)?
6. **Interpretability.** Faithful attribution for multi-layer attention, and a mechanistic account of artifact tokens and class-token computation.
7. **Data curation at scale.** Gains increasingly come from curated or deduplicated pre-training data (DINOv2, DataComp for CLIP). Principled curation remains an open, mostly empirical problem.

## 8. References (seminal → modern)

- Vaswani, A. et al. (2017). *Attention is all you need.*
- Cordonnier, J.-B., Loukas, A. & Jaggi, M. (2020). *On the relationship between self-attention and convolutional layers.* ICLR.
- Yun, C. et al. (2020). *Are Transformers universal approximators of sequence-to-sequence functions?* ICLR.
- Dosovitskiy, A. et al. (2021). *An image is worth 16x16 words: Transformers for image recognition at scale.* ICLR (arXiv Oct 2020).
- Touvron, H. et al. (2021). *Training data-efficient image transformers & distillation through attention* (DeiT). ICML.
- Liu, Z. et al. (2021). *Swin Transformer: hierarchical vision Transformer using shifted windows.* ICCV.
- Caron, M. et al. (2021). *Emerging properties in self-supervised vision transformers* (DINO). ICCV.
- Raghu, M. et al. (2021). *Do vision transformers see like convolutional neural networks?* NeurIPS.
- Naseer, M. et al. (2021). *Intriguing properties of vision transformers.* NeurIPS.
- Bao, H., Dong, L., Piao, S. & Wei, F. (2022). *BEiT: BERT pre-training of image transformers.* ICLR.
- He, K. et al. (2022). *Masked autoencoders are scalable vision learners* (MAE). CVPR.
- Zhai, X., Kolesnikov, A., Houlsby, N. & Beyer, L. (2022). *Scaling vision transformers.* CVPR.
- Steiner, A. et al. (2022). *How to train your ViT? Data, augmentation, and regularization in vision transformers.* TMLR.
- Chen, X., Hsieh, C.-J. & Gong, B. (2022). *When vision transformers outperform ResNets without pre-training or strong data augmentations.* ICLR.
- Liu, Z. et al. (2022). *A ConvNet for the 2020s* (ConvNeXt). CVPR.
- Li, Y., Mao, H., Girshick, R. & He, K. (2022). *Exploring plain vision transformer backbones for object detection* (ViTDet). ECCV.
- Jelassi, S., Sander, M. & Li, Y. (2022). *Vision transformers provably learn spatial structure.* NeurIPS.
- Dao, T. et al. (2022). *FlashAttention: fast and memory-efficient exact attention with IO-awareness.* NeurIPS.
- Bolya, D. et al. (2023). *Token merging: your ViT but faster.* ICLR.
- Dehghani, M. et al. (2023). *Scaling vision transformers to 22 billion parameters.* ICML.
- Dehghani, M. et al. (2023). *Patch n' Pack: NaViT, a vision transformer for any aspect ratio and resolution.* NeurIPS.
- Beyer, L. et al. (2023). *FlexiViT: one model for all patch sizes.* CVPR.
- Kirillov, A. et al. (2023). *Segment anything.* ICCV.
- Peebles, W. & Xie, S. (2023). *Scalable diffusion models with transformers* (DiT). ICCV.
- Assran, M. et al. (2023). *Self-supervised learning from images with a joint-embedding predictive architecture* (I-JEPA). CVPR.
- Smith, S. L., Brock, A., Berrada, L. & De, S. (2023). *ConvNets match vision transformers at scale.* arXiv.
- Oquab, M. et al. (2024). *DINOv2: learning robust visual features without supervision.* TMLR.
- Darcet, T., Oquab, M., Mairal, J. & Bojanowski, P. (2024). *Vision transformers need registers.* ICLR.

## 9. Links to related problems

- **In this registry (machine learning):**
  - *Transformer (self-attention):* ViT is its encoder applied to patches; every Level 5 complexity term carries over with N = HW/P².
  - *BERT:* the class-token readout and masked-prediction pre-training (BEiT, MAE) come from it.
  - *CLIP* (next): ViT is the standard image tower; language supervision is one of the main ways ViTs are pre-trained today.
  - *LoRA:* the usual way to adapt large ViTs to medical or other small target datasets without full fine-tuning.
  - *Denoising diffusion probabilistic models:* DiT replaces the U-Net with a ViT over latent patches.
  - *Mamba:* selective state-space models are being tested as linear-time replacements for patch attention.
  - *Principal component analysis:* patch embeddings learned by ViT resemble a PCA-like basis of patch textures in the first layer (the original paper visualizes the top principal components of E).
- **Computer vision tasks:** detection (ViTDet, DETR-style heads), segmentation (SAM, Mask2Former backbones), video (ViViT, TimeSformer: spatio-temporal patches), medical imaging (TransUNet, UNETR, Swin-UNETR; gigapixel pathology with hierarchical ViTs).
- **Other sequence-ification of non-text data:** audio spectrogram patches (AST), point clouds, and graphs, all reusing "tokenize, add positions, run a Transformer".

*Uncertainty flags:* compute and accuracy figures are quoted from the cited papers under their own protocols; cross-paper comparisons mix resolutions, pre-training data and augmentation. The ConvNet-vs-ViT conclusions in §5 and the robustness claims rest on empirical studies with recipe-sensitive outcomes. Accuracy figures for state-space vision models (§3) and the "data threshold" in §6 are approximate and still contested. The theoretical results in §6 hold for stylized data models and do not quantitatively predict real-data behaviour.
