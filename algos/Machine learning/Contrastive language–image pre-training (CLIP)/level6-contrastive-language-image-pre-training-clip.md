# Contrastive language–image pre-training (CLIP) — Level 6: Researcher / frontier

> **Example problems:** Zero-shot image classification, Text-to-image search, Guiding and filtering image generators  ·  **Type:** Self-supervised — contrastive representation learning (image–text)  ·  **Guarantee:** No global-optimum guarantee; the symmetric InfoNCE loss over a batch of N pairs costs O(N²·d), and log N minus the loss lower-bounds the image–text mutual information (van den Oord et al. 2018)
> **Used for:** Learning a shared embedding space for images and text from captioned images, enabling zero-shot classification and search
> **Level 6 of 6** — researcher: data as the main lever, objective variants, CLIP inside generators and multimodal LLMs, robust fine-tuning, compositionality and bias, theory, open problems, references, related problems. See sibling files for other levels.

---

## 1. Position: a recipe that became infrastructure

Radford et al. (arXiv Feb 2021; ICML 2021) did not invent image–text contrastive learning: ConVIRT, VirTex and ICMLM preceded it, and the loss is InfoNCE. Its contribution was **scale and simplification**: 400M web pairs, linear projections, a learned temperature, batches of 32,768, and a systematic zero-shot evaluation on 30+ datasets. The result was 76.2% zero-shot ImageNet and a large jump in effective robustness. Five years on, CLIP-family encoders are infrastructure:

- the text encoder of latent diffusion models;
- the vision encoder of most open multimodal LLMs;
- the filter that built the open datasets used to train their successors;
- the default metric for text–image agreement.

Research now centres on **data curation**, **objective and efficiency variants**, **robust adaptation**, **compositional and spatial understanding**, and a **theory** of zero-shot transfer.

**Map of the field.**

```mermaid
flowchart TD
    P["Precursors: NCE 2010, CPC/InfoNCE 2018, ConVIRT 2020, VirTex, ICMLM"] --> C["CLIP 2021: 400M pairs, symmetric InfoNCE, zero-shot prompts"]
    C --> D["Data: ALIGN 1.8B noisy pairs; LAION-400M/5B; DataComp 2023; MetaCLIP 2023"]
    C --> O["Objectives: LiT 2022, CoCa 2022, FLIP 2023, SigLIP 2023, SigLIP 2 2025"]
    C --> R["Robust adaptation: WiSE-FT 2022, FLYP, model soups"]
    C --> G["Generation: CLIP guidance, unCLIP / DALL·E 2 2022, latent diffusion text encoders"]
    C --> M["Multimodal LLMs: CLIP/SigLIP vision towers in LLaVA-style models"]
    C --> E["Evaluation and failure modes: CLIPScore 2021, Winoground 2022, ARO 2023, modality gap 2022"]
    D --> S["Open scaling laws: OpenCLIP on LAION-2B 2023"]
```

## 2. Data is the main lever

- **ALIGN** (Jia et al. 2021) used 1.8B noisy alt-text pairs with only minimal frequency-based filtering and an EfficientNet/BERT dual encoder: 76.4% zero-shot ImageNet. Scale compensated for noise.
- **LAION** (Schuhmann et al. 2021, 2022) released 400M and then **5.85B** CLIP-filtered pairs (2.32B English), enabling open replication. **OpenCLIP** (Cherti et al. 2023) fit power-law scaling curves on LAION-2B (ViT-H/14: 78.0% zero-shot) and found that **the training distribution changes the scaling curves**: OpenAI's and OpenCLIP's models scale differently despite identical architectures.
- **DataComp** (Gadre et al. 2023) fixes the model and training code and turns dataset construction into the benchmark: a 12.8B-pair Common Crawl pool, 38 evaluation sets, compute scales spanning four orders of magnitude. Its DataComp-1B trains ViT-L/14 to **79.2%**, 3.7 points above OpenAI's ViT-L/14 at the same compute.
- **MetaCLIP** (Xu et al. 2024) reconstructs CLIP's curation (substring matching against ~500k metadata entries plus per-entry balancing). On 400M Common Crawl pairs it beats OpenAI's data at ViT-B (70.8% vs 68.3%), and reaches 80.5% with ViT-H.
- **Robustness comes from data.** Fang et al. (2022) attribute CLIP's effective robustness mainly to training-distribution diversity, not to language supervision or the contrastive loss.

*Caveat:* web-scale datasets carry harmful and illegal content. Audits of LAION-5B led to its withdrawal and a re-filtered re-release in 2024. *Reported in public audits; exact counts and remediation details vary by source.*

## 3. Objective and efficiency variants

- **Locked-image tuning (LiT;** Zhai et al. 2022). Freeze a strong pre-trained image tower and contrastively train only the text tower: 85.2% zero-shot ImageNet with ViT-g/14, at a fraction of the cost.
- **Contrastive + generative (CoCa;** Yu et al. 2022). A captioning decoder whose first half is a unimodal text encoder used for the contrastive loss, and whose second half cross-attends to image tokens: 86.3% zero-shot, 90.6% frozen-encoder and 91.0% fine-tuned ImageNet.
- **Masking for speed (FLIP;** Li et al. 2023). Drop 50–75% of image patches during training; more pairs per second and larger effective batches at equal memory, with better accuracy at equal wall-clock time.
- **Sigmoid loss (SigLIP;** Zhai et al. 2023). Replace the softmax with N² independent binary logistic terms plus a learned bias; no global normalization, better at small batch sizes. With LiT on four TPUv4 chips it reaches 84.5% zero-shot in two days, and gains saturate around a batch of 32k (tested up to one million). **SigLIP 2** (Tschannen et al. 2025) adds captioning-based pre-training, self-distillation, masked prediction and online data curation; it is multilingual, comes in sizes from 86M to 1B, and improves dense features and localization.
- **Finer-grained matching.** Token-wise late interaction (FILIP), region–text alignment for detection (RegionCLIP, OWL-ViT), and composition-aware hard negatives (NegCLIP; Yuksekgonul et al. 2023).

## 4. CLIP inside other systems

- **Generation.** Early text-to-image work optimized images or latents to maximize CLIP similarity (CLIP-guided VQGAN and diffusion). **unCLIP / DALL·E 2** (Ramesh et al. 2022) learns a prior from captions to CLIP image embeddings and a diffusion decoder from embeddings to pixels. Latent diffusion models condition on CLIP text encoders (the first public Stable Diffusion releases used CLIP ViT-L/14's text tower). LAION itself was filtered by CLIP similarity, so CLIP shaped the training data of open generators.
- **Evaluation.** **CLIPScore** (Hessel et al. 2021) scores captions without references and correlates with human judgements better than CIDEr or SPICE on the benchmarks it tested. CLIP similarity is also a standard (and gameable) metric for text-to-image alignment.
- **Multimodal LLMs.** LLaVA (Liu et al. 2023) connects a CLIP ViT-L/14 vision encoder to a language model through a projection and instruction-tunes the result; SigLIP towers play the same role in many later open models. The vision tower's weaknesses (counting, spatial relations, text in images) propagate to the assistant.
- **Open-vocabulary detection and segmentation.** CLIP text embeddings serve as classifier weights for arbitrary category names (ViLD, OWL-ViT, CLIPSeg, MaskCLIP).

## 5. Robust adaptation

Fine-tuning CLIP on a target task raises in-distribution accuracy but erodes its effective robustness: in the CLIP paper, a linear probe gained 9.2 ImageNet points and slightly lost accuracy under shift.

- **WiSE-FT** (Wortsman et al. 2022) linearly interpolates zero-shot and fine-tuned weights. That gains 4–6 points under distribution shift over prior work while *raising* ImageNet accuracy 1.6 points, which also shows the two solutions are linearly connected in weight space.
- **FLYP** (Goyal et al. 2023) fine-tunes with the contrastive loss itself, using class prompts as text; **model soups** (Wortsman et al. 2022) average several fine-tuned models.
- **Parameter-efficient adaptation:** prompt learning (CoOp, CoCoOp), adapters (CLIP-Adapter, Tip-Adapter) and LoRA (next in this registry) trade adaptation strength for preserving zero-shot behaviour.

## 6. Failure modes that define current research

- **Compositionality.** On **Winoground** (Thrush et al. 2022), where both captions use the same words in a different order, no tested model did much better than chance. **ARO** (Yuksekgonul et al. 2023) shows that contrastive retrieval on web data can be solved as bag-of-words, so models need not learn order or attribute binding; composition-aware hard negatives partially help.
- **Counting, spatial relations, negation**: weak in the original paper (CLEVR counts, KITTI distance) and persistent in successors. *Negation handling in particular is reported to be poor by several later benchmarks.*
- **The modality gap** (Liang et al. 2022): images and texts occupy separate cones, by a distance set by initialization and temperature.
- **Typographic and adversarial attacks**: rendered words override visual evidence (Goh et al. 2021), and dual encoders inherit standard adversarial fragility.
- **Social bias**: the CLIP paper's own probes found demographic misclassifications into crime-related and non-human categories. Bias is measurable at the embedding level and propagates to generators that use CLIP.

## 7. Theory frontier

- **MI bounds.** log N − ℒ ≤ I(X; T) (Section 2 of Level 5), but the bound saturates at log N and any distribution-free high-confidence MI lower bound needs sample sizes exponential in the MI (McAllester & Stratos 2020). CLIP's success therefore isn't explained by MI maximization alone; Tschannen et al. (2020) argue that the critic's inductive bias matters more than the bound.
- **Geometry.** Asymptotically the loss is alignment plus uniformity on the sphere (Wang & Isola 2020); temperature sets the hardness of negatives (Wang & Liu 2021).
- **Downstream guarantees.** Saunshi et al. (2019) bound downstream linear-classification error by the contrastive loss under latent-class assumptions; HaoChen et al. (2021) connect contrastive learning to spectral clustering of the augmentation graph (a spectral contrastive loss). Extending these to two modalities and to *zero-shot* transfer, where the classifier comes from text rather than labelled examples, is largely open; identifiability results for multimodal contrastive learning are an emerging line (Daunhawer et al. 2023).
- **Zero-shot generalization.** There's no accepted theory of when "a photo of a {class}" yields a good classifier. Empirically, zero-shot accuracy tracks how often the concept appears in pre-training data, and frequency analyses suggest it grows roughly log-linearly in concept frequency. *Reported in 2024 work on concept frequency; treat as an empirical regularity.*

## 8. Open problems

1. **Compositional binding.** Objectives or data that force attribute binding, relations, order and negation without losing retrieval performance.
2. **Principled data curation.** What makes a pair "good"? Current filters use CLIP itself (a circular dependency), metadata balancing, or learned data-filtering networks. A theory of which distribution yields robust, broad zero-shot transfer is missing.
3. **Closing or exploiting the modality gap.** Is the gap harmful, harmless, or useful? Can encoders share a cone without hurting contrastive performance?
4. **Negatives without huge batches.** The sigmoid loss, memory banks and GradCache remove the memory barrier, but the role of N in representation quality (beyond the log N ceiling) isn't well understood.
5. **Dense and grounded features.** Image-level contrast gives weak per-patch features; SigLIP 2, region-level alignment and register tokens attack this from different angles.
6. **Robust adaptation.** Fine-tuning methods that provably preserve effective robustness, and an explanation of why weight interpolation works.
7. **Bias, safety and provenance.** Auditable training data, measurement of social bias at scale, and mitigation that doesn't simply move bias elsewhere.

## 9. References (seminal → modern)

- Gutmann, M. & Hyvärinen, A. (2010). *Noise-contrastive estimation: a new estimation principle for unnormalized statistical models.*
- Sohn, K. (2016). *Improved deep metric learning with multi-class N-pair loss objective.*
- van den Oord, A., Li, Y. & Vinyals, O. (2018). *Representation learning with contrastive predictive coding.*
- Poole, B. et al. (2019). *On variational bounds of mutual information.* ICML.
- Saunshi, N. et al. (2019). *A theoretical analysis of contrastive unsupervised representation learning.* ICML.
- Chen, T. et al. (2020). *A simple framework for contrastive learning of visual representations* (SimCLR). ICML.
- Zhang, Y. et al. (2020). *Contrastive learning of medical visual representations from paired images and text* (ConVIRT).
- Wang, T. & Isola, P. (2020). *Understanding contrastive representation learning through alignment and uniformity on the hypersphere.* ICML.
- McAllester, D. & Stratos, K. (2020). *Formal limitations on the measurement of mutual information.* AISTATS.
- Radford, A. et al. (2021). *Learning transferable visual models from natural language supervision* (CLIP). ICML.
- Jia, C. et al. (2021). *Scaling up visual and vision-language representation learning with noisy text supervision* (ALIGN). ICML.
- Goh, G. et al. (2021). *Multimodal neurons in artificial neural networks.* Distill.
- Hessel, J. et al. (2021). *CLIPScore: a reference-free evaluation metric for image captioning.* EMNLP.
- Wang, F. & Liu, H. (2021). *Understanding the behaviour of contrastive loss.* CVPR.
- HaoChen, J. Z. et al. (2021). *Provable guarantees for self-supervised deep learning with spectral contrastive loss.* NeurIPS.
- Liang, W. et al. (2022). *Mind the gap: understanding the modality gap in multi-modal contrastive representation learning.* NeurIPS.
- Fang, A. et al. (2022). *Data determines distributional robustness in contrastive language image pre-training.* ICML.
- Wortsman, M. et al. (2022). *Robust fine-tuning of zero-shot models* (WiSE-FT). CVPR.
- Zhai, X. et al. (2022). *LiT: zero-shot transfer with locked-image text tuning.* CVPR.
- Yu, J. et al. (2022). *CoCa: contrastive captioners are image-text foundation models.* TMLR.
- Ramesh, A. et al. (2022). *Hierarchical text-conditional image generation with CLIP latents* (unCLIP).
- Thrush, T. et al. (2022). *Winoground: probing vision and language models for visio-linguistic compositionality.* CVPR.
- Schuhmann, C. et al. (2022). *LAION-5B: an open large-scale dataset for training next generation image-text models.* NeurIPS Datasets & Benchmarks.
- Cherti, M. et al. (2023). *Reproducible scaling laws for contrastive language-image learning.* CVPR.
- Li, Y. et al. (2023). *Scaling language-image pre-training via masking* (FLIP). CVPR.
- Zhai, X., Mustafa, B., Kolesnikov, A. & Beyer, L. (2023). *Sigmoid loss for language image pre-training* (SigLIP). ICCV.
- Gadre, S. Y. et al. (2023). *DataComp: in search of the next generation of multimodal datasets.* NeurIPS.
- Yuksekgonul, M. et al. (2023). *When and why vision-language models behave like bags-of-words, and what to do about it?* ICLR.
- Liu, H. et al. (2023). *Visual instruction tuning* (LLaVA). NeurIPS.
- Xu, H. et al. (2024). *Demystifying CLIP data* (MetaCLIP). ICLR.
- Tschannen, M. et al. (2025). *SigLIP 2: multilingual vision-language encoders with improved semantic understanding, localization, and dense features.*

## 10. Links to related problems

- **In this registry (machine learning):**
  - *Vision Transformer (ViT):* CLIP's strongest image tower; CLIP pre-training is now a main way ViTs are trained.
  - *Transformer (self-attention), GPT, BERT:* the text tower is a GPT-2-style masked Transformer; CLIP-style dual encoders mirror BERT-based dense retrievers in NLP.
  - *Logistic regression:* zero-shot CLIP is temperature-scaled multinomial logistic regression with text-generated weights; SigLIP is literally N² logistic regressions.
  - *Hierarchical navigable small world graphs (HNSW):* billion-scale CLIP retrieval runs on ANN indexes.
  - *Denoising diffusion probabilistic models:* CLIP text encoders condition latent diffusion; unCLIP decodes CLIP image embeddings; CLIP guidance steers sampling.
  - *LoRA* (next): a common way to adapt CLIP and the generators it conditions.
  - *Principal component analysis:* the modality gap and the "narrow cone" are routinely visualized with PCA of the joint embedding.
- **Neighbouring problems:** dense passage retrieval and sentence embeddings (the same InfoNCE dual-encoder recipe), audio–text (CLAP), video–text (VideoCLIP), metric learning, noise-contrastive density-ratio estimation.

*Uncertainty flags:* accuracy figures are from each paper's own protocol (resolution, prompt sets and data differ), so cross-paper comparisons are approximate. The LAION audit outcome in §2, the negation weakness and the concept-frequency regularity in §6–7 are reported findings, not settled results. The theory in §7 covers single-modality or stylized settings; no result yet explains zero-shot transfer quantitatively.
