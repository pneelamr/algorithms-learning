# Low-rank adaptation (LoRA) — Level 6: Researcher / frontier

> **Example problems:** Fine-tuning a language model for a new task, Customizing an image generator to a style, Serving many task-specific adapters on one base model  ·  **Type:** Supervised — parameter-efficient fine-tuning  ·  **Guarantee:** No global-optimum guarantee; trains r·(d+k) parameters per adapted d×k weight instead of d·k; no extra inference latency once the update is merged (W + BA)
> **Used for:** Fine-tuning large pretrained models cheaply by learning a small low-rank update to frozen weights
> **Level 6 of 6** — researcher: the PEFT landscape, variants (rank allocation, scaling, decomposition, initialization, quantization, sharing), low-rank training beyond fine-tuning, multi-adapter systems, theory, open problems, references, related problems. See sibling files for other levels.

---

## 1. Position: the default parameter-efficient fine-tuning method

LoRA (Hu et al., arXiv June 2021; ICLR 2022) entered a crowded field of **parameter-efficient fine-tuning (PEFT)**:

- adapter layers (Houlsby et al. 2019), which add sequential bottleneck MLPs and so add inference latency;
- prefix tuning (Li & Liang 2021) and prompt tuning (Lester et al. 2021), which learn virtual tokens, use up sequence length and are hard to optimize;
- BitFit (Ben Zaken et al. 2022), which tunes only biases;
- IA³ (Liu et al. 2022), which learns rescaling vectors.

LoRA won adoption by being **mergeable** (zero inference overhead), **architecture-agnostic** (any linear map), **composable** (adapters are additive deltas) and **simple** (two matrices, one zero-initialized). By 2023 it was the standard way to adapt open LLMs, diffusion models and vision encoders. QLoRA made 65B-parameter fine-tuning fit on one GPU. Research has since moved along five axes: better use of a fixed parameter budget, better optimization, combination with quantization, low-rank ideas for *pre-training*, and serving many adapters at once.

**Map of the field.**

```mermaid
flowchart TD
    P["PEFT before LoRA: adapters 2019, prefix / prompt tuning 2021, BitFit"] --> L["LoRA 2021: W0 + (α/r) B A, B = 0 at init"]
    L --> RA["Rank and budget: AdaLoRA 2023"]
    L --> SC["Scaling and optimization: rsLoRA 2023, LoRA+ 2024, LoRA-FA"]
    L --> DE["Decomposition: DoRA 2024 (magnitude + direction)"]
    L --> IN["Initialization: PiSSA 2024, LoftQ 2023, data-driven inits"]
    L --> QU["Quantized bases: QLoRA 2023 (NF4, double quantization, paged optimizers)"]
    L --> SH["Fewer parameters: VeRA 2023 (shared random matrices + vectors)"]
    L --> PT["Low rank for pre-training: ReLoRA 2023, GaLore 2024"]
    L --> MU["Many adapters: LoraHub composition, Punica / S-LoRA serving 2023"]
    L --> TH["Theory: intrinsic dimension 2021, expressive power 2024, NTK landscape 2024, learns less / forgets less 2024"]
```

## 2. Spending the parameter budget better

- **Adaptive rank allocation.** AdaLoRA (Zhang et al. 2023) parameterizes ΔW = PΛQ in SVD form, with an orthogonality penalty on P and Q, and prunes singular values by an importance score during training. Rank flows to the matrices and layers that need it, instead of a uniform r everywhere.
- **Magnitude and direction.** DoRA (Liu et al. 2024) decomposes W = m · V/‖V‖_c (column norms m, direction V), trains m directly and updates V with LoRA. A weight-decomposition analysis shows that full fine-tuning and LoRA change magnitude and direction in different patterns, and DoRA moves LoRA's pattern closer to full fine-tuning's.
- **Smarter initialization.** PiSSA (Meng et al. 2024) initializes B and A from W₀'s top-r singular triplets and freezes the residual, so training updates the principal components (faster convergence than "noise and zero" initialization). LoftQ (Li et al. 2023) chooses the quantized base and the low-rank initialization jointly, so that Q(W₀) + BA ≈ W₀, which especially helps at 2–4 bits. `peft` 0.22.0 offers about a dozen `init_lora_weights` choices (Gaussian, PiSSA, OLoRA, EVA, CorDA, LoftQ, orthogonal and others), a sign that the right start is still an open question.
- **Even fewer trainable numbers.** VeRA (Kopiczko et al. 2024) shares one frozen random pair (A, B) across all layers and learns only per-layer scaling vectors; LoRA-FA freezes A and trains only B. Both rest on the observation that the random A already defines a usable input subspace.

## 3. Optimization and scaling

- **rsLoRA** (Kalajdzievski 2023): scale by α/√r instead of α/r. It is proved rank-stable in the infinite-width limit and makes high ranks useful.
- **LoRA+** (Hayou, Ghosh & Yu 2024): equal learning rates for A and B are suboptimal at large width; set η_B = λη_A with λ ≫ 1 (they report up to about 2× faster fine-tuning and 1–2% better accuracy).
- **Riemannian and preconditioned views.** Treating BA as a point on the fixed-rank manifold suggests scaled or preconditioned updates that remove the GL(r) gauge dependence (for example Zhang & Pilanci 2024). *Several such proposals exist; none is yet a standard default.*
- **Where to put adapters.** The original paper's W_q/W_v default has given way to "all linear layers", including MLPs. QLoRA found adapters on every layer necessary to match 16-bit full fine-tuning, and later studies report the same for harder tasks.

## 4. Quantized bases: QLoRA and successors

QLoRA (Dettmers et al. 2023) backpropagates through a frozen **4-bit NormalFloat (NF4)** base: an information-theoretically motivated data type with quantiles of N(0, 1) and an exact zero. It adds **double quantization** of the block-wise scaling constants (from 0.5 to 0.127 bits per parameter for block size 64, saving about 3 GB on 65B) and **paged optimizers** that spill optimizer states to CPU memory during spikes. The results: 65B fine-tuning drops from more than 780 GB to under 48 GB of GPU memory with no loss against 16-bit fine-tuning on their benchmarks, and the Guanaco models reach 99.3% of ChatGPT's score on the Vicuna benchmark after 24 hours on one GPU. Successors make the adapter quantization-aware (LoftQ, QA-LoRA) so the merged model can stay low-bit.

## 5. Low rank beyond fine-tuning

- **ReLoRA** (Lialin et al. 2023) pre-trains with low-rank updates that are periodically **merged and restarted** (with optimizer resets and warm restarts), so the *sum* of many rank-r updates becomes high-rank. It reaches comparable performance to regular training for Transformers up to 1.3B parameters, with memory and speed savings.
- **GaLore** (Zhao et al. 2024) keeps full-rank weights but projects *gradients* onto a low-rank subspace (refreshed periodically by SVD) before the optimizer. That gives full-parameter learning with up to 65.5% less optimizer memory, and makes 7B pre-training feasible on a 24 GB consumer GPU.
- **Long context.** LongLoRA (Chen et al. 2024) extends context windows by combining LoRA with shifted sparse attention during fine-tuning, and finds that making embeddings and normalization layers trainable is needed for long-context adaptation. *Exact recipe details vary by version.*
- **Privacy.** Differentially private fine-tuning benefits from LoRA's small trainable set, because noise scales with the dimension of what's being privatized (Yu et al. 2022).

## 6. Many adapters: composition and serving

- **Composition.** Adapters are additive deltas, so they can be summed, weighted or routed. LoraHub (Huang et al. 2023) learns gradient-free mixing weights over a library of adapters from a few examples of a new task. Mixtures of LoRA experts route tokens to adapters. Interference between adapters trained against the same base is the main obstacle.
- **Diffusion models.** Style, subject and character LoRAs (often a few to tens of MB) are the main unit of customization for open image generators, frequently combined with DreamBooth-style subject fine-tuning and stacked at user-chosen weights.
- **Serving.** Punica (Chen et al. 2023) batches requests for different adapters on one base model with an SGMV kernel (12× throughput over the systems it compared). S-LoRA (Sheng et al. 2023) pages thousands of adapters between host and GPU memory, using a unified pool shared with the KV cache (up to 4× throughput over `peft` and naive vLLM support, with several orders of magnitude more adapters). Multi-adapter serving is now built into mainstream inference engines.

## 7. Theory frontier

- **Why it works.** Intrinsic dimension (Li et al. 2018; Aghajanyan, Zettlemoyer & Gupta 2021): 200 random-subspace parameters reach 90% of full fine-tuning on MRPC with RoBERTa, and larger pretrained models have lower intrinsic dimension. Compression-based generalization bounds then favour low-dimensional adaptation.
- **Expressivity.** For fully connected networks, under mild assumptions, rank ≥ width(f) × depth(f̄)/depth(f) suffices to make f represent any smaller target f̄ exactly; for Transformers, rank (embedding size)/2 suffices for same-size targets (Zeng & Lee 2024).
- **Landscape.** In the NTK regime with N examples, a rank ≲ √N solution exists, and LoRA with r ≳ √N has no spurious local minima (Jang, Lee & Ryu 2024). Prompt-based fine-tuning is often close to kernel behaviour (Malladi et al. 2023). Beyond the kernel regime, there are no landscape guarantees.
- **Asymmetry of A and B.** Width-scaling analysis (LoRA+), the success of frozen-A variants, and the induced dynamics (Level 5: from B = 0 the first update is ΔW = −ηs²·G·AᵀA, the full gradient G sketched through A's random row space) all point to B carrying most of the task information and A acting as a random feature map. *A complete account is open.*
- **What LoRA changes.** Full fine-tuning learns updates of rank 10–100× higher than typical LoRA settings; LoRA "learns less and forgets less" on code and math (Biderman et al. 2024). LoRA-tuned matrices acquire **intruder dimensions**, new high-ranking singular vectors that the authors link to forgetting of the pre-training distribution (Shuttleworth et al. 2024). The SVD lens from PCA turns out to be the natural diagnostic.

## 8. Open problems

1. **When does low rank lose?** A predictive account, from task, data size and base model, of when rank-r adaptation matches full fine-tuning (behaviour, format, preference tuning) and when it can't (knowledge injection, new domains, continued pre-training).
2. **Optimal rank allocation and scaling** across layers and matrix types, ideally derived rather than searched (AdaLoRA, rsLoRA and LoRA+ each fix one piece).
3. **Theory outside the kernel regime.** Convergence and generalization for feature-learning fine-tuning with the factored, gauge-redundant parameterization.
4. **Forgetting and intruder dimensions.** Can adapters be constrained (orthogonality to W₀'s principal subspace, spectral regularization) to keep "forgets less" while learning more?
5. **Composition.** Principled merging of many adapters without interference, and routing among thousands of adapters at inference.
6. **Quantization co-design.** Training adapters that make the *merged* low-bit model accurate, not just the unmerged one.
7. **Low-rank pre-training.** Do ReLoRA- or GaLore-style methods match full-rank training at frontier scale, and what is the right rank schedule?

## 9. References (seminal → modern)

- Li, C., Farkhoor, H., Liu, R. & Yosinski, J. (2018). *Measuring the intrinsic dimension of objective landscapes.* ICLR.
- Houlsby, N. et al. (2019). *Parameter-efficient transfer learning for NLP* (adapters). ICML.
- Li, X. L. & Liang, P. (2021). *Prefix-tuning: optimizing continuous prompts for generation.* ACL.
- Lester, B., Al-Rfou, R. & Constant, N. (2021). *The power of scale for parameter-efficient prompt tuning.* EMNLP.
- Aghajanyan, A., Zettlemoyer, L. & Gupta, S. (2021). *Intrinsic dimensionality explains the effectiveness of language model fine-tuning.* ACL.
- Hu, E. J. et al. (2022). *LoRA: low-rank adaptation of large language models.* ICLR (arXiv June 2021).
- Ben Zaken, E., Ravfogel, S. & Goldberg, Y. (2022). *BitFit: simple parameter-efficient fine-tuning for Transformer-based masked language models.* ACL.
- Yu, D. et al. (2022). *Differentially private fine-tuning of language models.* ICLR.
- Malladi, S. et al. (2023). *A kernel-based view of language model fine-tuning.* ICML.
- Zhang, Q. et al. (2023). *AdaLoRA: adaptive budget allocation for parameter-efficient fine-tuning.* ICLR.
- Dettmers, T., Pagnoni, A., Holtzman, A. & Zettlemoyer, L. (2023). *QLoRA: efficient finetuning of quantized LLMs.* NeurIPS.
- Lialin, V. et al. (2023). *ReLoRA: high-rank training through low-rank updates.*
- Huang, C. et al. (2023). *LoraHub: efficient cross-task generalization via dynamic LoRA composition.*
- Chen, L. et al. (2023). *Punica: multi-tenant LoRA serving.*
- Sheng, Y. et al. (2023). *S-LoRA: serving thousands of concurrent LoRA adapters.*
- Li, Y. et al. (2024). *LoftQ: LoRA-fine-tuning-aware quantization for large language models.* ICLR (arXiv Oct 2023).
- Kalajdzievski, D. (2023). *A rank stabilization scaling factor for fine-tuning with LoRA* (rsLoRA).
- Kopiczko, D. J., Blankevoort, T. & Asano, Y. M. (2024). *VeRA: vector-based random matrix adaptation.* ICLR.
- Zeng, Y. & Lee, K. (2024). *The expressive power of low-rank adaptation.* ICLR.
- Chen, Y. et al. (2024). *LongLoRA: efficient fine-tuning of long-context large language models.* ICLR.
- Hayou, S., Ghosh, N. & Yu, B. (2024). *LoRA+: efficient low rank adaptation of large models.* ICML.
- Liu, S.-Y. et al. (2024). *DoRA: weight-decomposed low-rank adaptation.* ICML.
- Jang, U., Lee, J. D. & Ryu, E. K. (2024). *LoRA training in the NTK regime has no spurious local minima.* ICML.
- Zhao, J. et al. (2024). *GaLore: memory-efficient LLM training by gradient low-rank projection.* ICML.
- Meng, F., Wang, Z. & Zhang, M. (2024). *PiSSA: principal singular values and singular vectors adaptation of large language models.* NeurIPS.
- Biderman, D. et al. (2024). *LoRA learns less and forgets less.* TMLR.
- Shuttleworth, R. et al. (2024). *LoRA vs full fine-tuning: an illusion of equivalence.*

## 10. Links to related problems

- **In this registry (machine learning):**
  - *Principal component analysis:* Eckart–Young gives the best rank-r approximation; PiSSA initializes from W₀'s top singular triplets; intruder dimensions are diagnosed with the SVD.
  - *Transformer, GPT, BERT:* the attention and MLP projections LoRA adapts; QLoRA's results are on LLaMA-family decoders.
  - *Vision Transformer (ViT) and CLIP:* LoRA is a standard way to adapt both to small or specialized datasets (medical imaging, new domains) while keeping CLIP's zero-shot abilities more intact than full fine-tuning.
  - *Denoising diffusion probabilistic models:* style and subject LoRAs for latent diffusion models.
  - *Reinforcement learning from human feedback* (next): reward models and policies are often trained with LoRA adapters; preference-tuning methods commonly use them to keep a frozen reference model.
- **Neighbouring problems:** low-rank matrix factorization and matrix sensing (the same BA landscape questions), model compression by low-rank decomposition, multi-task learning with shared bases, federated fine-tuning (adapters as the communicated update), model merging and task arithmetic.

*Uncertainty flags:* reported speed-ups and accuracy gains for variants (LoRA+, DoRA, PiSSA, AdaLoRA, VeRA) come from their own papers and settings and are not consistently replicated across benchmarks. The asymmetry account of A and B in §7 is a synthesis of several partial results, not a theorem. LongLoRA's exact recipe and the claim that "all linear layers" is universally better are recipe-dependent. Theory results in §7 assume fully connected networks, kernel regimes or stylized data.
