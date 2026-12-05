# Transformer (self-attention) — Level 6: Researcher / frontier

> **Example problems:** Machine translation (English → German), Text summarization, Speech recognition  ·  **Type:** Supervised / self-supervised — sequence modeling (neural network architecture)  ·  **Guarantee:** No global-optimum guarantee (non-convex training); self-attention costs O(n²·d) time and O(n²) memory per layer for sequence length n
> **Used for:** Modeling sequences by letting every token directly weigh every other token; the backbone of modern language, vision and speech models
> **Level 6 of 6** — researcher: the modern block, efficient and sub-quadratic attention, state-space alternatives, scaling, theory of expressivity and in-context learning, translation after 2017, open problems, references, related problems. See sibling files for other levels.

---

## 1. Position: from a translation model to the default architecture

Vaswani et al. (2017) introduced the Transformer as an encoder–decoder for machine translation and showed that attention alone, without recurrence, beat RNN and CNN systems on WMT 2014 En→De and En→Fr at lower training cost. Within two years the block had been specialized into encoder-only (BERT, 2018), decoder-only (GPT, 2018–2019) and vision (ViT, 2020) models. By the early 2020s it was the default backbone across language, vision, speech (e.g. Whisper, 2022), proteins (e.g. AlphaFold 2's Evoformer, 2021) and multimodal systems.

The research frontier has three strands:

1. **Engineering the block and its memory traffic:** normalization, activations, position schemes, KV-cache structure, IO-aware kernels.
2. **Escaping or living with n²:** sparse, low-rank and kernel attention; state-space and recurrent alternatives; hybrids.
3. **Understanding:** what fixed-size Transformers can compute, how in-context learning arises, and why scaling works.

**Map of the field.**

```mermaid
flowchart TD
    RNN["Seq2seq RNNs 2014 and RNN attention 2015"] --> T["Transformer 2017: attention-only encoder–decoder"]
    T --> ARCH["Modern block: pre-LN, RMSNorm, SwiGLU, RoPE or ALiBi, MQA and GQA"]
    T --> SPEC["Specializations: BERT 2018, GPT 2018–2020, T5 2020, ViT 2020"]
    T --> EFF["Sub-quadratic attention: sparse, low-rank, kernel, LSH 2019–2021"]
    EFF --> IO["IO-aware exact attention: FlashAttention 2022–2024, paged KV cache 2023"]
    T --> MOE["Conditional compute: mixture-of-experts 2017–2022"]
    T --> SSM["Alternatives: S4 2022, Mamba 2023, RWKV, RetNet, hybrids"]
    T --> SCALE["Scaling laws 2020, compute-optimal training 2022"]
    T --> THEORY["Theory: universality 2020, TC0 bounds 2023, chain of thought 2024, in-context learning"]
    T --> MT["Translation after 2017: back-translation, massively multilingual, LLM-based"]
```

## 2. The modern block

What changed between the 2017 block and typical large models of the mid-2020s:

- **Normalization:** pre-LN (Xiong et al. 2020) and RMSNorm (Zhang & Sennrich 2019), which drops mean-centering.
- **FFN activation:** gated linear units such as SwiGLU (Shazeer 2020), which improve perplexity at equal compute.
- **Positions:**
  - rotary position embeddings, RoPE (Su et al. 2021), which encode relative offsets as rotations of q and k;
  - ALiBi (Press, Smith & Lewis, ICLR 2022), a linear distance penalty on scores that extrapolates to longer inputs;
  - context-extension methods such as position interpolation, which rescale RoPE frequencies (Chen et al. 2023).
- **KV-cache economy:**
  - multi-query attention (Shazeer 2019) and grouped-query attention (Ainslie et al., EMNLP 2023) share keys and values across heads;
  - latent-compressed KV (e.g. DeepSeek-V2's multi-head latent attention, 2024) *(architectural details vary by release)*.
- **Conditional computation:** sparsely gated mixture-of-experts FFNs (Shazeer et al., ICLR 2017; GShard, Lepikhin et al. 2021; Switch Transformer, Fedus, Zoph & Shazeer, JMLR 2022) decouple parameter count from per-token FLOPs.
- **Normalizing q and k** ("QK-norm") and logit soft-capping to prevent attention-logit growth at scale.

None of these changes the core operator softmax(QKᵀ/√d)V. They change its stability, its position signal and its memory footprint.

## 3. Sub-quadratic attention and what happened to it

A wave of 2019–2021 work replaced dense attention with cheaper operators:

- **Fixed sparse patterns:** Sparse Transformer (Child et al. 2019), Longformer (Beltagy, Peters & Cohan 2020), BigBird (Zaheer et al., NeurIPS 2020). BigBird's sparse pattern (local + global + random) retains universal approximation and Turing completeness.
- **Low-rank projection of keys and values:** Linformer (Wang et al. 2020).
- **Hashing:** Reformer (Kitaev, Kaiser & Levskaya, ICLR 2020).
- **Kernel feature maps that make attention linear in n:** Katharopoulos et al. (ICML 2020), whose causal linear attention is literally an RNN; Performer (Choromanski et al., ICLR 2021), with random features that approximate the softmax kernel without bias.

The Long Range Arena benchmark (Tay et al., ICLR 2021) compared them. In large language models, most of these approximations lost to **exact attention made cheaper in memory traffic**:

- FlashAttention (Dao et al. 2022), FlashAttention-2 (Dao, ICLR 2024) and FlashAttention-3 (Shah et al. 2024, for Hopper GPUs);
- paged KV caches for serving (vLLM; Kwon et al., SOSP 2023);
- ring and sequence-parallel attention across devices for million-token contexts (Liu, Zaharia & Abbeel 2023).

The theoretical backdrop: exact attention is quadratic under SETH (Keles et al., ALT 2023), and fast approximation is possible only for bounded entries (Alman & Song, NeurIPS 2023). Approximation therefore has to exploit structure in Q and K, and the trained models apparently don't offer enough of it for generic approximations to match quality. *(This is the prevailing empirical reading, not a theorem.)*

## 4. Alternatives and hybrids

- **Structured state-space models:**
  - S4 (Gu, Goel & Ré, ICLR 2022) gives linear-time sequence mixing via long convolutions / linear recurrences.
  - Mamba (Gu & Dao 2023) makes the SSM parameters input-dependent ("selective"), which recovers content-based reasoning at O(n) cost with a constant-size state for generation (see the Mamba entry).
  - Mamba-2 (Dao & Gu, ICML 2024) shows a *structured state-space duality*: a class of SSMs equals a form of masked linear attention.
- **Other recurrent-style designs:** RWKV (Peng et al. 2023) and RetNet (Sun et al. 2023).
- **The cost of a fixed state.** Any model with a fixed-size recurrent state must compress the past. Jelassi, Brandfonbrener, Kakade & Malach (ICML 2024) prove that copying a string of length n requires a state that grows with n, and show that Transformers copy far better than SSMs in practice.
- **Hybrids** interleave a few attention layers with many SSM or linear-attention layers (e.g. Jamba, 2024). The right ratio is an open empirical question.

## 5. Scaling

Test loss falls as a power law in parameters, data and compute over many orders of magnitude (Kaplan et al. 2020). Hoffmann et al. (2022, "Chinchilla") revised the compute-optimal allocation to roughly equal scaling of parameters and tokens: about 20 tokens per parameter in their fits. Later practice often over-trains smaller models for cheaper inference. Whether capabilities "emerge" discontinuously with scale (Wei et al., TMLR 2022) or only appear to because of discontinuous metrics (Schaeffer, Miranda & Koyejo, NeurIPS 2023) remains debated.

## 6. Theory

- **What one forward pass can compute.**
  - Log-precision Transformers lie in uniform TC⁰ (Merrill & Sabharwal 2023), with explicit failures on parity and related tasks (Hahn 2020).
  - Chain of thought with polynomially many steps reaches P (Merrill & Sabharwal 2024).
  - Under precision and attention-type assumptions, results differ between papers *(compare statements carefully)*.
- **In-context learning.**
  - Transformers trained on regression prompts learn to implement least squares or ridge regression in context (Garg et al., NeurIPS 2022).
  - Constructions and evidence show linear self-attention layers can implement gradient-descent steps (von Oswald et al., ICML 2023; Akyürek et al., ICLR 2023).
  - Whether large language models use such algorithms in practice is unresolved.
- **Mechanisms.**
  - Induction heads, pairs of heads that implement "find the previous occurrence and copy what followed", form in a phase change during training that coincides with a jump in in-context learning (Olsson et al. 2022).
  - Sparse dictionary learning on activations (Bricken et al. 2023; Cunningham et al., ICLR 2024) recovers many interpretable features.
- **Length generalization.** Models trained on short sequences often fail on longer ones even for simple algorithmic tasks. Position schemes, scratchpads and data formatting help unevenly (Anil et al., NeurIPS 2022; Zhou et al., ICLR 2024).
- **Optimization.** There are no global-optimum guarantees for realistic settings. Analyses exist for one-layer or linearized attention, and the stability of training at scale (logit growth, loss spikes) is largely understood empirically.

## 7. Translation after 2017 (the running example)

- **Using monolingual data:** back-translation (Sennrich, Haddow & Birch, ACL 2016), scaled by Edunov et al. (EMNLP 2018).
- **Massively multilingual models:** M2M-100 (Fan et al., JMLR 2021) and NLLB (NLLB Team 2022, 200 languages).
- **General-purpose LLMs** became competitive with specialized systems for high-resource pairs in recent WMT general-task evaluations *(the details vary by language pair and year; check the WMT findings papers)*.
- **Evaluation** shifted from BLEU toward learned metrics (COMET; Rei et al., EMNLP 2020), because BLEU correlates poorly with human judgments at the top end.

## 8. Open problems

1. **Long context that is actually used.** Models accept 10⁵–10⁶ tokens but retrieve unevenly from the middle of long inputs ("lost in the middle", Liu et al., TACL 2024). What architecture or training fixes that efficiently?
2. **Sub-quadratic without quality loss.** Can structured, input-adaptive sparsity or SSM hybrids match dense attention at scale on retrieval-heavy tasks, given the copying lower bounds?
3. **Length generalization and systematic composition** beyond the training distribution, with provable guarantees for some task classes.
4. **A theory of scaling laws**: why power laws, and what sets the exponents (data manifold dimension, task spectra)?
5. **In-context learning mechanisms in real models**, not just constructed ones, and their limits.
6. **Faithful interpretability:** attention weights are not explanations (Jain & Wallace, NAACL 2019; Wiegreffe & Pinter, EMNLP 2019). Can circuit-level accounts scale to frontier models?
7. **Training stability at scale:** principled replacements for warmup, QK-norm and loss-spike heuristics.
8. **Translation quality for low-resource languages,** and evaluation metrics robust to fluent-but-wrong output.

## 9. References (seminal → modern)

- Sutskever, I., Vinyals, O. & Le, Q. (2014). *Sequence to sequence learning with neural networks.* NeurIPS.
- Bahdanau, D., Cho, K. & Bengio, Y. (2015). *Neural machine translation by jointly learning to align and translate.* ICLR.
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A., Kaiser, Ł. & Polosukhin, I. (2017). *Attention is all you need.* NeurIPS.
- Shazeer, N. et al. (2017). *Outrageously large neural networks: the sparsely-gated mixture-of-experts layer.* ICLR.
- Child, R., Gray, S., Radford, A. & Sutskever, I. (2019). *Generating long sequences with sparse transformers.* arXiv.
- Shazeer, N. (2019). *Fast transformer decoding: one write-head is all you need.* arXiv. (MQA.)
- Yun, C. et al. (2020). *Are transformers universal approximators of sequence-to-sequence functions?* ICLR.
- Xiong, R. et al. (2020). *On layer normalization in the transformer architecture.* ICML.
- Katharopoulos, A. et al. (2020). *Transformers are RNNs: fast autoregressive transformers with linear attention.* ICML.
- Kaplan, J. et al. (2020). *Scaling laws for neural language models.* arXiv.
- Hahn, M. (2020). *Theoretical limitations of self-attention in neural sequence models.* TACL.
- Zaheer, M. et al. (2020). *Big Bird: transformers for longer sequences.* NeurIPS.
- Choromanski, K. et al. (2021). *Rethinking attention with Performers.* ICLR.
- Dong, Y., Cordonnier, J.-B. & Loukas, A. (2021). *Attention is not all you need: pure attention loses rank doubly exponentially with depth.* ICML.
- Su, J. et al. (2021). *RoFormer: enhanced transformer with rotary position embedding.* arXiv (journal version 2024).
- Press, O., Smith, N. & Lewis, M. (2022). *Train short, test long: attention with linear biases enables input length extrapolation.* ICLR.
- Fedus, W., Zoph, B. & Shazeer, N. (2022). *Switch Transformers.* JMLR.
- Dao, T., Fu, D., Ermon, S., Rudra, A. & Ré, C. (2022). *FlashAttention: fast and memory-efficient exact attention with IO-awareness.* NeurIPS.
- Hoffmann, J. et al. (2022). *Training compute-optimal large language models.* NeurIPS.
- Olsson, C. et al. (2022). *In-context learning and induction heads.* Transformer Circuits Thread.
- Gu, A., Goel, K. & Ré, C. (2022). *Efficiently modeling long sequences with structured state spaces.* ICLR.
- Merrill, W. & Sabharwal, A. (2023). *The parallelism tradeoff: limitations of log-precision transformers.* TACL.
- Keles, F., Wijewardena, P. & Hegde, C. (2023). *On the computational complexity of self-attention.* ALT.
- Alman, J. & Song, Z. (2023). *Fast attention requires bounded entries.* NeurIPS.
- von Oswald, J. et al. (2023). *Transformers learn in-context by gradient descent.* ICML.
- Ainslie, J. et al. (2023). *GQA: training generalized multi-query transformer models from multi-head checkpoints.* EMNLP.
- Kwon, W. et al. (2023). *Efficient memory management for large language model serving with PagedAttention.* SOSP.
- Gu, A. & Dao, T. (2023). *Mamba: linear-time sequence modeling with selective state spaces.* arXiv.
- Merrill, W. & Sabharwal, A. (2024). *The expressive power of transformers with chain of thought.* ICLR.
- Jelassi, S. et al. (2024). *Repeat after me: transformers are better than state space models at copying.* ICML.
- Dao, T. & Gu, A. (2024). *Transformers are SSMs: generalized models and efficient algorithms through structured state space duality.* ICML.

## 10. Links to related problems

- **In this registry (machine learning):**
  - *Multilayer perceptron:* the FFN sub-layer and the training machinery.
  - *Graph convolutional networks:* fixed-weight neighbourhood aggregation, where attention is learned aggregation on a complete graph (graph attention networks sit between them).
  - *Hierarchical navigable small world graphs (HNSW):* nearest-neighbour search over Transformer embeddings, the retrieval half of retrieval-augmented generation; kNN-attention variants retrieve keys with ANN indexes.
  - *Principal component analysis (PCA):* a standard probe of learned representations and attention-head subspaces.
  - *GPT* and *BERT:* the decoder-only and encoder-only descendants.
  - *Vision Transformer (ViT)* and *CLIP:* attention over image patches, and contrastive image–text models.
  - *Denoising diffusion probabilistic models (DDPM):* modern diffusion backbones are often Transformers (DiT).
  - *Low-rank adaptation (LoRA):* fine-tuning attention projections with low-rank updates.
  - *Reinforcement learning from human feedback (RLHF)* and *Proximal policy optimization (PPO):* how chat Transformers are aligned.
  - *Mamba:* the selective state-space alternative.
  - *Hidden Markov models (Baum–Welch):* the classical recurrent sequence model whose fixed-state bottleneck SSMs share.
- **Outside the registry:** memory networks and neural Turing machines (content-based addressing), kernel smoothers, Hopfield networks (modern Hopfield updates coincide with attention; Ramsauer et al., ICLR 2021).

*Uncertainty flags:* claims about which architectural variants are "standard" (§2) describe common practice in published open models and may not reflect undisclosed systems. The statement that exact IO-aware attention beat approximate attention for LLMs (§3) is an empirical consensus, not a theorem. LLM-vs-specialized translation comparisons (§7) depend on language pair and evaluation year. The expressivity results (§6) are sensitive to precision and attention-type assumptions.
