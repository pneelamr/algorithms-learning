# Generative pre-trained transformer (GPT) — Level 6: Researcher / frontier

> **Example problems:** Text generation (next-word prediction), Code completion, Few-shot classification by prompting  ·  **Type:** Self-supervised — autoregressive language modeling (pretraining)  ·  **Guarantee:** No global-optimum guarantee; next-token loss falls as a power law in parameters, data and compute (empirical scaling laws, Kaplan et al. 2020); generating n tokens takes n sequential forward passes
> **Used for:** Pretraining a decoder-only transformer on next-token prediction, then fine-tuning or prompting it for downstream tasks
> **Level 6 of 6** — researcher: lineage, scaling and data, architecture refinements, in-context learning theory, expressivity, post-training and test-time compute, efficiency, open problems, references, related problems. See sibling files for other levels.

---

## 1. Position: a recipe that became the field

"GPT" names a specific OpenAI model series (GPT-1 2018, GPT-2 2019, GPT-3 2020, GPT-4 2023 and later). It also names a **recipe** that now defines most of language modelling: a decoder-only Transformer, trained by next-token maximum likelihood on web-scale text, then adapted by fine-tuning, prompting or reinforcement learning. Its success rests far more on empirical scaling than on theory. The research frontier is therefore split between:

- making the recipe cheaper, longer-context and more capable;
- explaining *why* it works (in-context learning, emergence, generalization);
- deciding what to do when the supply of fresh human text stops growing.

**Map of the field.**

```mermaid
flowchart TD
    LM["n-gram and neural LMs: Shannon 1948, Bengio et al. 2003, RNN LMs 2010"] --> T["Transformer 2017"]
    T --> G1["GPT-1 2018: generative pretraining + fine-tuning"]
    G1 --> G2["GPT-2 2019: zero-shot multitask, 1.5B"]
    G2 --> G3["GPT-3 2020: in-context learning, 175B"]
    G3 --> SC["Scaling laws: Kaplan 2020, Chinchilla 2022"]
    G3 --> CODE["Code models: Codex 2021"]
    G3 --> POST["Post-training: InstructGPT / RLHF 2022, DPO 2023"]
    POST --> CHAT["Chat assistants: ChatGPT 2022, GPT-4 2023"]
    SC --> OPEN["Open weights: OPT, BLOOM 2022; LLaMA 2023; Mistral, Qwen, DeepSeek"]
    T --> ARCH["Refinements: RoPE, SwiGLU, RMSNorm, GQA, MoE"]
    ARCH --> OPEN
    CHAT --> REASON["Test-time compute: chain of thought 2022, o1 2024, DeepSeek-R1 2025"]
    G3 --> THEORY["Theory: ICL as Bayes or GD, induction heads, expressivity of transformers"]
    T --> ALT["Sub-quadratic alternatives: state-space models (Mamba), linear attention"]
```

## 2. Lineage and what each step showed

| Model | Year | Key claim | Status of the details |
|---|---|---|---|
| GPT-1 (Radford, Narasimhan, Salimans & Sutskever) | 2018 | Generative pretraining + discriminative fine-tuning beats task-specific architectures on 9 of 12 benchmarks | Paper (OpenAI report) |
| GPT-2 (Radford et al.) | 2019 | Zero-shot task transfer; staged release over 2019 because of misuse concerns | Paper + released weights |
| GPT-3 (Brown et al.) | 2020 | Few-shot in-context learning improves smoothly with scale | Paper; weights not released |
| Codex (Chen et al.) | 2021 | GPT fine-tuned on code; HumanEval and the pass@k metric | Paper |
| InstructGPT (Ouyang et al.) | 2022 | RLHF makes a 1.3B model preferred over the 175B base model | Paper |
| GPT-4 (OpenAI) | 2023 | Multimodal input, large gains on exams; predictable scaling from small runs | Technical report withholds architecture, size and data |

Since GPT-4, frontier labs have published few architectural details. Much of what is publicly known about state-of-the-art GPT-style training comes from open-weight model reports (LLaMA, Llama 2/3, Mistral/Mixtral, Qwen, DeepSeek-V2/V3, OLMo). *Claims about closed models' sizes and architectures that circulate informally are unverified and are not repeated here.*

## 3. Scaling: parameters, data and the data wall

- **Power laws.** Kaplan et al. (2020) and Hoffmann et al. (2022) are the two anchor studies (Level 5). Later work fits laws for downstream tasks, for mixture-of-experts models, for data repetition and for inference-aware budgets.
- **Data-constrained scaling.** Muennighoff et al. (2023) find that repeating data for up to about 4 epochs is nearly as good as fresh data, with rapidly diminishing returns after that. Projections of when high-quality public human text runs out (Villalobos et al. 2022/2024) put it roughly in the late 2020s. *These projections are highly assumption-dependent.*
- **Data quality over quantity.** Filtering, deduplication (Lee et al. 2022) and classifier-based selection give gains equivalent to large multiples of compute. "Textbook-quality" synthetic data (the Phi series; Gunasekar et al. 2023) showed small models can punch above their size. *How well this holds at the frontier is contested.*
- **Synthetic data and model collapse.** Training recursively on model outputs can lose the tails of the distribution (Shumailov et al. 2024, Nature). Mixing in or accumulating real data mitigates it (Gerstgrasser et al. 2024). The safe ratio and the right curation methods are open.
- **Emergence.** Wei et al. (2022) catalogued abilities that appear abruptly with scale; Schaeffer, Miranda & Koyejo (2023) argue much of this is an artifact of discontinuous metrics (exact match), since per-token loss improves smoothly. *Both effects are real; which dominates depends on the task.*

## 4. Architecture refinements of the GPT block

The 2018 block (learned absolute positions, GELU MLP, LayerNorm, multi-head attention) has been replaced piece by piece in most open models:

- **Rotary position embeddings, RoPE** (Su et al. 2021): relative positions through rotation of q and k. Context extension by interpolating positions (Chen et al. 2023; YaRN, Peng et al. 2023). **ALiBi** (Press et al. 2022) adds a linear distance penalty instead.
- **SwiGLU MLPs** (Shazeer 2020) and **RMSNorm** (Zhang & Sennrich 2019), used in pre-norm form.
- **Grouped-query attention** (Ainslie et al. 2023) and multi-head latent attention (DeepSeek-V2, 2024) shrink the KV cache.
- **Mixture of experts:** sparse routing to a few of many MLP experts per token (Shazeer et al. 2017; Switch Transformer, Fedus et al. 2022; Mixtral 2024; DeepSeek-V3 2024). This decouples parameter count from per-token FLOPs.
- **Multi-token prediction** heads as an auxiliary objective (Gloeckle et al. 2024; used in DeepSeek-V3).
- **Long context:** sliding-window and sparse attention; FlashAttention kernels (Dao et al. 2022; Dao 2023); ring attention across devices. Whether models actually *use* very long contexts well is a separate question ("lost in the middle", Liu et al. 2024).

## 5. Theory: what is understood

**In-context learning (ICL).**

- *Bayesian view:* with pretraining data drawn from a mixture of latent "concepts", ICL emerges as posterior inference (Xie et al. 2022).
- *Algorithmic view:* transformers can implement gradient descent or ridge regression in their forward pass, and trained ones behave like it on linear-regression tasks (Garg et al. 2022; Akyürek et al. 2023; von Oswald et al. 2023). Bai et al. (2023) show transformers can select among algorithms in context.
- *Mechanistic view:* induction heads form in a phase change that coincides with a jump in ICL ability (Olsson et al. 2022).
- *Gap:* these explain toy settings; none is a complete account for natural-language ICL. Task diversity in pretraining appears necessary for ICL to beat memorization (Raventós et al. 2023).

**Expressivity.**

- Log-precision transformers with a fixed number of layers fall within the circuit class TC⁰ (uniform threshold circuits; Merrill & Sabharwal 2023). They therefore cannot solve inherently sequential problems, such as composing many permutations, without intermediate tokens, unless TC⁰ = NC¹.
- Chain-of-thought tokens strictly increase expressivity: with polynomially many steps a decoder can simulate polynomial-time computation (Merrill & Sabharwal 2024; Feng et al. 2023). This is one theoretical rationale for test-time reasoning.

**Hallucination and calibration.** Pretrained base models are often well calibrated on multiple-choice questions (Kadavath et al. 2022; the GPT-4 report shows calibration degrading after post-training). Kalai & Vempala (2024) prove that a calibrated model must hallucinate at a rate tied to the fraction of facts seen only once in training. *That is a lower bound for one stylized setting, not a full theory.*

**Generalization.** Why next-token pretraining transfers so broadly lacks a theory. Compression-based arguments ("prediction is compression"; Delétang et al. 2024) and the "platonic representation" convergence hypothesis (Huh et al. 2024) are suggestive, not proofs.

## 6. Post-training and test-time compute

- **Instruction tuning and RLHF** turn a base GPT into an assistant (see the *RLHF* entry). DPO (Rafailov et al. 2023) and successors fit preferences without an explicit reward model or PPO.
- **Chain of thought** prompting (Wei et al. 2022) and self-consistency (Wang et al. 2023) trade inference compute for accuracy.
- **Reasoning models** trained with reinforcement learning on verifiable rewards (math, code) to produce long chains of thought before answering: OpenAI o1 (2024; few details published) and DeepSeek-R1 (2025; GRPO-based RL, open weights and report). They show a second scaling axis, *test-time compute*. *How far this generalizes beyond verifiable domains is an active question as of this writing.*

## 7. Efficiency frontier

- **Quantization:** 8-bit (LLM.int8(), Dettmers et al. 2022), 4-bit weight-only (GPTQ, Frantar et al. 2023; AWQ, Lin et al. 2024), and quantized fine-tuning (QLoRA, Dettmers et al. 2023).
- **Distillation** of large models into small ones, including on-policy distillation of reasoning traces.
- **Decoding:** speculative decoding (Leviathan et al. 2023; Chen et al. 2023), Medusa heads, lookahead and EAGLE-style drafters.
- **Serving systems:** paged attention (vLLM), prefix caching, disaggregated prefill/decode.
- **Sub-quadratic sequence models** (Mamba, RWKV, linear attention, hybrids that keep a few attention layers) attack the O(t) per-token decode cost and the O(n²) training cost. *Whether they match attention on retrieval-heavy tasks at scale is still debated*; hybrids are the current compromise.

## 8. Open problems

1. **A theory of transfer.** Why does minimizing next-token cross-entropy produce general-purpose representations and in-context learning? What properties of the data distribution are necessary?
2. **Scaling beyond the data wall.** What are the right scaling laws for repeated, synthetic and multimodal data? Can self-generated data keep improving models without collapse?
3. **Reliable factuality.** Can hallucination be reduced to near zero without retrieval, or is it inherent to calibrated generative modelling (Kalai & Vempala's lower bound)? How should models express uncertainty?
4. **Long-context reasoning.** Effective use of million-token contexts, length generalization beyond training lengths, and memory architectures that aren't just a bigger KV cache.
5. **Expressivity vs learnability.** Constructions show what transformers *can* represent; much less is known about what gradient descent actually *learns* (e.g. length-generalizing algorithms).
6. **Interpretability at scale.** Sparse-autoencoder feature dictionaries (Bricken et al. 2023; Templeton et al. 2024) and circuit tracing find interpretable features; whether they give complete, faithful accounts of behaviour is open.
7. **Evaluation under contamination.** Benchmarks leak into training data; dynamic and private evaluation sets only partly fix this.
8. **Efficient inference.** Closing the gap between memory-bound autoregressive decoding and hardware peak, possibly with non-autoregressive or diffusion-style text generation (see *DDPM*, Level 6).

## 9. References (seminal → modern)

- Shannon, C. (1948, 1951). *A mathematical theory of communication*; *Prediction and entropy of printed English.*
- Bengio, Y., Ducharme, R., Vincent, P. & Jauvin, C. (2003). *A neural probabilistic language model.*
- Vaswani, A. et al. (2017). *Attention is all you need.*
- Radford, A., Narasimhan, K., Salimans, T. & Sutskever, I. (2018). *Improving language understanding by generative pre-training.* (GPT-1.)
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D. & Sutskever, I. (2019). *Language models are unsupervised multitask learners.* (GPT-2.)
- Brown, T. et al. (2020). *Language models are few-shot learners.* (GPT-3.)
- Kaplan, J. et al. (2020). *Scaling laws for neural language models.*
- Holtzman, A., Buys, J., Du, L., Forbes, M. & Choi, Y. (2020). *The curious case of neural text degeneration.*
- Chen, M. et al. (2021). *Evaluating large language models trained on code.* (Codex.)
- Su, J. et al. (2021). *RoFormer: enhanced transformer with rotary position embedding.*
- Hoffmann, J. et al. (2022). *Training compute-optimal large language models.* (Chinchilla.)
- Ouyang, L. et al. (2022). *Training language models to follow instructions with human feedback.*
- Olsson, C. et al. (2022). *In-context learning and induction heads.*
- Xie, S. M., Raghunathan, A., Liang, P. & Ma, T. (2022). *An explanation of in-context learning as implicit Bayesian inference.*
- Wei, J. et al. (2022). *Chain-of-thought prompting elicits reasoning in large language models*; *Emergent abilities of large language models.*
- Garg, S., Tsipras, D., Liang, P. & Valiant, G. (2022). *What can transformers learn in-context? A case study of simple function classes.*
- Dao, T., Fu, D., Ermon, S., Rudra, A. & Ré, C. (2022). *FlashAttention.*
- OpenAI (2023). *GPT-4 technical report.*
- Touvron, H. et al. (2023). *LLaMA: open and efficient foundation language models.*
- Leviathan, Y., Kalman, M. & Matias, Y. (2023). *Fast inference from transformers via speculative decoding.*
- von Oswald, J. et al. (2023). *Transformers learn in-context by gradient descent.*
- Schaeffer, R., Miranda, B. & Koyejo, S. (2023). *Are emergent abilities of large language models a mirage?*
- Muennighoff, N. et al. (2023). *Scaling data-constrained language models.*
- Merrill, W. & Sabharwal, A. (2023, 2024). *The parallelism tradeoff: limitations of log-precision transformers*; *The expressive power of transformers with chain of thought.*
- Rafailov, R. et al. (2023). *Direct preference optimization.*
- Kalai, A. T. & Vempala, S. (2024). *Calibrated language models must hallucinate.*
- Shumailov, I. et al. (2024). *AI models collapse when trained on recursively generated data.* Nature.
- Besiroglu, T., Erdil, E., Barnett, M. & You, J. (2024). *Chinchilla scaling: a replication attempt.*
- DeepSeek-AI (2024, 2025). *DeepSeek-V3 technical report*; *DeepSeek-R1: incentivizing reasoning capability in LLMs via reinforcement learning.*

## 10. Links to related problems

- **In this registry (machine learning):**
  - *Transformer (self-attention):* GPT is its decoder half, trained with the causal mask.
  - *BERT:* the encoder-only, masked-token counterpart; better per parameter for classification and embeddings at small scale, but it can't generate left to right.
  - *Reinforcement learning from human feedback (RLHF)* and *Proximal policy optimization (PPO):* the standard post-training stack that made GPT models into assistants.
  - *Low-rank adaptation (LoRA):* the default way to fine-tune GPT-style models cheaply.
  - *Mamba (selective state-space model):* a linear-time alternative for the same next-token objective.
  - *Contrastive language–image pre-training (CLIP)* and *Vision Transformer (ViT):* the image encoders that multimodal GPT-style models attach to.
  - *Denoising diffusion probabilistic models (DDPM):* a competing generative paradigm; discrete/masked diffusion for text is a live alternative to autoregression.
  - *Hierarchical navigable small world graphs (HNSW):* vector search behind retrieval-augmented generation.
  - *Naive Bayes* and *Hidden Markov models:* classical generative sequence and text models; HMM mixtures are the setting of the Bayesian ICL analysis.
- **Beyond the registry:** n-gram smoothing (Kneser–Ney), arithmetic coding and compression, sequence-to-sequence models (T5), program synthesis, autoregressive models of images (PixelCNN, Image GPT) and audio (WaveNet).

*Uncertainty flags:* closed-model details after GPT-3 are not public; the dates and descriptions of o1 and DeepSeek-R1 come from their own announcements and reports. Data-exhaustion timelines, the exact Chinchilla tokens-per-parameter ratio, the extent of "emergence", and the ICL theories above are contested or setting-specific. Expressivity results assume specific precision and architecture models (log-precision, hard or soft attention) and may not transfer to trained networks.
