# Generative pre-trained transformer (GPT) — Level 5: Graduate

> **Example problems:** Text generation (next-word prediction), Code completion, Few-shot classification by prompting  ·  **Type:** Self-supervised — autoregressive language modeling (pretraining)  ·  **Guarantee:** No global-optimum guarantee; next-token loss falls as a power law in parameters, data and compute (empirical scaling laws, Kaplan et al. 2020); generating n tokens takes n sequential forward passes
> **Used for:** Pretraining a decoder-only transformer on next-token prediction, then fine-tuning or prompting it for downstream tasks
> **Level 5 of 6** — graduate: MLE and cross-entropy, the causal-mask lemma, compute accounting, scaling-law optimization, decoding, speculative sampling with proof, edge cases. See sibling files for other levels.

---

## 1. Setup and notation

Let V be a finite vocabulary and q a distribution over finite strings u = (u₁, …, u_T) ∈ V*, each ending in an end-of-text symbol. An **autoregressive model** p_θ is specified by conditionals p_θ(u_t | u_{<t}), and defines

  p_θ(u) = Πₜ p_θ(u_t | u_{<t}).

Every distribution over strings factorizes this way (chain rule), so nothing is lost by the parametrization itself. The only restriction GPT adds is the finite context: p_θ(u_t | u_{<t}) = p_θ(u_t | u_{t−n:t−1}).

The pretraining objective is the empirical cross-entropy rate

  L̂(θ) = −(1/|D|) Σ_{u∈D} Σₜ log p_θ(u_t | u_{t−n:t−1}),

measured in nats per token. Perplexity is exp L̂; bits per byte is L̂ / (ln 2 · average bytes per token), which allows comparison across tokenizers.

## 2. Why maximum likelihood: cross-entropy, KL and compression

**Gibbs' inequality.** For distributions q and p on V, E_{x∼q}[−log p(x)] = H(q) + KL(q‖p) ≥ H(q), with equality iff p = q on supp q.

*Proof.* −KL(q‖p) = Σ_x q(x) log(p(x)/q(x)) ≤ log Σ_{x: q(x)>0} p(x) ≤ log 1 = 0 by Jensen (log is strictly concave), with equality iff p/q is constant on supp q, i.e. p = q there. ∎

Applied per context, the population loss E_q[−log p_θ(u_t | u_{<t})] decomposes into the conditional entropy rate of the source plus an expected KL. So:

- With unlimited capacity and data, the minimizer is the true conditional q(u_t | u_{t−n:t−1}).
- The irreducible part is the source's entropy rate. This is the E term of the Chinchilla fit (§5), estimated at 1.69 nats/token for their data and tokenizer.
- **Loss = code length.** With arithmetic coding, a model with cross-entropy rate H′ compresses text at ≈ H′/ln 2 bits per token (Shannon 1948). Better language modelling is literally better compression.

**MLE vs other divergences.** Forward KL(q‖p) is *mass-covering*: p_θ pays −log p_θ(u) for any real string it assigns low probability, so it spreads mass over everything plausible. That makes pretrained models diverse but leaves probability on low-quality continuations, which decoding (§6) and post-training (RLHF) then have to suppress.

## 3. The causal decoder and why teacher forcing is exact

A masked attention layer computes, for each position t,

  a_t = Σ_{s≤t} softmax_s((q_t·k_s)/√d_k + M_{ts}) v_s,  with M_{ts} = 0 if s ≤ t, −∞ otherwise.

**Lemma (causal dependence).** In a stack of masked attention layers interleaved with position-wise maps (LayerNorm, MLP, residual sums), the hidden state h_t^l depends only on u₁..u_t.

*Proof.* Induction on l. h_t^0 = W_E[u_t] + W_P[t] depends on u_t only. If every h_s^{l−1} depends only on u_{≤s}, then a_t^l is a function of {h_s^{l−1} : s ≤ t}, which depend only on u_{≤t}. Position-wise maps preserve this. ∎

**Corollaries.**

1. **Teacher forcing is exact.** The n logits of one parallel pass equal the logits of n separate prefix evaluations, so one pass yields n unbiased loss terms.
2. **KV caching is exact.** k_s and v_s at every layer are fixed once u_{≤s} is fixed, so incremental decoding can reuse them.
3. **No position can see its own target**, so the loss is not trivially zero. (BERT needs masking of inputs instead, because its attention is bidirectional.)

## 4. Design paradigm: self-supervised pretraining plus transfer

- **GPT-1 (Radford et al. 2018):** generative pretraining, then discriminative fine-tuning of all weights with an auxiliary LM loss. Structured inputs (entailment pairs, multiple choice) are linearized into one token string with delimiter tokens, so the architecture never changes.
- **GPT-2 (Radford et al. 2019):** "language models are unsupervised multitask learners". Any task can be posed as p(output | input, task description) in text, so a strong enough LM performs tasks zero-shot.
- **GPT-3 (Brown et al. 2020):** in-context learning. Accuracy rises with the number of in-context examples k, and the gap between zero-shot and few-shot widens with model size. On LAMBADA, for example, the 175B model scored 76.2% zero-shot and 86.4% few-shot.

**Why in-context learning works is not settled.** Three hypotheses, each with formal support only in stylized settings:

- *implicit Bayesian inference* over a latent "concept" (Xie et al. 2022, for mixtures of HMMs);
- *implicit gradient descent* in the forward pass (von Oswald et al. 2023, Akyürek et al. 2023, for linear-regression tasks);
- *induction heads*, circuits that copy patterns of the form [A][B] … [A] → [B] (Olsson et al. 2022).

## 5. Compute accounting and scaling laws

**Why 6N.** A weight matrix W ∈ ℝ^{a×b} applied to one token costs 2ab FLOPs (a multiply and an add per weight). Summed over all matrices: **2N** FLOPs forward per token. The backward pass computes gradients with respect to both inputs and weights, two products of the same shape, so **4N**. Total ≈ **6N FLOPs per training token**. Attention adds 2·L·n·d_attn FLOPs forward per token (QKᵀ and AV), which is small while n ≪ 12d.

**Kaplan et al. (2020).** With N = non-embedding parameters and D = tokens, test loss follows L(N) = (N_c/N)^{α_N} with α_N ≈ 0.076, and L(D) = (D_c/D)^{α_D} with α_D ≈ 0.095, when the other factor is not a bottleneck. Their compute-optimal recipe put most extra compute into N (N ∝ C^{0.73}), which is why GPT-3 used only ~1.7 tokens per parameter.

**Hoffmann et al. (2022, "Chinchilla").** Fitting L(N, D) = E + A/N^α + B/D^β gives E = 1.69, A = 406.4, B = 410.7, α = 0.34, β = 0.28. Minimizing it subject to C = 6ND by Lagrange multipliers:

  N_opt = G·(C/6)^{β/(α+β)}, D_opt = G⁻¹·(C/6)^{α/(α+β)}, G = (αA/(βB))^{1/(α+β)},

so N_opt ∝ C^{≈0.45} and D_opt ∝ C^{≈0.55} (the paper reports 0.46 / 0.54 for this approach, and ≈ 0.5 / 0.5 from its two other approaches). The headline: scale parameters and tokens **about equally**. The 70B Chinchilla model, trained on 1.4T tokens (20 tokens/parameter), beat the 280B Gopher at the same compute.

*A caution, computed from the published constants:* at Chinchilla's budget (C ≈ 5.9 × 10²³), the parametric fit's optimum is N ≈ 33B and D ≈ 3T, about 93 tokens per parameter, not 20. The 20:1 rule comes from approaches 1–2. Besiroglu et al. (2024) report that the published parametric fit is itself mis-estimated. Treat the exact ratio as data- and tokenizer-dependent.

**Inference changes the optimum.** If a model will serve many tokens, the cost of total compute (training + inference) favours smaller models trained on far more than 20 tokens per parameter. Llama-family models (2023 onward) were trained this way.

## 6. Decoding

Given logits z over V:

- **Temperature:** p_T ∝ exp(z/T). T → 0 gives argmax; T = 1 samples the model.
- **Top-k:** truncate to the k largest, renormalize (Fan et al. 2018).
- **Nucleus (top-p):** truncate to the smallest set whose mass is ≥ p (Holtzman et al. 2020).
- **Beam search:** approximately maximizes Σ log p. For open-ended text the maximum-probability string is degenerate, with repetitive loops and blandness. Holtzman et al. show human text is *not* the highest-likelihood text, so truncated sampling is preferred for open-ended generation, while beam search remains useful for closed tasks such as translation.

**Exposure bias.** Training conditions on gold prefixes; generation conditions on the model's own samples. An early sampling error moves the context off the training distribution, and errors can compound (Bengio et al. 2015; Ranzato et al. 2016). How much this matters at scale is debated.

## 7. Speculative sampling (exact acceleration)

Decoding is memory-bandwidth bound: each step reads all N weights to produce one token per sequence. Speculative sampling (Leviathan, Kalman & Matias 2023; Chen et al. 2023) uses a cheap draft model q to propose γ tokens, then checks them with **one** parallel pass of the target model p.

**Acceptance rule.** For a drafted token x ∼ q(·), accept with probability min(1, p(x)/q(x)). On rejection, sample from r(x) = max(0, p(x) − q(x)) / Σ_y max(0, p(y) − q(y)) and stop.

**Theorem.** The emitted token is distributed exactly as p.

*Proof.* Let β = Σ_x min(p(x), q(x)) be the acceptance probability. Then

P(emit x) = q(x)·min(1, p(x)/q(x)) + (1 − β)·r(x) = min(p(x), q(x)) + max(0, p(x) − q(x)) = p(x),

using 1 − β = Σ_x (p(x) − min(p(x), q(x))) = Σ_x max(0, p(x) − q(x)), which is exactly r's normalizer. ∎

The expected number of tokens per target pass is (1 − β^{γ+1})/(1 − β) when acceptances are i.i.d. with rate β. A good draft model gives speed-ups of about 2–3× at identical output distribution.

```
SPECULATIVE_STEP(prefix, p = target, q = draft, γ):
    for i = 1..γ:                                     # cheap and sequential
        x_i ~ q(· | prefix, x_1..x_{i−1}); keep q_i(·)
    P_1..P_{γ+1} ← p(· | prefix, x_1..x_{i−1}) for i = 1..γ+1   # ONE parallel target pass
    for i = 1..γ:
        if uniform() < min(1, P_i(x_i) / q_i(x_i)):   # accept: still exact w.r.t. p
            emit x_i
        else:
            emit a sample from normalize(max(0, P_i − q_i))   # residual distribution
            return                                    # tokens after a rejection are discarded
    emit a sample from P_{γ+1}                        # all accepted: one bonus token for free
```

```mermaid
flowchart LR
    A["Prefix"] --> B["Draft model proposes γ tokens"]
    B --> C["Target model scores all γ + 1 positions in one pass"]
    C --> D{"Accept token i with prob min of 1 and p/q"}
    D -- yes --> E{"More drafted tokens?"}
    E -- yes --> D
    E -- no --> F["Sample bonus token from target"]
    D -- no --> G["Sample from the residual max of 0 and p − q"]
    F --> H["Append emitted tokens to prefix"]
    G --> H
    H --> A
```

## 8. Edge cases

- **Context overflow.** Learned absolute position embeddings (GPT-1/2/3) have no entries beyond n, so long inputs must be truncated or chunked. Relative schemes (RoPE, ALiBi; Level 6) extrapolate better but not freely.
- **Document packing.** GPT-3 packs several documents into each 2,048-token window, separated only by an end-of-text token and with no attention masking across the boundary; the model learns that the token marks unrelated context.
- **Tokenization artifacts.** BPE splits numbers and rare words inconsistently, which hurts arithmetic and spelling. Leading spaces are part of tokens (" positive" ≠ "positive"), which matters when reading off few-shot answers. Rare under-trained tokens can trigger anomalous behaviour ("glitch tokens", reported informally in 2023).
- **Prompt sensitivity.** Few-shot accuracy can swing widely with example order and label wording; calibrating against a content-free input helps (Zhao et al. 2021).
- **Numerics.** Compute softmax and the loss in fp32 with max-subtraction. fp16 training overflows at scale; bf16 is standard. Loss spikes are handled with warmup, gradient clipping, lower peak learning rates and restarts that skip the offending batches.
- **Memorization and contamination.** Large models can regurgitate training data verbatim (Carlini et al. 2021). Benchmark test sets leak into web crawls; GPT-3's paper devotes an appendix to measuring this overlap.

## 9. Practical optimizations

- **Training:** data, tensor and pipeline parallelism (Megatron-LM, Shoeybi et al. 2019; GPipe, Huang et al. 2019); sharded optimizer states (ZeRO, Rajbhandari et al. 2020); activation checkpointing; fused IO-aware attention (FlashAttention, Dao et al. 2022); bf16 mixed precision.
- **Serving:** KV caching; multi-query and grouped-query attention to shrink the cache (Shazeer 2019; Ainslie et al. 2023); paged KV memory with continuous batching (vLLM, Kwon et al. 2023); weight quantization to 8 or 4 bits (Dettmers et al. 2022; Frantar et al. 2023); speculative decoding (§7).

## 10. Complexity derivation summary

- **Training:** 6N·D FLOPs plus attention, O(L·n·d) per token. Time is dominated by matmuls at high arithmetic intensity, so it is compute-bound.
- **Prefill:** 2N·m + O(L·m²·d) FLOPs for an m-token prompt, also compute-bound.
- **Decode:** 2N + O(L·t·d) FLOPs per token, but it must read all weights and the KV cache per step. Arithmetic intensity is about B FLOPs per byte for a batch of B sequences, so it is memory-bandwidth bound unless B is large.
- **Memory:** weights (2N bytes in bf16), plus optimizer state (≈ 12N to 16N bytes with fp32 Adam moments and master weights) for training, plus a KV cache of 2·L·t·d values per sequence for serving.

## 11. Synthesis

GPT is maximum-likelihood estimation of a causally factorized sequence model with a Transformer parametrization. The causal-mask lemma makes training parallel and decoding cacheable; Gibbs' inequality makes the true conditional the population optimum; the 6N rule and empirical scaling laws turn model design into a compute-allocation problem. What the theory does not explain, namely why next-token prediction yields transferable skills and in-context learning, is the content of Level 6.
