# BERT — Level 5: Graduate

> **Example problems:** Sentiment classification of reviews, Question answering (SQuAD), Named-entity recognition  ·  **Type:** Self-supervised — masked language modeling (pretraining + fine-tuning)  ·  **Guarantee:** No global-optimum guarantee; O(n²·d) per layer like any transformer encoder; fine-tuning adds only a small output layer
> **Used for:** Pretraining a bidirectional transformer encoder on masked-word prediction, then fine-tuning it for language-understanding tasks
> **Level 5 of 6** — graduate: MLM as denoising, the leakage lemma, Bayes-optimal predictions under 80/10/10, the missing joint likelihood, NSP, fine-tuning theory and instability, edge cases, optimizations. See sibling files for other levels.

---

## 1. Setup and notation

Let x = (x_1, …, x_n) ∼ D be a token sequence. A **corruption process** C(x̃, M | x) draws a set M of positions (each with probability ρ = 0.15, or exactly ⌈ρn⌉ of them) and replaces x_i for i ∈ M by [MASK] with probability 0.8, by a token u ∼ Unif(V) with probability 0.1, and leaves it unchanged with probability 0.1. The encoder f_θ maps x̃ to T = (T_1, …, T_n), and the MLM head gives p_θ(· | x̃, i) = softmax(Wg(T_i) + b) over V. The MLM risk is

  R(θ) = E_{x∼D} E_{(x̃,M)∼C(·|x)} [ −Σ_{i∈M} log p_θ(x_i | x̃, i) ].

## 2. Masked LM is a denoising autoencoder with partial reconstruction

R is the objective of a denoising autoencoder (Vincent et al. 2008), except that only the corrupted coordinates are scored. It is also a *cloze* task (Taylor 1953). By Gibbs' inequality, applied per (x̃, i), the population minimizer over unrestricted conditionals is the **true posterior under the corruption process**:

  p*(u | x̃, i) = P_D,C(x_i = u | x̃, i ∈ M).

For a [MASK]ed position this is the ordinary conditional of the masked token given every visible token: q(x_i | x_{\M}), with x_{\M} the unmasked tokens.

**Proposition (Bayes-optimal output at a visible quizzed position).** Suppose position i was chosen but shows a real token v. Write q(u) for the conditional of x_i given the rest of x̃. The corruption likelihood is P(x̃_i = v | x_i = u, i ∈ M, not masked) ∝ [u = v] + 1/|V|. Then

  P(x_i = v | x̃) = q(v)(1 + 1/|V|) / (q(v) + 1/|V|).

*Proof.* Bayes' rule with prior q and the likelihood above; the normalizer is Σ_u q(u)([u = v] + 1/|V|) = q(v) + 1/|V|. ∎

With |V| = 30,522 (so 1/|V| ≈ 3.3 × 10⁻⁵):

| Context plausibility q(v) | 0.5 | 0.01 | 10⁻⁴ | 1/30,522 | 10⁻⁶ |
|---|---|---|---|---|---|
| Optimal P(token is genuine) | 1.000 | 0.997 | 0.753 | 0.5 | 0.030 |

So the objective forces the encoder to **assess every visible token's plausibility in context**: trust it if it fits, override it if it doesn't. That is the formal content of "the model can't trust any token", and it's why T_i is a contextual representation even for unmasked tokens. (ELECTRA's replaced-token detection makes this the main objective; Level 6.)

## 3. Why the input must be corrupted: the leakage lemma

**Lemma.** In an encoder with full (bidirectional) self-attention and L ≥ 2 layers, T_i^{(L)} depends on x_i even if every position is forbidden to attend to *itself* in every layer.

*Proof.* At layer 1, every j ≠ i attends to i, so h_j^{(1)} depends on x_i. At layer 2, position i attends to some j ≠ i and receives h_j^{(1)}. ∎

So "predict every token from its own output vector" is solvable by copying. The only ways out are (a) a causal mask (GPT; this sacrifices right context), (b) removing the target from the input (BERT's [MASK]), or (c) a permuted factorization with two-stream attention (XLNet; Level 6). BERT accepts that only the ρ = 15% corrupted positions give a training signal, a ρ-fraction sample efficiency.

## 4. No joint likelihood

GPT defines p(x) = Πₜ p(x_t | x_{<t}) by the chain rule. BERT does not:

- **Independence across masked positions.** For |M| ≥ 2, the loss scores Π_{i∈M} p_θ(x_i | x̃), a product of marginals given the same corrupted context. With "[MASK] [MASK] is a city" from "New York" and "Los Angeles", the product of marginals puts mass on "New Angeles". XLNet (Yang et al. 2019) was motivated by this kind of failure, using "New York is a city" as its example.
- **Incompatible conditionals.** The learned full conditionals {p_θ(x_i | x_{\i})} need not be the conditionals of *any* joint distribution, so Gibbs sampling from BERT (Wang & Cho 2019) is a heuristic generator, not an exact sampler.
- **Scoring.** The standard substitute is the **pseudo-log-likelihood** PLL(x) = Σ_i log p_θ(x_i | x_{\i}), computed with n forward passes, one per masked position (Salazar et al. 2020). It ranks hypotheses well in ASR/MT rescoring, but it is not a normalized likelihood. Besag's (1975) pseudo-likelihood consistency theory applies only if the conditionals come from a true joint.

## 5. Next sentence prediction and input format

NSP trains C = T_[CLS] for 50/50 binary classification of "is B the true continuation of A?". The BERT ablation removed NSP and lost accuracy on QNLI, MNLI and SQuAD 1.1. RoBERTa (Liu et al. 2019) found the opposite once inputs were packed with contiguous full sentences up to 512 tokens instead of sentence pairs. The confound was the input format, not the loss. NSP is also too easy: a random B usually differs in *topic*, so it can be solved without modelling coherence. ALBERT's sentence-order prediction (swap A and B) removes the topic cue (Lan et al. 2020). Modern encoders drop NSP.

## 6. Design paradigm: transfer by fine-tuning

BERT completed the move from *feature-based* transfer (ELMo: frozen contextual features feeding a task model) to *fine-tuning* transfer (GPT-1, ULMFiT): the whole encoder is the task model's initialization.

- **Linear probe vs full fine-tune.** A linear head on frozen features (LP) is convex in the head and stable, but underfits. Full fine-tuning (FT) is better in-distribution, but it can **distort** pretrained features, hurting out-of-distribution accuracy when the head starts random. Training LP first, then FT (LP-FT), gives the best of both (Kumar et al. 2022). The mechanism: with a random head, early gradients flowing into the encoder are large and noisy.
- **Low intrinsic dimension.** Fine-tuning BERT-scale models succeeds even when updates are restricted to a random subspace of a few hundred to a few thousand dimensions (Aghajanyan et al. 2021). This is the empirical basis for parameter-efficient methods such as adapters and *LoRA*.
- **Instability.** On small GLUE tasks (RTE, MRPC, CoLA), fine-tuning BERT-large fails to beat the majority class on some seeds. Dodge et al. (2020) attribute much variance to weight initialization of the head and to data order. Mosbach et al. (2021) trace failures to optimization (vanishing gradients early on), aggravated by the omitted Adam bias correction in the original BERT optimizer. Their fix: use bias correction, a small learning rate with warmup, and train for more iterations.
- **Practical refinements:** layer-wise learning-rate decay (lower layers move less), re-initializing the top layers before fine-tuning (Zhang et al. 2021), and early stopping on a dev set.

## 7. Complexity derivation

- **Per layer:** QKV and output projections 4nH², FFN 8nH² (with 4H inner size), attention scores and mixing 2n²H. Multiply-adds count as 2 FLOPs, so forward ≈ 24nH² + 4n²H FLOPs per layer, and ≈ 3× that for forward + backward.
- **Whole model:** O(L(nH² + n²H)), parallel across all n positions; one forward pass per input at inference, versus n sequential passes for GPT generation.
- **Sample efficiency:** each sequence costs a full forward/backward over n positions but yields only ≈ 0.15n supervised predictions. ELECTRA's argument is precisely that the remaining 85% of compute gives no direct signal.
- **Memory:** activations O(L·(nH + A·n²)) per sequence; the A·n² attention maps dominate at long n unless fused kernels (FlashAttention) avoid storing them.

## 8. Edge cases

- **Length > 512.** Learned position embeddings stop at 512. SQuAD-style QA uses overlapping windows (a "doc stride", typically 128) and takes the best span across windows; classification truncates, or pools over chunks.
- **Sub-word labels.** For NER, a word split into several WordPieces gets its label on the first piece only, with the others masked out of the loss (the BERT paper's convention). The cased model matters for NER.
- **Unanswerable questions (SQuAD 2.0).** Treat the span (0, 0) at [CLS] as "no answer" and predict it when s_null = S·C + E·C exceeds the best non-null span score by a threshold tuned on dev.
- **Sentence embeddings.** Raw [CLS] or mean-pooled BERT vectors are poor for cosine similarity: they underperform averaged GloVe on STS (Reimers & Gurevych 2019), partly because contextual embeddings are anisotropic, occupying a narrow cone (Ethayarajh 2019). Use Sentence-BERT-style contrastive fine-tuning.
- **Shortcut learning.** Fine-tuned BERT on NLI exploits lexical-overlap heuristics and collapses on HANS (McCoy et al. 2019).
- **[MASK] mismatch at inference.** Fill-mask predictions for several adjacent masks are made independently (§4), so multi-token completions are inconsistent.

## 9. Practical optimizations

- **Large-batch pretraining:** the LAMB optimizer trains BERT with batch 32k–64k, cutting pretraining time from days to 76 minutes on a TPUv3 pod (You et al. 2020).
- **Dynamic masking** (a new mask each epoch; RoBERTa) and **whole-word masking** (mask all pieces of a word together; a later Google release).
- **Compression:** DistilBERT (Sanh et al. 2019) keeps about 97% of BERT-base's GLUE score with 40% fewer parameters and 60% faster inference. TinyBERT and MobileBERT distil further; attention-head pruning shows many heads are redundant (Michel et al. 2019); 8-bit quantization (Zafrir et al. 2019).
- **Serving:** sequence bucketing and padding removal, fused attention kernels, ONNX/TensorRT export.

## 10. The objective family

```mermaid
flowchart TD
    A["Denoising autoencoder: Vincent 2008"] --> B["Masked LM: BERT 2018, predict corrupted positions only"]
    B --> C["Dynamic masking, no NSP, more data: RoBERTa 2019"]
    B --> D["Permutation LM, two-stream attention: XLNet 2019"]
    B --> E["Span masking + span boundary objective: SpanBERT 2020"]
    B --> F["Replaced-token detection on all positions: ELECTRA 2020"]
    B --> G["Span corruption, encoder–decoder: T5 2020"]
    H["Causal LM: GPT 2018"] -.->|"same Transformer, causal mask"| B
    B --> I["Sentence-order prediction instead of NSP: ALBERT 2020"]
```

## 11. Annotated pseudocode: SQuAD span prediction with sliding windows

```
ANSWER(question q, passage P, model with start/end vectors S, E; max_len = 384, stride = 128, max_ans = 30):
    best ← (score = −∞, span = none); null_best ← +∞
    for each window W of P with overlap (len(q) + len(W) + 3 ≤ max_len; next window starts `stride` tokens later):
        x ← [CLS] q [SEP] W [SEP]
        T ← Encoder(x)                                # one bidirectional pass
        s_i ← S · T_i ;  e_j ← E · T_j                # start and end logits
        null_best ← min(null_best, s_[CLS] + e_[CLS]) # SQuAD 2.0 "no answer" score
        for i in top-20 start positions inside W:     # prune: avoid the O(n²) pair loop
            for j in top-20 end positions with i ≤ j < i + max_ans:
                if s_i + e_j > best.score: best ← (s_i + e_j, map (i, j) back to passage text)
    if null_best − best.score > τ: return "no answer"   # τ tuned on dev (SQuAD 2.0 only)
    return best.span                                  # loss in training: CE(start) + CE(end)
```

## 12. Synthesis

BERT is a partial-reconstruction denoising autoencoder with a Transformer encoder. The leakage lemma forces input corruption; the 80/10/10 corruption makes the Bayes-optimal encoder assess every token in context; and the price is a ρ-fraction training signal and no joint likelihood. Its success comes from transfer by fine-tuning, whose behaviour (low intrinsic dimension, feature distortion, seed instability) is better understood empirically than theoretically. Level 6 traces how each weakness spawned a successor.
