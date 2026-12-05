# Generative pre-trained transformer (GPT) — Level 4: Undergraduate CS

> **Example problems:** Text generation (next-word prediction), Code completion, Few-shot classification by prompting  ·  **Type:** Self-supervised — autoregressive language modeling (pretraining)  ·  **Guarantee:** No global-optimum guarantee; next-token loss falls as a power law in parameters, data and compute (empirical scaling laws, Kaplan et al. 2020); generating n tokens takes n sequential forward passes
> **Used for:** Pretraining a decoder-only transformer on next-token prediction, then fine-tuning or prompting it for downstream tasks
> **Level 4 of 6** — undergrad: precise statement, architecture, training and decoding pseudocode, Big-O and parameter counts, Python, mermaid. See sibling files for other levels.

---

## Problem statement

**Input:** a corpus tokenized into a sequence u₁, …, u_N over a vocabulary V (GPT-2/3 use byte-level BPE with |V| = 50,257), and a context length n (512 / 1,024 / 2,048 for GPT-1/2/3).

**Model:** a decoder-only Transformer p_θ(u_t | u_{t−n}, …, u_{t−1}) that outputs a distribution over V.

**Objective (pretraining):** maximize the log-likelihood of the corpus, i.e. minimize the average next-token cross-entropy

  L(θ) = −(1/N) Σₜ log p_θ(u_t | u_{t−n:t−1}).

**Then one of:**

1. **Fine-tuning (GPT-1, 2018):** add a linear head on the last position's hidden state and minimize L_task + λ·L_LM on labelled data (λ = 0.5 in GPT-1), with the task input serialized as one token string (e.g. premise $ hypothesis).
2. **Zero-/few-shot prompting (GPT-2, 2019; GPT-3, 2020):** no weight updates; put a task description and k examples in the context and read the answer off the continuation.

## Architecture

With d = d_model, L layers, h heads and d_ff = 4d:

```
h⁰ = W_E[u] + W_P[positions]                       # token + learned position embeddings, n × d
for l = 1..L:                                      # pre-LN block (GPT-2 onward; GPT-1 was post-LN)
    a  = h^{l−1} + MaskedMultiHeadAttention(LN(h^{l−1}))
    h^l = a + MLP(LN(a))                           # MLP: d → 4d → d with GELU
logits = LN(h^L) · W_Eᵀ                            # output layer tied to the input embedding
p(u_{t+1} | u_{≤t}) = softmax(logits[t])
```

The **causal mask** sets attention scores to −∞ wherever key position > query position, so position t sees only u₁..u_t. GPT-3 uses the GPT-2 design but alternates dense attention layers with locally banded sparse ones.

## Pseudocode

**Pretraining step (teacher forcing).** All positions of a sequence are trained in one forward pass:

```
TRAIN_STEP(θ, batch of B token windows, each of length n + 1):
    X ← window[:, 0:n]          # inputs  u_1 .. u_n
    Y ← window[:, 1:n+1]        # targets u_2 .. u_{n+1}  (shifted by one)
    logits ← GPT_θ(X)           # B × n × |V|, causal mask inside
    loss ← mean over B·n positions of −log softmax(logits)[Y]
    g ← ∇θ loss                 # backpropagation
    clip ‖g‖ to 1.0; AdamW update (warmup, then cosine learning-rate decay)
```

**Generation with a KV cache.** Keys and values of past positions never change (they can't see the future), so they are cached:

```
GENERATE(prompt u_1..u_m, max_new, T, top_p):
    logits, cache ← GPT_θ(u_1..u_m)                  # one parallel pass over the prompt ("prefill")
    for s = 1..max_new:
        z ← logits[last] / T                          # temperature
        P ← softmax(z)
        keep the smallest set of tokens whose P sums to ≥ top_p; renormalize   # nucleus sampling
        u_next ← sample from P                        # T → 0 recovers greedy argmax
        if u_next = end_of_text: break
        logits, cache ← GPT_θ(u_next, cache)          # one position: attend to cached K, V
        append u_next to the output
    return output
```

## Complexity

Let N_p ≈ 12·L·d² be the non-embedding parameter count (4d² for the attention projections plus 8d² for the MLP, per layer).

| Quantity | Cost |
|---|---|
| Parameters | 12·L·d² + V·d + n·d, with V = vocabulary size |
| Training compute | ≈ 6·N_p FLOPs per token (2 forward + 4 backward), plus an attention term ≈ 6·L·n·d per token |
| Training activations | O(B·L·n·d + B·L·h·n²) without recomputation or fused attention |
| Prefill of an m-token prompt | O(m·N_p + L·m²·d), parallel over positions |
| Each generated token with KV cache | O(N_p + L·t·d) at context length t; sequential |
| Each generated token without a cache | O(t·N_p + L·t²·d): recomputes the whole prefix |
| KV cache memory | 2·L·t·d numbers per sequence |

**Check against the papers.**

- GPT-3 (L = 96, d = 12,288): 12·96·12,288² = 173.9 B, plus a 50,257 × 12,288 embedding (0.62 B) = **174.6 B**. The paper reports 175 B, and its compute appendix uses 174,600 M.
- Training on 300 B tokens: 6 × 174.6 B × 300 B = **3.14 × 10²³ FLOPs ≈ 3,640 petaflop/s-days**, exactly the paper's figure.
- GPT-2 small (L = 12, d = 768, n = 1,024): 84.9 M + 39.4 M = **124 M**. The released checkpoint has 124 M weights; the GPT-2 paper's table lists it as 117 M.
- KV cache for GPT-3 at t = 2,048 in 16-bit floats: 2 × 96 × 2,048 × 12,288 × 2 bytes ≈ **9.7 GB per sequence**, which is why serving long contexts is memory-bound.

## Correctness intuition

- **Chain rule.** p(u₁..u_T) = Πₜ p(uₜ | u_{<t}) holds for *any* distribution. So learning every next-token conditional is the same as learning a full model of text, and it can both score text (perplexity) and sample from it.
- **Cross-entropy is minimized by the truth.** For each context, E_{u∼q}[−log p(u)] is minimized exactly at p = q (Gibbs' inequality; proof at Level 5). So the global optimum of the pretraining loss is the true conditional distribution of the data, given enough capacity and data.
- **Teacher forcing is exact.** With the causal mask, the output at position t depends only on u_{≤t}, so the n parallel predictions in one pass equal n separate left-to-right predictions. That's what makes training parallel while generation stays sequential.
- **The KV cache is exact.** A past position's keys and values don't depend on later tokens, so caching them gives the same logits as recomputing from scratch.
- **Why it transfers.** Predicting arbitrary web text well requires syntax, world knowledge and some reasoning; fine-tuning or prompting then reads those capabilities out. This is an empirical observation, not a theorem.

## Guarantees and what is only empirical

- **No optimization guarantee.** Training is non-convex stochastic optimization; loss spikes and divergences happen at scale and are handled by engineering (gradient clipping, warmup, lower learning rates, restarts from checkpoints).
- **Scaling laws (empirical).** Kaplan et al. (2020) fit test loss as power laws, L(N) = (N_c/N)^0.076 in non-embedding parameters and L(D) = (D_c/D)^0.095 in tokens, over about seven orders of magnitude. Hoffmann et al. (2022, "Chinchilla") revised the compute-optimal allocation to scale N and D about equally, roughly **20 tokens per parameter** (Level 5).
- **Decoding has no optimality guarantee.** Greedy and beam search find high-probability strings, which are often repetitive and dull. Sampling with temperature, top-k (Fan et al. 2018) or nucleus top-p (Holtzman et al. 2020) produces more human-like text, but nothing guarantees truth or quality.

## In Python

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

tok = AutoTokenizer.from_pretrained("openai-community/gpt2")          # GPT-2 small, 124M
model = AutoModelForCausalLM.from_pretrained("openai-community/gpt2").eval()

ids = tok("The cat sat on the mat", return_tensors="pt").input_ids
with torch.no_grad():
    out = model(ids, labels=ids)        # labels are shifted inside: position t is scored on token t+1
print(torch.exp(out.loss))              # perplexity of the sentence under GPT-2

prompt = tok("The cat sat on the", return_tensors="pt")
torch.manual_seed(0)
gen = model.generate(**prompt, max_new_tokens=20, do_sample=True,
                     temperature=0.8, top_p=0.95,
                     pad_token_id=tok.eos_token_id)   # GPT-2 has no pad token
print(tok.decode(gen[0]))               # varies with the seed
```

**Versions.** Hugging Face's library started as `pytorch-pretrained-bert` (first release Nov 2018). It added the original OpenAI GPT in 0.5.0 (Feb 11, 2019) and GPT-2 in 0.6.0 (Feb 18, 2019), was renamed `pytorch-transformers` (1.0.0, July 2019) and then `transformers` (2.0.0, Sep 2019); `transformers` 5.0.0 came out in Jan 2026. The GPT-2 checkpoints now live under the `openai-community` organization on the Hub. Andrej Karpathy's minGPT and nanoGPT are widely used from-scratch teaching implementations.

## Control flow

```mermaid
flowchart TD
    A["Raw text corpus"] --> B["Byte-level BPE tokenizer: token ids"]
    B --> C["Cut into windows of n + 1 tokens"]
    C --> D["Inputs = first n tokens, targets = same tokens shifted by one"]
    D --> E["Decoder stack: embeddings, L masked self-attention + MLP blocks"]
    E --> F["Tied output layer and softmax at every position"]
    F --> G["Loss = mean cross-entropy over all positions"]
    G --> H["Backprop, gradient clipping, AdamW step"]
    H --> I{"Token budget left?"}
    I -- yes --> C
    I -- no --> J["Pretrained GPT"]
    J --> K{"How is it used?"}
    K -->|"fine-tune"| L["Add a task head and train on labelled data"]
    K -->|"prompt"| M["Prefill prompt into the KV cache"]
    M --> N["Temperature / top-p sampling of the next token"]
    N --> O{"End token or length limit?"}
    O -- no --> P["Append token, run one cached step"]
    P --> N
    O -- yes --> Q["Output text"]
```

## Where it sits

- **Earlier in this registry:** the *Transformer* entry is the architecture; GPT keeps only its decoder stack, without cross-attention. The MLP sub-layer and the training machinery come from the *Multilayer perceptron (backpropagation)* entry. *Naive Bayes* and n-gram models are the count-based ancestors of next-word prediction.
- **Later in this registry:** *BERT* is the encoder-only sibling: it sees both directions but can't generate left to right. *LoRA* fine-tunes GPT-style models cheaply; *RLHF* (with *PPO*) turns a pretrained GPT into an instruction-following assistant; *Mamba* replaces attention to make generation cost O(1) per token instead of O(t).
- **Retrieval:** pairing GPT with a vector index (*HNSW*) over document embeddings gives retrieval-augmented generation, which helps against stale or missing knowledge.

## One-line summary

GPT trains a causally masked decoder-only Transformer to minimize next-token cross-entropy on raw text (≈ 6N FLOPs per training token, 12Ld² parameters), then generates autoregressively, one cached forward pass per token, and is adapted by fine-tuning or by in-context prompting.
