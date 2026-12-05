# BERT — Level 4: Undergraduate CS

> **Example problems:** Sentiment classification of reviews, Question answering (SQuAD), Named-entity recognition  ·  **Type:** Self-supervised — masked language modeling (pretraining + fine-tuning)  ·  **Guarantee:** No global-optimum guarantee; O(n²·d) per layer like any transformer encoder; fine-tuning adds only a small output layer
> **Used for:** Pretraining a bidirectional transformer encoder on masked-word prediction, then fine-tuning it for language-understanding tasks
> **Level 4 of 6** — undergrad: precise statement, input format, MLM/NSP objectives, task heads, pseudocode, Big-O and parameter counts, Python, mermaid. See sibling files for other levels.

---

## Problem statement

**Pretraining input:** a corpus of documents, tokenized with WordPiece (|V| = 30,000 pieces; 30,522 in the released uncased checkpoint). Each training example is a pair of text segments (A, B) packed as

  x = [CLS] A [SEP] B [SEP],  with |x| ≤ n = 512.

**Model:** an L-layer **bidirectional** Transformer encoder with hidden size H and A heads. Every position attends to every other; there is no causal mask. The input embedding at position i is

  e_i = E_token[x_i] + E_segment[A or B] + E_position[i],

and the outputs are contextual vectors T_1..T_n ∈ ℝ^H, with C = T_[CLS].

**Pretraining objectives:**

1. **Masked LM (MLM):** choose a random set M of 15% of positions. Corrupt each chosen x_i to [MASK] (80%), a random token (10%) or itself (10%). Then minimize −(1/|M|) Σ_{i∈M} log p_θ(x_i | x̃), where x̃ is the corrupted sequence and p_θ(· | x̃) = softmax(E_tokenᵀ g(T_i) + b), with g a dense + GELU + LayerNorm transform and the output matrix tied to the input embedding.
2. **Next sentence prediction (NSP):** B is the true next segment with probability ½ and a random segment otherwise. Minimize the cross-entropy of softmax(W_nsp C) against IsNext/NotNext.

The total loss is the sum of the two mean losses.

**Fine-tuning:** initialize from the pretrained weights, add a task head, and train *all* parameters on labelled data:

| Task | Input | Head | Output |
|---|---|---|---|
| Sentiment (SST-2), single-text classification | [CLS] review [SEP] | softmax(W·C), W ∈ ℝ^{K×H} | class |
| Sentence pairs (MNLI, paraphrase) | [CLS] A [SEP] B [SEP] | softmax(W·C) | class |
| Extractive QA (SQuAD) | [CLS] question [SEP] passage [SEP] | start vector S, end vector E ∈ ℝ^H | span (i, j) maximizing S·T_i + E·T_j, j ≥ i |
| NER | [CLS] tokens [SEP] | softmax(W·T_i) at every token | tag per token |

## Pseudocode

```
MAKE_MLM_EXAMPLE(tokens x_1..x_n, rate = 0.15):
    M ← random subset of non-special positions with |M| ≈ rate·n
    x̃ ← copy of x
    for i in M:
        r ← uniform(0, 1)
        if r < 0.8:   x̃_i ← [MASK]
        elif r < 0.9: x̃_i ← random token from V
        else:         x̃_i ← x_i                 # unchanged, but still predicted
    return x̃, targets {(i, x_i) : i ∈ M}

PRETRAIN_STEP(θ, batch of (A, B, is_next)):
    x̃, targets ← MAKE_MLM_EXAMPLE([CLS] A [SEP] B [SEP])
    T ← Encoder_θ(x̃)                              # bidirectional: no attention mask except padding
    L_mlm ← mean over targets (i, x_i) of −log softmax(E_tokenᵀ g(T_i) + b)[x_i]
    L_nsp ← −log softmax(W_nsp T_[CLS])[is_next]
    θ ← AdamW(θ, ∇(L_mlm + L_nsp))                # lr 1e-4, warmup 10k steps, linear decay

FINE_TUNE(θ_pretrained, labelled set {(text, y)}, K classes):
    W ← small random K × H matrix; θ ← θ_pretrained
    for epoch = 1..3:                             # paper's search: 2, 3 or 4 epochs
        for minibatch (16 or 32 examples):
            C ← Encoder_θ([CLS] text [SEP])[CLS]
            loss ← cross-entropy(softmax(W·C), y)
            update θ and W with Adam, lr ∈ {5e-5, 3e-5, 2e-5}
    return θ, W
```

## Complexity

| Quantity | Cost |
|---|---|
| One encoder layer, sequence length n | O(n²·H) for attention scores and mixing + O(n·H²) for projections and FFN |
| Whole forward pass | O(L·(n²·H + n·H²)) time, O(L·(A·n² + n·H)) activation memory |
| Parameters | ≈ 12·L·H² (layers) + (V + 512 + 2)·H (embeddings, V = vocabulary size) + H² (pooler) |
| Inference per input | One parallel pass: no token-by-token loop, unlike GPT |
| Fine-tuning head | K·H + K parameters for classification; 2H for SQuAD |

**Parameter check.** BERT-base (L = 12, H = 768, |V| = 30,522): layers 85.1 M + embeddings 23.8 M + pooler 0.6 M = **109.5 M** (reported 110 M). BERT-large (L = 24, H = 1,024): 302.3 M + 31.8 M + 1.0 M = **335.1 M** (reported 340 M).

**Where the time goes.** At n = 512 and H = 768, the n²·H attention term (2.0 × 10⁸ per layer) is still smaller than the ≈ 12·n·H² projection and FFN term (3.6 × 10⁹). That's why BERT pretrained 90% of its steps at n = 128 and only the last 10% at n = 512.

**Pretraining compute.** Roughly 4.3 × 10¹⁰ tokens processed (0.9 × 10⁶ steps × 256 × 128 + 0.1 × 10⁶ steps × 256 × 512), and 6 × 110 M × 4.3 × 10¹⁰ ≈ **2.8 × 10¹⁹ FLOPs** for BERT-base. That is about 10,000 times less than GPT-3 (3.1 × 10²³).

## Correctness intuition

- **Why masking is necessary.** In a bidirectional encoder, position i's output depends on its own input token (directly, and via every other position from layer 2 on). Predicting x_i from T_i with x_i visible is trivial. Removing x_i from the input (or hiding which positions are corrupted) is what makes the task informative. GPT avoids this with a causal mask instead, which BERT can't use without losing the right context.
- **Why bidirectional helps understanding.** For classification and tagging, the whole input is available at test time, so conditioning every representation on both sides uses strictly more information. The BERT paper's ablation: a left-to-right model of the same size did worse on all tasks, with large drops on MRPC and SQuAD.
- **Why 80/10/10.** If chosen tokens were always [MASK], the model could ignore uncorrupted positions, and [MASK] never appears at fine-tuning time. Random replacements make every token possibly corrupt, so the encoder must keep a contextual representation of all of them. The paper's ablation found the mix only mildly better for fine-tuning (MNLI 84.2 vs 84.3 for always-[MASK]), and clearly better for feature-based NER (94.9 vs 94.0).
- **Why fine-tuning is cheap.** Only W is new; the encoder starts near a good solution, so 2–4 epochs at a small learning rate suffice.

## Guarantees and reported results

- **No optimization guarantee.** Non-convex pretraining and fine-tuning; fine-tuning on small datasets is notably unstable across random seeds (Level 5).
- **No likelihood.** MLM does not define a normalized joint distribution over sentences, so BERT can't report perplexity or sample text the way GPT can (Level 5).
- **Reported (Devlin et al. 2019):** GLUE score 80.5 (+7.7 points); MultiNLI 86.7%; SQuAD v1.1 test F1 93.2 (ensemble with TriviaQA data); SQuAD v2.0 test F1 83.1; SST-2 accuracy 93.5 (base) and 94.9 (large), against 91.3 for OpenAI GPT.

## In Python

```python
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import torch

fill = pipeline("fill-mask", model="google-bert/bert-base-uncased")
print(fill("the movie was [MASK], i loved it.")[:3])      # top guesses with scores

tok = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
model = AutoModelForSequenceClassification.from_pretrained(
    "google-bert/bert-base-uncased", num_labels=2)          # new 768 × 2 head on the pooled [CLS]

texts = ["loved it, wonderful", "great acting", "boring and too long", "a waste of time"]
labels = torch.tensor([1, 1, 0, 0])
batch = tok(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
model.train()
for epoch in range(3):                                      # real runs: thousands of examples, 2–4 epochs
    out = model(**batch, labels=labels)                     # cross-entropy computed inside
    out.loss.backward(); opt.step(); opt.zero_grad()
model.eval()
with torch.no_grad():
    probs = model(**tok(["not bad at all"], return_tensors="pt")).logits.softmax(-1)
print(probs)                                                # meaningless after 4 examples; use SST-2 in practice
```

**Versions.** Google released TensorFlow code and checkpoints at `google-research/bert`. Hugging Face's PyTorch port, `pytorch-pretrained-bert`, first appeared on PyPI on Nov 17, 2018 (0.1.x). It was renamed `pytorch-transformers` (1.0.0, July 2019) and then `transformers` (2.0.0, Sep 2019). The original checkpoints now live under the `google-bert` organization on the Hugging Face Hub. For an off-the-shelf sentiment model, `distilbert/distilbert-base-uncased-finetuned-sst-2-english` is the long-standing default of the `sentiment-analysis` pipeline.

## Control flow

```mermaid
flowchart TD
    A["Unlabelled documents"] --> B["WordPiece tokenize; sample segment pairs A, B (50% true next)"]
    B --> C["Pack: CLS, A, SEP, B, SEP; add token, segment and position embeddings"]
    C --> D["Choose 15% of positions: 80% MASK, 10% random, 10% unchanged"]
    D --> E["Bidirectional encoder: L layers of full self-attention + FFN"]
    E --> F["MLM loss on chosen positions + NSP loss on the CLS vector"]
    F --> G["AdamW step"]
    G --> H{"1M steps done?"}
    H -- no --> B
    H -- yes --> I["Pretrained BERT"]
    I --> J["Add task head: classifier on CLS, span start/end vectors, or per-token tagger"]
    J --> K["Fine-tune all weights: 2–4 epochs, lr 2e-5 to 5e-5"]
    K --> L["Predict: one forward pass per input"]
```

## Where it sits

- **Earlier in this registry:** *Transformer (self-attention)* supplies the encoder stack. *Generative pre-trained transformer (GPT)* is the decoder-only sibling; GPT-1 introduced the pretrain-then-fine-tune recipe that BERT made bidirectional. The fine-tuning head for sentiment is just *Logistic regression* (softmax regression) on the [CLS] vector. *Multilayer perceptron (backpropagation)* gives the FFN sub-layers and the training machinery.
- **Uses elsewhere in the registry:** BERT-family encoders produce the text embeddings that *HNSW* indexes for semantic search, that *UMAP* is used to visualize, and that BERTopic clusters (see the *DBSCAN* and *UMAP* Level 6 files). *SHAP* is commonly used to attribute BERT classifier outputs to tokens.
- **Later in this registry:** *Vision Transformer (ViT)* applies the same encoder, with a [CLS] token, to image patches; *CLIP*'s text tower is a Transformer encoder; *LoRA* is a cheap alternative to full fine-tuning.

## One-line summary

BERT pretrains a bidirectional Transformer encoder by predicting 15% randomly corrupted tokens (80/10/10) plus a next-sentence task, at O(L·(n²H + nH²)) per sequence. It is then fine-tuned end to end with a tiny task head (softmax on [CLS], span vectors or per-token tags) for understanding tasks, but it defines no generative likelihood.
