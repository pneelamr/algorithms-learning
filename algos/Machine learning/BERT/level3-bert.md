# BERT — Level 3: High-school student

> **Example problems:** Sentiment classification of reviews, Question answering (SQuAD), Named-entity recognition  ·  **Type:** Self-supervised — masked language modeling (pretraining + fine-tuning)  ·  **Guarantee:** No global-optimum guarantee; O(n²·d) per layer like any transformer encoder; fine-tuning adds only a small output layer
> **Used for:** Pretraining a bidirectional transformer encoder on masked-word prediction, then fine-tuning it for language-understanding tasks
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

We'll follow BERT's two stages on movie reviews:

1. **Pre-training:** learn language by filling in hidden words.
2. **Fine-tuning:** learn to label reviews **positive** or **negative**.

Real BERT turns each word piece into 768 numbers and has 110 million adjustable weights. We'll use tiny versions so every number fits on the page. The Transformer layers inside BERT are explained in the *Transformer* entry; here we focus on what BERT trains them to do.

## Step 1 — Turn a review into tokens

BERT adds two special tokens: **[CLS]** at the start (its final vector will summarize the whole input) and **[SEP]** at the end (it also separates two sentences when there are two).

`[CLS] the movie was great , i loved it [SEP]`

Rare words are split into known pieces, with "##" marking a piece that continues a word; something like "unwatchable" → `un ##watch ##able`. BERT's dictionary has 30,000 pieces, so no word is ever completely unknown.

## Step 2 — Hide some tokens (masking)

BERT picks **15%** of the token positions to quiz itself on. For each picked position:

| What happens to the picked token | How often | Our example (picked word "great") |
|---|---|---|
| Replaced by [MASK] | 80% | the movie was **[MASK]** , i loved it |
| Replaced by a random token | 10% | the movie was **pizza** , i loved it |
| Left unchanged | 10% | the movie was **great** , i loved it |

In all three cases BERT must output "great" at that position. In a full 512-token passage, 15% means about **77** quiz positions: about 61 [MASK]s, 8 random swaps and 8 unchanged.

Why not always use [MASK]? Because [MASK] never appears in real reviews at fine-tuning time. The random swaps and unchanged tokens mean BERT can't tell which visible words are genuine, so it learns to build a good understanding of **every** word, not just the blanks.

## Step 3 — Why reading both sides helps

Here's an 8-review training set. We'll predict the blank in **"the movie was ___ , i loved it"** by counting what filled that slot in the training reviews. Counting is the simplest possible "model"; BERT learns something similar but far richer.

| # | Review |
|---|---|
| 1 | the movie was **great** , i loved it |
| 2 | the film was **great** , i loved it |
| 3 | the movie was **good** , i loved it |
| 4 | the movie was **bad** , i hated it |
| 5 | the film was **bad** , i hated it |
| 6 | the movie was **awful** , i hated it |
| 7 | the plot was **good** , i liked it |
| 8 | the plot was **bad** , i hated it |

**Left side only** ("…was ___"), the way a left-to-right model like GPT must guess:

| Word | great | good | bad | awful |
|---|---|---|---|---|
| Count | 2 | 2 | 3 | 1 |
| Probability | 0.25 | 0.25 | **0.375** | 0.125 |

The top guess is "bad": wrong. The loss on the correct word is −ln 0.25 = **1.386**.

**Both sides** ("…was ___ , i loved…"): only reviews 1–3 have "loved" after the blank.

| Word | great | good | bad | awful |
|---|---|---|---|---|
| Count | 2 | 1 | 0 | 0 |
| Probability | **0.667** | 0.333 | 0 | 0 |

Now "great" wins, and the loss falls to −ln 0.667 = **0.405**. The words *after* the blank carried the deciding clue. That's the "B" (bidirectional) in BERT.

## Step 4 — BERT's guess and its loss

At the [MASK] position, BERT's final vector is turned into one score per word in its dictionary, then softmax turns scores into probabilities (raise e ≈ 2.718 to each score, divide by the total). Showing just 5 words:

| Word | great | good | bad | awful | movie | Total |
|---|---|---|---|---|---|---|
| Score | 2.5 | 1.5 | −0.5 | −1.0 | −2.0 | |
| e^score | 12.182 | 4.482 | 0.607 | 0.368 | 0.135 | 17.774 |
| Probability | **0.685** | 0.252 | 0.034 | 0.021 | 0.008 | 1 |

Loss = −ln 0.685 = **0.378**. Only the ~15% quizzed positions contribute to the loss; the other 85% of positions are inputs only. Training nudges all of BERT's weights to make losses like this smaller, over billions of such quiz positions.

**The second game, next sentence prediction (NSP).** For half the training pairs, sentence B really follows sentence A; for the other half, B is a random sentence from elsewhere. BERT reads `[CLS] A [SEP] B [SEP]` and uses the [CLS] vector to answer "IsNext" or "NotNext". The original paper found this helped on question-answering and sentence-pair tasks. (Later work disagreed; see Level 5.)

## Step 5 — Fine-tune for sentiment

After pre-training, pretend BERT summarizes each review's [CLS] vector in just **2 numbers**. (Real BERT gives 768.) We add one tiny layer:

**p(positive) = σ(w₁·h₁ + w₂·h₂ + b)**, where σ(z) = 1 / (1 + e^(−z)) squashes any number into 0–1.

Four labelled reviews:

| Review | [CLS] summary (h₁, h₂) | Label y |
|---|---|---|
| "loved it, wonderful" | (0.9, 0.2) | 1 (positive) |
| "great acting" | (0.7, 0.4) | 1 |
| "boring and too long" | (0.1, 0.8) | 0 (negative) |
| "a waste of time" | (0.2, 0.9) | 0 |

**Start:** w₁ = w₂ = b = 0, so every review gets p = 0.5 and the average loss is ln 2 = 0.693.

**One learning step.** The nudge for each weight is the average of (p − y) × input:

- w₁: [(0.5−1)(0.9) + (0.5−1)(0.7) + (0.5−0)(0.1) + (0.5−0)(0.2)] / 4 = (−0.65) / 4 = **−0.1625**
- w₂: [(−0.5)(0.2) + (−0.5)(0.4) + (0.5)(0.8) + (0.5)(0.9)] / 4 = 0.55 / 4 = **0.1375**
- b: (−0.5 − 0.5 + 0.5 + 0.5) / 4 = **0**

With step size 2: w₁ = 0 − 2(−0.1625) = **0.325**, w₂ = 0 − 2(0.1375) = **−0.275**, b = 0.

| After | w₁ | w₂ | b | p for the 4 reviews | Average loss |
|---|---|---|---|---|---|
| 0 steps | 0 | 0 | 0 | 0.50, 0.50, 0.50, 0.50 | 0.693 |
| 1 step | 0.325 | −0.275 | 0 | 0.559, 0.529, 0.453, 0.455 | 0.607 |
| 10 steps | 2.238 | −1.866 | 0.024 | 0.841, 0.699, 0.224, 0.230 | 0.261 |
| 50 steps | 5.106 | −4.167 | 0.126 | **0.980, 0.884, 0.063, 0.069** | 0.070 |

All four are now classified correctly. The tiny layer learned: "a big h₁ means positive, a big h₂ means negative."

**A new review**, "not bad at all", with [CLS] summary (0.6, 0.5):

z = 5.106 × 0.6 − 4.167 × 0.5 + 0.126 = 1.106, so p(positive) = σ(1.106) = **0.751**: positive.

A word-counting classifier would see "bad" and lean negative. BERT can get this right because it read "not" and "bad" *together, in context* during pre-training, so its [CLS] summary already leans positive. The small layer only has to read it off.

(In real fine-tuning, all 110 million BERT weights are nudged too, gently, for 2–4 passes over the labelled data. The new layer is tiny: 768 × 2 weights plus 2 biases for a two-class task.)

## Step 6 — Scale it up

| | BERT-base | BERT-large |
|---|---|---|
| Layers | 12 | 24 |
| Numbers per token vector | 768 | 1,024 |
| Attention heads | 12 | 16 |
| Weights | 110 million | 340 million |
| Pre-training | 4 days on 16 TPU chips | 4 days on 64 TPU chips |

Both were pre-trained on BooksCorpus (800 million words) plus English Wikipedia (2,500 million words), for 1,000,000 steps of 256 passages of up to 512 tokens: about 40 passes over the data. On the SST-2 movie-review sentiment test, BERT-base scored **93.5%** and BERT-large **94.9%** accuracy, against 91.3% for the original GPT.

## Why it works

- **Fill-in-the-blank forces understanding.** To guess "great" from "…I loved it", BERT must connect words across the sentence. Facts, grammar and word meanings all help, so they get learned.
- **Both directions at once.** Every token's vector is built from the words on both sides, so "bank" next to "river" and "bank" next to "loan" get different vectors.
- **Free labels.** Hiding words makes quiz questions out of any text, so pre-training can use billions of words.
- **Transfer.** The expensive general learning happens once; each new task only needs a small layer and a short, cheap fine-tune. That's why a few thousand labelled reviews are enough.

## Where it can go wrong

- **It can't write fluently.** Because it trained on blanks with both sides visible, there's no natural way to produce text left to right.
- **Only 15% of positions teach it.** The other 85% give no direct learning signal, which makes pre-training less efficient than it could be (ELECTRA, Level 6, fixes this).
- **[MASK] is a training-only token** (Step 2): the 80/10/10 rule softens, but doesn't remove, the mismatch with real text.
- **512-token limit.** Long reviews or documents must be cut, and information across the cut is lost.
- **Shortcuts.** If most negative training reviews contain "boring", the fine-tuned model may label anything containing "boring" negative, even "not boring at all".
- **Small data, shaky results.** On tiny labelled sets, fine-tuning can give quite different accuracy depending on the random starting point; trying a few runs and keeping the best on a held-out set is common practice.
