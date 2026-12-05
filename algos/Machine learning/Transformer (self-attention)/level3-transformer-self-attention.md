# Transformer (self-attention) — Level 3: High-school student

> **Example problems:** Machine translation (English → German), Text summarization, Speech recognition  ·  **Type:** Supervised / self-supervised — sequence modeling (neural network architecture)  ·  **Guarantee:** No global-optimum guarantee (non-convex training); self-attention costs O(n²·d) time and O(n²) memory per layer for sequence length n
> **Used for:** Modeling sequences by letting every token directly weigh every other token; the backbone of modern language, vision and speech models
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

Translate **"the cat sat"** into **"die Katze saß"**. Real models use vectors of 512 numbers or more; here every vector has just **2 numbers**, so all the arithmetic fits on a page. Think of the first number as "noun-ness" and the second as "verb-ness".

In a trained model, each word's vector is multiplied by three learned tables to give three new vectors. We'll just write down the results:

| Word | Query q ("what am I looking for?") | Key k ("what do I offer?") | Value v ("what I pass on") |
|---|---|---|---|
| the | (1.2, 0.2) | (0.3, 0.3) | (0.1, 0.1) |
| cat | (0.3, 1.2) | (2, 0) | (1, 0) |
| sat | (1.5, 0) | (0, 2) | (0, 1) |

"the" and "sat" are both looking for a noun (their queries point along the first number); "cat" is looking for a verb.

## Step 1 — Score: how well does each question match each label?

Take the word **"sat"**. Its score with each word is the **dot product** q · k (multiply matching numbers and add):

- with "the": 1.5 × 0.3 + 0 × 0.3 = **0.45**
- with "cat": 1.5 × 2 + 0 × 0 = **3.00**
- with "sat": 1.5 × 0 + 0 × 2 = **0.00**

## Step 2 — Scale

Divide by √(length of the key vectors) = √2 ≈ 1.414: the scores become **0.318, 2.121, 0.000**. (Step 6 shows why.)

## Step 3 — Softmax: turn scores into percentages

Raise e ≈ 2.718 to each score, then divide by the total:

| | the | cat | sat | Total |
|---|---|---|---|---|
| e^(score) | 1.375 | 8.342 | 1.000 | 10.717 |
| Weight | **0.128** | **0.778** | **0.093** | 1 |

"sat" puts **78%** of its attention on "cat": the verb has found its subject.

## Step 4 — Mix the values

The new vector for "sat" is the weighted average of everyone's value:

0.128 × (0.1, 0.1) + 0.778 × (1, 0) + 0.093 × (0, 1) = **(0.791, 0.106)**

Before attention, "sat" was (0, 1), pure verb. Now it carries mostly cat-information: it "knows" who sat.

## Step 5 — Every word at once

Do the same for all three words. Each row is one word's attention, and each row adds up to 1:

| Word ↓ looks at → | the | cat | sat | New vector |
|---|---|---|---|---|
| the | 0.166 | **0.671** | 0.163 | (0.688, 0.180) |
| cat | 0.164 | 0.183 | **0.653** | (0.199, 0.669) |
| sat | 0.128 | **0.778** | 0.093 | (0.791, 0.106) |

The article "the" attends to its noun, "cat" attends to its verb, and "sat" attends to its subject. All nine scores are independent, so a graphics card computes them **at the same time**. That's what makes Transformers fast to train.

## Step 6 — Why divide by √(key length)?

In a real model the keys have 64 numbers. If those numbers are random-ish with spread 1, a dot product of 64 products has a spread of about √64 = **8**. Compare softmax on typical scores with and without the scaling:

| Scores | Weights after softmax |
|---|---|
| 8, 0, −8 (unscaled) | 0.99966, 0.00034, 0.0000001 |
| 1, 0, −1 (divided by 8) | 0.665, 0.245, 0.090 |

Unscaled, softmax becomes a hard "pick one" and the losing words get almost zero weight. Then training can barely adjust them, because a tiny change to a near-zero weight does almost nothing. Scaling keeps the weights soft enough to learn.

## Step 7 — Translate: cross-attention picks "Katze"

The decoder has already written "die" and must choose the next German word. Its query, built from what it has written so far, is **(1.5, 0.3)**: it expects a noun. It compares that query with the English keys:

| | the | cat | sat |
|---|---|---|---|
| Score q · k | 0.54 | 3.00 | 0.60 |
| ÷ √2 | 0.382 | 2.121 | 0.424 |
| Weight | 0.129 | **0.736** | 0.135 |

The context it gathers is 0.129 × (0.1, 0.1) + 0.736 × (1, 0) + 0.135 × (0, 1) = **(0.749, 0.148)**.

The output layer scores each German word by how well the word's own vector matches the context (another dot product), then applies softmax:

| German word | Word vector | Score | Probability |
|---|---|---|---|
| **Katze** | (4, 0) | 2.995 | **0.749** |
| Hund | (2, −2) | 1.202 | 0.125 |
| saß | (0, 4) | 0.591 | 0.068 |
| die | (0.5, 0.5) | 0.448 | 0.059 |

It writes **"Katze"**. On the next step, the query will look for the verb, and "sat" will win the attention.

## Step 8 — Word order: position patterns

Attention by itself ignores order: shuffle "the cat sat" into "sat the cat" and each word gets exactly the same weights and new vector as before, just listed in a different order. So, before the first layer, each word's vector gets a **position pattern** added. The original Transformer used waves of different speeds. With 4 numbers per position, the pattern is (sin p, cos p, sin(p/100), cos(p/100)):

| Position p | sin p | cos p | sin(p/100) | cos(p/100) |
|---|---|---|---|---|
| 0 | 0.000 | 1.000 | 0.000 | 1.000 |
| 1 | 0.841 | 0.540 | 0.010 | 1.000 |
| 2 | 0.909 | −0.416 | 0.020 | 1.000 |
| 3 | 0.141 | −0.990 | 0.030 | 1.000 |

Fast waves tell neighbours apart; slow waves tell "early" from "late" in long sentences, like the second hand and hour hand of a clock.

## Step 9 — No peeking: the mask

During training the decoder sees the whole correct German sentence "⟨start⟩ die Katze" at once (to be fast), but the position that must predict "Katze" mustn't look at "Katze". Its score for any later position is set to −∞, so the weight becomes e^(−∞) = 0. If its scores were 1.0, 0.5 and 2.0:

- **without the mask:** weights 0.231, 0.140, **0.629**, so most of its attention goes to the answer it is supposed to predict;
- **with the mask:** scores 1.0, 0.5, −∞, giving weights **0.622, 0.378, 0**.

## Step 10 — Scale it up

The original "base" model (Vaswani et al. 2017) uses:

- vectors of **512** numbers;
- **8 heads** per layer, each with 64-number queries and keys, each free to look for something different;
- **6 encoder + 6 decoder layers**, each also with a small two-layer network applied to every word;
- about **65 million** adjustable numbers.

Trained on about 4.5 million English–German sentence pairs, it scored 27.3 BLEU on the standard WMT 2014 test (the larger version: 28.4). BLEU measures overlap with human translations, and those scores were the best reported at the time.

## Why it works

- **Matching by dot product.** A dot product is large when two vectors point the same way, so "what I'm looking for" vs "what you offer" becomes a single number.
- **Softmax turns matches into a budget.** Each word has 100% of attention to spend, and it spends most of it where the match is best.
- **Any word can reach any word in one step.** The path from "it" to "cat" is one attention hop, however far apart they are, unlike reading word by word.
- **Stacking builds meaning.** After layer 1, "sat" contains cat-information; in layer 2, other words attending to "sat" also get "a cat is sitting". Layers compose simple lookups into complex understanding.
- **Learned, not designed.** We chose the q, k, v numbers by hand here. In a real model, training adjusts the three tables until the useful lookups (subject ↔ verb, pronoun ↔ noun, English word ↔ German word) emerge on their own.

## Where it can go wrong

- **The cost grows with the square of the length.** 3 words need 9 scores; 1 000 words need 1 000 000 per head per layer. Long documents get slow and memory-hungry.
- **Without position patterns, word order vanishes** (Step 8). And sentences longer than any seen in training can confuse the position signal.
- **Attention weights aren't explanations.** A high weight shows where information flowed in one layer, not necessarily *why* the model chose a word.
- **Unscaled scores freeze learning** (Step 6), and a missing mask lets the model cheat during training and fail at test time (Step 9).
- **Data hunger.** Millions of sentence pairs, or far more, are needed. On small datasets simpler models often do better.
