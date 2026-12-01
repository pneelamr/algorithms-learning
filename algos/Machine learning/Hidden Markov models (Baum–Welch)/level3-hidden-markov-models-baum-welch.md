# Hidden Markov models (Baum–Welch) — Level 3: High-school student

> **Example problems:** Part-of-speech tagging, Speech recognition, Gene finding in DNA sequences  ·  **Type:** Probabilistic sequence model — unsupervised training (EM)  ·  **Guarantee:** Forward–backward and Viterbi are exact dynamic programs, O(N²T); Baum–Welch never decreases likelihood but reaches a local optimum only
> **Used for:** Modeling sequences driven by hidden states: scoring (forward), decoding (Viterbi), and learning parameters (Baum–Welch)
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

One three-word sentence, **"fish can swim"**, and only two hidden tags: **N** (noun, a thing-word) and **V** (verb, a doing-word). Every word could be either. The model's habits are three small tables. The numbers are made up but sensible; a real tagger uses about 45 tags and tens of thousands of words.

**Start chances** (tag of the first word): N = 0.7, V = 0.3.

**Transition chances** (row = this word's tag, column = next word's tag):

| from \ to | N | V |
|---|---|---|
| N | 0.2 | 0.8 |
| V | 0.5 | 0.5 |

**Emission chances** (how likely each tag is to come out as each word):

| tag | fish | can | swim |
|---|---|---|---|
| N | 0.5 | 0.3 | 0.2 |
| V | 0.2 | 0.5 | 0.3 |

**Goals:** (1) the probability of the sentence, (2) the best tags, (3) better habits learned from the sentence itself.

## Step 1 — Score one tag sequence

The chance of the tags N V V *together with* the words "fish can swim" is a chain of start, transition and emission chances:

start N × (N says fish) × (N→V) × (V says can) × (V→V) × (V says swim)
= 0.7 × 0.5 × 0.8 × 0.5 × 0.5 × 0.3 = **0.021**

## Step 2 — The slow way: score all 8 sequences

| Tags | Probability | | Tags | Probability |
|---|---|---|---|---|
| N N N | 0.00084 | | V N N | 0.00036 |
| N N V | 0.00504 | | V N V | 0.00216 |
| N V N | 0.01400 | | V V N | 0.00150 |
| **N V V** | **0.02100** | | V V V | 0.00225 |

- **Sentence probability** = sum of all 8 = **0.04715**.
- **Best tags** = the largest entry: **N V V** (0.021, which is 44.5% of the total).

That works for 8 sequences. With 45 tags and 20 words there are 45²⁰ ≈ 1.2 × 10³³ sequences, so we need something smarter.

## Step 3 — The forward algorithm: add as you go

Keep one running number per tag per word: α = "chance of the words so far, with this word's tag being N (or V)". Each new word needs only the previous word's two numbers.

- **fish:** N = 0.7 × 0.5 = **0.35**; V = 0.3 × 0.2 = **0.06**
- **can:**
  - N = (0.35 × 0.2 + 0.06 × 0.5) × 0.3 = 0.10 × 0.3 = **0.030**
  - V = (0.35 × 0.8 + 0.06 × 0.5) × 0.5 = 0.31 × 0.5 = **0.155**
- **swim:**
  - N = (0.030 × 0.2 + 0.155 × 0.5) × 0.2 = 0.0835 × 0.2 = **0.0167**
  - V = (0.030 × 0.8 + 0.155 × 0.5) × 0.3 = 0.1015 × 0.3 = **0.03045**

Sentence probability = 0.0167 + 0.03045 = **0.04715**, exactly the brute-force total, from 14 multiplications instead of 40.

## Step 4 — The Viterbi algorithm: keep only the best

Same walk, but replace "add the two ways in" with "keep the bigger one", and remember which tag it came from.

| Word | Best ending in N | Best ending in V |
|---|---|---|
| fish | 0.35 | 0.06 |
| can | max(0.35 × 0.2, 0.06 × 0.5) × 0.3 = **0.021** (from N) | max(0.35 × 0.8, 0.06 × 0.5) × 0.5 = **0.14** (from N) |
| swim | max(0.021 × 0.2, 0.14 × 0.5) × 0.2 = **0.014** (from V) | max(0.021 × 0.8, 0.14 × 0.5) × 0.3 = **0.021** (from V) |

The best final number is V = 0.021. Follow the arrows back: swim = V ← can = V ← fish = N. Answer: **N V V**, matching Step 2.

## Step 5 — How sure is each tag? (forward × backward)

Run the same idea **from the right end**: β = "chance of the words *after* this one, given this word's tag". At the last word β = 1.

- **can:** N: 0.2 × 0.2 + 0.8 × 0.3 = **0.28**; V: 0.5 × 0.2 + 0.5 × 0.3 = **0.25**
- **fish:** N: 0.2 × 0.3 × 0.28 + 0.8 × 0.5 × 0.25 = **0.1168**; V: 0.5 × 0.3 × 0.28 + 0.5 × 0.5 × 0.25 = **0.1045**

The chance that a word has a tag, given the **whole** sentence, is (forward × backward) ÷ sentence probability:

| Word | P(N) | P(V) |
|---|---|---|
| fish | 0.35 × 0.1168 / 0.04715 = **0.867** | 0.133 |
| can | 0.030 × 0.28 / 0.04715 = **0.178** | 0.822 |
| swim | 0.0167 / 0.04715 = **0.354** | 0.646 |

"swim" is only 65% a verb: the model honestly isn't sure it isn't "a swim".

## Step 6 — Learn better habits (one round of Baum–Welch)

Pretend the tags were half-known and **count softly**: "fish" counts as 0.867 of a noun and 0.133 of a verb.

**Pairs of neighbours.** The chance that the tags of two neighbouring words are, say, N then V is
forward(left, N) × (N→V) × (V says right word) × backward(right, V) ÷ 0.04715.
For fish→can: 0.35 × 0.8 × 0.5 × 0.25 / 0.04715 = **0.742**. Adding both gaps (fish→can and can→swim):

| Expected pairs | N→N | N→V | V→N | V→V |
|---|---|---|---|---|
| soft count | 0.150 | 0.895 | 0.382 | 0.573 |

**Re-estimate** each chance as (soft count of the event) ÷ (soft count of the situation):

- **Start:** N = 0.867, V = 0.133 (the first word's tag chances).
- **Transitions:** N is "left of a gap" 0.867 + 0.178 = 1.045 times, so N→N = 0.150 / 1.045 = **0.144** and N→V = **0.856**. V is left of a gap 0.955 times, so V→N = **0.400** and V→V = **0.600**.
- **Emissions:** N appears 0.867 + 0.178 + 0.354 = 1.399 times in total, so N says fish 0.867 / 1.399 = **0.620**, can **0.127**, swim **0.253**. V appears 1.601 times: fish **0.083**, can **0.513**, swim **0.403**.

**Check.** Rerun the forward algorithm with the new tables: the sentence probability rises from 0.04715 to **0.0862**, almost double. Keep going:

| Round | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 onward |
|---|---|---|---|---|---|---|---|---|
| P("fish can swim") | 0.0472 | 0.0862 | 0.1450 | 0.1849 | 0.2212 | 0.2457 | 0.2499 | 0.2500 |

It never goes down. It stops at 0.25 with: always start with N, N is always followed by V, N only ever says "fish", V says "can" or "swim" half the time each. The model has **memorized this one sentence**, and in its world "fish" can no longer be a verb. That's why real training uses many thousands of sentences.

## Why it works

- **Short memory makes merging safe.** What happens next depends only on the current tag, so every path that reaches "V at word 2" can be merged into one number. That turns 2³ paths into 2 numbers per word; for 45 tags and 20 words, about 1.2 × 10³³ paths become 20 × 45 × 45 = 40,500 multiply-adds.
- **The best path is built from best pieces.** If the best full path passes through V at "can", its first part must be the best way to reach V at "can"; otherwise you could swap in the better start and beat the "best" path. So Viterbi can throw away everything else.
- **Soft counting is fair counting.** With hand-tagged text you'd count real nouns and verbs. Without tags, forward × backward tells you how much each tag deserves each word, and counting with those weights is the next best thing. Each round can only make the sentences more likely (Level 5 proves it).

## Where it can go wrong

- **Numbers too small for a computer.** Multiply a few hundred chances like 0.01 and a computer rounds the result to 0. Real code rescales at every word or works with logarithms.
- **Memorizing.** One sentence gave a model where "fish" is never a verb. More data, or adding a little to every count, prevents it.
- **Different starts, different answers.** Baum–Welch climbs to the nearest hilltop. Start from a symmetric guess, with N and V having identical tables, and it can never tell them apart at all.
- **No names for the states.** Without tagged examples, nothing forces "state 1" to mean noun. In practice, Baum–Welch alone learns states that only roughly match human tags.
- **Too short a memory.** "The dogs that the cat chased *are* hungry": the verb agrees with "dogs", five words back, which a one-step memory can't see.
