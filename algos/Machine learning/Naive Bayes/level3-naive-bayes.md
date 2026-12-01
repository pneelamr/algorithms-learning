# Naive Bayes — Level 3: High-school student

> **Example problems:** Spam filtering, Document / sentiment classification, Medical diagnosis from symptoms  ·  **Type:** Supervised — probabilistic classification (generative)  ·  **Guarantee:** Closed-form fit in one pass, O(nd); Bayes-optimal only if features are conditionally independent given the class
> **Used for:** Fast probabilistic classification with many features, especially text
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

Seven short training emails, already labelled:

| # | Email | Label |
|---|---|---|
| 1 | free money now | spam |
| 2 | win free cash | spam |
| 3 | free prize money | spam |
| 4 | lunch meeting tomorrow | ham (not spam) |
| 5 | project meeting now | ham |
| 6 | lunch money tomorrow | ham |
| 7 | project update tomorrow | ham |

**Goal:** decide whether the new email **"free lunch tomorrow"** is spam, and with what probability.

## Step 1 — Priors: how common is each class?

P(spam) = 3/7 = **0.429**, P(ham) = 4/7 = **0.571**. Before reading a single word, a random email here is slightly more likely to be ham.

## Step 2 — Count the words in each class

The vocabulary has **11 different words**. Spam emails contain **9 words** in total, ham emails **12**.

| Word | Count in spam | Count in ham |
|---|---|---|
| free | 3 | 0 |
| money | 2 | 1 |
| now | 1 | 1 |
| win | 1 | 0 |
| cash | 1 | 0 |
| prize | 1 | 0 |
| lunch | 0 | 2 |
| meeting | 0 | 2 |
| tomorrow | 0 | 3 |
| project | 0 | 2 |
| update | 0 | 1 |
| **Total** | **9** | **12** |

## Step 3 — First try: raw fractions (and why it fails)

The obvious estimate is P(word | spam) = count / 9 and P(word | ham) = count / 12. Score each class as prior × (product of its word fractions):

- Spam: 3/7 × P(free | spam) × P(lunch | spam) × P(tomorrow | spam) = 3/7 × 3/9 × **0/9** × 0/9 = **0**
- Ham: 4/7 × P(free | ham) × … = 4/7 × **0/12** × 2/12 × 3/12 = **0**

Both are zero, so there is no answer at all. One unseen word wipes out every other clue: "free" never appeared in ham, so ham is "impossible"; "lunch" never appeared in spam, so spam is "impossible" too.

## Step 4 — Fix: add-one (Laplace) smoothing

Pretend every vocabulary word was seen **once more** in each class than it really was:

  **P(word | class) = (count + 1) / (total words in class + 11)**

The denominators become 9 + 11 = **20** for spam and 12 + 11 = **23** for ham, so each class's 11 probabilities still add up to 1.

| Word | P(word \| spam) | P(word \| ham) | Ratio spam ÷ ham |
|---|---|---|---|
| free | 4/20 = 0.200 | 1/23 = 0.043 | **4.60** |
| money | 3/20 = 0.150 | 2/23 = 0.087 | 1.73 |
| now | 2/20 = 0.100 | 2/23 = 0.087 | 1.15 |
| win, cash, prize | 2/20 = 0.100 | 1/23 = 0.043 | 2.30 |
| lunch, meeting, project | 1/20 = 0.050 | 3/23 = 0.130 | 0.38 |
| tomorrow | 1/20 = 0.050 | 4/23 = 0.174 | **0.29** |
| update | 1/20 = 0.050 | 2/23 = 0.087 | 0.58 |

The last column is each word's **spamminess**: above 1 points toward spam, below 1 toward ham. "now" (1.15) barely matters because it shows up in both.

## Step 5 — Score "free lunch tomorrow"

Multiply the prior by each word's probability, treating the words as independent (the "naive" step):

- **Spam score** = 3/7 × 0.200 × 0.050 × 0.050 = **0.000214**
- **Ham score** = 4/7 × 0.043 × 0.130 × 0.174 = 4/7 × (1/23 × 3/23 × 4/23) = **0.000564**

These are not probabilities yet, just two numbers to compare. Divide by their sum:

  P(spam | "free lunch tomorrow") = 0.000214 / (0.000214 + 0.000564) = **0.276**

Verdict: **ham, with 72% confidence.** "free" pulled toward spam, but "lunch" and "tomorrow" pulled harder toward ham.

## Step 6 — The same answer as a chain of odds

Start from the **prior odds** of spam, 3 : 4 = 0.75, and multiply by each word's spamminess ratio from Step 4:

  0.75 × 4.60 (free) × 0.38 (lunch) × 0.29 (tomorrow) = **0.380**

Odds of 0.380 mean P(spam) = 0.380 / (1 + 0.380) = **0.276**, the same answer. This is Bayes' rule in its most useful form: **posterior odds = prior odds × the product of the evidence ratios.**

## Step 7 — A second email: "win money now"

- Spam score = 3/7 × 2/20 × 3/20 × 2/20 = **0.000643**
- Ham score = 4/7 × 1/23 × 2/23 × 2/23 = **0.000188**
- P(spam) = 0.000643 / (0.000643 + 0.000188) = **0.774** → spam folder.

## Step 8 — Use logarithms in practice

A real email has hundreds of words, and multiplying hundreds of numbers like 0.001 underflows to 0 on a computer. Adding logarithms instead gives the same comparison:

- "free lunch tomorrow": log spam score = ln(3/7) + ln 0.2 + ln 0.05 + ln 0.05 = **−8.448**; log ham score = **−7.481**.
- Ham is bigger by 0.967, so P(spam) = 1 / (1 + e^0.967) = **0.276** again.

## Why it works

- **Bayes' rule flips the question.** We want P(spam | words) but can only count P(words | spam). Bayes' rule says P(spam | words) is proportional to P(spam) × P(words | spam), and the normalizing step (dividing by the sum) handles the rest.
- **The naive assumption makes counting enough.** P(words | spam) for a whole email would need a count for every possible *combination* of words, which no dataset has. Assuming the words are independent given the class turns it into a product of single-word counts, which every dataset has.
- **To pick the winner, the probabilities only need to rank correctly.** Even when the independence assumption is false and the percentages are off, the larger score is often still the right class.

## Where it can go wrong

- **Double-counting evidence.** "free money" gives P(spam) = 0.856. Repeat the same words, "free free money money", and it jumps to **0.979**, though no new information arrived. Correlated words ("free" and "prize" usually appear together) cause the same inflation. With six spammy words, "free prize money cash win now" scores **0.988** from just seven training emails. The *ranking* is sensible, but the confidence isn't.
- **The smoothing amount changes the answer.** With +0.1 instead of +1, "free lunch tomorrow" drops from 0.276 to **0.072** and "win money now" rises from 0.774 to **0.972**. With tiny data, the made-up counts are a large part of the evidence. In practice the amount is tuned on held-out emails.
- **Order and negation are invisible.** "Free lunch tomorrow?" and "Tomorrow, lunch free" score identically.
- **Unseen words carry no evidence.** A word outside the training vocabulary ("fr3e") is simply skipped, which is exactly how spammers dodge word-count filters.
