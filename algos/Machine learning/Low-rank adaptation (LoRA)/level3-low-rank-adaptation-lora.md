# Low-rank adaptation (LoRA) — Level 3: High-school student

> **Example problems:** Fine-tuning a language model for a new task, Customizing an image generator to a style, Serving many task-specific adapters on one base model  ·  **Type:** Supervised — parameter-efficient fine-tuning  ·  **Guarantee:** No global-optimum guarantee; trains r·(d+k) parameters per adapted d×k weight instead of d·k; no extra inference latency once the update is merged (W + BA)
> **Used for:** Fine-tuning large pretrained models cheaply by learning a small low-rank update to frozen weights
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

**The new task:** a language model must judge comments on skateboarding videos, where **"sick" means great**. The pretrained model learned from ordinary text, where "sick" means ill, so it reads the word as negative.

We'll fine-tune one small layer of the model. The layer is a frozen table of numbers **W** that turns a 3-number word vector **x** into a 3-number output **y = W x** (multiply each row of W by x and add up). The first output number is the **positivity** that the model's sentiment reader looks at.

| W (frozen) | column 1 | column 2 | column 3 |
|---|---|---|---|
| row 1 (positivity) | 0.5 | −0.2 | −0.6 |
| row 2 | 0.1 | 0.8 | 0.0 |
| row 3 | 0.0 | 0.3 | 0.9 |

The word "sick" has vector **x = (1.0, 0.5, 1.0)**, so

y = (0.5 − 0.1 − 0.6, 0.1 + 0.4 + 0.0, 0.0 + 0.15 + 0.9) = **(−0.20, 0.50, 1.05)**.

Positivity −0.20: negative. **Goal:** positivity **+0.60**, with the other two outputs left as they are, so the target is (0.60, 0.50, 1.05).

## Step 1 — Freeze W, add two thin tables

LoRA leaves W alone and adds a **change table** built from two thin pieces, with **rank r = 1**:

- **B**: 3 rows × 1 column, starts at **(0, 0, 0)**;
- **A**: 1 row × 3 columns, starts at small random numbers **(0.3, −0.1, 0.2)**.

The layer now computes **y = W x + B (A x)**. First A turns the input into one number, h = A · x, "how strongly does this input set off the note?"; then B turns h into a change to the output.

**Counting:** fine-tuning W directly would train 9 numbers; LoRA trains 3 + 3 = **6**. That's not much of a saving at this size. At real sizes it's dramatic (Step 9).

## Step 2 — At the start, nothing changes

Because B is all zeros, B (A x) = 0, and the output is exactly W x. **The fine-tuned model starts as an exact copy of the pretrained one.** Training can only move it away gradually.

## Step 3 — Measure the error

error = output − target = (−0.20 − 0.60, 0, 0) = **(−0.80, 0, 0)**

loss = ½ × (sum of squared errors) = ½ × 0.80² = **0.320**

## Step 4 — The nudges (gradients)

Calculus gives two simple rules for which way to move each thin table:

- **nudge for B** = error × h, where h = A · x = 0.3 × 1.0 + (−0.1) × 0.5 + 0.2 × 1.0 = **0.45**. So nudge_B = (−0.80 × 0.45, 0, 0) = **(−0.36, 0, 0)**.
- **nudge for A** = (B · error) × x. B is all zeros, so B · error = 0 and nudge_A = **(0, 0, 0)**.

Move each table a step **against** its nudge, using a **learning rate** of 0.5: B ← B − 0.5 × nudge_B = **(0.18, 0, 0)**. A doesn't move yet.

On the first step **only B learns**. A starts learning once B is nonzero. This is why exactly one of the two starts at zero: if both started at zero, both nudges would be zero forever, and nothing would ever learn.

## Step 5 — Keep going

Repeat Steps 3–4. Each row shows the values at the start of that step, then the tables after the update:

| Step | h = A · x | Positivity | Loss | B (first number) after | A after |
|---|---|---|---|---|---|
| 1 | 0.450 | −0.200 | 0.320 | 0.180 | (0.300, −0.100, 0.200) |
| 2 | 0.450 | −0.119 | 0.259 | 0.342 | (0.365, −0.068, 0.265) |
| 3 | 0.596 | 0.004 | 0.178 | 0.519 | (0.467, −0.017, 0.367) |
| 4 | 0.825 | 0.229 | 0.069 | 0.673 | (0.563, 0.032, 0.463) |
| 5 | 1.042 | 0.501 | 0.0049 | 0.724 | (0.596, 0.048, 0.496) |

After the fifth update, positivity is **0.609** (target 0.60) and the loss is **0.00004**. "Sick" now reads as great. Two things grew together: B got bigger, and A turned toward the "sick" vector (every change to A was a multiple of x = (1.0, 0.5, 1.0)). The only nonzero part of B is its first number, because only the positivity output needed to change.

## Step 6 — The change is "simple": rank 1

Multiply B (as a column) by A (as a row) to see the full change table:

| ΔW = B × A | column 1 | column 2 | column 3 |
|---|---|---|---|
| row 1 | 0.432 | 0.035 | 0.360 |
| row 2 | 0 | 0 | 0 |
| row 3 | 0 | 0 | 0 |

Every row of ΔW is a multiple of A, and every column a multiple of B. That's what **rank 1** means: the change can only **read one direction of the input** (A: "how sick-like is this word?") and **write one direction of the output** (B: "add positivity"). A rank-r change reads r directions and writes r directions.

## Step 7 — Merge: no slowdown

Add ΔW into W once: the first row becomes (0.5 + 0.432, −0.2 + 0.035, −0.6 + 0.360) = **(0.932, −0.165, −0.240)**; the other rows don't change. Then

W′ x = (0.932 − 0.0825 − 0.240, 0.50, 1.05) = **(0.609, 0.50, 1.05)**,

exactly what the frozen table plus thin tables gave. After merging, the layer is one ordinary table again, so the model runs exactly as fast as the original. To switch to another task, subtract this ΔW and add a different one.

## Step 8 — What happened to other words?

Take "boring", x = (−0.5, 1.0, 0.0). Before training, W x = (−0.45, 0.75, 0.30). After training, the change is B × (A · x):

- A · x = 0.596 × (−0.5) + 0.048 × 1.0 + 0.496 × 0 = **−0.25**
- change in positivity = 0.724 × (−0.25) = −0.18, so "boring" goes to **(−0.63, 0.75, 0.30)**.

"Boring" became a little *more* negative: harmless here, but a real side effect. It happened because A started at random numbers that overlap with "boring" (A · x was already −0.25 at the start), and training never touched that overlap: every change to A was along "sick", which is exactly perpendicular to "boring" (1.0 × −0.5 + 0.5 × 1.0 + 1.0 × 0 = 0). **The change leaks onto any input that lines up with A.** Real fine-tuning data contains many examples, including ones that should stay the same, and those keep leaks in check.

## Step 9 — Scale it up

| | Our toy | One attention table in GPT-3 175B |
|---|---|---|
| Table size | 3 × 3 = 9 numbers | 12,288 × 12,288 ≈ 151 million |
| Rank r | 1 | 4 |
| LoRA numbers for that table | 3 + 3 = 6 | 4 × (12,288 + 12,288) = 98,304 |
| Fraction trained | 67% | 0.065% |

The LoRA paper (Hu et al. 2021) adapted the **query** and **value** tables in all 96 layers of GPT-3 with r = 4: 96 × 2 × 98,304 = **18.9 million** trainable numbers, against 175 billion for full fine-tuning: about **9,300 times fewer** (the paper says "10,000 times"). Saved at 16 bits per number that's about 36 MB, against 350 GB for a full copy (the paper rounds to 35 MB). Training memory fell from 1.2 TB to 350 GB.

Did quality suffer? GPT-3 results from the paper:

| Method | Trainable numbers | WikiSQL (English → SQL) | MultiNLI (sentence logic) |
|---|---|---|---|
| Full fine-tuning | 175,255.8 million | 73.8% | 89.5% |
| LoRA | 4.7 million | 73.4% | **91.7%** |
| LoRA | 37.7 million | **74.0%** | 91.6% |

And how small can r be? Adapting query and value tables, the paper found almost no difference between r = 1 (73.4%, 91.3%), r = 8 (73.8%, 91.6%) and r = 64 (73.5%, 91.4%).

## Why it works

- **The needed change is simple.** A pretrained model already knows language. Adapting it to a task mostly means turning up a few things it already knows, a change of low "rank". The rank experiments above are the evidence: rank 1 to 8 does as well as rank 64.
- **Frozen weights don't drift.** The original 175 billion numbers aren't touched, so there's nothing to store for them during training except the model itself: no gradients or optimizer bookkeeping for frozen numbers.
- **Zero start = safe start** (Step 2). Training begins from the pretrained model's exact behaviour.
- **Merging is free** (Step 7). Unlike adding extra layers, nothing new runs at prediction time.

## Where it can go wrong

- **Rank too small for a big change.** Teaching a model a new language or a large body of new facts can need more than a few directions; full fine-tuning then learns more.
- **Learning rate too big.** Rerun our toy with a learning rate of 1.0 instead of 0.5: the loss falls 0.320 → 0.204 → 0.015, then *rises* to 0.019 as the step overshoots the target.
- **Both tables starting at zero** means no learning at all (Step 4).
- **Leaks to other inputs** (Step 8). A narrow training set can shift behaviour on things it never showed.
- **Which tables?** The paper found that spreading a fixed budget over query and value tables beat putting it all into one table type. Choosing badly wastes the budget.
- **Merging into a compressed model.** If the frozen model is stored with very few bits per number (as in QLoRA), adding ΔW in and re-compressing loses precision; keeping the adapter separate avoids that.
- **Hand-picked numbers.** W, x and the starting A were chosen for readable arithmetic. Real layers have thousands of rows, and A starts as random noise.
