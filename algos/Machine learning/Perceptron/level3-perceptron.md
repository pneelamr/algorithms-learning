# Perceptron — Level 3: High-school student

> **Example problems:** Learning AND / OR logic gates, Spam vs. not-spam, Linearly separable two-class data  ·  **Type:** Supervised — linear binary classification (online)  ·  **Guarantee:** Converges in ≤ (R/γ)² mistakes if the data are linearly separable with margin γ (Novikoff 1962); never converges otherwise
> **Used for:** Learning a linear decision boundary online by correcting mistakes; the building block of neural networks
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

Teach a perceptron the **AND** gate. Inputs are 0 (off) or 1 (on). We write the target as **+1** for "light on" and **−1** for "light off"; using ±1 makes the update rule one line.

| Example | x₁ | x₂ | Target y |
|---|---|---|---|
| 1 | 0 | 0 | −1 |
| 2 | 0 | 1 | −1 |
| 3 | 1 | 0 | −1 |
| 4 | 1 | 1 | **+1** |

**The perceptron** has two weights w₁, w₂ and a bias b. For an input it computes a **score**

  **z = w₁·x₁ + w₂·x₂ + b**

and answers **on** if z > 0, **off** if z < 0. If z = 0 it's undecided, and we count that as a mistake.

**The learning rule.** A guess is a mistake when the score has the wrong sign (or is 0), that is, when **y·z ≤ 0**. On a mistake:

  **w₁ ← w₁ + y·x₁,  w₂ ← w₂ + y·x₂,  b ← b + y**

So a missed "on" adds the input to the weights, and a wrong "on" subtracts it. Start with **w₁ = w₂ = b = 0** and present the examples in the order 1, 2, 3, 4, again and again.

## Step 1 — Epoch 1

| Example | (x₁, x₂), y | Weights before (w₁, w₂, b) | Score z | Mistake? | Weights after |
|---|---|---|---|---|---|
| 1 | (0, 0), −1 | (0, 0, 0) | 0 | yes (z = 0) | (0, 0, **−1**) |
| 2 | (0, 1), −1 | (0, 0, −1) | −1 | no | (0, 0, −1) |
| 3 | (1, 0), −1 | (0, 0, −1) | −1 | no | (0, 0, −1) |
| 4 | (1, 1), +1 | (0, 0, −1) | −1 | yes | (**1, 1, 0**) |

Example 1 taught it to lean "off" (b = −1). Example 4 then pushed both weights up, because a missed "on" adds (1, 1) to the weights and +1 to the bias.

## Step 2 — Epoch 2

| Example | (x₁, x₂), y | Weights before | Score z | Mistake? | Weights after |
|---|---|---|---|---|---|
| 1 | (0, 0), −1 | (1, 1, 0) | 0 | yes | (1, 1, −1) |
| 2 | (0, 1), −1 | (1, 1, −1) | 1 − 1 = 0 | yes | (1, 0, −2) |
| 3 | (1, 0), −1 | (1, 0, −2) | 1 − 2 = −1 | no | (1, 0, −2) |
| 4 | (1, 1), +1 | (1, 0, −2) | 1 + 0 − 2 = −1 | yes | (2, 1, −1) |

Fixing one example can break another. Example 4's fix in epoch 1 made examples 1 and 2 go wrong in epoch 2. The weights wobble, but (as Level 4 proves) they wobble toward a solution.

## Step 3 — Keep going until an epoch has no mistakes

| Epoch | Mistakes this epoch | Weights at end (w₁, w₂, b) |
|---|---|---|
| 1 | 2 | (1, 1, 0) |
| 2 | 3 | (2, 1, −1) |
| 3 | 3 | (2, 1, −2) |
| 4 | 2 | (2, 2, −2) |
| 5 | 2 | (3, 2, −2) |
| 6 | 3 | (3, 2, −3) |
| 7 | 2 | (3, 3, −3) |
| 8 | 1 | (3, 2, −4) |
| 9 | **0** | (3, 2, −4), **stop** |

**18 mistakes** in total, then a clean epoch.

## Step 4 — Check the answer

Final rule: **z = 3·x₁ + 2·x₂ − 4**.

| Input | Score z | Answer | Correct? |
|---|---|---|---|
| (0, 0) | −4 | off | ✓ |
| (0, 1) | 2 − 4 = −2 | off | ✓ |
| (1, 0) | 3 − 4 = −1 | off | ✓ |
| (1, 1) | 3 + 2 − 4 = **+1** | on | ✓ |

The boundary is the line 3x₁ + 2x₂ = 4. On the unit square it crosses the top edge at x₁ = 2/3 and the right edge at x₂ = 1/2, cutting off the corner (1, 1) from the other three:

```
x₂
1 |o                   *         #
  |                      *
  |                        *
  |                          *
  |                            *
½ |                              *
  |
  |
  |
  |
0 |o                             o
  +--------------------------------
   0                   ⅔         1   x₁

o = off (score < 0)   # = on (score > 0)   * = the line 3x₁ + 2x₂ = 4
```

## Step 5 — OR is easier, XOR is impossible

**OR** (targets −1, +1, +1, +1), same start and order: 9 mistakes over 5 epochs, a clean 6th epoch, and final rule **z = 2x₁ + 2x₂ − 1**. Scores: −1, +1, +1, +3, all correct.

**XOR** ("exactly one switch on": targets −1, +1, +1, −1). Watch epoch 1:

| Example | y | Weights before | z | Mistake? | Weights after |
|---|---|---|---|---|---|
| (0, 0) | −1 | (0, 0, 0) | 0 | yes | (0, 0, −1) |
| (0, 1) | +1 | (0, 0, −1) | −1 | yes | (0, 1, 0) |
| (1, 0) | +1 | (0, 1, 0) | 0 | yes | (1, 1, 1) |
| (1, 1) | −1 | (1, 1, 1) | 3 | yes | **(0, 0, 0)** |

Four mistakes, and the weights are **back exactly where they started**. Epoch 2 is identical, and so is every epoch after it: the perceptron loops forever. No straight line puts (0, 1) and (1, 0) on one side and (0, 0) and (1, 1) on the other, so there's nothing to converge to.

## Why it works

- **Each fix moves the bad score the right way.** A mistake on an "on" example with input (x₁, x₂) raises that example's score by x₁² + x₂² + 1 (adding the input to the weights adds x₁·x₁ + x₂·x₂, and the bias adds 1). For (1, 1) that's +3. A mistake on an "off" example lowers its score the same way: by 2 for (0, 1), and by 1 for (0, 0).
- **The weights drift toward a good solution.** A perfect separator exists for AND; one is 2x₁ + 2x₂ − 3 (scores −3, −1, −1, +1). Every mistake moves the perceptron's weights a bit more in that separator's direction, while their length grows only slowly. That squeeze means the mistakes must run out: Level 4 turns this into a proof that caps AND at **51** mistakes. It used 18.
- **No mistake, no change.** Once every example is right, nothing ever changes again, so the perceptron stops on its own.

## Where it can go wrong

- **Not separable → never stops.** XOR cycles forever. Real data with a few mislabeled examples can do the same, so cap the number of epochs.
- **Barely-right answers.** AND's final line leaves (1, 0) with score −1 and (1, 1) with score +1: correct, but close to the line. A slightly noisy new input could land on the wrong side. Methods that maximize the gap (support vector machines) fix this.
- **Order changes the answer.** Of the 24 possible orders for the four examples, half end at 3x₁ + 2x₂ − 4 and half at 2x₁ + 3x₂ − 4, after 18 to 22 mistakes. Both lines separate the data, but they aren't the same line.
- **Learning rate doesn't help here.** Using "add 0.1 × input" instead of "add 1 × input", starting from zero, multiplies every weight by 0.1 and changes nothing else: same mistakes, same line.
- **Scale matters.** If one input ranged up to 1,000 while the other stayed 0/1, the mistake cap from Level 4 would grow enormously and learning could take far longer. Rescale inputs first.
