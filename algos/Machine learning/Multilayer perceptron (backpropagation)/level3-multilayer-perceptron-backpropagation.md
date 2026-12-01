# Multilayer perceptron (backpropagation) — Level 3: High-school student

> **Example problems:** XOR (non-linearly separable classification), Handwritten digit recognition (MNIST), Tabular regression  ·  **Type:** Supervised — neural network  ·  **Guarantee:** Universal approximator with one hidden layer (Cybenko 1989, Hornik 1991); training is non-convex, so gradient descent finds local minima / saddle points only
> **Used for:** Learning nonlinear functions from data with stacked layers trained by gradient descent
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

XOR has four examples. Input x₁, x₂ ∈ {0, 1}; the target t is 1 when exactly one input is 1.

| Example | x₁ | x₂ | Target t |
|---|---|---|---|
| a | 0 | 0 | 0 |
| b | 0 | 1 | 1 |
| c | 1 | 0 | 1 |
| d | 1 | 1 | 0 |

A single perceptron computes "1 if w₁x₁ + w₂x₂ + b > 0". Examples b and c need w₂ + b > 0 and w₁ + b > 0. Adding them gives w₁ + w₂ + 2b > 0. Example a needs b ≤ 0, so w₁ + w₂ + b > −b ≥ 0, which means example d comes out 1. That's wrong. **No single line works**, so we add a hidden layer.

## Step 1 — Show that two layers *can* do it (by hand)

Use "step" units that output 1 if their total is > 0, else 0.

- Helper h₁ = step(x₁ + x₂ − 0.5): "at least one input is on" (OR).
- Helper h₂ = step(x₁ + x₂ − 1.5): "both inputs are on" (AND).
- Output y = step(h₁ − h₂ − 0.5): "OR but not AND".

| x₁, x₂ | h₁ | h₂ | h₁ − h₂ − 0.5 | y |
|---|---|---|---|---|
| 0, 0 | 0 | 0 | −0.5 | 0 ✓ |
| 0, 1 | 1 | 0 | 0.5 | 1 ✓ |
| 1, 0 | 1 | 0 | 0.5 | 1 ✓ |
| 1, 1 | 1 | 1 | −0.5 | 0 ✓ |

The hidden layer moved the four points to new positions (h₁, h₂) = (0,0), (1,0), (1,0), (1,1), where a straight line *does* separate them. Now the question is how a network could **find** weights like these by itself.

## Step 2 — Make the units smooth

Learning means nudging weights in the direction that reduces the error, so we need to know *how much* the output changes when a weight changes. A step has no useful slope, so replace it with the **sigmoid**

σ(z) = 1 / (1 + e^(−z)),

an S-curve from 0 to 1 with σ(0) = 0.5. Its slope has a neat form: σ′(z) = σ(z)·(1 − σ(z)).

**Network (2 inputs → 2 hidden → 1 output):**

- z₁ = w₁₁x₁ + w₁₂x₂ + b₁, h₁ = σ(z₁)
- z₂ = w₂₁x₁ + w₂₂x₂ + b₂, h₂ = σ(z₂)
- z_o = v₁h₁ + v₂h₂ + c, output o = σ(z_o), read as "probability the light is on"

**Mistake (loss):** L = −ln(o) if t = 1, and L = −ln(1 − o) if t = 0. A confident right answer costs almost 0; a confident wrong one costs a lot. (This is the same log-loss used by logistic regression.)

**Starting weights** (small, picked by hand to look random):

| Unit | weight from x₁ | weight from x₂ | bias |
|---|---|---|---|
| h₁ | w₁₁ = 0.5 | w₁₂ = −0.4 | b₁ = 0.1 |
| h₂ | w₂₁ = 0.3 | w₂₂ = 0.6 | b₂ = −0.2 |
| output | v₁ = 0.7 | v₂ = −0.5 | c = 0.2 |

At the start the outputs for a, b, c, d are 0.585, 0.550, 0.596, 0.562: all near 0.5, so the network knows nothing yet. Average loss = 0.705.

## Step 3 — Forward pass on one example

Take example c: x = (1, 0), t = 1.

1. z₁ = 0.5·1 + (−0.4)·0 + 0.1 = 0.6, so h₁ = σ(0.6) = **0.6457**.
2. z₂ = 0.3·1 + 0.6·0 − 0.2 = 0.1, so h₂ = σ(0.1) = **0.5250**.
3. z_o = 0.7·0.6457 + (−0.5)·0.5250 + 0.2 = 0.3895, so o = σ(0.3895) = **0.5962**.
4. Loss = −ln(0.5962) = **0.517**.

## Step 4 — Backward pass: share out the blame

Backpropagation computes, for every weight, "if I increase this weight a little, how fast does the loss go up?" It starts at the output and works backwards, reusing each result.

5. **Output error.** With sigmoid + log-loss the slope with respect to z_o simplifies to δ_o = o − t = 0.5962 − 1 = **−0.4038**. Negative means "the output should be bigger".
6. **Output weights.** Slope for v₁ = δ_o · h₁ = −0.4038 · 0.6457 = **−0.2607**. Slope for v₂ = δ_o · h₂ = **−0.2120**. Slope for c = δ_o = **−0.4038**.
7. **Blame for each helper.** Helper j gets δ_j = δ_o · vⱼ · hⱼ(1 − hⱼ). It is the output's error, times how loudly the boss listens to that helper, times the helper's own slope.
   - δ₁ = −0.4038 · 0.7 · 0.6457 · 0.3543 = **−0.0647**
   - δ₂ = −0.4038 · (−0.5) · 0.5250 · 0.4750 = **+0.0504**
8. **Helper weights.** Slope for wⱼᵢ = δⱼ · xᵢ, and slope for bⱼ = δⱼ. Since x₂ = 0 here, w₁₂ and w₂₂ get slope 0 from this example.

## Step 5 — Update: step downhill

New weight = old weight − (learning rate) × slope, with learning rate 1:

| Weight | Old | Slope | New |
|---|---|---|---|
| v₁ | 0.7 | −0.2607 | 0.9607 |
| v₂ | −0.5 | −0.2120 | −0.2880 |
| c | 0.2 | −0.4038 | 0.6038 |
| w₁₁ | 0.5 | −0.0647 | 0.5647 |
| b₁ | 0.1 | −0.0647 | 0.1647 |
| w₂₁ | 0.3 | +0.0504 | 0.2496 |
| b₂ | −0.2 | +0.0504 | −0.2504 |

Run example c again: the output rises from 0.596 to **0.752** and its loss falls from 0.517 to **0.285**. Helper 1 is listened to positively (v₁ > 0), so it was told to fire *more* on (1, 0). Helper 2 is listened to negatively (v₂ < 0), so it was told to fire *less*.

## Step 6 — Train on all four, many times

Each training step now averages the slopes over all four examples, then updates every weight once (learning rate 1, same start as above):

| Step | Average loss | Outputs a, b, c, d (targets 0, 1, 1, 0) |
|---|---|---|
| 0 | 0.705 | 0.585, 0.550, 0.596, 0.562 |
| 100 | 0.693 | 0.510, 0.485, 0.515, 0.490 |
| 500 | 0.691 | 0.508, 0.480, 0.523, 0.490 |
| 700 | 0.596 | 0.457, 0.394, 0.735, 0.413 |
| 800 | 0.359 | 0.310, 0.525, 0.856, 0.233 |
| 1000 | 0.056 | 0.054, 0.922, 0.958, 0.044 |
| 2000 | 0.008 | 0.008, 0.989, 0.993, 0.007 |
| 5000 | 0.002 | 0.002, 0.997, 0.998, 0.002 |

For about 500 steps almost nothing happens: everything sits at ≈ 0.5, the "I don't know" answer. Then the helpers break their symmetry and the loss collapses. This **plateau-then-drop** shape is typical of neural network training.

## Step 7 — Look inside: what did the helpers learn?

After 5000 steps the weights are h₁: (7.17, −7.35, bias −3.81), h₂: (7.26, −6.97, bias 3.47), output: (13.47, −13.00, bias 6.19).

| x₁, x₂ | h₁ | h₂ | output |
|---|---|---|---|
| 0, 0 | 0.022 | 0.970 | 0.002 |
| 0, 1 | 0.000 | 0.029 | 0.997 |
| 1, 0 | 0.966 | 1.000 | 0.998 |
| 1, 1 | 0.018 | 0.977 | 0.002 |

- h₁ is on only for (1, 0): it learned "**x₁ and not x₂**".
- h₂ is off only for (0, 1): it learned "**not (x₂ and not x₁)**".
- The output fires when h₁ is on **or** h₂ is off, which gives "(x₁ and not x₂) or (x₂ and not x₁)". That's exactly XOR.

It found a *different* hidden decomposition from the OR/AND one in Step 1. Many weight settings solve the problem, and training lands on whichever one is downhill from its starting point.

## Why it works

- **Hidden units re-draw the picture.** Each hidden unit is a soft straight line. Two of them carve the square into regions, and in the new (h₁, h₂) coordinates the classes *are* separable by a line, which the output unit can learn.
- **Blame flows backwards along the same wires.** A helper's share of the blame is the output's error times the strength of the wire from that helper. That is just the chain rule from calculus ("rate of change of a rate of change"), applied one layer at a time. Computing the output's error once and reusing it for every earlier weight makes backprop cheap: one backward pass costs about the same as a couple of forward passes.
- **Downhill steps add up.** Each step moves every weight a little in the direction that reduces the average loss, so the loss tends to go down.

## Where it can go wrong

- **All-zero start: nothing ever moves.** If every weight starts at 0, both helpers output 0.5, the output is 0.5, and the four errors (+0.5, −0.5, −0.5, +0.5) cancel exactly. Every slope is 0, and after 1000 steps the loss is still 0.693. More generally, two helpers that start identical get identical nudges forever, so **random starts are essential**.
- **Stuck halfway.** Starting instead from h₁ = (0.6, 0.4, bias −0.1), h₂ = (−0.3, 0.5, bias 0.2), output = (0.8, −0.6, bias 0.1), the network learns a and c perfectly but outputs 0.500 for b and d. After 20,000 steps the loss is 0.347 (= ln 2 / 2) and the slopes are about 0.0001: it is on a flat shelf and practically stuck.
- **How often?** From 1000 random starts (all 9 numbers between −1 and 1, learning rate 1, 5000 steps), **778** reached loss < 0.05. **204** ended on the "two right, two at 0.5" shelf, and **18** on another shelf (one corner right, the other three all at 2/3). With **3** hidden units, 198 of 200 random starts succeeded; with **8**, all 200 did. Extra helpers make the landscape easier.
- **Step size.** A learning rate that's too large overshoots and bounces; one that's too small makes the 500-step plateau last for ages.
- **Overfitting on real data.** XOR has only 4 examples and we want them memorised. On real data like handwritten digits, a big network can memorise the training images and do worse on new ones. That's why we test on data held out from training.
