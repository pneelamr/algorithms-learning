# Perceptron — Level 4: Undergraduate CS

> **Example problems:** Learning AND / OR logic gates, Spam vs. not-spam, Linearly separable two-class data  ·  **Type:** Supervised — linear binary classification (online)  ·  **Guarantee:** Converges in ≤ (R/γ)² mistakes if the data are linearly separable with margin γ (Novikoff 1962); never converges otherwise
> **Used for:** Learning a linear decision boundary online by correcting mistakes; the building block of neural networks
> **Level 4 of 6** — undergrad: precise statement, pseudocode, the Novikoff mistake bound with proof, Big-O, non-separable behavior, Python, mermaid. See sibling files for other levels.

---

## Problem statement

Input: examples (x₁, y₁), …, (xₙ, yₙ) with xᵢ ∈ ℝᵈ and yᵢ ∈ {−1, +1}, presented one at a time, possibly repeatedly.

Output: weights w ∈ ℝᵈ and bias b ∈ ℝ such that the linear classifier

  **ŷ(x) = sign(w·x + b)**

satisfies yᵢ(w·xᵢ + b) > 0 for every i, whenever such (w, b) exist. The data are then called **linearly separable**: a hyperplane w·x + b = 0 has all positives on one side and all negatives on the other.

**Augmentation.** Append a constant 1 to every input, x̃ = (x, 1), and fold the bias into the weights, w̃ = (w, b). Then w̃·x̃ = w·x + b, and the problem becomes finding w̃ with yᵢ w̃·x̃ᵢ > 0: a hyperplane through the origin in ℝᵈ⁺¹. Everything below uses augmented vectors, written simply as w and x.

## Pseudocode

```
PERCEPTRON(examples (xᵢ, yᵢ), max_epochs):          # xᵢ already augmented with a trailing 1
    w ← 0 ∈ ℝᵈ⁺¹
    for epoch ← 1 to max_epochs:
        mistakes ← 0
        for i ← 1 to n:                              # fixed order, or shuffled each epoch
            if yᵢ · (w · xᵢ) ≤ 0:                     # wrong sign, or exactly on the boundary
                w ← w + yᵢ xᵢ                        # Rosenblatt's update
                mistakes ← mistakes + 1
        if mistakes = 0: return w                    # a full clean pass: separates all examples
    return w                                         # not separated within max_epochs
```

**Learning rate.** The common form w ← w + η yᵢ xᵢ changes nothing when w starts at 0: every w is just η times the η = 1 trajectory, and the sign tests y·(w·x) ≤ 0 are unaffected. η only matters with a nonzero start or in variants that normalize or regularize.

**0/1 form.** With targets t ∈ {0, 1} and output ŷ = 1[w·x > 0], the update w ← w + η(t − ŷ)x is the same rule: t − ŷ is ±1 on a mistake and 0 otherwise. The two forms differ only in how they treat w·x = 0.

## Why it converges: Novikoff's theorem

**Assumptions.** ‖xᵢ‖ ≤ R for all i, and some unit vector u (‖u‖ = 1) separates the data with **margin** γ > 0: yᵢ (u·xᵢ) ≥ γ for all i.

**Theorem (Block 1962; Novikoff 1962).** The perceptron makes at most **(R/γ)²** mistakes, regardless of the order of the examples and how often they repeat.

**Proof.** Let w_k be the weights after the k-th mistake, with w₀ = 0. Suppose the k-th mistake is on (x, y).

1. **Progress toward u.** w_k·u = w_{k−1}·u + y(x·u) ≥ w_{k−1}·u + γ. By induction, **w_k·u ≥ kγ**.
2. **Slow growth.** ‖w_k‖² = ‖w_{k−1}‖² + 2y(w_{k−1}·x) + ‖x‖² ≤ ‖w_{k−1}‖² + R². The middle term is ≤ 0 precisely because it was a mistake. By induction, **‖w_k‖² ≤ kR²**.
3. **Squeeze.** By Cauchy–Schwarz, kγ ≤ w_k·u ≤ ‖w_k‖ ≤ √k R. So √k ≤ R/γ, that is, **k ≤ (R/γ)²**. ∎

The intuition: every mistake moves w a fixed amount *toward* u (linear growth in k), but can only lengthen w by a bounded amount (square-root growth in k). Linear can't stay below square root forever, so mistakes must stop.

**Check against Level 3 (AND, augmented inputs (x₁, x₂, 1)).**

- R² = max ‖x‖² = 1 + 1 + 1 = 3, from (1, 1, 1).
- The best margin comes from u = (2, 2, −3)/√17: the margins y(u·x) are 3/√17 for (0, 0) and 1/√17 for the other three, so γ = 1/√17 ≈ 0.243. A numerical search over unit vectors confirms nothing does better.
- Bound: (R/γ)² = 3 × 17 = **51**. The perceptron made **18**.
- For OR, the best separator is (2, 2, −1)/3 with γ = 1/3, so the bound is 27; it made 9. Its final weights (2, 2, −1) happen to point exactly along the maximum-margin direction. That's luck: the perceptron doesn't seek the maximum margin.

## When the data are not separable

- **It never stops on its own.** Every pass makes at least one mistake, so the loop runs until `max_epochs`. On XOR (Level 3) the weights return exactly to 0 after every epoch.
- **But the weights stay bounded.** The **perceptron cycling theorem** (Block & Levin 1970; Minsky & Papert 1969) says that with finitely many examples, ‖w‖ stays bounded, so the algorithm cycles through a bounded set of states rather than blowing up.
- **Practical fixes:**
  - **Pocket algorithm** (Gallant 1990): keep "in your pocket" the weights that classified the most training examples correctly so far.
  - **Averaged perceptron:** return the average of all intermediate weight vectors, which is much more stable on noisy data.
  - **Smooth losses:** switch to logistic regression or a soft-margin SVM.

## Complexity

| Quantity | Cost |
|---|---|
| One prediction or update | O(d), or O(nnz(x)) for sparse inputs such as bag-of-words text |
| One epoch | O(nd) |
| Total updates, separable case | ≤ (R/γ)² |
| Total time, separable case | O(nd · (R/γ)²) worst case: each epoch before convergence has ≥ 1 mistake |
| Memory | O(d) for w, plus the data stream |

The bound is **independent of n and d**: it depends only on the geometry, through R/γ. That's why the perceptron works in very high dimensions (millions of word features) as long as the margin is decent. The flip side: γ can be tiny. For data with b-bit integer coordinates, γ can be exponentially small, and then (R/γ)² is exponentially large (Level 6).

## Capacity: what a single perceptron can and can't represent

- Of the 16 Boolean functions of 2 inputs, **14** are linearly separable. The two that aren't are XOR and XNOR. This matches Cover's (1965) counting formula: C(n, d) = 2 Σ_{k<d} C(n−1, k) separable labelings for n points in general position in ℝᵈ (through the origin). With n = 4 and d = 3 (augmented) that gives 2(1 + 3 + 3) = 14.
- Halfspaces in ℝᵈ (with bias) have VC dimension d + 1.
- For n random points in d dimensions (d large), random labelings are almost always separable when n < 2d and almost never when n > 2d. The capacity of a perceptron is **2 patterns per weight**.

## In Python

```python
from sklearn.linear_model import Perceptron

X = [[0, 0], [0, 1], [1, 0], [1, 1]]
y = [0, 0, 0, 1]                                   # AND (labels 0/1 are mapped to ∓1 internally)
clf = Perceptron(shuffle=False, tol=None, max_iter=20).fit(X, y)
print(clf.coef_, clf.intercept_, clf.score(X, y))
# shuffle=False, zero start and eta0=1 should reproduce Level 3's updates: w = (3, 2), b = −4, score 1.0
```

The scikit-learn 1.9 documentation states that `Perceptron()` is equivalent to `SGDClassifier(loss="perceptron", eta0=1, learning_rate="constant", penalty=None)`. Its defaults include `max_iter=1000`, `tol=1e-3`, `eta0=1`, `shuffle=True` and `early_stopping=False`. With the default `shuffle=True` the visiting order is random, so the final line varies with `random_state`. Every result still separates the data, but not necessarily as the line found in Level 3.

## Control flow

```mermaid
flowchart TD
    A["Augment inputs with a constant 1; w = 0"] --> B["Start epoch: mistakes = 0"]
    B --> C["Take next example (x, y)"]
    C --> D{"y · (w · x) ≤ 0 ?"}
    D -- yes --> E["Mistake: w = w + y·x; mistakes = mistakes + 1"]
    D -- no --> F{"More examples in this epoch?"}
    E --> F
    F -- yes --> C
    F -- no --> G{"mistakes = 0 ?"}
    G -- yes --> H["Return w: separates every example"]
    G -- no --> I{"epoch = max_epochs ?"}
    I -- no --> B
    I -- yes --> J["Return w (or pocket / averaged w): data likely not separable"]
```

## Where it sits

- **In this registry's machine learning list**, the perceptron is the simplest linear classifier.
  - **Logistic regression** replaces the hard step with a sigmoid and the mistake-driven update with gradient descent on the log-loss. It gives probabilities and handles non-separable data gracefully.
  - **Support vector machines** pick the separating hyperplane with the **largest** margin, which the perceptron doesn't. The SVM's dual form shares the perceptron's "weights are a sum of training examples" structure (kernel perceptron, Level 5).
  - **Multilayer perceptron (backpropagation)** stacks perceptron-like units with smooth activations and solves XOR with one hidden layer.
- **Naive Bayes** on word counts is also a linear classifier, fitted in closed form rather than by mistake-driven updates.
- **k-nearest neighbors** sits at the other extreme: no fitted boundary at all, any shape allowed.

## One-line summary

The perceptron predicts sign(w·x + b) and, on each mistake, adds y·x to w. On linearly separable data with margin γ and radius R it makes at most (R/γ)² mistakes, independent of n and d; on non-separable data it never settles, so it is capped, pocketed or averaged in practice.
