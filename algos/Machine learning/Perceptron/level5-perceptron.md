# Perceptron — Level 5: Graduate

> **Example problems:** Learning AND / OR logic gates, Spam vs. not-spam, Linearly separable two-class data  ·  **Type:** Supervised — linear binary classification (online)  ·  **Guarantee:** Converges in ≤ (R/γ)² mistakes if the data are linearly separable with margin γ (Novikoff 1962); never converges otherwise
> **Used for:** Learning a linear decision boundary online by correcting mistakes; the building block of neural networks
> **Level 5 of 6** — graduate: the mistake-bound model, Novikoff with bias, the matching lower bound, the non-separable bound, dual/kernel form, online-to-batch, capacity, edge cases, averaged perceptron. See sibling files for other levels.

---

## 1. Setup: the online mistake-bound model

At rounds t = 1, 2, …, an adversary presents xₜ ∈ ℝᵈ; the learner predicts ŷₜ ∈ {±1}; then yₜ is revealed. The learner's cost is the number of mistakes M = Σₜ 1[ŷₜ ≠ yₜ] (Littlestone 1988).

**Realizable case.** Some unit u has yₜ(u·xₜ) ≥ γ > 0 for all t, and ‖xₜ‖ ≤ R. The ratio R/γ is scale-invariant: it's the inverse of the normalized margin.

**The perceptron.** w₁ = 0. Predict sign(wₜ·xₜ), with 0 counted as a mistake. On a mistake, wₜ₊₁ = wₜ + yₜxₜ; otherwise wₜ₊₁ = wₜ.

**Batch use.** Cycle through a finite sample until a clean pass. Novikoff's bound (§2) caps the total number of updates, so the number of passes is at most (R/γ)² + 1.

## 2. Upper bound, with the bias made explicit

**Homogeneous case.** M ≤ (R/γ)², by the three-line potential argument (Level 4): wₖ·u ≥ kγ and ‖wₖ‖² ≤ kR².

**With a bias.** Suppose y(u·x + β) ≥ γ with ‖u‖ = 1 and |β| ≤ R. This holds whenever the hyperplane meets the ball containing the data. Augment with a constant c: x̃ = (x, c), ũ = (u, β/c). Then

- ‖x̃‖² ≤ R² + c²;
- ũ·x̃ = u·x + β;
- ‖ũ‖² = 1 + β²/c².

Normalizing ũ gives

  M ≤ (R² + c²)(1 + β²/c²) / γ².

With c = R and |β| ≤ R this is **M ≤ 4R²/γ²**: a bias costs at most a factor 4 over the homogeneous bound. Choosing c ≪ R (as with the default c = 1 when features are large) can make the bound much worse. That's one concrete reason to standardize features.

**AND check (Level 3).** With c = 1, R² = 3 and γ = 1/√17 (the optimal ũ is (2, 2, −3)/√17), the bound is 51; 18 mistakes observed. With 24 presentation orders the count ranges from 18 to 22.

## 3. Matching lower bound: (R/γ)² is optimal

**Claim.** For any deterministic online learner and any N ≤ d with N ≤ (R/γ)², an adversary can force N mistakes on a sequence separable with margin γ.

**Construction.** Present xₜ = R·eₜ for t = 1..N (orthogonal coordinate vectors) and set yₜ = −ŷₜ. The vector u = Σₜ yₜeₜ/√N has unit norm and yₜ(u·xₜ) = R/√N ≥ γ. ∎

So the perceptron is **worst-case optimal** among all online algorithms in the dimension-free setting. Improvements must exploit structure: sparsity (Winnow, Level 6), or second-order information about the actual xₜ (second-order perceptron).

## 4. Non-separable data

**Freund–Schapire bound (1999).** For any unit u and any γ > 0, define the hinge deficits dₜ = max(0, γ − yₜ(u·xₜ)) and D = (Σₜ dₜ²)^{1/2}. Then

  **M ≤ ((R + D)/γ)².**

*Proof idea.* Embed each xₜ into a higher-dimensional space with an extra coordinate that "pays" the deficit dₜ. The data become separable with margin γ at radius √(R² + Δ²) for a free parameter Δ. Apply Novikoff's bound and optimize Δ. ∎

So the perceptron degrades gracefully: a few badly violated examples add to D but don't destroy the guarantee.

**Cycling theorem (Minsky & Papert 1969; Block & Levin 1970).** On a finite set of examples, the perceptron's weights remain bounded even when the data aren't separable, so the sequence of weight vectors is confined to a bounded set (with integer data, it eventually cycles). XOR (Level 3) is the extreme case: the weights return to 0 after every epoch.

## 5. Dual form and the kernel perceptron

Since w only ever changes by adding ±xᵢ, after training

  w = Σᵢ αᵢ yᵢ xᵢ,  where αᵢ = the number of mistakes made on example i,

and predictions need only inner products: f(x) = Σᵢ αᵢyᵢ⟨xᵢ, x⟩. Replace ⟨·,·⟩ by a positive-definite kernel K and you get the **kernel perceptron** (Aizerman, Braverman & Rozonoer 1964): a linear perceptron in the feature space of K. Novikoff's bound holds there, with R² = maxᵢ K(xᵢ, xᵢ) and γ the feature-space margin.

**XOR becomes learnable.** With K(x, x′) = (1 + x·x′)², zero start and the same presentation order as Level 3, the kernel perceptron makes 21 mistakes over 7 epochs and then a clean 8th. The final α = (7, 5, 5, 4) gives scores (−1, 2, 2, −3) on (0,0), (0,1), (1,0), (1,1): all correct. The degree-2 feature x₁x₂ is what separates XOR.

The dual form is also why only "mistake" examples matter, which gives the compression bound in §6.

## 6. From online mistakes to batch generalization

- **Compression.** The final hypothesis is determined by the (ordered) sub-sequence of mistake examples, at most (R/γ)² of them. Sample-compression bounds (Littlestone & Warmuth 1986; Floyd & Warmuth 1995) then give test error Õ((R/γ)²/n) with high probability, independent of d.
- **Voted and averaged perceptron** (Freund & Schapire 1999). Each intermediate wₖ votes with weight equal to its survival time (the number of examples it classified correctly before the next mistake). Their leave-one-out-style analysis bounds the expected error on a fresh example by about 2·E[M]/(n + 1), where M is the mistake bound on n + 1 examples, and the bound extends to non-separable data through the (R + D)/γ form. *Flag: see the paper for the exact statement.* The **averaged** perceptron, the mean of all intermediate w, is the cheap, deterministic approximation used in practice (Collins 2002).
- **Contrast with SVMs.** SVMs maximize γ explicitly. The perceptron's guarantee depends on the best γ but doesn't achieve it. Its final margin can be arbitrarily small, as in Level 3's AND, where (1, 0) ends at score −1 against (1, 1) at +1.

## 7. Design paradigm and connections

- **Error-driven additive updates.** Learn only from mistakes; each update is a step on the perceptron criterion Σᵢ max(0, −yᵢ w·xᵢ). This is SGD on a convex, piecewise-linear loss whose minimizer includes the useless w = 0. The "≤ 0" mistake rule is what keeps the algorithm from stalling there.
- **Online convex optimization.** Replace the criterion with the hinge loss max(0, 1 − y w·x) plus L2 regularization and you get Pegasos-style SVM training. The log-loss gives online logistic regression.
- **Linear feasibility.** The perceptron solves "find w with Aw > 0" for A with rows yᵢxᵢ. It is a relative of von Neumann's algorithm for the dual problem, and its running time depends on a condition number (1/γ). Rescaled perceptrons make this polynomial (Level 6).
- **Multiclass.** Keep one weight vector per class and predict argmax_c w_c·x. On a mistake, w_y += x and w_ŷ −= x. Kesler's construction shows this is a binary perceptron in a larger space, so the same bound applies with R replaced by √2·R.

## 8. Capacity

- **Cover (1965).** n points in general position in ℝᵈ admit exactly C(n, d) = 2 Σ_{k=0}^{d−1} binom(n−1, k) homogeneously separable labelings. For d = 3 (2 inputs + bias) and n = 4, C = 14 of 16. A direct check confirms that exactly XOR and XNOR are the non-separable 2-input Boolean functions.
- **The threshold.** At n = 2d, C(2d, d) = 2^{2d−1}: exactly half of all labelings. As d → ∞ the separable fraction drops sharply from 1 to 0 around n = 2d, so the **capacity is 2 patterns per weight**. Gardner (1988) extended this to margins in the statistical-mechanics framework.
- **VC dimension** of halfspaces with bias in ℝᵈ is d + 1.

## 9. Edge cases

- **The z = 0 convention.** With w = 0 and a *strict* mistake test (y·z < 0), the perceptron never updates: every score is 0, and 0 isn't "wrong". Treat 0 as a mistake (y·z ≤ 0), or start from a random w.
- **Conflicting duplicates.** The same x with both labels is never separable. Expect cycling.
- **Feature scale.** Scaling one coordinate changes both R and γ, and therefore the bound and the trajectory. Standardize, and choose the bias constant c ≈ R (§2).
- **Order dependence.** The final w depends on presentation order (Level 3: two different AND solutions across 24 orders). Shuffle per epoch for i.i.d. behavior.
- **Imbalance.** With 99% negatives, the perceptron can settle on a hyperplane that barely separates the rare class. Margin or cost-sensitive variants help.
- **Tiny margins.** Integer data with b-bit coordinates can need margins as small as 2^{−Θ(d log d)}, so iteration counts can be exponential in the input size (Level 6). That's the price of a combinatorially simple update.

## 10. Practical optimizations

- **Averaging with lazy updates.** Maintaining the running average naively costs O(d) per *example*. The trick below costs O(nnz(x)) per *mistake*.
- **Margin perceptron.** Update whenever y·(w·x) ≤ τ, not just ≤ 0. This yields a positive final margin and approaches the maximum margin as τ grows relative to ‖w‖ (Krauth & Mézard 1987 "minover"; Li et al. 2002, uneven margins).
- **Sparse inputs.** Text features have nnz(x) ≪ d, and both the prediction and the update are O(nnz(x)) with hashed or sparse weights.
- **Kernel cost control.** The kernel perceptron's prediction cost grows with the number of mistakes. Budgeted variants such as the Forgetron and Projectron cap the support set (Level 6).

## 11. Relationships

```mermaid
flowchart LR
    P["Perceptron: update w += y·x on mistakes"] -->|dual form + kernel| K["Kernel perceptron"]
    K -->|maximize margin explicitly| S["Support vector machine"]
    P -->|average or vote the iterates| V["Averaged / voted perceptron"]
    V -->|argmax over structures| C["Structured perceptron (Collins 2002)"]
    P -->|replace step with sigmoid + log-loss| L["Logistic regression (online SGD)"]
    P -->|stack units, smooth activations, backprop| M["Multilayer perceptron"]
    P -->|multiplicative instead of additive update| W["Winnow (Littlestone 1988)"]
    P -->|update when y·w·x ≤ τ| G["Margin perceptron → approximate max margin"]
```

## 12. Annotated pseudocode: averaged perceptron with lazy averaging

```
AVERAGED_PERCEPTRON(examples (xᵢ, yᵢ), epochs):     # xᵢ augmented; sparse-friendly
    w ← 0;  u ← 0                                    # u accumulates time-weighted updates
    c ← 0                                            # number of examples processed so far
    for epoch ← 1 to epochs:
        shuffle the examples                         # removes order artifacts (§9)
        for (x, y) in examples:
            if y · (w · x) ≤ 0:                      # mistake (0 counts: escapes w = 0)
                w ← w + y·x                          # O(nnz(x))
                u ← u + c·y·x                        # remember WHEN the update happened
            c ← c + 1
    return w − u / c                                 # = (1/c) Σ_{t=1..c} w_t exactly:
                                                     #   an update at step s (c = s−1 at the time)
                                                     #   counts in the last c−s+1 iterates,
                                                     #   so avg = Σ Δ_s (c−s+1)/c = w − (Σ (s−1)Δ_s)/c
```

**Check.** On AND (Level 3 order, 9 epochs, 36 steps, no shuffling), this returns (2.08, 1.33, −2.56): exactly the mean of the 36 intermediate weight vectors, computed directly. It also separates the data, with scores −2.56, −1.22, −0.47 and +0.86.

## 13. Synthesis

The perceptron is the canonical mistake-driven online learner. Its (R/γ)² bound is dimension-free and worst-case optimal, it extends to non-separable data via the hinge deficit D, it kernelizes through its dual form, and it turns into a batch learner through compression or averaging. Its weaknesses are just as instructive. It doesn't maximize the margin (the SVM does), it doesn't output probabilities (logistic regression does), and it can't represent non-linear concepts without features or kernels (the multilayer perceptron learns them). Each of those fixes is a later entry in this registry.
