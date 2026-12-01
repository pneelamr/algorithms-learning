# Decision trees (CART) — Level 5: Graduate

> **Example problems:** Loan approval / credit risk, Titanic survival prediction, House-price regression  ·  **Type:** Supervised — classification & regression (rule-based)  ·  **Guarantee:** Greedy top-down splits, no global optimality (optimal tree learning is NP-complete, Hyafil–Rivest 1976); O(d·n log n) per level with presorting
> **Used for:** Learning interpretable if-then rules; the base learner for random forests and boosting
> **Level 5 of 6** — graduate: concavity lemma, Gini as variance, optimal categorical splits, NP-hardness, nested-subtree pruning theorem, consistency and bias, edge cases, optimizations. See sibling files for other levels.

---

## 1. Setup and notation

- **Data.** 𝒟 = {(xᵢ, yᵢ)}ᵢ₌₁ⁿ, xᵢ ∈ 𝒳 = ∏ⱼ 𝒳ⱼ (ordered or nominal coordinates), yᵢ ∈ [C] or ℝ.
- **Trees.** A tree T is a finite binary tree. Each internal node t carries a split sₜ: an indicator of {x_j ≤ c} for ordered j, or of {x_j ∈ A} for nominal j with A ⊂ 𝒳ⱼ. Its leaves T̃ induce a partition of 𝒳 into cells.
- **Node quantities.** For a node t: nₜ examples, empirical class distribution pₜ ∈ Δ_{C−1}, weight wₜ = nₜ / n.
- **Impurity.** An impurity function φ : Δ_{C−1} → ℝ₊ is symmetric, maximal at the uniform distribution, zero exactly at the vertices, and **concave**. Node impurity is i(t) = φ(pₜ), and the tree's total impurity is I(T) = Σ_{ℓ∈T̃} w_ℓ i(ℓ).
- **Regression.** i(t) = (1/nₜ) Σ_{i∈t} (yᵢ − ȳₜ)².

## 2. Splits never hurt: the concavity lemma

**Lemma.** For any split of t into t_L, t_R with proportions π_L = n_L/nₜ and π_R = 1 − π_L,

Δi = i(t) − π_L i(t_L) − π_R i(t_R) ≥ 0,

with equality, for strictly concave φ, iff p_{t_L} = p_{t_R} = pₜ.

*Proof.* pₜ = π_L p_{t_L} + π_R p_{t_R} (class counts add), so by concavity φ(pₜ) ≥ π_L φ(p_{t_L}) + π_R φ(p_{t_R}). Strict concavity gives equality only when the arguments coincide. ∎

**Consequences.**

- Total training impurity is monotone non-increasing under refinement.
- Gini (p ↦ 1 − ‖p‖²) and entropy are strictly concave, so *any* change in class proportions registers as positive gain.
- Misclassification, 1 − max p, is concave but **piecewise linear**: it is linear on regions where the argmax is fixed, so Δ = 0 for every split that leaves both children with the parent's majority class. That produces the plateaus behind the (300,100)/(100,300) vs (200,400)/(200,0) example in Level 4.

**Gini as variance.** With one-hot labels eᵧ, Σ_{i∈t} ‖e_{yᵢ} − pₜ‖² = nₜ(1 − ‖pₜ‖²) = nₜ · Gini(t). So Gini-CART on C classes is exactly least-squares regression-CART on the one-hot targets. Entropy-CART corresponds to log-loss (deviance) reduction, and its gain equals the empirical mutual information I(𝟙[split]; Y) in the node.

## 3. Optimal splits in polynomial time per node

- **Ordered feature.** Only the nₜ − 1 thresholds between consecutive distinct values matter. After sorting, a sweep with running class counts (or running Σy, Σy² for regression: SSE = Σy² − (Σy)²/m) evaluates every threshold in O(nₜC) total.
- **Nominal feature with L levels and C = 2 (or squared-error regression).** Order the levels by p̂(y = 1 | level), or by the level mean. Some optimal subset split is a prefix of that order (Fisher 1958 for least squares; Breiman et al. 1984 for concave impurities with two classes). That's L − 1 candidates instead of 2^{L−1} − 1.
  - *Sketch:* the impurity of a child is a concave function of its class-1 proportion. Viewing levels as points weighted by counts, any non-contiguous partition can be improved by an exchange argument that makes it contiguous.
- **Nominal with C ≥ 3.** The shortcut fails in general. Heuristics order levels along the first principal component of the class-probability vectors (Coppersmith, Hong & Hosking 1999), or use one-vs-rest encodings.

## 4. The greedy design paradigm and its limits

CART is **greedy recursive partitioning**: top-down induction with a one-step lookahead surrogate (impurity decrease) for a global objective (size-penalized risk).

- **NP-hardness.** Finding a minimum-size tree consistent with the data, measured by expected path length or number of nodes, is NP-complete (Hyafil & Rivest 1976). Approximating the minimum size within constant factors is also hard (Sieling 2008).
- **Failure mode.** Take y = x₁ ⊕ x₂ with independent uniform bits and any number of irrelevant features. Every single split has Δ = 0 in expectation, so the root choice is noise. A depth-2 tree is perfect, but greedy can only find it by luck. Lookahead or randomization addresses this at exponential or probabilistic cost.
- **Positive results.** Kearns & Mansour (1996/1999) show that top-down induction with Gini, entropy or their √(p(1−p)) criterion **is boosting**: if every node admits a split that is a γ-weak learner, the tree reaches training error ε with size polynomial in 1/ε for fixed γ, with exponents depending on the criterion *(exact exponents in the paper)*.

## 5. Cost-complexity pruning: the nested-subtree theorem

For a subtree T ⪯ T_max (obtained by collapsing internal nodes), define R_α(T) = R(T) + α|T̃|, where R is the resubstitution error (CART classification) or SSE.

**Theorem (Breiman et al. 1984).**
- For every α ≥ 0 there is a unique smallest subtree T(α) minimizing R_α.
- If α ≤ α', then T(α') ⪯ T(α).
- T(α) is piecewise constant, with finitely many breakpoints α₁ < α₂ < … < α_K.
- These breakpoints and subtrees are produced by **weakest-link cutting**: repeatedly collapse the internal node(s) minimizing
 g(t) = (R(t) − R(Tₜ)) / (|T̃ₜ| − 1),
 the per-leaf price at which keeping branch Tₜ stops paying for itself.

*Proof idea.* R_α is additive over the leaves, so optimal subtrees satisfy a Bellman recursion: at node t, keep the branch iff R_α(best subtree of t) < R(t) + α. Each comparison is linear in α, and the minimum of linear functions is concave piecewise-linear. Nestedness follows from monotonicity of each node's keep/collapse decision in α. ∎

**Selecting α.**
- Grow V trees on V-fold training splits, compute each one's error at the geometric midpoints √(αₖα_{k+1}), and pick the minimizer.
- The **1-SE rule** picks the largest α whose CV error is within one standard error of the minimum. It prefers smaller trees at nearly the same risk.

**Edge case on the Level 3 tree.** With misclassification, the path is 3 → 2 → 1 leaves (α = 2/11, then 3/11). With impurity-weighted R (scikit-learn), the root's g = (60/121)/2 ≈ 0.248 is smaller than the income node's 20/77 ≈ 0.260, so the root is the weakest link and the sequence **skips the 2-leaf tree**. The pruning path need not visit every size; a strong first split followed by an even stronger second one can make the whole tree "cheaper per leaf" than its lower branch.

## 6. Statistical properties

- **Consistency of partitioning estimates.** For data-independent or "nice" data-dependent partitions, the estimate is universally consistent if (i) cell diameters → 0 in probability and (ii) the number of points per cell → ∞ (Devroye, Györfi & Lugosi 1996; Gordon & Olshen 1984; Nobel 1996, for data-dependent partitions with VC-type control).
  - CART's greedy, label-dependent splits don't automatically guarantee (i): splits can avoid irrelevant-looking regions forever.
  - Consistency results for CART-style criteria hold under structural assumptions, e.g. additive regression functions (Scornet, Biau & Vert 2015, for random forests built on CART splits; Klusowski & Tian 2024, for CART itself with high-dimensional additive models) *(conditions vary; see the papers)*.
- **Approximation and rates.** For Lipschitz f on [0, 1]ᵈ, piecewise-constant fits on cells of side h have bias O(h) and variance O(1/(nhᵈ)). That gives the n^{−2/(d+2)} squared-error rate, which is minimax-optimal for the Lipschitz class but cursed by d. Trees adapt when f depends on few coordinates, which is the main reason they work on tabular data. A lower bound: for additive models, any single tree suffers a generalization gap compared with additive fits (Tan, Agarwal & Yu 2022).
- **Instability (high variance).** Small perturbations can change the root split, after which the entire subtree differs. Breiman (1996) calls trees "unstable" learners, the regime where bagging helps most, which motivates random forests.
- **Split-selection bias.** Exhaustive search gives features with more candidate thresholds (continuous, or high-cardinality nominal) more chances to win by noise. This biases both selection and mean-decrease-impurity importance (Loh & Shih 1997; Strobl, Boulesteix, Zeileis & Hothorn 2007). Unbiased alternatives separate variable selection, via a statistical test, from threshold search: QUEST, GUIDE, conditional inference trees (Hothorn, Hornik & Zeileis 2006).

## 7. Edge cases

- **Ties and constant features.** No threshold between equal values. A constant feature yields no candidate. Identical x with different y makes impurity 0 impossible, so growth must stop.
- **Missing values.**
  - CART's **surrogate splits** rank alternative splits on other features by how well they mimic the primary split, and use the first available one at prediction time. They also give a principled variable-importance measure.
  - Alternatives: "missing incorporated in attributes", which treats missingness as its own direction (Twala, Jones & Hand 2008), and the send-all-missing-to-the-better-side rule used by scikit-learn ≥ 1.3.
- **Class imbalance and costs.** Reweight with class priors or a loss matrix. In CART this can be built into the impurity through altered priors (Breiman et al. 1984).
- **Regression extrapolation.** Predictions are constant outside the training range. Trees can't extrapolate trends.
- **Leakage through preprocessing.** Target-encoding nominal features on the full data before splitting inflates CV estimates. Encode within folds.
- **Monotonicity requirements** (e.g. credit: more missed payments must not *raise* approval odds) can be enforced by rejecting splits whose child predictions violate the order. Several libraries support monotonic constraints.

## 8. Practical optimizations

- **Presorting / index partitioning.** Sort each feature once and stably partition the index lists as nodes split, giving O(dn) per tree level.
- **Histogram binning.** Quantize each feature into B ≤ 256 bins. Split search becomes O(dBC) per node after O(dn) accumulation, and the **subtraction trick** (child histogram = parent − sibling) halves the work. This is used in LightGBM, XGBoost's `hist` method and scikit-learn's `HistGradientBoosting*`.
- **Depth-first vs best-first growth.** Best-first growth (expand the leaf with the largest Δ) under a max-leaf budget gives better trees for a fixed size.
- **Parallelism** across features within a node, or across nodes at a level.
- **Sparse inputs.** Iterate only over nonzeros, treating zeros as one block per feature.

## 9. Complexity derivation

At a node with nₜ examples:
- sorting d features costs O(d nₜ log nₜ), or O(d nₜ) if presorted orders are partitioned;
- the threshold sweep costs O(d nₜ C);
- partitioning the data costs O(nₜ).

The nodes at one depth hold disjoint example sets, so per level the cost is O(dn(C + log n)), or O(dnC) presorted. Over depth D the total is **O(dnD(C + log n))**. For balanced trees D = O(log n), giving O(dn log² n), or O(dn log n) with presorting. For chain-like trees D = Θ(n), giving O(dn² log n). Cost-complexity pruning over m nodes costs O(m²) by recomputing g after each cut, or O(m log m) with a heap and incremental updates of ancestors' R(Tₜ) and leaf counts. Prediction costs O(D) per query.

## 10. Lifecycle

```mermaid
stateDiagram-v2
    [*] --> Grow: all examples at root
    Grow --> Grow: split leaf with max Δi (Gini / entropy / SSE) if stop rule not met
    Grow --> MaxTree: every leaf pure, tiny, or at max depth
    MaxTree --> PrunePath: weakest-link: α₁ < α₂ < … and nested T₁ ⊃ T₂ ⊃ …
    PrunePath --> CrossValidate: V-fold CV error at √(αₖ αₖ₊₁)
    CrossValidate --> Final: choose α (min CV or 1-SE rule), refit on all data, prune to T(α)
    Final --> [*]
```

## 11. Annotated pseudocode: one node's split search

```
BEST-SPLIT(S, features, C, min_leaf):            # S = example indices at node t
    parent ← counts(S);  n ← |S|;  I_parent ← φ(parent / n)
    best ← (gain = 0, none)
    for j in features:
        idx ← presorted order of S on feature j   # stable partition of the parent's order: O(n)
        L ← zero vector of length C;  R ← parent  # running class counts
        for r = 1 .. n−1:                         # sweep: O(nC) per feature
            L[y(idx[r])] += 1;  R[y(idx[r])] −= 1
            if x_j(idx[r]) == x_j(idx[r+1]): continue   # thresholds only between distinct values
            if r < min_leaf or n − r < min_leaf: continue
            gain ← I_parent − (r/n)·φ(L/r) − ((n−r)/n)·φ(R/(n−r))
            if gain > best.gain:                  # ties: first found (implementations randomize feature order)
                best ← (gain, j, (x_j(idx[r]) + x_j(idx[r+1])) / 2)
    return best                                   # gain ≥ 0 by concavity; gain = 0 ⇒ make a leaf
```

*Invariant:* L + R = parent at every step. With Gini, φ(L/r) = 1 − ‖L‖²/r², so maintaining ‖L‖² and ‖R‖² incrementally makes each gain O(1) rather than O(C).

## 12. Synthesis

CART is greedy recursive partitioning with a concave impurity surrogate. Its per-node subproblem is solved exactly and fast: a sort-and-sweep for ordered features, Fisher's ordering for binary-class nominal ones. The global problem is NP-hard, so greed is a necessity rather than a convenience. Cost-complexity pruning then solves the size–fit trade-off *exactly* within the grown tree via nested subtrees and a short α path.

Statistically, trees are adaptive, scale-free and interaction-seeking. They are also high-variance, biased toward splittable features, and slow to converge in smooth high-dimensional settings. That profile makes them weak alone, prized for interpretability, and the ideal base learner for bagging and boosting.
