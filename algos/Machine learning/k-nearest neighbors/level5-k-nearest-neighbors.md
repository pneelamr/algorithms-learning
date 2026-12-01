# k-nearest neighbors — Level 5: Graduate

> **Example problems:** Iris flower classification, Handwritten digit recognition, Item / user similarity for recommendations  ·  **Type:** Supervised — classification & regression (instance-based)  ·  **Guarantee:** No training step; asymptotic 1-NN error ≤ 2 × Bayes error (Cover–Hart 1967); consistent if k→∞ and k/n→0
> **Used for:** Predicting from the majority vote or average of the closest labeled examples; a simple, assumption-light baseline
> **Level 5 of 6** — graduate: Cover–Hart proof, Stone's universal consistency, rates and the curse of dimensionality, bias–variance, tree search, edge cases, optimizations. See sibling files for other levels.

---

## 1. Setup and notation

(X, Y) ~ P on ℝᵈ × {1, …, C}, with marginal μ of X and posterior η_c(x) = P(Y = c | X = x). The **Bayes rule** g*(x) = argmax_c η_c(x) has risk R* = E[1 − max_c η_c(X)] = E[r(X)], where r(x) = 1 − max_c η_c(x) is the conditional Bayes risk. Given an i.i.d. sample Dₙ = {(Xᵢ, Yᵢ)}, let X₍ᵢ₎(x) be the i-th nearest sample point to x under ‖·‖ and Y₍ᵢ₎(x) its label. The k-NN rule is gₙ(x) = argmax_c Σ_{i≤k} 1[Y₍ᵢ₎(x) = c], with risk Rₙ = P(gₙ(X) ≠ Y | Dₙ). For regression, m(x) = E[Y | X = x] and m̂ₙ(x) = (1/k) Σ_{i≤k} Y₍ᵢ₎(x).

## 2. Cover–Hart: the 1-NN rule is at most twice Bayes

**Lemma (the nearest neighbor converges).** For every x in the support of μ, ‖X₍₁₎(x) − x‖ → 0 almost surely. *Proof:* any ball B(x, ε) has μ-mass p > 0, so P(no sample in it) = (1 − p)ⁿ → 0, and these probabilities are summable. ∎

**Conditional 1-NN error.** Given X = x and nearest neighbor x′, the labels Y and Y′ are independent, so

P(Y ≠ Y′ | x, x′) = 1 − Σ_c η_c(x) η_c(x′) → 1 − Σ_c η_c(x)²  as x′ → x

(at continuity points of η, as in the original paper; DGL 1996, Ch. 5, remove the continuity assumption in ℝᵈ).

**Bounding 1 − Σ η_c².** Let c* be the Bayes class, so η_{c*} = 1 − r. The other C − 1 posteriors sum to r, so by Cauchy–Schwarz Σ_{c≠c*} η_c² ≥ r²/(C − 1). Hence

1 − Σ_c η_c² ≤ 1 − (1 − r)² − r²/(C − 1) = 2r − (C/(C − 1)) r².

Take expectations and use E[r²] ≥ (E r)² = R*²:

**R* ≤ R₁ := lim Rₙ ≤ R*(2 − C R*/(C − 1)) ≤ 2R*.** ∎

For C = 2 the limit is exactly R₁ = E[2η(1 − η)] ≤ 2R*(1 − R*). Interpretation: the nearest neighbor's label is an independent draw from (almost) the same posterior, so 1-NN errs when *either* draw disagrees with the truth. For fixed odd k and C = 2, the asymptotic risk R_k decreases in k toward R*, with R_k − R* = O(1/√k) (Devroye 1981). The bound is tight: equality holds when r(x) is constant over the support and the non-Bayes classes share the remaining mass r equally (equality in both Jensen and Cauchy–Schwarz).

## 3. Universal consistency (Stone 1977)

**Theorem.** If k → ∞ and k/n → 0, then E[Rₙ] → R* for **every** distribution of (X, Y) (with ties broken at random). For regression with E[Y²] < ∞, E[(m̂ₙ(X) − m(X))²] → 0.

*Proof sketch (regression).* Write m̂ₙ(x) = Σᵢ Wₙᵢ(x) Yᵢ with Wₙᵢ = 1/k on the k nearest points. Stone's theorem for local averaging needs three conditions:

1. **Locality:** the weight on points farther than any fixed a > 0 vanishes. True because k/n → 0 forces the k-NN radius to 0.
2. **Vanishing maximum weight:** max Wₙᵢ = 1/k → 0, so the noise averages out (variance σ²/k).
3. **Bounded sum:** E[Σᵢ Wₙᵢ(X) f(Xᵢ)] ≤ c · E[f(X)] for all nonnegative f. This is the geometric heart, **Stone's lemma**: a point can be among the k nearest neighbors of at most k·γ_d other points, where γ_d is the number of 30° cones needed to cover ℝᵈ. γ_d is finite but grows exponentially in d.

Consistent regression for each η_c implies consistent plug-in classification, because Rₙ − R* ≤ 2 E|η̂(X) − η(X)| for two classes (generalizing to C). **Strong** consistency (almost sure) holds under slightly stronger growth, k/log n → ∞ (Devroye, Györfi, Krzyżak & Lugosi 1994). **No universal rate** exists: for any rule and any rate, some distribution converges more slowly (DGL 1996, Ch. 7).

## 4. Rates and the curse of dimensionality

**Bias–variance at a point (regression).** Conditional on the inputs, with noise variance σ²:

E[(m̂ₙ(x) − m(x))²] = ( m(x) − (1/k) Σ_{i≤k} m(X₍ᵢ₎(x)) )² + σ²/k.

If m is L-Lipschitz and μ has a density bounded below on a nice support, the k-NN radius is ≍ (k/n)^{1/d}, so bias² ≲ L²(k/n)^{2/d}. Balancing against σ²/k gives **k ≍ n^{2/(2+d)}** and risk **≍ n^{−2/(2+d)}**, which is the minimax rate for Lipschitz regression (Stone 1982). For β-Hölder m (β ≤ 1), replace 2/(2+d) by 2β/(2β+d). Classification rates additionally depend on a margin (Tsybakov) exponent α; Audibert & Tsybakov (2007) give the minimax plug-in rates, and Chaudhuri & Dasgupta (2014) give k-NN rates with smoothness measured relative to μ, which avoids the density-lower-bound assumption.

**The curse.** The exponent 2/(2+d) collapses as d grows. To halve the error in d = 20 you need roughly 2^{(2+d)/2} ≈ 2,000 times more data. Two concrete views:

- **Neighborhoods aren't local.** For uniform data in [0,1]ᵈ, a sub-cube holding 10% of the data needs edge 0.1^{1/d}: 0.32 in d = 2, 0.79 in d = 10, 0.98 in d = 100. The "neighborhood" spans most of every coordinate's range.
- **Distances concentrate** (Beyer, Goldstein, Ramakrishnan & Shaft 1999). If Var(‖X − q‖)/E[‖X − q‖]² → 0 as d grows, then max/min distance → 1 in probability. A simulation with 500 uniform points in [0,1]ᵈ and one random query (seed 0) gave max/min ratios of 36.1 (d = 2), 3.45 (d = 10), 1.39 (d = 100) and 1.13 (d = 1000).

**The escape: intrinsic dimension.** Real data rarely fill ℝᵈ. k-NN regression adapts to the **local intrinsic dimension** of μ, attaining rates governed by it rather than by the ambient d (Kpotufe 2011). This is why k-NN on learned embeddings works in practice: the embedding concentrates data on low-dimensional structure where Euclidean distance is meaningful.

## 5. Design paradigm: nonparametric local averaging

k-NN is the **adaptive-bandwidth** member of the local-averaging family (Parzen kernels, Nadaraya–Watson, partitioning estimates, trees). A fixed-bandwidth kernel uses a radius h everywhere; k-NN uses the data-dependent radius r_k(x) = ‖X₍ₖ₎(x) − x‖, which is small where data are dense and large where they are sparse. The same idea gives the k-NN **density estimate** f̂(x) = k / (n · V_d · r_k(x)^d), where V_d is the volume of the unit ball. The model is "memory plus a metric": all inductive bias lives in the choice of ρ, k and the weights. Learning ρ (metric learning) is therefore the main lever for improving it.

## 6. Edge cases

- **Distance ties.** With discrete or duplicated features, the k-th and (k+1)-th neighbors can be equidistant. Deterministic tie-breaking by index makes the output depend on data order (scikit-learn warns about this). Random tie-breaking is what the consistency theorems assume.
- **Vote ties.** For C = 2 use odd k. Otherwise break ties by distance-weighted vote, by the nearest tied neighbor, or by class prior.
- **Conflicting duplicates.** Identical x with different labels make zero training error impossible; 1-NN's output then depends on tie-breaking.
- **Class imbalance.** Majority classes dominate large neighborhoods. Fix with class-weighted votes or by thresholding the estimated posteriors.
- **Mixed and missing features.** Use a metric that handles them (Gower distance, Hamming for categoricals) rather than one-hot encoding plus Euclidean, which over-weights categorical mismatches.
- **Hubness.** In high d, some points appear in very many k-NN lists and others in none (Radovanović, Nanopoulos & Ivanović 2010), which skews votes. Mitigations include local scaling and shared-neighbor distances.
- **Metric requirements.** Tree pruning needs the triangle inequality. Cosine "distance" 1 − cos θ violates it, but for unit-normalized vectors ‖a − b‖² = 2 − 2 cos θ, so normalize and use Euclidean.
- **Leakage.** Fit scalers, PCA and metric learners on training folds only.

## 7. Practical optimizations

- **BLAS distances.** ‖q − x‖² = ‖q‖² + ‖x‖² − 2qᵀx turns batch queries into GEMM. Clamp tiny negatives caused by cancellation to zero.
- **Space-partitioning indexes.** k-d trees (Bentley 1975; Friedman, Bentley & Finkel 1977), ball and metric trees (Omohundro 1989; Uhlmann 1991), and cover trees, which use O(n) space and answer queries in O(c¹² log n) for data with expansion constant c (Beygelzimer, Kakade & Langford 2006).
- **Dimension reduction.** PCA, or random projections: by Johnson–Lindenstrauss, m = O(log n / ε²) dimensions preserve all pairwise distances within 1 ± ε.
- **Prototype reduction.** Condensed NN (Hart 1968) keeps a subset that still classifies the training set correctly; edited NN (Wilson 1972) removes points misclassified by their neighbors, which denoises the boundary.
- **Metric learning.** Neighbourhood Components Analysis (Goldberger, Roweis, Hinton & Salakhutdinov 2004) and LMNN (Weinberger & Saul 2009) learn a Mahalanobis metric that pulls same-class neighbors in and pushes impostors out.
- **Approximate search.** When exact search is too slow, LSH, graph indexes (HNSW) and product quantization trade a little recall for orders of magnitude in speed (Level 6).

## 8. Complexity derivation

- **Brute force:** n distance evaluations at O(d) each, plus selection of the k smallest in O(n log k) with a heap or O(n) with quickselect. Total O(nd) per query, O(nd) memory.
- **k-d tree build:** median split per level with linear-time selection gives T(n) = 2T(n/2) + O(n) = O(n log n).
- **k-d tree query:** descend in O(log n), then backtrack into any node whose box intersects the current k-th-NN ball. For fixed d and well-behaved data the expected number of leaves visited is bounded by a constant that grows roughly like 2ᵈ (Friedman, Bentley & Finkel 1977), giving O(log n) expected time. When d ≳ log₂ n, nearly every box intersects the ball, and the query degrades to brute force plus overhead.

## 9. k-d tree search: control flow

```mermaid
flowchart TD
    A["SEARCH(node, x)"] --> B{"Leaf?"}
    B -- yes --> C["Scan the leaf's points; update the max-heap of the k best"]
    B -- no --> D["Near child = side of the split containing x; far child = the other"]
    D --> E["SEARCH(near child, x)"]
    E --> F{"Heap holds fewer than k points, or abs(x[split dim] − split value) < current k-th distance?"}
    F -- yes --> G["SEARCH(far child, x): the k-th ball crosses the splitting plane"]
    F -- no --> H["Prune the far child"]
    C --> I["Return"]
    G --> I
    H --> I
```

## 10. Annotated pseudocode: k-d tree build and k-NN query

```
BUILD(P, depth):                          # P: list of (point, label)
    if |P| ≤ leaf_size: return Leaf(P)
    j ← depth mod d                       # cycle dimensions (or: the dimension of largest spread)
    m ← median of P along dimension j     # linear-time selection → O(n log n) total build
    L ← {p ∈ P : p[j] ≤ m};  R ← P \ L
    return Node(dim = j, split = m, left = BUILD(L, depth+1), right = BUILD(R, depth+1))

KNN(root, x, k):
    H ← max-heap of (distance, label), capacity k        # H.top = current k-th best
    SEARCH(root, x, H)
    return labels in H                                    # then vote or average

SEARCH(node, x, H):
    if node is Leaf:
        for (p, y) in node.points:                        # exact distances only at leaves
            δ ← ‖x − p‖
            if |H| < k or δ < H.top: push (δ, y), evicting the top if full
        return
    diff ← x[node.dim] − node.split
    near, far ← (node.left, node.right) if diff ≤ 0 else (node.right, node.left)
    SEARCH(near, x, H)                                    # go where x lives first: tightens H.top fast
    if |H| < k or |diff| < H.top:                         # invariant: every point in `far` is at
        SEARCH(far, x, H)                                 #   distance ≥ |diff| from x, so prune if
                                                          #   |diff| ≥ the current k-th distance
```

**Correctness invariant.** A pruned subtree lies entirely on the far side of a hyperplane at distance |diff| ≥ H.top from x, so none of its points can enter the heap. Every point not pruned is examined, so the result is exact. Using the full bounding box instead of the single splitting plane prunes more (the original FBF formulation).

## 11. Synthesis

k-NN is the purest nonparametric learner: no fitting, an inductive bias that lives entirely in the metric, and a guarantee that holds for every distribution: within 2× Bayes for 1-NN, and Bayes-consistent when k → ∞ with k/n → 0. The costs are the curse of dimensionality (statistical rates of n^{−2/(2+d)}, softened only by low intrinsic dimension) and query-time computation (O(nd) brute force, with tree indexes that stop working as d grows). Modern practice addresses both the same way: learn a representation and metric in which neighbors are meaningful, then search it with approximate indexes.
