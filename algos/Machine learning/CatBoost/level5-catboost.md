# CatBoost — Level 5: Graduate

> **Example problems:** Customer churn prediction with categorical features, Search ranking, Demand forecasting  ·  **Type:** Supervised — gradient-boosted decision trees (ordered boosting, categorical features)  ·  **Guarantee:** Stagewise greedy boosting, no global optimum; ordered boosting and ordered target statistics remove the prediction shift of plain target encoding (Prokhorenkova et al. 2018); symmetric (oblivious) trees predict in O(depth)
> **Used for:** Gradient boosting that handles categorical features natively without target leakage
> **Level 5 of 6** — graduate: target statistics and the conditional-shift property, the prediction-shift theorem, ordered boosting and its practical implementation, oblivious trees, paradigm, edge cases, complexity. See sibling files for other levels.

---

## 1. Setup and notation

- **Data:** D = {(xₖ, yₖ)}ₖ₌₁ⁿ drawn i.i.d. from P. Each xₖ = (xₖ¹, …, xₖᵐ) mixes numerical and categorical coordinates. A categorical coordinate i takes values in an unordered set Cᵢ, possibly with |Cᵢ| comparable to n.
- **Boosting:** F^t = F^{t−1} + α hᵗ, with hᵗ chosen from a class H of trees to approximate the negative functional gradient:

  hᵗ = argmin_{h∈H} E[(−gᵗ(x, y) − h(x))²], gᵗ(x, y) = ∂L(y, s)/∂s |_{s = F^{t−1}(x)}.

  In practice the expectation is replaced by the empirical mean over D. **That substitution is where the trouble starts.**
- **Running example:** churn prediction with log-loss. The categorical columns are contract, payment method and city, the latter with hundreds of values.

## 2. Target statistics and the conditional-shift property

A **target statistic** (TS) replaces xₖⁱ by an estimate of E[y | xⁱ = xₖⁱ] computed on a subset Dₖ ⊆ D:

x̂ₖⁱ = ( Σ_{xⱼ∈Dₖ} 𝟙[xⱼⁱ = xₖⁱ]·yⱼ + a·p ) / ( Σ_{xⱼ∈Dₖ} 𝟙[xⱼⁱ = xₖⁱ] + a ).

Prokhorenkova et al. state two desiderata:

- **P1 (no conditional shift):** E(x̂ⁱ | y = v) = E(x̂ₖⁱ | yₖ = v) for a training example k and a test example. The encoded feature must relate to the label the same way at train and test time.
- **P2 (effective data use):** all of D is used both for computing TS and for learning the model.

| Choice of Dₖ | P1 | P2 | Failure mode |
|---|---|---|---|
| Greedy: Dₖ = D | ✗ | ✓ | A value seen once gives x̂ₖ = (yₖ + ap)/(1 + a): a perfect training split at threshold (0.5 + ap)/(1 + a), and x̂ = p at test time |
| Leave-one-out: Dₖ = D \ {xₖ} | ✗ | ✓ | For a **constant** feature, x̂ₖ = (n⁺ − yₖ + ap)/(n − 1 + a), strictly decreasing in yₖ, so the threshold (n⁺ − 0.5 + ap)/(n − 1 + a) separates the training labels perfectly |
| Holdout: D = D₀ ⊔ D₁ | ✓ | ✗ | Half the data is wasted for each purpose |
| Cross-fitted (k-fold) | ≈ ✓ | ≈ ✓ | Close to P1 except through fold-level dependence; standard outside CatBoost |
| **Ordered:** Dₖ = {xⱼ : σ(j) < σ(k)} | ✓ | ✓ | Early positions in σ have high-variance TS |

**Why ordered TS satisfies P1.** x̂ₖ is a measurable function of {(xⱼ, yⱼ) : σ(j) < σ(k)} and xₖ only. Given xₖ, it is independent of yₖ, exactly as a test example's TS is independent of the test label. The residual train/test difference is in **variance**, not in conditional bias: a training row at position j uses about j − 1 rows of history, while a test row uses n. CatBoost mitigates this with several permutations (different trees see different positions).

**Bias–variance of the prior.** x̂ is a shrinkage (empirical-Bayes-style) estimator: for a category with c occurrences in the history, the weight on the prior is a/(c + a). Micci-Barreca (2001) introduced the smoothed form for high-cardinality attributes. CatBoost's defaults use several priors per feature and let the trees choose among the resulting statistics.

## 3. Prediction shift in gradient boosting

The same leakage occurs one level up. F^{t−1} was fitted on D, so the conditional law of F^{t−1}(xₖ) | xₖ for a **training** point differs from F^{t−1}(x) | x for a test point. The chain is:

1. gradients gᵗ(xₖ, yₖ) are shifted relative to their test-time distribution;
2. so the fitted hᵗ is biased relative to the solution of the population problem;
3. so F^t is biased.

**Theorem (Prokhorenkova et al. 2018, Thm. 1).** Let x¹, x² be i.i.d. Bernoulli(½), y = f*(x) = c₁x¹ + c₂x², squared loss, N = 2 boosting steps with decision stumps and step size α = 1, so F = h¹ + h².

1. If h¹ and h² are estimated on independent samples of size n, then E F²(x) = f*(x) + O(2⁻ⁿ).
2. If the same sample is used for both, then E F²(x) = f*(x) − (1/(n−1))·c₂·(x² − ½) + O(2⁻ⁿ).

The bias is Θ(1/n) and proportional to the signal c₂ in the feature fitted second. It is a **systematic** error, not variance, and shrinks only with n. This explains the empirical finding that Ordered mode helps most on small datasets (the paper reports the largest gains on datasets under 40 000 training examples).

**Earlier partial fixes.** Friedman's stochastic gradient boosting (subsampling) alleviates the shift only heuristically. Breiman's iterated bagging uses out-of-bag residuals, which the paper shows are still shifted.

## 4. Ordered boosting

**Idealized algorithm.** For a permutation σ, maintain n supporting models M₁, …, M_n, where M_j is trained only on the first j examples of σ. The residual for example i at step t is computed with M_{σ(i)−1}^{t−1}, which never used yᵢ. The tree structure is learned from these unshifted residuals.

**Combining with ordered TS.** The TS permutation and the boosting permutation **must be the same** (σ_cat = σ_boost). Otherwise yᵢ can enter M_{σ(i)−1} through another row's TS, which reintroduces the shift.

**Practical implementation (paper §5 and appendix).**

- **Permutations.** Draw s + 1 permutations. σ₁, …, σ_s are used to evaluate candidate splits (tree structure). σ₀ is used to compute the final leaf values with the standard procedure, applied to TS computed along σ₀.
- **Per iteration.** Sample r ∈ {1..s}. Compute TS along σ_r and gradients from M_{r, σ_r(i)−1}. While evaluating candidate splits, row i's tentative leaf value is the average gradient of the **preceding** rows in its leaf (Level 3, Step 6).
- **Split score.** Candidate splits are scored by the cosine similarity between the vector of tentative leaf values and the gradient vector (other score functions are available).
- **One structure, many leaf-value sets.** After choosing the structure T_t, that single structure is added to every supporting model M_{r′,j}, each with its own leaf values computed from its own prefix.
- **Log-spaced trick.** Instead of O(s·n²) values M_{r,j}(i), store only M′_{r,j} = M_{r,2ʲ} for j = 1..⌈log₂ n⌉ and rows with σ_r(i) ≤ 2^{j+1}. The number of maintained predictions is (s+1)·Σⱼ 2^{j+1} < 8(s+1)n = O(s·n).

## 5. Oblivious trees

**Definition.** An oblivious tree of depth d is a sequence of tests (f_l, b_l), l = 1..d, plus a table w ∈ ℝ^{2ᵈ}. Then h(x) = w[Σₗ 2^{l−1}𝟙[x_{f_l} > b_l]]. Equivalently, it is a **decision table** on d binary features.

**Expressiveness.**

- Every oblivious tree of depth d is a depth-d binary tree.
- A general depth-d tree with up to 2ᵈ − 1 distinct tests can need an oblivious tree of depth up to 2ᵈ − 1 to represent it exactly (stack all tests as levels).
- So H_obl(d) ⊊ H_tree(d), with a much smaller capacity: the number of distinct structures is about (mB)ᵈ rather than (mB)^{2ᵈ−1}.

**Consequences.**

- **Regularization.** Fewer structural degrees of freedom, a balanced partition, and leaf counts that are never tiny in one branch only. Overfitting per tree is lower; more trees are needed for the same training loss.
- **Split selection.** One (f, b) is chosen for all 2^{l−1} nodes at level l by summing per-leaf gains. Histograms are computed once per level and aggregated across leaves.
- **Inference.** The index is a d-bit integer built from comparisons; there is no data-dependent branching. Prediction is SIMD-friendly, and a model is a list of (feature, border) pairs plus tables, so export to C++, CoreML, ONNX or PMML is straightforward.

**Leaf values.** For the final model, leaves use a gradient or Newton step with L2 regularization: w_leaf = −Σ gᵢ / (Σ hᵢ + λ) for Newton, with g the gradient here. CatBoost's default for classification losses is Newton with several iterations. Other `grow_policy` options (`Depthwise`, `Lossguide`) exist but lose the table structure.

## 6. Design paradigm

CatBoost is **functional gradient descent with honest (out-of-sample) estimation** of every label-dependent intermediate. The ordering principle is the online-learning or prequential idea (Dawid 1984): evaluate each point with a predictor built only from its past, so that the training-time behaviour of every statistic mimics test time. The same principle appears elsewhere:

- out-of-fold predictions in stacking (Wolpert 1992);
- cross-fitting in double/debiased machine learning (Chernozhukov et al. 2018), where nuisance estimates for a row come from folds excluding it;
- conformal prediction's exchangeability arguments.

CatBoost's contribution is to apply it **inside** the boosting loop, at O(s·n) extra cost rather than the factor-k cost of refitting per fold.

## 7. Edge cases

- **Time-ordered data.** A random σ lets a row's TS use future rows. Setting `has_time=True` uses row order as σ, so the encoding respects causality. This is the right choice for forecasting and churn snapshots taken over time.
- **Unseen categories at test time** receive the prior p (plus Counter-type statistics). If most test categories are new, the TS features are uninformative, so rely on numerical features or on combinations with frequent categories.
- **Very high cardinality with few repeats per value** (IDs). Ordered TS correctly makes such a feature near-useless, but it still costs compute. Drop true IDs.
- **Low cardinality.** At most `one_hot_max_size` distinct values are one-hot encoded instead. Binary features need no TS.
- **Missing values.** Numerical NaNs are treated as a separate extreme bin (the default `nan_mode` is "Min").
- **Class imbalance.** The TS prior and log-loss gradients are dominated by the majority class. Use `auto_class_weights` or `scale_pos_weight` and evaluate with AUC or PR-AUC.
- **Regression TS.** For continuous targets, the library quantizes the label into buckets and computes TS per bucket, so the statistic becomes a set of exceedance-type frequencies rather than one mean. The exact CTR types differ by mode and processing unit; see the CTR settings in the docs.
- **Small data with Ordered mode.** The supporting models for early positions are poor. That is variance, not bias, and it is mitigated by several permutations and by early stopping on a validation set.

## 8. Practical optimizations

- **Quantize once:** features become byte-sized bin indices, and histograms replace sorting.
- **Cache TS of combinations** across iterations. Only new combinations (N_TS,t per iteration) cost O(n) each.
- **Minimal variance sampling** (Ibragimov & Gusev 2019) subsamples rows with probability depending on gradient magnitude, which reduces split-score variance per sampled row.
- **`random_strength`** adds noise to split scores, a cheap form of model averaging over structures.
- **GPU training** parallelizes histogram building across features and leaves. The Ordered-mode default on GPU (for ≤ 50 000 rows) reflects where the bias matters most.
- **Early stopping** with an overfitting detector on a validation set is standard. With the default 1000 iterations and an auto-tuned learning rate, it is the main capacity control.

## 9. Complexity derivation

Per iteration t, with |C| candidate splits, n rows, s permutations (paper's Table 2):

- gradients: O(s·n) in Ordered mode via the log-spaced models;
- tree structure: O(|C|·n), where |C| = (features + new combinations) × borders, and histogramming reduces the per-level cost to O(n·m) + O(2^{l−1}·m·B);
- leaf values: O(n);
- updating supporting models: O(s·n);
- new ordered TS: O(N_TS,t · n).

The paper states that ordered boosting has the same asymptotic complexity as standard GBDT with ordered TS, and that ordered TS slow gradient computation, model updates and TS computation by a factor of s. Its timing experiment on the Epsilon dataset found Ordered mode about 1.7× slower than Plain. Prediction costs O(T·d) per row.

## 10. Ordered mode, one iteration

```mermaid
flowchart TD
    A["Iteration t: sample r from 1..s"] --> B["Ordered TS along σr for categorical features and combinations"]
    B --> C["Gradient for row i from supporting model M r,σr(i)−1 (log-spaced approximation)"]
    C --> D["Level l: for each candidate split, tentative leaf value of row i = mean gradient of preceding rows in its leaf"]
    D --> E["Score candidate by cosine between tentative values and gradients"]
    E --> F{"Depth d reached?"}
    F -- no --> D
    F -- yes --> G["Tree structure T t fixed"]
    G --> H["Add T t to every supporting model with prefix-specific leaf values"]
    G --> I["Final model: leaf values from all rows, TS along σ0"]
    H --> J{"More iterations and validation still improving?"}
    I --> J
    J -- yes --> A
    J -- no --> K["Model F plus TS tables computed on all training rows"]
```

## 11. Annotated pseudocode (Ordered mode, structure search)

```
BuildTree(M, σ_r, y, depth d):
    # M[j][i]: prediction for row i of the supporting model trained on σ_r's first j rows
    for i in 1..n:
        g[i] ← ∂L(y_i, s)/∂s at s = M[σ_r(i) − 1][i]          # row i's label never used by that model
    T ← empty structure
    for level = 1..d:
        best ← None
        for each candidate (f, b) incl. new categorical combinations (TS along σ_r):
            leaf_i ← leaf index of row i under T + (f, b)
            for i in 1..n:                                   # prefix average, O(n) with running sums
                Δ[i] ← mean{ g[p] : leaf_p = leaf_i, σ_r(p) < σ_r(i) }
            score ← cos(Δ, g)                                 # default score function in the paper
            keep the (f, b) with the highest score
        T ← T + best
    return T

AfterStructure(T):
    for each permutation r′ and log-spaced prefix j:
        M[r′][j] ← M[r′][j] − α · (per-leaf mean gradient over rows with σ_r′(p) ≤ 2ʲ)
    final leaf values: standard Newton/gradient step over all rows, leaves assigned with TS along σ₀
```

## 12. Synthesis

CatBoost identifies a single failure mode, target leakage, that appears twice in gradient boosting: in categorical encodings and in residuals. It removes both with one device, an artificial time order in which every label-dependent quantity for a row is computed from that row's past only. The cost is extra variance for early positions (mitigated by several permutations) and a factor-s overhead (bounded by log-spaced supporting models). Oblivious trees complement this with a lower-capacity, branch-free base learner. The approach provably removes a Θ(1/n) bias in a toy model and empirically matters most when n is small or categories are many. It leaves the usual boosting limitations untouched: greedy stagewise fitting, no global optimum, no extrapolation outside the training range.
