# Random forest — Level 4: Undergraduate CS

> **Example problems:** Credit risk / loan default, Feature-importance ranking, Medical diagnosis  ·  **Type:** Supervised — bagging (parallel ensemble of decision trees)  ·  **Guarantee:** No optimality guarantee; generalization error converges as trees → ∞, bounded by tree strength and correlation (Breiman 2001)
> **Used for:** Robust, low-tuning classification and regression by averaging many decorrelated decision trees
> **Level 4 of 6** — undergrad: precise statement, pseudocode, Big-O, why averaging works (variance and strength–correlation), OOB error, feature importance, Python, mermaid. See sibling files for other levels.

---

## Problem statement

Input: a training set Dₙ = {(x₁, y₁), …, (xₙ, yₙ)} with xᵢ ∈ ℝᵖ (or mixed numeric/categorical features) and labels yᵢ ∈ {1, …, K} for classification or yᵢ ∈ ℝ for regression. Hyperparameters: the number of trees **B**, the number of features tried per split **m** (`mtry`, `max_features`), and a tree-size control (minimum leaf size, maximum depth).

Output: an ensemble of trees h₁, …, h_B. Each tree hᵦ = h(·; Θᵦ, Dₙ) depends on the data and on independent random variables Θᵦ, namely a bootstrap sample and the feature subsets drawn at each node. The forest predicts:

- **Classification:** the majority vote, Ĉ(x) = argmax_k Σᵦ 1[hᵦ(x) = k], or the averaged class probabilities p̂_k(x) = (1/B) Σᵦ p̂ᵦ,k(x). scikit-learn averages probabilities; Breiman's original votes.
- **Regression:** the average f̂(x) = (1/B) Σᵦ hᵦ(x).

This is **Breiman's (2001) Forest-RI**: bagging (Breiman 1996) plus random feature selection at every node, which goes back to the random subspace method (Ho 1998) and randomized trees (Amit & Geman 1997).

## Pseudocode

```
RandomForest-Train(D, B, m, min_leaf):
    for b = 1 … B:                                    # independent → embarrassingly parallel
        Dᵦ ← n draws from D with replacement          # bootstrap; ≈ 63.2% distinct points
        hᵦ ← GrowTree(Dᵦ, m, min_leaf)
        OOBᵦ ← D \ Dᵦ                                 # remember who was left out
    return {h₁ … h_B}

GrowTree(S, m, min_leaf):
    if S is pure or |S| < 2·min_leaf: return Leaf(majority class / mean of S)
    F ← m features sampled without replacement from the p features
    (j*, t*) ← argmin over j ∈ F and thresholds t of the weighted impurity
               (|S_L|·Gini(S_L) + |S_R|·Gini(S_R)) / |S|     # MSE for regression
    if no valid split exists: return Leaf(S)
    return Node(j*, t*, GrowTree(S_L, m, min_leaf), GrowTree(S_R, m, min_leaf))   # no pruning

Predict(x):  majority vote (or mean) of hᵦ(x) over b = 1 … B

OOB-Error():
    for each i: vote over {b : (xᵢ, yᵢ) ∈ OOBᵦ} only
    return fraction of i whose OOB vote ≠ yᵢ
```

**Defaults that work.** m = ⌊√p⌋ for classification and m = ⌊p/3⌋ for regression (Breiman; Liaw & Wiener 2002). Fully grown trees (min_leaf = 1) for classification and min_leaf = 5 for regression in Breiman's code. B in the hundreds, enough that OOB error has flattened. Level 3 used p = 3, m = 2.

## Complexity

| Step | Time | Space |
|---|---|---|
| Bootstrap one sample | O(n) | O(n) indices |
| Split search at a node with s samples | O(m · s log s) by sorting, or O(m · s) with presorted / histogram features | O(s) |
| One tree, roughly balanced (depth ≈ log n) | O(m · n log² n), or O(m · n log n) with presorting | O(n) nodes |
| One tree, worst case (degenerate depth) | O(m · n² log n) | O(n) nodes |
| Whole forest | B × one tree; parallel across B cores with no communication | O(B · n) nodes |
| Predict one point | O(B · depth) ≈ O(B log n) | O(1) extra |
| OOB error | O(B · n · depth), or free during training if computed incrementally | O(nK) vote counts |

A fully grown tree on a bootstrap sample has at most about 0.632n leaves (one per distinct training point), so memory is the practical limit. Large forests can reach gigabytes.

## Why it works (correctness intuition)

**Variance reduction.** Let each tree's prediction at x have variance σ² and let any two trees have correlation ρ, which comes from training on the same data. For a regression forest,

Var( (1/B) Σᵦ hᵦ(x) ) = **ρσ² + (1 − ρ)σ²/B**.

The second term vanishes as B grows, so more trees never hurt, but the first term stays. Bagging alone leaves ρ high, because every tree tends to pick the same dominant splits. Random feature subsets lower ρ at a modest cost in each tree's accuracy. That trade-off is what m controls.

**Bias.** Averaging doesn't change bias: E[forest] = E[single randomized tree]. Hence deep, low-bias trees, with variance handled by the vote. The randomized tree's bias is a little higher than a full CART tree's, which is the price of decorrelation.

**Strength and correlation (Breiman 2001).** For classification, let the margin be mg(x, y) = P_Θ(h(x;Θ) = y) − max_{k≠y} P_Θ(h(x;Θ) = k), let the strength s = E[mg], and let ρ̄ be the mean correlation between trees' raw margins. Then the generalization error PE\* satisfies

**PE\* ≤ ρ̄ (1 − s²) / s²**.

The bound is loose, but it states the design goal: strong individual trees, weakly correlated with each other.

**Convergence, not overfitting in B.** By the strong law of large numbers, as B → ∞ the forest's error converges almost surely to that of the "infinite forest", E_Θ-averaged (Breiman 2001, Thm 1.2). Adding trees therefore doesn't overfit. The individual trees can still overfit noisy data, which is controlled by leaf size and depth, not by B.

**OOB error is an honest estimate.** Each point's OOB prediction aggregates only trees that never trained on it, about B·e⁻¹ ≈ 0.37B trees. That makes OOB error close to a leave-one-out-style estimate and usually comparable to cross-validation, without refitting. With small B it can be pessimistic, because each point is judged by fewer trees than the full forest uses.

## Feature importance

- **Mean decrease in impurity (MDI, "Gini importance").** For each feature, sum the weighted impurity decreases (n_node/n · ΔGini) over all splits that use it, averaged over trees. It's free to compute but **biased toward features with many split points** (continuous or high-cardinality), and it is computed on training data (Strobl et al. 2007). Level 3 showed an irrelevant income column getting 18%.
- **Permutation importance (mean decrease in accuracy).** Shuffle feature j in the OOB (or held-out) data and measure the drop in accuracy. Breiman's original used OOB samples per tree. It's unbiased with respect to cardinality but **shares credit among correlated features**: permuting one feature when a near-copy exists barely hurts. Conditional permutation schemes address this (Strobl et al. 2008).
- **Proximities.** Breiman and Cutler also define the proximity of two points as the fraction of trees in which they land in the same leaf. This gives a supervised similarity useful for imputation, outlier detection and visualization.

## In Python

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

X = [[22,1,46],[26,0,43],[29,2,38],[34,0,31],[41,1,36],[47,3,24],
     [53,0,22],[60,2,33],[68,1,28],[75,2,19],[80,0,17],[45,0,44]]   # Level 3 borrowers
y = [1,1,1,0,0,1,0,1,0,1,0,1]                                       # 1 = default

rf = RandomForestClassifier(n_estimators=500, max_features=2, oob_score=True,
                            random_state=0, n_jobs=-1).fit(X, y)
print(rf.oob_score_)                     # OOB accuracy (exact value depends on the random draws)
print(rf.predict_proba([[31, 1, 38]]))   # vote shares (averaged leaf probabilities) for applicant Y
print(rf.feature_importances_)           # MDI, normalized to sum to 1
```

Notes on scikit-learn:

- The default `n_estimators` became 100 in 0.22 (Dec 2019); it was 10 before.
- Since 1.1 (May 2022), `max_features` defaults to `"sqrt"` for `RandomForestClassifier` and to `1.0` (all features, i.e. plain bagging of trees) for `RandomForestRegressor`. Breiman's p/3 rule for regression must be set explicitly.
- `sklearn.inspection.permutation_importance` (added in 0.22) computes permutation importance on any data you pass, preferably held-out data.
- The class probabilities are averages of leaf class frequencies, not hard votes, so they can differ slightly from Level 3's vote counts. Different random draws also give different trees from Level 3's hand-picked three.

In R, `randomForest` (Liaw & Wiener 2002) wraps Breiman and Cutler's Fortran code, and `ranger` (Wright & Ziegler 2017) is a fast C++ reimplementation.

## Control flow

```mermaid
flowchart TD
    A["Training data D: n rows, p features"] --> B["b = 1"]
    B --> C["Bootstrap: draw n rows with replacement"]
    C --> D["Grow tree on the sample"]
    D --> E{"Node pure or too small?"}
    E -- yes --> F["Make leaf: majority class / mean"]
    E -- no --> G["Sample m of p features at random"]
    G --> H["Best threshold split among those m features"]
    H --> I["Recurse on both children"]
    I --> E
    F --> J{"b < B?"}
    J -- yes --> K["b = b + 1"]
    K --> C
    J -- no --> L["Forest of B trees"]
    L --> M["Predict: majority vote / average over trees"]
    L --> N["OOB error: each point judged only by trees that didn't see it"]
```

## Guarantees

- **No optimality.** Each tree is greedy (CART), and the forest optimizes no global objective.
- **Convergence in B.** The error converges almost surely as B → ∞, so there's no overfitting from adding trees (Breiman 2001).
- **Error bound.** PE\* ≤ ρ̄(1 − s²)/s² in terms of strength and correlation (Breiman 2001). It's qualitative rather than tight.
- **Consistency.** Simplified forests are provably consistent (Biau, Devroye & Lugosi 2008). Breiman's actual algorithm is proven consistent for additive regression models (Scornet, Biau & Vert 2015). General consistency of the exact algorithm is still open (Level 6).
- **Invariances.** Like single trees, forests are unaffected by monotone transformations of each feature and need no scaling.

## Where it sits

- **Decision trees (CART)** are the base learner. A forest trades the single tree's readability for much lower variance.
- **AdaBoost** and **gradient boosting** (next in this list) also combine trees, but **sequentially**: each new tree targets the current errors, which mainly reduces bias. Forests grow trees **in parallel** and reduce variance. Boosting usually wins on accuracy after tuning; forests are more robust with defaults.
- **k-nearest neighbors:** a forest is an adaptive nearest-neighbour method. Its prediction is a weighted average of training labels, with weights given by how often each training point shares a leaf with x (Lin & Jeon 2006).
- **Isolation Forest** (later in this list) reuses the "many random trees" idea without labels: anomalies are isolated in fewer random splits.

## One-line summary

A random forest grows B deep CART trees, each on a bootstrap sample and each choosing every split from a random subset of m features, then votes or averages. The averaging cuts variance by ρσ² + (1 − ρ)σ²/B, the feature randomness keeps ρ low, the left-out samples give a free OOB error estimate, and training costs about B · O(m n log n), parallel across trees.
