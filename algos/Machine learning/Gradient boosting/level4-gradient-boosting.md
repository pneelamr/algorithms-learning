# Gradient boosting — Level 4: Undergraduate CS

> **Example problems:** House-price regression, Click-through-rate prediction, Learning to rank (search)  ·  **Type:** Supervised — boosting (stagewise additive trees)  ·  **Guarantee:** Functional gradient descent on a differentiable loss; greedy stagewise fit, no global optimum; overfits without shrinkage or early stopping
> **Used for:** High accuracy on tabular data by adding trees that fit the current errors (negative gradients)
> **Level 4 of 6** — undergrad: precise statement, pseudo-residuals for common losses, pseudocode, Big-O, convergence intuition, shrinkage and early stopping, Python, mermaid. See sibling files for other levels.

---

## Problem statement

Input: training data {(xᵢ, yᵢ)}ᵢ₌₁ⁿ, xᵢ ∈ ℝᵖ; a differentiable loss L(y, F); a base-learner family (regression trees with at most J leaves, or depth d); a number of rounds M; and a learning rate ν ∈ (0, 1].

Output: an additive model

**F_M(x) = F₀(x) + ν Σₘ₌₁ᴹ hₘ(x)**,

built **stagewise**: each hₘ is fitted once and never revisited. The target is the minimizer of the empirical risk R(F) = Σᵢ L(yᵢ, F(xᵢ)). Classification uses a real-valued score F (log-odds), turned into probabilities with a sigmoid or softmax.

This is Friedman's (2001) **gradient boosting machine**. It is gradient descent in function space: at each round, compute the negative gradient of the loss at the current predictions, fit a tree to it, and take a step along that tree.

## The pseudo-residual: one recipe, many losses

At round m, the **pseudo-residual** of point i is rᵢₘ = −∂L(yᵢ, F)/∂F evaluated at F = F_{m−1}(xᵢ).

| Loss | L(y, F) | Pseudo-residual rᵢ | Initial F₀ | Optimal leaf value |
|---|---|---|---|---|
| Squared error | ½(y − F)² | y − F (the residual) | mean(y) | mean of r in the leaf |
| Absolute error | \|y − F\| | sign(y − F) | median(y) | median of (y − F) in the leaf |
| Huber (δ) | quadratic for \|y−F\| ≤ δ, linear beyond | y − F, clipped to ±δ | median(y) | one Newton/median-based step |
| Logistic (binary, y ∈ {0,1}) | −[y log p + (1−y) log(1−p)], p = σ(F) | y − p | log(ȳ/(1−ȳ)) | Σr / Σp(1−p) (one Newton step) |
| Quantile (τ) | τ(y−F)⁺ + (1−τ)(F−y)⁺ | τ − 1[y < F] | τ-quantile of y | τ-quantile of (y − F) in the leaf |

Level 3 used squared error, where pseudo-residuals are literally the leftovers. With the other losses, the tree still fits rᵢ by least squares, which decides the *shape* of the tree. The leaf values are then re-optimized for the actual loss (Friedman's "TreeBoost"). AdaBoost is the special case with exponential loss e^{−yF} (Friedman, Hastie & Tibshirani 2000).

## Pseudocode

```
GradientBoost(D = {(x_i, y_i)}, L, M, ν, J):
    F₀ ← argmin_c Σ_i L(y_i, c)                     # constant: mean / median / log-odds
    for m = 1 … M:
        r_i ← −∂L(y_i, F)/∂F at F = F_{m−1}(x_i)    # pseudo-residuals, i = 1…n
        tree ← RegressionTree(x_i → r_i, ≤ J leaves) # least-squares fit to the gradient
        for each leaf R_j of tree:                   # TreeBoost: per-leaf line search
            γ_j ← argmin_γ Σ_{x_i ∈ R_j} L(y_i, F_{m−1}(x_i) + γ)
        h_m(x) ← Σ_j γ_j · 1[x ∈ R_j]
        F_m ← F_{m−1} + ν · h_m                      # shrinkage
        if validation loss hasn't improved for K rounds: break   # early stopping
    return F_m
```

**Stochastic gradient boosting** (Friedman 2002) fits each tree on a random subsample (often 50–80%) of the rows. It's faster, it regularizes, and it gives an out-of-bag estimate of improvement.

## Complexity

| Step | Time | Space |
|---|---|---|
| Pseudo-residuals | O(n) per round | O(n) |
| Grow one tree, exact (presorted) split search | O(p · n · d) for depth d | O(np) presorted indices |
| Grow one tree, histogram (B bins) | O(p · n) to build histograms + O(p · B · 2^d) to scan | O(pB) per node |
| Update predictions | O(n · d) | O(n) |
| **Training, M rounds** | **O(M · p · n · d)** (histogram / presorted) | O(np + M · 2^d) |
| Predict one point | O(M · d) | O(1) |

Rounds are inherently **sequential**: round m needs F_{m−1}. Parallelism comes from inside each tree (over features, histogram bins and rows) and from GPUs. Typical settings are M in the hundreds to thousands, ν between 0.01 and 0.1, and depth 3–8 (or 31 leaves in histogram libraries).

## Correctness and convergence intuition

- **Descent.** The tree hₘ is the closest function in the tree class to the negative gradient vector (r₁, …, rₙ). If hₘ correlates positively with it, a small enough step ν reduces R(F), so training loss is non-increasing for small ν with a line search. For convex, smooth L, the empirical risk converges to its infimum over the span of the base learners as M → ∞ with small ν.
- **Stagewise = greedy.** Earlier trees are never refitted, so the procedure is forward stagewise additive modelling, not joint optimization. It's a coordinate-descent-like method over the huge "dictionary" of all trees.
- **Regularization comes from stopping.** Running to convergence drives training loss toward its minimum (for trees, often near-interpolation), which overfits. **M is the main complexity knob,** and ν trades rounds for smoothness: Friedman found that small ν (≤ 0.1) with more rounds consistently generalizes better (Level 3, Step 5).
- **Tree depth sets the interaction order.** Stumps (d = 1) give an additive model Σⱼ fⱼ(xⱼ); depth d allows interactions of up to d features.

## Guarantees

- **No global optimum.** Each tree is greedy, and stagewise fitting never revisits earlier trees.
- **Convergence of training risk** for convex, differentiable losses with suitable step sizes (Level 5). The generalization guarantees, such as consistency with early stopping (Zhang & Yu 2005), need M chosen to grow appropriately with n.
- **Overfits as M → ∞** unless stopped. This is unlike random forests, which converge as B → ∞.
- **Invariances.** Like all tree methods, it's invariant to monotone transforms of each feature, needs no scaling, and doesn't extrapolate beyond the training range.

## In Python

```python
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor

X = [[50,30],[60,10],[70,35],[80,5],[90,40],[100,15],[120,30],[140,10]]   # size m², age yr
y = [140,200,150,220,210,290,230,320]                                     # price $k

gb = GradientBoostingRegressor(n_estimators=3, learning_rate=0.5, max_depth=1).fit(X, y)
print(gb.predict([[88, 12]]))   # ≈ [227.8], Level 3's three stumps (squared error, exhaustive split search)

# Real data: histogram-based, with built-in early stopping and missing-value support
hgb = HistGradientBoostingRegressor(learning_rate=0.1, max_iter=1000,
                                    early_stopping=True, validation_fraction=0.2)
```

Notes:

- `GradientBoostingRegressor` defaults are `learning_rate=0.1`, `n_estimators=100`, `max_depth=3` and squared-error loss.
- `HistGradientBoostingRegressor` and its classifier counterpart, LightGBM-style histogram boosting, appeared as experimental in 0.21 (May 2019) and became stable in 1.0 (Sep 2021). They are much faster for n ≳ 10⁴ and handle missing values natively.
- Dedicated libraries: XGBoost (Chen & Guestrin 2016), LightGBM (Ke et al. 2017) and CatBoost (Prokhorenkova et al. 2018), compared at Level 5.
- For **click-through rate** use the logistic loss. For **learning to rank**, ranking losses such as LambdaMART (`objective="lambdarank"` in LightGBM, `rank:ndcg` / `rank:pairwise` in XGBoost).

## Control flow

```mermaid
flowchart TD
    A["Data, loss L, rounds M, learning rate ν, tree size J"] --> B["F₀ = best constant (mean / median / log-odds)"]
    B --> C["m = 1"]
    C --> D["Pseudo-residuals r_i = −∂L/∂F at current predictions"]
    D --> E["Fit a small regression tree to (x_i, r_i)"]
    E --> F["Re-optimize each leaf value for loss L"]
    F --> G["F_m = F_(m−1) + ν × tree"]
    G --> H{"Validation loss improved recently?"}
    H -- yes --> I{"m < M?"}
    I -- yes --> J["m = m + 1"]
    J --> D
    I -- no --> K["Output F_m"]
    H -- "no (early stop)" --> K
```

## Where it sits

- **AdaBoost** (previous in this list) is gradient boosting with exponential loss and classifiers as base learners. Gradient boosting generalizes it to any differentiable loss and to regression and ranking.
- **Random forest** averages deep, independent trees to cut variance. Boosting adds shallow, dependent trees to cut bias, and needs early stopping. Tuned boosting usually wins on accuracy; forests are more forgiving.
- **Decision trees (CART)** supply the base learner and its split search.
- **Logistic regression** is the case where the base learners are single features with linear effects: boosting with linear base learners and logistic loss approaches a (regularized) logistic regression fit.
- **Multilayer perceptrons** also do gradient descent, but in parameter space. Boosting does it in function space, adding a new basis function each step.

## One-line summary

Gradient boosting builds F = F₀ + ν Σ hₘ by repeatedly fitting a small regression tree to the negative gradient of the loss (for squared error, the residuals), re-optimizing its leaf values and adding a shrunken copy. It is greedy functional gradient descent that costs O(M · p · n · d) with histogram split finding, and it must be stopped early because, unlike a forest, it overfits as rounds increase.
