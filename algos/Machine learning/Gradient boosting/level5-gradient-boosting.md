# Gradient boosting — Level 5: Graduate

> **Example problems:** House-price regression, Click-through-rate prediction, Learning to rank (search)  ·  **Type:** Supervised — boosting (stagewise additive trees)  ·  **Guarantee:** Functional gradient descent on a differentiable loss; greedy stagewise fit, no global optimum; overfits without shrinkage or early stopping
> **Used for:** High accuracy on tabular data by adding trees that fit the current errors (negative gradients)
> **Level 5 of 6** — graduate: functional gradient descent, Newton boosting and the XGBoost gain, L2Boosting spectral theory, shrinkage–lasso link, consistency, edge cases, histogram optimizations. See sibling files for other levels.

---

## 1. Setup and notation

Data (xᵢ, yᵢ), i = 1…n, and a loss L(y, F) that is convex and differentiable in F. The empirical risk is a function of the prediction vector **F** = (F(x₁), …, F(xₙ)) ∈ ℝⁿ:

R(**F**) = Σᵢ L(yᵢ, Fᵢ).

The base-learner class 𝓗 is the set of regression trees with ≤ J leaves: h(x) = Σⱼ wⱼ 1[x ∈ Rⱼ]. Boosting searches the linear span of 𝓗 by greedy stagewise steps. Write gᵢ = ∂L/∂F and hᵢ = ∂²L/∂F² at F_{m−1}(xᵢ) (the context distinguishes the hessian hᵢ from a tree h), and G_j = Σ_{i∈Rⱼ} gᵢ, H_j = Σ_{i∈Rⱼ} hᵢ.

## 2. Functional gradient descent (first order)

Unconstrained steepest descent in ℝⁿ would set **F** ← **F** − ρ**g**. But −**g** is defined only at the n training points, so it must be generalized to new x by a member of 𝓗. Two equivalent formulations:

- **Mason, Baxter, Bartlett & Frean (1999), "AnyBoost":** choose h ∈ 𝓗 maximizing ⟨−**g**, h⟩, i.e. the base learner most aligned with the descent direction, then line-search ρ.
- **Friedman (2001):** choose h = argmin_{h∈𝓗} Σᵢ (−gᵢ − h(xᵢ))², the least-squares projection of the negative gradient onto 𝓗, then optimize each leaf value separately for L ("TreeBoost"):
  wⱼ = argmin_w Σ_{i∈Rⱼ} L(yᵢ, F_{m−1}(xᵢ) + w).

For squared loss ½(y − F)², −gᵢ = yᵢ − Fᵢ, and both views reduce to "fit the residuals", which is Level 3. Least-squares boosting is exactly **matching pursuit** (Mallat & Zhang 1993) over the dictionary of trees: greedily pick the atom best correlated with the residual and subtract a shrunken multiple of it.

## 3. Second-order (Newton) boosting: the XGBoost objective

Expand the loss to second order around F_{m−1} and add a complexity penalty on the new tree:

Obj(h) ≈ Σᵢ [gᵢ h(xᵢ) + ½ hᵢ h(xᵢ)²] + γT + ½λ Σⱼ wⱼ²,

where T is the number of leaves. For a fixed tree structure, this separates by leaf: Σⱼ [G_j wⱼ + ½(H_j + λ)wⱼ²] + γT. So:

- **optimal leaf weight:** wⱼ\* = −G_j / (H_j + λ);
- **optimal objective:** −½ Σⱼ G_j² / (H_j + λ) + γT;
- **split gain** (a leaf splitting into L and R): **Gain = ½ [G_L²/(H_L+λ) + G_R²/(H_R+λ) − (G_L+G_R)²/(H_L+H_R+λ)] − γ** (Chen & Guestrin 2016).

*Check against Level 3 (round 1, squared loss, λ = γ = 0).* gᵢ = −rᵢ and hᵢ = 1, so wⱼ\* = mean residual in the leaf. For "size ≤ 95", G_L = 180 (the negated residual sum −180) over 5 houses and G_R = −180 over 3, giving Gain = ½(180²/5 + 180²/3 − 0) = **8 640**. That is exactly half the SSE reduction 26 800 − 9 520 = 17 280, as it must be. Newton boosting and least-squares boosting coincide for squared loss. For logistic loss, hᵢ = pᵢ(1 − pᵢ) and the Newton step gives Friedman's leaf value Σr/Σp(1−p).

λ shrinks leaf weights (ridge on leaves). γ is a minimum gain to split (a pre-pruning threshold). min_child_weight bounds H_j from below, which prevents leaves with near-zero curvature, such as logistic points with p ≈ 0 or 1, from getting huge weights.

## 4. Convergence and the role of shrinkage

**Training risk.** For convex L with Lipschitz gradient and a base class closed under negation, stagewise boosting with small enough steps decreases R monotonically. R(F_m) converges to inf over the span of 𝓗 of R (Zhang & Yu 2005; Mason et al. 1999 for AnyBoost). Rates depend on the loss and on how well 𝓗 aligns with the gradient. Freund, Grigas & Mazumder (2017) show that least-squares boosting is a subgradient method on a dual problem and give explicit iteration bounds.

**L2Boosting with linear smoothers** (Bühlmann & Yu 2003) gives an exact picture. If each round fits residuals with a fixed linear smoother S (symmetric, eigenvalues μₖ ∈ [0, 1]), then

**F̂_m = [I − (I − νS)ᵐ] y.**

Each eigen-component of y is kept with factor 1 − (1 − νμₖ)ᵐ. So:

- **bias decays exponentially in m**;
- **variance grows**, but slowly;
- **early stopping is spectral regularization**, like Landweber iteration or gradient flow on least squares.

Trees aren't linear smoothers (their partitions depend on the data), but this explains the Level 3 curves qualitatively: small ν makes the factor change slowly, so the stopping time is less critical.

**Shrinkage ↔ the lasso.** As ν → 0, forward stagewise fitting over a fixed dictionary traces a path closely related to the ℓ₁-regularized (lasso) path. It is identical when coefficient paths are monotone (Efron, Hastie, Johnstone & Tibshirani 2004; Hastie, Taylor, Tibshirani & Walther 2007). For classification, Rosset, Zhu & Hastie (2004) show that ε-boosting with exponential or logistic loss approaches an ℓ₁-margin-maximizing separator. That explains why **small ν + early stopping ≈ ℓ₁-type regularization** over tree "features".

## 5. Statistical guarantees

- **Consistency with early stopping.** Zhang & Yu (2005) prove consistency of boosting with early stopping for general convex losses under conditions on M(n) and the base class. Bartlett & Traskin (2007) show that AdaBoost stopped after n^{1−ε} rounds is consistent.
- **High-dimensional linear models.** Componentwise L2Boosting is consistent for sparse high-dimensional linear regression when p grows faster than n (Bühlmann 2006).
- **Why trees of small depth?** A depth-d tree models interactions of order ≤ d. If the true function's ANOVA decomposition has low-order interactions, shallow trees remove a large source of variance at little bias cost. Friedman recommends J ≈ 4–8 leaves.
- **What's not guaranteed.** There is no optimal M independent of the data, and no global optimality of the tree sequence. Finite-sample guarantees for adaptive CART-based boosting remain weak (Level 6).

## 6. Design paradigm: greedy stagewise approximation

Gradient boosting is a **greedy algorithm in an infinite-dimensional dictionary**. The same template covers matching pursuit (signal processing), forward stagewise regression (statistics), Frank–Wolfe/conditional gradient (optimization, when the step is constrained to a convex hull), and coordinate descent over all trees. Its power comes from three regularizers acting together: **shrinkage** ν, **early stopping** M and **base-learner capacity** (J, λ, γ, min_child_weight), plus **subsampling** of rows and columns (Friedman 2002).

## 7. Edge cases

- **Heavy-tailed noise and outliers.** Squared loss gives an outlier unbounded influence; Level 3's single typo captured five stumps. Use Huber, absolute or quantile loss. Their pseudo-residuals are bounded.
- **Multiclass.** With K classes, fit K trees per round, one per class score, on softmax gradients yᵢₖ − pᵢₖ. The cost is K times binary.
- **Class imbalance.** Gradients from the majority class dominate. Use class weights (e.g. `scale_pos_weight`), focal-type losses, or evaluate with appropriate metrics instead of accuracy.
- **Categorical features and target leakage.** Target statistics such as mean-y encodings computed on the same rows leak labels. CatBoost's **ordered target statistics** and **ordered boosting** (Prokhorenkova et al. 2018) compute every statistic and gradient from a prefix of a random permutation, which removes this "prediction shift".
- **Missing values.** XGBoost's sparsity-aware split finding learns a **default direction** for missing entries at each split. LightGBM and scikit-learn's HGB do the same.
- **Monotonicity.** Monotone constraints are enforced at split time by restricting child-weight ordering. They are useful in credit and pricing models where regulation or common sense demands them.
- **Extrapolation.** Outside the training range of x, each tree is constant, so F is constant too. Detrend or use a linear base learner / linear leaves for trending targets.
- **Learning to rank.** LambdaMART (Burges 2010) defines pseudo-gradients λᵢ = Σⱼ λᵢⱼ from pairwise RankNet gradients scaled by |ΔNDCG| of swapping i and j. These are not gradients of any single smooth objective, but they work as boosting targets. *(LambdaLoss, Wang et al. 2018, gives a probabilistic justification.)*

## 8. Practical optimizations

- **Histogram split finding.** Pre-bin each feature into ≤ 256 quantile bins. Node histograms of (G, H) per bin make split search O(bins) per feature. The **subtraction trick** computes the larger child's histogram as parent − smaller child.
- **Weighted quantile sketch** (XGBoost) gives approximate split proposals with hessian-weighted quantiles for distributed data.
- **GOSS** (LightGBM): keep the top a·n rows by |g|, sample b·n of the rest, and up-weight those by (1 − a)/b. Most of the gradient information is kept at a fraction of the rows.
- **Exclusive feature bundling** (LightGBM) merges mutually exclusive sparse features, such as one-hot columns, into one histogram.
- **Growth policy.** Leaf-wise (best-first, LightGBM) reaches lower loss for a given number of leaves but overfits small data without a depth cap. Depth-wise is XGBoost's default. Oblivious (symmetric) trees, as in CatBoost, use one split per level, which is fast and regularizing at inference.
- **Systems:** column-block layout and cache-aware prefetching, GPU histogram kernels, and distributed allreduce of histograms.

## 9. One Newton-boosting round

```mermaid
flowchart TD
    A["Current scores F_(m−1)(x_i)"] --> B["Per-row g_i = ∂L/∂F, h_i = ∂²L/∂F²"]
    B --> C["Optional: row subsample / GOSS, column subsample"]
    C --> D["Root node: histograms of (G, H) per feature bin"]
    D --> E["For each candidate split: Gain = ½[G_L²/(H_L+λ) + G_R²/(H_R+λ) − G²/(H+λ)] − γ"]
    E --> F{"Best gain > 0 and depth / leaf limits allow?"}
    F -- yes --> G["Split; smaller child's histogram built, larger = parent − smaller"]
    G --> E
    F -- no --> H["Leaf weight w = −G/(H+λ)"]
    H --> I["F_m = F_(m−1) + ν × tree"]
    I --> J["Evaluate validation metric; early-stop check"]
```

## 10. Annotated pseudocode: histogram Newton boosting

```
NewtonBoost(X ∈ ℝⁿˣᵖ, y, L, M, ν, λ, γ, max_leaves, n_bins = 256):
    bins ← quantile-bin each column of X into ≤ n_bins       # once, O(np log n)
    F ← argmin_c Σ L(y_i, c) for all i                        # base score
    for m = 1 … M:
        g_i ← L′(y_i, F_i);  h_i ← L″(y_i, F_i)              # O(n); squared loss: g = F − y, h = 1
        tree ← single leaf containing all rows
        while tree has < max_leaves leaves:
            for each expandable leaf ℓ (best-first):
                Hist_ℓ[f][b] ← (Σ g, Σ h) over rows of ℓ in bin b of feature f
                                 # build for the smaller sibling; the larger = parent − smaller
                best_ℓ ← max over f, b of Gain(prefix sums up to b | remainder) − γ
            ℓ* ← leaf with largest best_ℓ;  if best_ℓ* ≤ 0: break   # γ acts as pre-pruning
            split ℓ* at its best (f, b), sending missing values in the learned default direction
        for each leaf j: w_j ← −G_j / (H_j + λ)               # Newton step, ridge-shrunk
        F_i ← F_i + ν · w_{leaf(x_i)}                         # shrinkage
        if no validation improvement for `patience` rounds: break
    return base score, trees, ν
```

## 11. Complexity derivation

- **Binning:** O(np log n) once.
- **Per round:** gradients O(n). Histograms O(n·p) per tree level for depth-wise growth. With the subtraction trick, each row is re-binned only when it lands in the *smaller* child, which happens at most min(depth, log₂ n) times, so a tree costs O(n·p·min(depth, log n)). Split scans cost O(p · n_bins) per leaf. Prediction updates cost O(n · depth).
- **Total:** O(M · n · p · depth + M · J · p · n_bins). Without histograms, exact presorted search is O(M · n · p · depth) with a larger constant plus O(np log n) presorting.
- **Inference:** O(M · depth) per row, or O(M · K · depth) for K classes.

## 12. Synthesis

Gradient boosting is greedy functional gradient (or Newton) descent: project the loss gradient onto a tree, re-optimize leaf values, take a shrunken step and repeat. Its statistical behaviour is controlled by early stopping and shrinkage, which together act like ℓ₁/spectral regularization, by tree size, which sets interaction order, and by subsampling. Second-order leaf weights −G/(H+λ) and histogram gain computation turn it into the engine of XGBoost, LightGBM and CatBoost, whose differences are mostly engineering choices: growth policy, sampling, categorical handling and tree shape.
