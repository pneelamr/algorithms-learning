# LightGBM — Level 4: Undergraduate CS

> **Example problems:** Click-through-rate prediction for ads, Credit default prediction, Learning to rank for search  ·  **Type:** Supervised — gradient-boosted decision trees (histogram-based)  ·  **Guarantee:** Stagewise greedy boosting, no global optimum; histogram split finding costs O(#bins·d) per node instead of O(n·d); GOSS sampling comes with an approximation-error bound (Ke et al. 2017)
> **Used for:** Fast, memory-efficient gradient boosting on large tabular datasets
> **Level 4 of 6** — undergrad: precise statement, the Newton split gain, histogram + leaf-wise + GOSS + EFB pseudocode, Big-O, Python, mermaid. See sibling files for other levels.

---

## Problem statement

Input: n training rows (xᵢ, yᵢ) with xᵢ ∈ ℝᵈ (numeric, categorical or missing entries), a twice-differentiable loss ℓ(y, F) (log-loss for CTR, squared error, LambdaRank for ranking…), a number of rounds T, a leaf budget L, a learning rate η and an L2 penalty λ ≥ 0.

Output: an additive model

**F(x) = F₀ + η Σₜ fₜ(x)**,

where each fₜ is a regression tree with at most L leaves, fₜ(x) = w_{q(x)}, q mapping x to a leaf index and w the leaf values.

LightGBM is gradient boosting (see the *Gradient boosting* entry) with four engineering ideas from Ke et al. (2017):

1. **Histogram-based split finding:** pre-bin every feature into ≤ B bins (default 255) and search splits over bin boundaries.
2. **Leaf-wise (best-first) growth** with a leaf budget, instead of level-wise growth.
3. **GOSS** (Gradient-based One-Side Sampling): train each tree on all large-gradient rows plus a reweighted sample of the rest.
4. **EFB** (Exclusive Feature Bundling): merge sparse features that are (almost) never non-zero together into one column.

## The per-round objective and the split gain

At round t, with current scores Fᵢ, take a second-order Taylor expansion of the loss around Fᵢ:

gᵢ = ∂ℓ(yᵢ, F)/∂F, hᵢ = ∂²ℓ(yᵢ, F)/∂F² (at F = Fᵢ)

Σᵢ ℓ(yᵢ, Fᵢ + f(xᵢ)) ≈ const + Σᵢ [gᵢ f(xᵢ) + ½ hᵢ f(xᵢ)²] + ½ λ Σⱼ wⱼ².

For a fixed tree shape, leaf j holds rows Iⱼ with Gⱼ = Σ_{i∈Iⱼ} gᵢ and Hⱼ = Σ_{i∈Iⱼ} hᵢ. The objective separates per leaf as Gⱼwⱼ + ½(Hⱼ + λ)wⱼ², minimized at

**wⱼ* = −Gⱼ / (Hⱼ + λ)**, with value −½ Gⱼ² / (Hⱼ + λ).

So splitting a leaf (G, H) into (G_L, H_L) and (G_R, H_R) reduces the objective by ½ × gain, where LightGBM's **gain** is

**gain = G_L²/(H_L + λ) + G_R²/(H_R + λ) − G²/(H + λ)**

(XGBoost writes the same quantity with the ½ and a per-leaf penalty γ). For log-loss, gᵢ = pᵢ − yᵢ and hᵢ = pᵢ(1 − pᵢ); for squared error, gᵢ = Fᵢ − yᵢ and hᵢ = 1, which recovers residual fitting.

The crucial observation: the gain depends on the rows only through **sums of g and h on each side**. Any data structure that delivers those sums quickly is enough; that's what the histogram is.

## Pseudocode

```
LightGBM-Train(X ∈ ℝⁿˣᵈ, y, ℓ, T, L, η, B, λ, min_leaf, GOSS(a, b)?, EFB?):
    columns ← EFB(X) if enabled else the d features        # d' ≤ d columns
    edges   ← per column, ≤ B bin boundaries from a sample of values
    Xb      ← bin index of every entry                        # n × d' small ints, built once
    F       ← F₀ = argmin_c Σᵢ ℓ(yᵢ, c)                       # e.g. log-odds of the base rate
    for t = 1..T:
        gᵢ, hᵢ ← first and second derivatives of ℓ at Fᵢ       # O(n)
        (S, ωᵢ) ← GOSS(g, a, b) if enabled else (all rows, ωᵢ = 1)
        tree ← GrowLeafWise(Xb, S, ω·g, ω·h, L, λ, min_leaf)
        F ← F + η · tree(X)
        if the validation loss hasn't improved for k rounds: break   # early stopping
    return F₀ and the trees

GrowLeafWise(Xb, S, g, h, L, λ, min_leaf):
    hist[root] ← BuildHistogram(S)                             # O(|S| · d')
    best[root] ← FindBestSplit(hist[root])
    leaves ← {root}
    while |leaves| < L:
        j ← the leaf in leaves with the largest best[j].gain
        if best[j].gain ≤ 0: break
        (small, big) ← the children of j, ordered by row count
        hist[small] ← BuildHistogram(rows of small)            # O(|small| · d')
        hist[big]   ← hist[j] − hist[small]                    # O(B · d'): subtraction trick
        best[small], best[big] ← FindBestSplit on each
        replace j by small and big in leaves
    for each leaf j: wⱼ ← −Gⱼ / (Hⱼ + λ)
    return the tree

BuildHistogram(rows):
    for each column c, for each bin b: (G, H, count)[c][b] ← 0
    for i in rows, for each column c:
        b ← Xb[i, c];  G[c][b] += gᵢ;  H[c][b] += hᵢ;  count[c][b] += 1

FindBestSplit(hist):
    for each column c:
        scan bins left to right, keeping running sums (G_L, H_L, n_L)
        skip boundaries where either side has < min_leaf rows or too little hessian
        score each boundary with gain; missing values are tried on both sides
    return the best (column, boundary, default direction, gain)

GOSS(g, a, b):                                                 # a = top_rate, b = other_rate
    A ← the ⌊a·n⌋ rows with largest |gᵢ|
    R ← ⌊b·n⌋ rows sampled uniformly from the rest
    ωᵢ ← 1 on A,  (1 − a)/b on R                               # rescales R to stand for all small rows
    return (A ∪ R, ω)
```

**EFB** in one paragraph: build a graph with one vertex per feature and an edge weighted by how often two features are non-zero on the same row (a *conflict*). Sort features by degree, and greedily add each to the first bundle whose total conflicts stay under a threshold γ·n, otherwise open a new bundle. Merge a bundle into one column by giving each member its own range of bins (add an offset), so a split on the bundle still recovers the original feature's thresholds.

## Complexity

Let n be the rows, d the features, d' the columns after bundling, B the bins, L the leaves, and s = (a + b)·n the rows kept by GOSS.

| Step | Pre-sorted GBDT (classic) | LightGBM |
|---|---|---|
| Preprocessing | sort every feature: O(n·d·log n) | find bin edges on a sample, then bin all values: O(n·d) |
| Histogram / statistics per node | — | O(rows in node · d'), only for the smaller child |
| Split search per node | O(rows in node · d) (scan sorted values) | O(B · d') (scan bins) |
| Rows used per tree | n | s with GOSS (e.g. 0.3 n with defaults 0.2 + 0.1) |
| Data memory | values + sorted indices, ~8 bytes per entry or more | one bin index per entry: 1 byte when B ≤ 256 |

Per tree, the dominant term is histogram building, about O(s · d' · depth) in the worst case, reduced by the subtraction trick (each row is in a "smaller child" at most log₂ n times). Split search adds O(L · B · d'), which is independent of n. Prediction for one row costs O(depth) per tree, O(T · depth) in total.

## Correctness intuition and guarantees

- **Each tree decreases a local model of the loss.** With hᵢ > 0 and λ ≥ 0, the leaf values are the exact minimizers of the second-order model, and every accepted split has positive gain. Whether the *true* loss falls depends on the step size η: small η keeps the Taylor model accurate.
- **Histograms are exact for binned data.** Given the bins, the histogram scan finds the best boundary exactly; the approximation lies only in restricting thresholds to bin edges.
- **Subtraction is exact.** Sums are additive, so parent − child equals the other child's histogram (up to floating-point rounding).
- **GOSS is unbiased-ish, not exact.** The reweighting makes the sampled gradient sums unbiased estimates of the small-gradient rows' sums. Ke et al. prove the estimated variance gain is close to the full-data gain with high probability, with error shrinking as the leaf sizes grow (Level 5).
- **EFB is exact when bundled features never conflict**, and approximate with a small conflict rate.
- **Terminates:** at most T rounds, each tree at most L − 1 splits.
- **No global optimum.** Boosting is greedy and stagewise; each tree is grown greedily too. The guarantee is "fast and nearly as accurate as exact greedy GBDT", not optimality.

## Leaf-wise vs level-wise

| | Level-wise (depth-wise) | Leaf-wise (LightGBM) |
|---|---|---|
| Grows | every leaf at the current depth | only the leaf with the largest gain |
| Same number of leaves | balanced tree | deeper, lopsided tree with lower training loss |
| Risk | wastes splits on leaves with little gain | overfits small data; limit `num_leaves`, `min_data_in_leaf`, `max_depth` |
| Knob | `max_depth` | `num_leaves` (keep it below 2^max_depth if you set both) |

## In Python

```python
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss, roc_auc_score

# X: pandas DataFrame (position, hour, device as category dtype, past_clicks, ...); y: clicked 0/1
X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)

model = lgb.LGBMClassifier(
    n_estimators=5000, learning_rate=0.05,   # many small steps, stopped early
    num_leaves=31, min_child_samples=20,     # leaf budget and minimum leaf size
    reg_lambda=1.0, max_bin=255,
    data_sample_strategy="goss",             # optional: GOSS (lightgbm >= 4.0)
)
model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric="binary_logloss",
          callbacks=[lgb.early_stopping(100), lgb.log_evaluation(200)])

p = model.predict_proba(X_va)[:, 1]
print(model.best_iteration_, log_loss(y_va, p), roc_auc_score(y_va, p))
contrib = model.predict(X_va, pred_contrib=True)   # per-feature SHAP values + bias column
```

Pandas `category` columns are split natively (no one-hot encoding needed). Missing values (NaN) are routed to whichever side of each split has the larger gain.

**Versions.** The LightGBM GitHub repository dates from August 2016; the first PyPI release was 2.0.2 (June 2017). Release 4.0.0 (July 2023) added `data_sample_strategy="goss"`, now the way to switch GOSS on (older code used `boosting="goss"`); added quantized-gradient training (`use_quantized_grad`); and removed the `early_stopping_rounds` argument of `fit()` in favour of the `lgb.early_stopping` callback. The latest release at the time of writing is 4.7.0 (July 2026).

## Control flow

```mermaid
flowchart TD
    A["Raw table: n rows × d features"] --> B["EFB: bundle sparse features that are rarely non-zero together"]
    B --> C["Bin every column once: at most max_bin bins"]
    C --> D["F0 = best constant, e.g. log-odds of the click rate"]
    D --> E["Round t: gradients g and hessians h for every row"]
    E --> F{"GOSS enabled?"}
    F -- yes --> G["Keep top a·n rows by gradient size, sample b·n of the rest, weight (1 − a)/b"]
    F -- no --> H["Use all rows with weight 1"]
    G --> I["Root histogram: per-bin sums of g, h and counts"]
    H --> I
    I --> J["Best split of each leaf by scanning bin boundaries"]
    J --> K{"Fewer than num_leaves leaves and best gain > 0?"}
    K -- yes --> L["Split the leaf with the largest gain; build the smaller child, subtract for the larger"]
    L --> J
    K -- no --> M["Leaf values −G/(H + λ); F = F + η · tree"]
    M --> N{"Validation loss still improving and t < T?"}
    N -- yes --> E
    N -- no --> O["Output: F0 plus the sum of trees"]
```

## Where it sits

- **Gradient boosting** (earlier in this registry) is the algorithm; LightGBM is a fast implementation with second-order (Newton) leaves, histograms and sampling.
- **XGBoost** (Chen & Guestrin 2016) introduced the regularized second-order objective and also has a histogram mode (`tree_method="hist"`) and a leaf-wise option (`grow_policy="lossguide"`). The gap between the two libraries has narrowed since 2017.
- **CatBoost** (next in this registry) changes how categorical features and gradients are estimated (ordered boosting) and uses symmetric trees.
- **Random forest:** LightGBM can also train one (`boosting="rf"`).
- **SHAP:** `pred_contrib=True` returns exact TreeSHAP attributions for every prediction.

## One-line summary

LightGBM is Newton-step gradient boosting whose trees are grown best-first from per-bin gradient histograms, with large-gradient-biased row sampling (GOSS) and sparse-feature bundling (EFB), so each node costs O(rows · features) to histogram and only O(bins · features) to search.
