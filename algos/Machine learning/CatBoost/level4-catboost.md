# CatBoost — Level 4: Undergraduate CS

> **Example problems:** Customer churn prediction with categorical features, Search ranking, Demand forecasting  ·  **Type:** Supervised — gradient-boosted decision trees (ordered boosting, categorical features)  ·  **Guarantee:** Stagewise greedy boosting, no global optimum; ordered boosting and ordered target statistics remove the prediction shift of plain target encoding (Prokhorenkova et al. 2018); symmetric (oblivious) trees predict in O(depth)
> **Used for:** Gradient boosting that handles categorical features natively without target leakage
> **Level 4 of 6** — undergrad: precise statement, ordered target statistics, oblivious trees, ordered vs plain boosting, pseudocode, Big-O, defaults, Python, mermaid. See sibling files for other levels.

---

## Problem statement

**Input:** training examples (xₖ, yₖ), k = 1..n. Each xₖ has numerical features and **categorical** features (values from a finite, possibly huge, unordered set). There is a differentiable loss L(y, s) on a raw score s; churn uses log-loss with s = log-odds.

**Output:** an additive model

F(x) = F⁰ + Σ_{t=1}^{T} α · hᵗ(x),

where each hᵗ is an **oblivious decision tree** of depth d, α is the learning rate, and F⁰ is a constant (or zero). The prediction is P(churn | x) = σ(F(x)).

**CatBoost** (Prokhorenkova, Gusev, Vorobev, Dorogush & Gulin 2018; open-sourced by Yandex in July 2017) is gradient boosting with three distinctive components:

1. **Ordered target statistics** encode categorical features (and their combinations) as numbers without using each row's own label.
2. **Ordered boosting** computes each row's gradient with a model that has not seen that row (in `Ordered` mode).
3. **Oblivious (symmetric) trees** use the same (feature, threshold) test for every node of a level.

## Component 1 — Ordered target statistics

For a categorical feature i and a random permutation σ of the rows, row k is encoded as

x̂ₖⁱ = ( Σ_{j: σ(j) < σ(k), xⱼⁱ = xₖⁱ} yⱼ + a·p ) / ( |{j: σ(j) < σ(k), xⱼⁱ = xₖⁱ}| + a ),

with prior p and prior weight a > 0. CatBoost's documentation writes the classification version as (countInClass + prior) / (totalCount + 1). The library computes several such statistics per feature (different priors, and a label-free frequency "Counter"). Features with at most `one_hot_max_size` distinct values are one-hot encoded instead.

**At prediction time**, the statistic for a value uses all n training rows. An unseen value gets the prior.

**Why order.** Greedy TS (all rows) and leave-one-out TS both let yₖ influence x̂ₖ. A tree then learns a relationship between x̂ and y that does not hold on test rows (Level 3: a unique coupon code becomes a "perfect" feature under greedy TS; leave-one-out separates labels within every category). Ordered TS satisfies the key property: **x̂ₖ is computed from other rows' labels only**, so its relationship to yₖ mirrors a test row's.

**Combinations.** When the tree already splits on categorical features (or their combinations), CatBoost greedily forms new combinations of those with every other categorical feature, for example "Monthly ∧ electronic check", and encodes each combination with its own ordered TS. `max_ctr_complexity` caps how many features one combination may contain.

## Component 2 — Oblivious trees

A depth-d oblivious tree is defined by d tests (f₁, b₁), …, (f_d, b_d) and a table of 2ᵈ leaf values:

leaf(x) = Σ_{l=1}^{d} 2^{l−1} · 𝟙[x_{f_l} > b_l], h(x) = w[leaf(x)].

Numerical features are first **quantized** into at most `border_count` bins (254 on CPU), so each test is "bin index > b". Tree growing is **level-wise and greedy**: at level l, choose the single (feature, border) pair that maximizes the split score summed over all 2^{l−1} current leaves.

**Leaf values** are set by a gradient or Newton step. For log-loss, CatBoost's default is Newton: w_leaf ≈ Σ gᵢ / (Σ hᵢ + λ), with gᵢ the negative gradient, hᵢ the second derivative and λ = `l2_leaf_reg` (default 3). The library rescales λ internally, so treat the formula as the textbook form.

## Component 3 — Ordered vs plain boosting

- **Plain:** gradients gᵢ = −∂L(yᵢ, s)/∂s at s = F^{t−1}(xᵢ), the standard GBDT procedure.
- **Ordered:** maintain **supporting models** M_j trained on the first j rows of a permutation σ. Row i's gradient uses M_{σ(i)−1}, so F's knowledge of yᵢ never contaminates the residual that the next tree fits.

Ordered TS and ordered residuals are computed along the same permutation. The paper samples s permutations for split evaluation and one more for the final leaf values. It keeps only log-spaced supporting models (j = 1, 2, 4, 8, …), which keeps the cost within a constant factor of plain boosting.

## Pseudocode

```
CatBoost(D = {(xₖ, yₖ)}, T trees, depth d, rate α, permutations s, mode ∈ {Plain, Ordered}):
    quantize numerical features into ≤ border_count bins          # once, O(n·m_num·log n)
    draw permutations σ₀, σ₁, …, σ_s of {1..n}
    F ← F⁰ (constant, e.g. log-odds of the base rate)
    for t = 1..T:
        r ← random index in 1..s
        compute ordered TS (and combination TS) for all categorical features along σ_r
        if mode = Ordered:
            gᵢ ← −∂L(yᵢ, M_{r, σ_r(i)−1}(xᵢ))                    # model that hasn't seen row i
        else:
            gᵢ ← −∂L(yᵢ, F(xᵢ))
        tree ← empty;  leaves ← {all rows}
        for level = 1..d:
            for each candidate (feature f, border b), including new categorical combinations:
                score(f, b) ← Σ over current leaves of the gain from splitting that leaf by (f, b)
            (f*, b*) ← argmax score;  add test (f*, b*) to tree;  split every leaf by it
        leaf values w ← Newton/gradient step on rows grouped by leaf, using σ₀
        F ← F + α · tree
        if mode = Ordered: update supporting models M_{r', j} with the same tree structure,
                           leaf values from rows that precede j in σ_{r'}
        if validation loss hasn't improved for `early_stopping_rounds`: stop
    return F

Predict(x):  s ← F⁰ + α · Σₜ wₜ[ Σₗ 2^{l−1}·𝟙[x_{f_l} > b_l] ]   (TS of x from all training rows)
```

## Complexity

n = rows, m = features after encoding, d = depth, B = bins per feature, T = trees, s = permutations.

| Phase | Time | Memory |
|---|---|---|
| Quantization | O(n·m·log n) once | O(n·m) bytes (bin indices) |
| Ordered TS per tree | O(n) per categorical feature or combination | O(n) per statistic |
| Gradients | Plain O(n); Ordered O(n) times a constant (log-spaced supporting models) | O(s·n) for Ordered supporting predictions (log-spaced models cover ≈ 4n rows per permutation), O(n) for Plain |
| Split search per tree | O(d·n·m) histogram building + O(2ᵈ·m·B) scanning | O(2ᵈ·m·B) |
| Leaf values | O(n) | O(2ᵈ) |
| **Training total** | **O(T·(d·n·m + 2ᵈ·m·B))** | |
| Prediction (one row) | **O(T·d)** comparisons + T table lookups | model O(T·(d + 2ᵈ)) |

Oblivious trees make prediction branch-free: the d comparisons form a bit-vector index, so many rows can be scored at once with vector instructions.

## Correctness intuition

- **No row's label leaks into its own feature** (ordered TS), and **no row's label leaks into its own residual** (ordered boosting). Split choices and step sizes are therefore based on quantities whose train-time behaviour matches test time.
- **Stagewise greedy:** each tree is a greedy approximation to the steepest-descent direction in function space. There is no global optimum and no guarantee of finding the best ensemble, only monotone decrease of training loss for small enough steps.
- **Oblivious trees regularize:** a depth-d oblivious tree has d tests instead of up to 2ᵈ − 1, so it fits less noise per tree. Depth-wise or leaf-wise trees can be chosen (`grow_policy`), trading speed and regularity for flexibility.

## Defaults worth knowing

| Parameter | Default | Note |
|---|---|---|
| `iterations` | 1000 | Use early stopping on a validation set |
| `learning_rate` | chosen automatically | For Logloss, MultiClass and RMSE, from dataset size and iterations, unless you set leaf-estimation parameters |
| `depth` | 6 | 64 leaves per tree |
| `l2_leaf_reg` | 3 | L2 penalty on leaf values |
| `border_count` | 254 (CPU) | Bins per numerical feature |
| `one_hot_max_size` | 2 in common settings | Up to this many distinct values: one-hot instead of TS |
| `boosting_type` | Plain on CPU; Ordered on GPU for ≤ 50 000 rows (most losses) | Docs are inconsistent across pages; check `model.get_all_params()` |
| `leaf_estimation_method` | Newton for classification | Gradient for most regression losses |

## In Python

```python
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split

df = pd.read_csv("telco_churn.csv")                  # e.g. the IBM Telco sample: 7 043 customers
y = (df.pop("Churn") == "Yes").astype(int)
df = df.drop(columns=["customerID"])
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")  # blank strings → NaN
cat_cols = [c for c in df.columns if df[c].dtype == object]

X_tr, X_va, y_tr, y_va = train_test_split(df, y, test_size=0.2, stratify=y, random_state=0)
model = CatBoostClassifier(loss_function="Logloss", eval_metric="AUC",
                           boosting_type="Ordered",   # make the choice explicit
                           random_seed=0, verbose=0)
model.fit(Pool(X_tr, y_tr, cat_features=cat_cols),
          eval_set=Pool(X_va, y_va, cat_features=cat_cols),
          early_stopping_rounds=100)
print(model.get_best_score(), model.get_best_iteration())
print(model.get_feature_importance(prettified=True).head())
```

Categorical columns are passed as raw strings; no manual encoding is needed. `has_time=True` makes the permutation follow row order for time-ordered data. **Versions:** the first PyPI release (0.1.1) appeared in July 2017; 1.0.0 came out in October 2021, and the 1.2 series began in May 2023.

## Control flow

```mermaid
flowchart TD
    A["Training table: numerical + categorical columns, labels"] --> B["Quantize numerical features into ≤ 254 bins"]
    B --> C["Draw random permutations σ0 … σs"]
    C --> D["Next tree: pick a permutation σr"]
    D --> E["Ordered target statistics along σr for categories and combinations"]
    E --> F{"Boosting mode?"}
    F -- Ordered --> G["Gradients from supporting models that have not seen each row"]
    F -- Plain --> H["Gradients from the current model"]
    G --> I["Grow oblivious tree level by level: one best feature and border per level"]
    H --> I
    I --> J["Leaf values by Newton step with L2 penalty"]
    J --> K["F = F + learning rate × tree"]
    K --> L{"Validation loss still improving and trees left?"}
    L -- yes --> D
    L -- no --> M["Model: sum of oblivious trees + TS tables from all training rows"]
```

## Where it sits

- **Gradient boosting** (earlier in this registry) is the framework: CatBoost changes how features are encoded and how gradients are estimated, not the stagewise idea.
- **LightGBM** (the previous entry) optimizes speed with histograms, leaf-wise growth, GOSS and EFB, and handles categoricals by sorting categories by gradient statistics, which can overfit high-cardinality features. CatBoost spends compute on unbiasedness instead.
- **Decision trees (CART)** and **Random forest**: CatBoost's trees are a restricted (oblivious) form of CART-style trees.
- **Shapley additive explanations (SHAP)**: TreeSHAP gives exact feature attributions for CatBoost models, and the library exposes them via `get_feature_importance(pool, type="ShapValues")`.
- **Logistic regression** with one-hot categories is the usual churn baseline. CatBoost typically wins when categories have many levels or interact.

## One-line summary

CatBoost is gradient boosting with oblivious trees in which every label-dependent quantity (categorical encodings and boosting residuals) is computed from rows earlier in a random permutation, removing target leakage and prediction shift. It trains in O(T·(d·n·m + 2ᵈ·m·B)) and predicts in O(T·d) per row.
