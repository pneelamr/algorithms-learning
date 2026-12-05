# Shapley additive explanations (SHAP) — Level 4: Undergraduate CS

> **Example problems:** Explaining a credit-approval decision, Debugging a medical risk model, Global feature importance for any model  ·  **Type:** Model explanation — feature attribution (post hoc)  ·  **Guarantee:** The unique additive attribution satisfying local accuracy, missingness and consistency (Shapley axioms); exact cost exponential in the number of features, polynomial for trees (TreeSHAP)
> **Used for:** Explaining an individual prediction by splitting it fairly among the input features
> **Level 4 of 6** — undergrad: precise statement, value functions, the four main estimators with pseudocode, Big-O, properties, Python, mermaid. See sibling files for other levels.

---

## Problem statement

**Given:**

- a trained model f: 𝒳 → ℝ over M features (for classifiers, usually the log-odds or the probability of one class);
- an instance x ∈ 𝒳 to explain;
- a reference distribution 𝒟 over 𝒳, in practice a **background sample** b⁽¹⁾, …, b⁽ᴿ⁾.

**Find:** attributions φ₀, φ₁, …, φ_M such that

**f(x) = φ₀ + Σᵢ φᵢ**, with φ₀ = E_{𝒟}[f(X)],

where φᵢ is "the contribution of feature i to moving f from its expected value to f(x)". Lundberg & Lee (2017) call any explanation of this form an **additive feature attribution**. LIME, DeepLIFT, layer-wise relevance propagation and classic Shapley regression values all fit it.

## The game and the Shapley value

Turn the explanation into a cooperative game with the features as players. A **value function** v: 2^{1..M} → ℝ says what the model predicts when only the features in S are "known". Then

**φᵢ = Σ_{S ⊆ {1..M}∖{i}} [ |S|! (M − |S| − 1)! / M! ] · ( v(S ∪ {i}) − v(S) )**

Equivalently, φᵢ = E_π[ v(Pre_π(i) ∪ {i}) − v(Pre_π(i)) ], where π is a uniformly random ordering of the features and Pre_π(i) is the set of features before i. That's Level 3's "average over arrival orders". The weight |S|!(M−|S|−1)!/M! is exactly the probability that the features before i in a random order are precisely S.

**Three standard choices of v.** These are the source of most disagreements between SHAP tools:

| Name | v(S) | Notes |
|---|---|---|
| Baseline | f(x_S, b_S̄) for one reference point b | Level 3's first example |
| **Interventional** (marginal) | E_{b ∼ 𝒟}[ f(x_S, b_S̄) ] | average of baseline SHAP over the background; ignores feature correlations; "true to the model" |
| **Observational** (conditional) | E[ f(X) \| X_S = x_S ] | respects correlations; "true to the data"; hard to estimate |

KernelSHAP and interventional TreeSHAP compute the interventional version. TreeSHAP's default without a background dataset ("tree path dependent") approximates the conditional one using the training counts stored in the tree.

## Properties (Lundberg & Lee 2017, Theorem 1)

For a fixed v, the Shapley value is the **only** attribution satisfying:

1. **Local accuracy:** f(x) = φ₀ + Σ φᵢ.
2. **Missingness:** a feature that is "missing" (in their binary encoding) gets φᵢ = 0. Equivalently, a feature whose marginal contribution is always 0 gets 0.
3. **Consistency:** if a model changes so that feature i's marginal contribution never decreases, for every S, then φᵢ doesn't decrease.

Property 3 is Young's (1985) *strong monotonicity*, which together with efficiency and symmetry characterizes the Shapley value. Popular alternatives violate it. Tree "gain" importance and split counts, for instance, can rank a feature *lower* after a model change that makes it matter more (Lundberg, Erion & Lee 2018).

## Algorithms

### 1. Exact enumeration

```
EXACT-SHAP(f, x, background B, M):
    for S in all 2^M subsets:                       # cache v(S) once per subset
        v[S] ← mean over b ∈ B of f(x_S, b_S̄)        # interventional value
    for i in 1..M:
        φ_i ← Σ_{S ∌ i} |S|!(M−|S|−1)!/M! · (v[S ∪ {i}] − v[S])
    return φ_0 = v[∅], φ
```

### 2. Permutation sampling (Castro, Gómez & Tejada 2009)

```
PERMUTATION-SHAP(f, x, B, M, T):
    φ ← 0⃗
    repeat T times:
        π ← random ordering of 1..M;  b ← random row of B
        z ← b;  prev ← f(z)
        for i in π:                                  # walk from b to x one feature at a time
            z_i ← x_i;  cur ← f(z)
            φ_i ← φ_i + (cur − prev);  prev ← cur
    return φ / T                                     # unbiased; each pass sums to f(x) − f(b) exactly
```

Each pass costs M + 1 model calls and satisfies local accuracy exactly (relative to its b). Pairing each π with its reverse (antithetic sampling) reduces variance.

### 3. KernelSHAP: Shapley values as weighted least squares

Lundberg & Lee show that the Shapley values solve

min over φ of Σ_{S} π(S) · ( v(S) − φ₀ − Σ_{i∈S} φᵢ )²,  with **π(S) = (M − 1) / [ C(M, |S|) · |S| · (M − |S|) ]**,

where the empty and full sets get infinite weight, i.e. they are enforced as constraints: φ₀ = v(∅) and Σφᵢ = v(full) − v(∅).

```
KERNEL-SHAP(f, x, B, M, n_samples):
    sample coalitions S_1..S_n with probability ∝ π(S) (|S| ∉ {0, M}),
        or enumerate the small and large sizes exhaustively first
    for each S_k: y_k ← mean over b ∈ B of f(x_{S_k}, b_{S̄_k})
    solve the weighted least-squares problem above,
        with Σ φ_i = f(x) − E[f] imposed by eliminating one variable
    return φ
```

**Check on Level 3** (M = 3, single reference): the six proper coalitions all get weight π = 1/3. Solving the constrained regression gives φ = (22.5, 15, −12), identical to the permutation average. With every coalition enumerated, KernelSHAP is exact; its approximation comes only from sampling coalitions when M is large.

### 4. Model-specific exact methods

- **Linear models:** interventional SHAP is φᵢ = wᵢ (xᵢ − E[Xᵢ]), whatever the feature correlations. The conditional version agrees only when features are independent. Level 3's linear terms are exactly this: 0.6 × (75 − 50) = 15.
- **TreeSHAP** (Lundberg, Erion et al. 2020): exact SHAP values for trees and tree ensembles in **O(T · L · D²)**, where T is the number of trees, L the maximum number of leaves and D the maximum depth. It works by pushing, along each root-to-leaf path, the proportion of all subsets that reach that leaf. Interventional TreeSHAP costs O(T · L · R) for R background rows.
- **Deep models:** DeepSHAP (DeepLIFT-style backpropagation of attributions with a background) and GradientExplainer (expected gradients) are fast approximations, not exact Shapley values.

## Complexity

| Method | Model evaluations or time | Exact? |
|---|---|---|
| Exact enumeration | 2^M · R calls | yes |
| Permutation sampling | T · (M + 1) calls | unbiased estimate |
| KernelSHAP | n · R calls + O(n M² + M³) regression | consistent estimate; exact if all 2^M coalitions are used |
| LinearSHAP | O(M) | yes (interventional; conditional only if features are independent) |
| TreeSHAP | O(T L D²) per explained row | yes, for its value function |
| Global importance | (per-row cost) × N rows | aggregates |

M = 30 already means 2³⁰ ≈ 1.07 × 10⁹ coalitions. For black-box models, sampling is mandatory beyond about 15–20 features.

## From local to global

- **Global importance:** Iᵢ = (1/N) Σₙ |φᵢ(xₙ)|, the mean absolute SHAP value. Unlike permutation importance, it comes with per-row explanations for free.
- **Summary ("beeswarm") plot:** one dot per row and feature, at position φᵢ, coloured by feature value. It shows the direction as well as the size of each effect.
- **Dependence plot:** φᵢ(xₙ) against xₙᵢ. Vertical spread at a fixed xᵢ reveals interactions.
- **Interaction values:** TreeSHAP computes a full M × M matrix per row, with main effects on the diagonal (Level 5).

## In Python

```python
import shap, xgboost

model = xgboost.XGBClassifier(n_estimators=300, max_depth=4).fit(X_train, y_train)  # credit default model

background = X_train.sample(200, random_state=0)          # the reference distribution
explainer = shap.TreeExplainer(model, data=background)     # with data: interventional TreeSHAP
sv = explainer(X_test)                                     # Explanation object: .values, .base_values, .data

shap.plots.waterfall(sv[0])    # one applicant: E[f] → +/− each feature → f(x), in log-odds
shap.plots.beeswarm(sv)        # global view across the test set
```

**Library facts** (checked against shap's source and PyPI, December 2026):

- `TreeExplainer(model, data=None, model_output="raw", feature_perturbation="auto")`. "auto" (added in 0.47, released 2025-03-05) uses interventional SHAP when `data` is given and "tree_path_dependent" otherwise.
- `KernelExplainer(f, background, link="logit")` explains any function.
- The package has been on PyPI since version 0.1 (December 2016); 0.54.1 was released 2026-10-16.
- XGBoost's `Booster.predict(..., pred_contribs=True)` and LightGBM's `predict(..., pred_contrib=True)` return TreeSHAP values natively.

Note that `model_output="raw"` explains the **margin** (log-odds) for XGBoost classifiers. `model_output="probability"` is supported only with `feature_perturbation="interventional"`.

## Control flow

```mermaid
flowchart TD
    A["Model f, instance x, background sample B"] --> B{"What kind of model?"}
    B -->|"tree ensemble"| C["TreeSHAP: exact, O(T·L·D²)"]
    B -->|"linear"| D["LinearSHAP: φi = wi (xi − mean of Xi)"]
    B -->|"neural network"| E["DeepSHAP or expected gradients (approximate)"]
    B -->|"anything else"| F{"M ≤ about 15?"}
    F -- yes --> G["Exact enumeration of 2^M coalitions"]
    F -- no --> H["KernelSHAP or permutation sampling (estimate)"]
    C --> I["φ0 = E[f], φ1..φM with φ0 + Σ φi = f(x)"]
    D --> I
    E --> I
    G --> I
    H --> I
    I --> J["Local: waterfall plot. Global: mean |φ| and beeswarm over many rows"]
```

## Where it sits

- **Decision trees, random forest, gradient boosting, LightGBM, CatBoost** (this registry): TreeSHAP makes exact explanations cheap, and it's the main reason SHAP became standard for tabular boosting. LightGBM, XGBoost and CatBoost compute it natively.
- **Logistic regression:** in log-odds, interventional SHAP reduces to wᵢ(xᵢ − x̄ᵢ). Coefficients alone don't tell you that, because they ignore where the applicant sits relative to the average.
- **Multilayer perceptron, Transformer, BERT:** gradient- or propagation-based approximations, or KernelSHAP on token or feature groups.
- **k-nearest neighbors, SVMs:** model-agnostic KernelSHAP or permutation SHAP.
- **Shapley values elsewhere:** data valuation (which *training points* matter) uses the same formula with training examples as the players (Level 6).

## One-line summary

SHAP explains f(x) as E[f] plus one Shapley value per feature: the average marginal contribution of that feature over all orderings, under a chosen value function (baseline, interventional or conditional). It is the unique attribution with local accuracy, missingness and consistency, exact in O(2^M) model calls in general, in O(T·L·D²) for trees and in O(M) for linear models, and estimated by sampling (permutations, KernelSHAP) otherwise.
