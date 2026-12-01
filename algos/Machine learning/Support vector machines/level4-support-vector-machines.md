# Support vector machines — Level 4: Undergraduate CS

> **Example problems:** Text classification, Handwritten digit recognition, Protein / gene classification  ·  **Type:** Supervised — maximum-margin classification & regression (kernel)  ·  **Guarantee:** Convex quadratic program → global optimum; margin-based generalization bounds; O(n²)–O(n³) training for kernel SVMs
> **Used for:** Maximum-margin classification, nonlinear via kernels; strong on small-to-medium, high-dimensional data
> **Level 4 of 6** — undergrad: primal and dual QPs, hinge loss, KKT conditions, SMO and Pegasos pseudocode, Big-O, kernels, Python, mermaid. See sibling files for other levels.

---

## Problem statement

**Input:** n training pairs (xᵢ, yᵢ) with xᵢ ∈ ℝᵈ and yᵢ ∈ {−1, +1}, a regularization constant C > 0, and optionally a kernel K(x, z) = ⟨φ(x), φ(z)⟩ for some feature map φ.

**Output:** a classifier f(x) = sign(⟨w, φ(x)⟩ + b).

**Geometric margin.** For a hyperplane ⟨w, x⟩ + b = 0, point i sits at signed distance yᵢ(⟨w, xᵢ⟩ + b)/‖w‖. Rescaling (w, b) doesn't move the hyperplane, so fix the scale by requiring min_i yᵢ(⟨w, xᵢ⟩ + b) = 1. The margin is then 1/‖w‖ and the "road" is 2/‖w‖ wide.

**Hard-margin primal** (separable data):

minimize ½‖w‖²  subject to  yᵢ(⟨w, xᵢ⟩ + b) ≥ 1 for all i.

**Soft-margin primal** (Cortes & Vapnik 1995):

minimize ½‖w‖² + C Σᵢ ξᵢ  subject to  yᵢ(⟨w, xᵢ⟩ + b) ≥ 1 − ξᵢ, ξᵢ ≥ 0.

Eliminating ξ gives the equivalent **regularized hinge-loss** form:

minimize ½‖w‖² + C Σᵢ max(0, 1 − yᵢ f(xᵢ)), where f(x) = ⟨w, x⟩ + b.

**Dual** (the form solvers use, and the one that admits kernels):

maximize Σᵢ αᵢ − ½ Σᵢ Σⱼ αᵢαⱼyᵢyⱼK(xᵢ, xⱼ)  subject to  0 ≤ αᵢ ≤ C, Σᵢ αᵢyᵢ = 0.

At the optimum, w = Σᵢ αᵢyᵢφ(xᵢ) and f(x) = Σᵢ αᵢyᵢK(xᵢ, x) + b. The **support vectors** are the points with αᵢ > 0.

## Correctness intuition: convexity and KKT

- **One global optimum.** The primal objective is strictly convex in w and the constraints are linear, so the optimal w is unique and any local solver that reaches a KKT point has found it. (The bias b can be non-unique in degenerate soft-margin cases.)
- **KKT conditions** tie each αᵢ to where point i sits:

| αᵢ | Condition | Meaning |
|---|---|---|
| αᵢ = 0 | yᵢf(xᵢ) ≥ 1 | outside or on the road: irrelevant to the solution |
| 0 < αᵢ < C | yᵢf(xᵢ) = 1 | exactly on the road's edge (a "free" support vector, pins b) |
| αᵢ = C | yᵢf(xᵢ) ≤ 1 | inside the road or misclassified (ξᵢ > 0) |

- **Strong duality.** Primal optimum = dual optimum (Slater's condition holds), so the dual value certifies optimality.

**Check against Level 3.** The 8 emails give α = (0.5, 0, 0, 0, 0.4, 0, 0, 0.1). Σαᵢyᵢ = 0.5 − 0.4 − 0.1 = 0 ✓. w = Σαᵢyᵢxᵢ = (0.6, −0.8) ✓. The dual value is Σα − ½‖w‖² = 1.0 − 0.5 = 0.5, equal to the primal ½‖w‖² = 0.5 ✓. All three support vectors are free (0 < α < C), and each has yᵢf(xᵢ) = 1, which gives b = 0.6. For the soft-margin run with H5 and C = 1, primal and dual both equal 2.125.

## Pseudocode

**SMO** (Platt 1998), as used in LIBSVM. It works on the dual: repeatedly pick the two multipliers that most violate the KKT conditions and solve the 2-variable subproblem in closed form. Two variables are the minimum, because the equality constraint Σαᵢyᵢ = 0 means a single αᵢ can't move alone.

```
SMO(X, y, C, K, tol):
    α ← 0;  G ← −1  (vector)                 # G = ∇ of dual (minimization form ½αᵀQα − 1ᵀα), Q_ij = y_i y_j K_ij
    loop:
        I_up  ← {i : (y_i = +1 and α_i < C) or (y_i = −1 and α_i > 0)}
        I_low ← {j : (y_j = +1 and α_j > 0) or (y_j = −1 and α_j < C)}
        i ← argmax_{i ∈ I_up}  −y_i G_i
        j ← argmin_{j ∈ I_low} −y_j G_j
        if (−y_i G_i) − (−y_j G_j) < tol: break          # KKT satisfied to tolerance
        η ← K_ii + K_jj − 2K_ij                           # curvature along the feasible direction
        t ← ((−y_i G_i) − (−y_j G_j)) / η                 # unconstrained optimal step
        clip t so α_i + y_i t ∈ [0, C] and α_j − y_j t ∈ [0, C]
        α_i ← α_i + y_i t ;  α_j ← α_j − y_j t            # keeps Σ α y unchanged
        G_k += Q_ki Δα_i + Q_kj Δα_j  for all k           # O(n) with cached kernel columns i, j
    b ← midpoint of [max_{I_up} −y G, min_{I_low} −y G]   # equals y_k − Σ_m α_m y_m K_mk on free SVs
    return α, b

PREDICT(x) = sign( Σ_{i: α_i > 0} α_i y_i K(x_i, x) + b )
```

**Pegasos** (Shalev-Shwartz, Singer, Srebro & Cotter 2011) is primal stochastic subgradient descent for the **linear** SVM written as min (λ/2)‖w‖² + (1/n)Σ hinge, with λ = 1/(nC):

```
PEGASOS(X, y, λ, T):
    w ← 0
    for t = 1..T:
        pick i uniformly at random;  η ← 1/(λ t)
        if y_i ⟨w, x_i⟩ < 1:  w ← (1 − ηλ) w + η y_i x_i       # hinge active: pull toward x_i
        else:                 w ← (1 − ηλ) w                   # only shrink (regularizer)
        (optional) w ← min(1, (1/√λ)/‖w‖) · w                  # project onto the ball containing w*
    return w
```

## Complexity

| Method | Training time | Memory | Prediction |
|---|---|---|---|
| Kernel SVM via SMO (LIBSVM) | empirically ~O(n²)–O(n³) kernel evaluations; each iteration O(n) given cached columns | O(n²) for the full kernel matrix, or an LRU cache of columns | O(n_SV · d) per point |
| Generic interior-point QP | O(n³) per Newton step | O(n²) | O(n_SV · d) |
| Linear SVM, dual coordinate descent (LIBLINEAR; Hsieh et al. 2008) | O(nnz(X)) per epoch, linear convergence | O(nnz(X)) | O(d) per point |
| Linear SVM, Pegasos | Õ(1/(λε)) iterations of O(d), **independent of n** | O(d) | O(d) per point |

Kernel SVMs are practical up to roughly 10⁵ examples. Beyond that, use a linear SVM on rich features, or approximate the kernel (random features, Nyström; Level 6). The number of support vectors usually grows linearly with n on noisy data (Steinwart 2003), which also makes prediction slower.

## Kernels and practicalities

- **Common kernels.**

| Kernel | Formula | Typical use |
|---|---|---|
| Linear | ⟨x, z⟩ | text (TF-IDF vectors) |
| Polynomial | (γ⟨x, z⟩ + r)ᵖ | handwritten digits (degree ~3–5) |
| RBF / Gaussian | exp(−γ‖x − z‖²) | the general-purpose default |
| String / spectrum kernels | count shared k-mers | protein sequences (Leslie, Eskin & Noble 2002) |

  Mercer's condition is that the kernel matrix must be positive semidefinite on every finite sample.
- **Level 3's bend** used φ(x) = (x, x²), so K(a, b) = ab + a²b².
- **Hyperparameters.** Grid-search C and γ on a log scale with cross-validation, and standardize features first, except for TF-IDF text, which is already normalized.
- **Multiclass** via one-vs-rest (K classifiers; LIBLINEAR's default) or one-vs-one (K(K−1)/2 classifiers with voting; LIBSVM).
- **Probabilities.** Platt scaling fits a sigmoid to the decision values (Platt 1999). In scikit-learn this is `probability=True`, which runs an internal cross-validation and is slower.

## Known guarantees

- **Optimization:** exact global optimum of a convex QP, with a duality-gap certificate.
- **Generalization (informal):** if all data lie in a ball of radius R and the margin is γ = 1/‖w‖, the VC-type capacity of large-margin hyperplanes scales like R²/γ², **independent of the dimension d** (Vapnik 1995). The leave-one-out error is at most (number of SVs)/n. Both are formalized at Level 5.
- **Not guaranteed:** calibrated probabilities, robustness to label noise when C is large, or good behaviour with an ill-chosen kernel or γ.

## In Python

Pure Python SMO (maximal-violating-pair selection), reproducing Level 3:

```python
def smo(X, y, C, kernel, tol=1e-9, max_iter=10_000):
    """Dual SVM by SMO with maximal-violating-pair selection. Returns (alpha, b)."""
    n = len(X)
    K = [[kernel(X[i], X[j]) for j in range(n)] for i in range(n)]
    a = [0.0] * n
    grad = [-1.0] * n                                   # ∂D/∂α_i of the dual, D = ½αᵀQα − Σα
    for _ in range(max_iter):
        # I_up: α_i can move so that y_i·α_i increases; I_low: so that it decreases
        up  = [i for i in range(n) if (y[i] > 0 and a[i] < C) or (y[i] < 0 and a[i] > 0)]
        low = [i for i in range(n) if (y[i] > 0 and a[i] > 0) or (y[i] < 0 and a[i] < C)]
        i = max(up,  key=lambda k: -y[k] * grad[k])
        j = min(low, key=lambda k: -y[k] * grad[k])
        gap = -y[i] * grad[i] + y[j] * grad[j]
        if gap < tol:                                    # KKT conditions hold to within tol
            break
        eta = K[i][i] + K[j][j] - 2 * K[i][j]            # curvature along the pair direction
        step = gap / max(eta, 1e-12)
        # clip so both alphas stay in [0, C]  (moves y_i·α_i up and y_j·α_j down by `step`)
        step = min(step,
                   C - a[i] if y[i] > 0 else a[i],
                   a[j] if y[j] > 0 else C - a[j])
        a_i_old, a_j_old = a[i], a[j]
        a[i] += y[i] * step
        a[j] -= y[j] * step
        for k in range(n):                               # rank-2 gradient update
            grad[k] += y[k] * (K[k][i] * (a[i] - a_i_old) * y[i] + K[k][j] * (a[j] - a_j_old) * y[j])
        # (the loop exits through the KKT check; max_iter is only a safety net)
    up  = [i for i in range(n) if (y[i] > 0 and a[i] < C) or (y[i] < 0 and a[i] > 0)]
    low = [i for i in range(n) if (y[i] > 0 and a[i] > 0) or (y[i] < 0 and a[i] < C)]
    b = (max(-y[k] * grad[k] for k in up) + min(-y[k] * grad[k] for k in low)) / 2
    return a, b                                          # free SVs pin b; else take the midpoint

dot = lambda u, v: sum(p * q for p, q in zip(u, v))
X = [(2, 1), (4, 1), (4, 2), (6, 2), (0, 2), (0, 4), (0, 6), (4, 5)]   # (money words, work words)
y = [1, 1, 1, 1, -1, -1, -1, -1]                                     # +1 spam, -1 ham
alpha, b = smo(X, y, C=1e6, kernel=dot)
w = [sum(alpha[i] * y[i] * X[i][d] for i in range(len(X))) for d in range(2)]
print([round(v, 3) for v in alpha])      # [0.5, 0.0, 0.0, 0.0, 0.4, 0.0, 0.0, 0.1]
print([round(v, 3) for v in w], round(b, 3))   # [0.6, -0.8] 0.6
```

Appending H5 = (3, 2) with label −1 and calling `smo(..., C=1)` gives w = (0.5, −1.0), b = 1.0 and α = (1.0, 0, 0.375, 0, 0.375, 0, 0, 0, 1.0). That is Level 3's soft-margin row, with H5 and S1 at the bound α = C.

With scikit-learn:

```python
from sklearn.svm import SVC, LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline

clf = SVC(kernel="linear", C=1e6).fit(X, y)
print(clf.coef_, clf.intercept_, clf.support_)   # expect ≈ [[0.6 -0.8]] [0.6], support indices [4 7 0]
                                                 # (LIBSVM stops at tol=1e-3, so digits may differ slightly)

texts  = ["win free cash now", "project meeting moved to 3pm", ...]   # real corpus here
labels = [1, -1, ...]
text_clf = make_pipeline(TfidfVectorizer(sublinear_tf=True), LinearSVC(C=1.0)).fit(texts, labels)
```

`SVC` wraps LIBSVM (SMO-type dual solver, any kernel, one-vs-one for multiclass). `LinearSVC` wraps LIBLINEAR (linear only, one-vs-rest, scales to millions of documents). `LinearSVC`'s `dual="auto"` option was added in scikit-learn 1.3 and, per the 1.3 documentation, scheduled to become the default in 1.5; current documentation lists `dual="auto"` as the default. *The printed values in the comment are the expected result, not a recorded run.*

## Control flow

```mermaid
flowchart TD
    A["Labelled data (x_i, y_i ∈ ±1)"] --> B{"Linear features enough? (e.g. TF-IDF text)"}
    B -- yes --> C["Linear SVM: LIBLINEAR dual coordinate descent or Pegasos"]
    B -- no --> D["Choose kernel: RBF / polynomial / string; standardize features"]
    D --> E["Precompute or cache kernel columns"]
    E --> F["SMO: pick maximal KKT-violating pair (i, j)"]
    F --> G{"Violation < tol?"}
    G -- no --> H["Solve 2-variable QP in closed form, clip to [0, C], update gradient"]
    H --> F
    G -- yes --> I["b from free support vectors"]
    C --> J["Cross-validate C (and γ); refit on all training data"]
    I --> J
    J --> K["Predict: sign(Σ α_i y_i K(x_i, x) + b), using support vectors only"]
```

## Where it sits

- **Perceptron** finds *some* separating hyperplane. The SVM finds the one with **maximum margin**, and the soft margin turns the perceptron's mistake-driven update into a regularized convex loss.
- **Logistic regression** has the same "regularizer + loss on yf(x)" form with log-loss instead of hinge loss. It gives probabilities, but every point influences the solution (no sparsity).
- **k-nearest neighbors** is also instance-based, but keeps every training point; an SVM keeps only the support vectors, each with a learned weight.
- **PCA** shares the kernel trick (kernel PCA), and PCA-reduced inputs are a common SVM preprocessing step.
- **Multilayer perceptron** learns its features at the cost of non-convex training. An SVM uses a fixed feature map (the kernel) with convex training.
- **AdaBoost** is also a margin maximizer, in the ℓ₁ sense over weak learners rather than ℓ₂ over features (Level 6).

## One-line summary

An SVM finds the separating hyperplane with the widest margin by solving a convex quadratic program. Its dual depends on the data only through a kernel K(xᵢ, xⱼ) and its solution depends only on the support vectors. It is trained exactly by SMO in roughly O(n²) kernel evaluations, or in linear time per epoch for linear SVMs.
