# Principal component analysis (PCA) — Level 4: Undergraduate CS

> **Example problems:** Visualizing the Iris dataset in 2D, Eigenfaces (face recognition), Gene-expression visualization  ·  **Type:** Unsupervised — dimensionality reduction  ·  **Guarantee:** Exact: top-k covariance eigenvectors give the minimum-squared-error rank-k linear projection (Eckart–Young); O(nd² + d³)
> **Used for:** Compressing many correlated features into a few uncorrelated directions for visualization, denoising, and preprocessing
> **Level 4 of 6** — undergrad: precise statement, the two equivalent objectives, pseudocode, Big-O, choosing k, Python, mermaid. See sibling files for other levels.

---

## Problem statement

Input: n data points x₁, …, xₙ ∈ ℝᵈ (the rows of X ∈ ℝⁿˣᵈ) and a target dimension k < d.

Output: a mean μ ∈ ℝᵈ and an **orthonormal** basis W = [w₁ … w_k] ∈ ℝᵈˣᵏ (WᵀW = I_k). Each point is then represented by its **scores** zᵢ = Wᵀ(xᵢ − μ) ∈ ℝᵏ and approximately reconstructed as x̂ᵢ = μ + W zᵢ.

Let S = (1/(n−1)) Σᵢ (xᵢ − μ)(xᵢ − μ)ᵀ be the sample covariance matrix (d × d, symmetric, positive semidefinite). PCA chooses W by either of two objectives, which turn out to be the same:

1. **Maximum variance** (Hotelling 1933): maximize the total variance of the scores, tr(WᵀSW).
2. **Minimum reconstruction error** (Pearson 1901): minimize Σᵢ ‖xᵢ − x̂ᵢ‖².

**Solution:** μ = the sample mean, and W = the eigenvectors of S for the k largest eigenvalues λ₁ ≥ … ≥ λ_k. Equivalently, W = the top-k right singular vectors of the centered data matrix.

## Why the top eigenvectors (correctness intuition)

**Variance along a direction.** For a unit vector w, the variance of the scores wᵀ(x − μ) is **wᵀSw**.

**Maximize it.** Maximize wᵀSw subject to wᵀw = 1. The Lagrangian wᵀSw − λ(wᵀw − 1) has gradient 2Sw − 2λw, so stationary points satisfy **Sw = λw**: they are eigenvectors, and the objective there equals wᵀSw = λ. The maximum is the eigenvector with the **largest eigenvalue**.

**Next components.** Maximize again subject to w ⟂ w₁ and you get the eigenvector with the second-largest eigenvalue, and so on. Because S is symmetric, its eigenvectors are orthogonal and its eigenvalues are real; because S is positive semidefinite, they are ≥ 0. So the components are orthogonal, and the variance along component j is exactly λⱼ.

**Why the two objectives agree.** WWᵀ is an orthogonal projection, so for every centered point Pythagoras gives
‖x‖² = ‖WWᵀx‖² + ‖x − WWᵀx‖².
The left side doesn't depend on W, so maximizing the kept part (variance) is the same as minimizing the lost part (reconstruction error).

**Check against Level 3.** The six flowers' covariance (dividing by 6) is [[2.99, 1.342], [1.342, 0.627]]. Its eigenvalues are 3.596 and 0.020, and the top eigenvector is (0.911, 0.412). That's exactly the 24.3° arrow the tan 2θ formula found.

## Pseudocode (SVD route)

```
PCA(X ∈ ℝⁿˣᵈ, k):
    μ  ← column means of X                  # O(nd)
    Xc ← X − 1μᵀ                            # center every column
    (optional) divide each column of Xc by its standard deviation   # "correlation PCA"
    U, Σ, Vᵀ ← thin SVD(Xc)                 # Xc = U Σ Vᵀ, σ₁ ≥ σ₂ ≥ … ≥ 0
    W  ← first k columns of V               # d × k principal axes (orthonormal)
    Z  ← Xc W                               # n × k scores  (= U_k Σ_k)
    λⱼ ← σⱼ² / (n − 1)  for all j           # variance along axis j
    ratioⱼ ← λⱼ / Σᵢ λᵢ                      # explained-variance ratio
    return μ, W, Z, ratio

Transform a new point x:   z = Wᵀ(x − μ)
Reconstruct:               x̂ = μ + W z
```

The **eigen route** replaces the SVD line with "S ← XcᵀXc / (n−1); (λ, V) ← symmetric eigendecomposition of S, sorted descending". It gives the same W, but squaring the data loses precision for small components (Level 5).

## Complexity

| Step | Time | Extra space |
|---|---|---|
| Center (and scale) | O(nd) | O(nd) for Xc |
| Eigen route: form S | O(nd²) | O(d²) |
| Eigen route: eigendecompose S | O(d³) | O(d²) |
| SVD route: thin SVD of Xc | O(nd · min(n, d)) | O(nd) |
| Truncated top-k (Lanczos / randomized SVD) | ≈ O(ndk) | O((n + d)k) |
| Transform one new point | O(dk) | O(k) |

Exact PCA costs **O(nd² + d³)** by the eigen route, or **O(nd · min(n, d))** by the SVD route. When d ≫ n (images, genomes), work with the n × n matrix XcXcᵀ instead; this is the "eigenfaces trick", and it costs O(n²d). After centering, at most min(n − 1, d) eigenvalues are nonzero.

## Choosing k

- **Explained-variance ratio:** keep the smallest k whose cumulative ratio Σ_{j≤k} λⱼ / Σⱼ λⱼ reaches a target such as 90%, 95% or 99%.
- **Scree plot:** plot λⱼ against j and cut where the curve flattens (the "elbow").
- **Visualization:** k = 2 or 3, whatever the ratio.
- **Downstream:** if PCA feeds a classifier, choose k by cross-validated accuracy of that classifier.

**Iris (150 × 4).** Unscaled eigenvalues ≈ 4.23, 0.24, 0.08, 0.02, giving ratios **92.5%, 5.3%, 1.7%, 0.5%**, so k = 2 keeps 97.8%. PC1 ≈ (0.36, −0.08, 0.86, 0.36) over (sepal length, sepal width, petal length, petal width): it is dominated by petal length, which has the largest raw variance. **Standardized** (correlation PCA), the ratios become 73.0%, 22.9%, 3.7%, 0.5%. Different scaling gives different components, and neither choice is wrong: it's a modelling decision.

## Guarantees

- **Exact and deterministic.** There are no iterations to converge, no random restarts and no local optima, unlike k-means or EM. The result is unique up to the sign of each axis when the eigenvalues are distinct.
- **Optimal.** Among all k-dimensional linear (affine) summaries, PCA has the smallest squared reconstruction error (Eckart–Young; proved at Level 5).
- **Uncorrelated outputs.** The covariance of the scores is diag(λ₁, …, λ_k).
- **No promise about labels.** PCA never looks at the species. The top-variance directions need not be the ones that separate classes (that's Fisher's linear discriminant, a supervised method).

## In Python

```python
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA

X, y = load_iris(return_X_y=True)      # 150 flowers × 4 measurements (cm)
pca = PCA(n_components=2)
Z = pca.fit_transform(X)               # 150 × 2 scores, ready to scatter-plot, coloured by y
print(pca.explained_variance_ratio_)   # ≈ [0.925 0.053]
print(pca.components_[0])              # ≈ [0.36 -0.08 0.86 0.36]  (overall sign may flip)
```

scikit-learn's `PCA` centers the data but does **not** scale it; put a `StandardScaler` in front (in a `Pipeline`) when features have different units. `PCA` has been in scikit-learn since 0.5 (Oct 2010). Release 0.18 (Sep 2016) added the `svd_solver` option (`full`, `arpack`, `randomized`), folding in the older `RandomizedPCA` class. `IncrementalPCA` (0.16, Mar 2015) handles data too big for memory.

## Control flow

```mermaid
flowchart TD
    A["Data X: n rows × d features"] --> B["Center: subtract each column's mean"]
    B --> C{"Features in different units?"}
    C -- yes --> D["Standardize: divide each column by its std"]
    C -- no --> E["Thin SVD of centered X (or eigendecompose covariance S)"]
    D --> E
    E --> F["Sort axes by variance: λ1 ≥ λ2 ≥ … ≥ λd"]
    F --> G["k = 1"]
    G --> H{"Cumulative explained variance ≥ target?"}
    H -- no --> I["k = k + 1"]
    I --> H
    H -- yes --> J["W = first k axes"]
    J --> K["Scores Z = centered X × W"]
    K --> L["Output: mean, axes W, scores Z, variance ratios"]
```

## Where it sits

- **In this registry's machine learning list**, PCA is the only entry with an exact closed-form solution. It is linear and unsupervised, and it is often a preprocessing step for the others: k-means, k-nearest neighbors and SVMs get faster and sometimes better on PCA-reduced data.
- **t-SNE** (later in the list) handles curved structure for visualization and is commonly run on data that PCA has first reduced to a few dozen dimensions.
- **EM for Gaussian mixture models** connects through *probabilistic PCA*, which recasts PCA as a latent-variable model that can be fitted by EM (Level 5).

## One-line summary

PCA centers the data, rotates it onto the eigenvectors of its covariance matrix, ranks those axes by variance and keeps the top k. That is the exact optimal k-dimensional linear summary under squared error, computed in O(nd² + d³) or by one SVD.
