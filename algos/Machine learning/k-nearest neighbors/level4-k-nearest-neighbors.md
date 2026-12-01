# k-nearest neighbors — Level 4: Undergraduate CS

> **Example problems:** Iris flower classification, Handwritten digit recognition, Item / user similarity for recommendations  ·  **Type:** Supervised — classification & regression (instance-based)  ·  **Guarantee:** No training step; asymptotic 1-NN error ≤ 2 × Bayes error (Cover–Hart 1967); consistent if k→∞ and k/n→0
> **Used for:** Predicting from the majority vote or average of the closest labeled examples; a simple, assumption-light baseline
> **Level 4 of 6** — undergrad: precise statement, pseudocode, Big-O for brute force and tree indexes, choosing k and the metric, guarantees, Python, mermaid. See sibling files for other levels.

---

## Problem statement

Input: a labeled training set D = {(x₁, y₁), …, (xₙ, yₙ)} with xᵢ ∈ ℝᵈ, a distance function ρ (usually Euclidean), a positive integer k ≤ n, and a query point x.

Let x₍₁₎(x), …, x₍ₖ₎(x) be the k training points closest to x under ρ (ties broken by a fixed rule, such as index order), and let N_k(x) be their index set.

Output:

- **Classification** (yᵢ ∈ {1, …, C}): ŷ(x) = argmax_c Σ_{i ∈ N_k(x)} wᵢ · 1[yᵢ = c].
- **Regression** (yᵢ ∈ ℝ): ŷ(x) = Σ_{i ∈ N_k(x)} wᵢ yᵢ / Σ_{i ∈ N_k(x)} wᵢ.

With **uniform** weights wᵢ = 1 this is a plain majority vote or mean. With **distance** weights wᵢ = 1/ρ(x, xᵢ), closer neighbors count more (an exact match gets all the weight).

k-NN is a **lazy** (instance-based, nonparametric) learner: "training" is storing D, and all the work happens at query time. The number of "parameters" grows with n.

## Why it works (correctness intuition)

**Local estimate of the class probabilities.** The fraction of the k neighbors with label c, (1/k) Σ_{i∈N_k(x)} 1[yᵢ = c], is an estimate of η_c(x) = P(Y = c | X = x). Predicting the argmax of the true η_c(x) is the best any classifier can do (the **Bayes rule**). k-NN predicts the argmax of its estimate.

**Two sources of error, controlled by k.**

- **Variance** (small k): with k = 1 the estimate is a single label, as noisy as one coin toss. Larger k averages more labels.
- **Bias** (large k): larger k reaches further from x, into regions where η_c is different. At k = n the prediction is the global majority class for every x.

**More data shrinks the neighborhood.** For fixed k, as n → ∞ the k nearest neighbors converge to x (for any distribution, at almost every x), so their labels behave like independent draws from η(x). This gives the two headline guarantees below.

**Decision boundary.** For k = 1 the boundary is a subset of the edges of the **Voronoi diagram** of the training points: each training point owns the region of space closer to it than to any other point. Larger k gives smoother boundaries.

## Pseudocode (brute force)

```
FIT(X ∈ ℝⁿˣᵈ, y):
    store X and y                              # O(1) extra work, O(nd) memory
    optionally: standardize columns (store μ, σ), build an index

PREDICT(x, k, weights = uniform):
    H ← empty max-heap (keyed by distance), capacity k
    for i ← 1 to n:                            # O(nd)
        dᵢ ← ρ(x, xᵢ)                          # Euclidean: √Σⱼ (x_j − x_ij)²; sqrt optional for ranking
        if |H| < k:            push (dᵢ, i) onto H
        else if dᵢ < max(H):   replace max(H) with (dᵢ, i)      # O(log k)
    score[c] ← 0 for every class c
    for (dᵢ, i) in H:
        w ← 1                  if weights = uniform
            1 / dᵢ             if weights = distance   (if dᵢ = 0, return yᵢ)
        score[yᵢ] ← score[yᵢ] + w
    return argmax_c score[c]                   # tie rule: e.g. class of the nearest tied neighbor
```

For regression, replace the vote with the weighted mean of the yᵢ in H.

**Many queries at once.** For m queries Q, the squared distances are ‖q‖² + ‖x‖² − 2qᵀx, so the whole m × n distance matrix is one matrix multiply (QXᵀ) plus two vectors of norms. That's how GPU and BLAS-based implementations get their speed.

## Complexity

| Step | Time | Space |
|---|---|---|
| Fit (store) | O(1), or O(nd) to copy/standardize | O(nd) |
| Brute-force query | O(nd + n log k) (O(nd) with quickselect) | O(k) extra |
| m brute-force queries (matrix form) | O(mnd) | O(mn) for the distance block, or tile it |
| k-d tree build (median splits) | O(n log n) | O(n) nodes + data |
| k-d tree query, low d, well-spread data | ~O(log n) expected | O(log n) stack |
| k-d tree query, high d | degrades toward O(nd): pruning stops working | |

**Tree indexes.** A k-d tree recursively splits space at the median of one coordinate. At query time it descends to the leaf containing x, then backtracks only into subtrees whose bounding region could still hold a point closer than the current k-th best. Friedman, Bentley & Finkel (1977) showed logarithmic expected query time for fixed dimension. A rough rule of thumb is that k-d trees pay off only when n ≫ 2ᵈ. Ball trees (bounding spheres instead of boxes) degrade more gracefully, and **approximate** nearest-neighbor indexes (LSH, graph-based HNSW, quantization) take over in hundreds of dimensions (Level 6).

## Choosing k, the metric and the features

- **k by cross-validation.** Try a grid (1, 3, 5, …, maybe up to √n) and keep the value with the best held-out accuracy. For two classes, odd k avoids voting ties.
- **Scale the features.** Euclidean distance adds squared differences, so a feature measured in large units dominates. Standardize (z-scores) or min-max scale, fitted on training data only.
- **Pick a metric that matches the data.** Euclidean or Manhattan for continuous features, cosine for text and embeddings (direction matters, length doesn't), Hamming or Jaccard for binary and set data.
- **Drop or down-weight irrelevant features.** Every useless feature adds noise to every distance.

**Iris (150 × 4), leave-one-out accuracy** (hide each flower, classify it from the other 149):

| k | All 4 features, raw cm | All 4, standardized | Petals only (2 features) |
|---|---|---|---|
| 1 | 96.0% | 94.7% | 95.3% |
| 5 | 96.7% | 94.7% | 96.0% |
| 11 | 97.3% | 95.3% | 96.0% |
| 21 | 98.0% | 94.7% | 96.0% |
| 51 | 92.0% | 86.7% | 96.0% |
| 149 | **0%** | **0%** | **0%** |

Two lessons. First, standardizing *hurt* slightly here: all four iris features are in centimetres, and z-scoring inflates sepal width, the least informative one. "Always standardize" is a default, not a law. Second, k = 149 scores 0%: the hidden flower's own species has only 49 remaining members against 50 for each of the other two, so the majority vote is always wrong. That's the bias of large k taken to its extreme.

## Guarantees

- **Zero training cost**, but O(nd) memory and query time without an index.
- **Cover–Hart (1967).** As n → ∞ with k = 1, the error R of the 1-NN rule satisfies R* ≤ R ≤ R*(2 − C·R*/(C − 1)) ≤ 2R*, where R* is the Bayes error and C the number of classes. For two classes the bound is 2R*(1 − R*): a Bayes error of 5% means 1-NN's error is at most 9.5%. "Half the available information is in the nearest neighbor."
- **Consistency (Stone 1977).** If k → ∞ and k/n → 0 as n → ∞, the k-NN error converges to the Bayes error R* for *every* distribution: no assumptions on the data.
- **No finite-sample rate without assumptions.** How fast it converges depends on the smoothness of η and on the dimension d; in high dimensions it can be very slow (curse of dimensionality, Level 5).
- **Training error is meaningless for k = 1:** each training point is its own nearest neighbor, so the training error is 0 unless duplicates carry conflicting labels. Always evaluate on held-out data.

## In Python

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import cross_val_score, LeaveOneOut
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_iris(return_X_y=True)
knn = KNeighborsClassifier(n_neighbors=5)           # Euclidean, uniform vote
print(cross_val_score(knn, X, y, cv=LeaveOneOut()).mean())

scaled = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, weights="distance"))
```

In the scikit-learn 1.9 documentation, `KNeighborsClassifier` defaults to `n_neighbors=5`, `weights='uniform'`, `algorithm='auto'` (it chooses among `'ball_tree'`, `'kd_tree'` and `'brute'`), `leaf_size=30`, and `metric='minkowski'` with `p=2`, which is Euclidean distance. The docs warn that when neighbors k and k+1 are at identical distances but have different labels, the result depends on the order of the training data. `KNeighborsRegressor` is the averaging counterpart. Exact leave-one-out numbers can differ slightly from the table above: the table was computed from the UCI copy of the iris data (scikit-learn's copy corrects two setosa rows), and the data contain duplicate points, so distance ties can be broken differently.

## Control flow

```mermaid
flowchart TD
    A["Labeled training set (X, y)"] --> B["Fit: scale features, store points, optionally build k-d / ball tree"]
    Q["Query point x"] --> C["Apply the same scaling to x"]
    B --> D
    C --> D{"Index available and d small?"}
    D -- yes --> E["Tree search: descend, then backtrack only into regions that could beat the current k-th distance"]
    D -- no --> F["Brute force: distance from x to all n points"]
    E --> G["k nearest neighbors with their distances"]
    F --> G
    G --> H{"Task?"}
    H -- classification --> I["Vote: uniform or 1/distance weights; apply tie rule"]
    H -- regression --> J["Weighted average of neighbor values"]
    I --> K["Prediction"]
    J --> K
```

## Where it sits

- **In this registry's machine learning list**, k-NN is the simplest supervised learner and the usual baseline. It shares the "nearest point" idea with **k-means**, whose assignment step is a 1-NN query against the k centroids, but k-means is unsupervised and its k counts clusters, not neighbors.
- **PCA** is a common preprocessing step: it shrinks d, speeds up distance computations and can remove noisy directions.
- **Decision trees and random forests** can be seen as *adaptive* nearest-neighbor methods: a leaf is a learned neighborhood (Lin & Jeon 2006, Level 6).
- **DBSCAN** and **t-SNE** are built on neighborhood queries, and k-NN distances are a classic anomaly score that competes with **Isolation Forest**.

## One-line summary

k-NN stores the training data and labels a query by a (weighted) vote or average of its k closest points. Training is free, a brute-force query costs O(nd), k trades variance against bias, feature scaling decides what "close" means, and as n → ∞ the error is at most twice the Bayes error for 1-NN and converges to it when k → ∞ with k/n → 0.
