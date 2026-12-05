# UMAP — Level 4: Undergraduate CS

> **Example problems:** Visualizing handwritten digits (MNIST), Single-cell RNA-seq maps, Exploring clusters of text embeddings  ·  **Type:** Unsupervised — visualization & dimensionality reduction (manifold learning)  ·  **Guarantee:** No global-optimum guarantee (non-convex, stochastic layout); built on an approximate k-NN graph, so it scales to millions of points; keeps more global structure than t-SNE in practice, not provably
> **Used for:** Fast 2-D/3-D maps of high-dimensional data that keep local neighborhoods, and general nonlinear dimensionality reduction
> **Level 4 of 6** — undergrad: precise statement, the graph construction, the cross-entropy layout objective and its sampled gradients, pseudocode, Big-O, defaults, Python, mermaid. See sibling files for other levels.

---

## Problem statement

**Input:** points x₁, …, xₙ ∈ ℝᴰ (or any metric space), a neighborhood size k (`n_neighbors`), an output dimension d (usually 2), and a layout parameter `min_dist`.

**Output:** an embedding y₁, …, yₙ ∈ ℝᵈ in which points that are near neighbors in the input are near each other.

**UMAP** (McInnes, Healy & Melville 2018) does this in two stages:

1. **Graph construction:** build a weighted, symmetric k-nearest-neighbor graph W = (wᵢⱼ), with wᵢⱼ ∈ [0, 1], using a per-point distance normalization.
2. **Layout optimization:** find Y minimizing the fuzzy-set **cross-entropy** between W and low-dimensional similarities vᵢⱼ = (1 + a‖yᵢ − yⱼ‖^{2b})⁻¹, using stochastic gradient descent with negative sampling.

## Stage 1 — The weighted graph

For each point i with k nearest neighbors j₁, …, j_k (the library's `n_neighbors` counts i itself, so there are k − 1 real neighbors):

- **ρᵢ** = distance to the nearest neighbor (with the default `local_connectivity=1`).
- **σᵢ** solves Σⱼ exp(−max(0, d(xᵢ, xⱼ) − ρᵢ)/σᵢ) = log₂ k, by binary search.
- **Directed weight:** w_{i→j} = exp(−max(0, d(xᵢ, xⱼ) − ρᵢ)/σᵢ). The nearest neighbor gets weight 1, so every point is connected.
- **Symmetrize (fuzzy union):** wᵢⱼ = w_{i→j} + w_{j→i} − w_{i→j}·w_{j→i}. `set_op_mix_ratio` interpolates toward the fuzzy intersection w_{i→j}·w_{j→i}.

The paper motivates this as building **fuzzy simplicial sets**: each point assumes the data is uniformly distributed on a manifold, so distances are rescaled locally (ρᵢ, σᵢ), and the local views are glued by a fuzzy union. Computationally, it is a **kNN graph with adaptive Gaussian-like kernels**.

**Neighbor search.** Below 4 096 points, `umap-learn` computes all pairwise distances exactly. Above that, it uses **NN-descent** (Dong, Charikar & Li 2011, via the `pynndescent` package), seeded with random-projection trees: min(64, 5 + round(√n/20)) trees and max(5, round(log₂ n)) iterations. NN-descent's running time was measured empirically at around O(n^1.14) in its paper, not proven.

## Stage 2 — The layout objective

With vᵢⱼ = 1/(1 + a‖yᵢ − yⱼ‖^{2b}), minimize

C(Y) = Σ_{i<j} [ wᵢⱼ log(wᵢⱼ/vᵢⱼ) + (1 − wᵢⱼ) log((1 − wᵢⱼ)/(1 − vᵢⱼ)) ].

- The first term is **attractive**: it is large when a strong edge has small v, that is, when the points are far apart.
- The second term is **repulsive**: it is large when a non-edge has v near 1, that is, when the points are close.
- **a, b** are fitted by least squares so that v(d) approximates "1 for d < `min_dist`, then exp(−(d − `min_dist`)/`spread`)". The defaults (0.1, 1.0) give **a ≈ 1.577, b ≈ 0.895**. With a = b = 1, v is t-SNE's Student-t kernel, unnormalized.

**Gradients.** Writing d² = ‖yᵢ − yⱼ‖²:

- attraction on yᵢ from an edge: −(2ab·d^{2(b−1)} / (1 + a·d^{2b})) · (yᵢ − yⱼ), scaled by wᵢⱼ;
- repulsion on yᵢ from a non-edge: +(2b / ((ε + d²)(1 + a·d^{2b}))) · (yᵢ − yⱼ), scaled by (1 − wᵢⱼ), with ε = 0.001 for numerical safety.

**Sampling instead of summing.**

- **Edges:** sampled in proportion to wᵢⱼ. An edge with the maximum weight is visited every epoch; an edge with weight w is visited every w_max/w epochs.
- **Negative samples:** each visit applies the attractive step to both endpoints, then pushes yᵢ away from `negative_sample_rate` = 5 uniformly random points, which stand in for all the (mostly) non-edges.

So each epoch costs O(|E|·(1 + 5)·d) instead of O(n²·d). Steps are clipped to ±4 per coordinate, and the learning rate decays linearly from `learning_rate` = 1 to 0.

**Initialization.** The default (`init="spectral"`) uses the bottom nontrivial eigenvectors of the normalized graph Laplacian I − D^{−1/2} W D^{−1/2} (Laplacian eigenmaps). Disconnected graphs are laid out component by component. The coordinates are scaled so the largest |coordinate| is 10, plus tiny noise.

## Pseudocode

```
UMAP(X, k = 15, d = 2, min_dist = 0.1, spread = 1.0, n_epochs = None, neg_rate = 5, lr = 1.0):
    # ---- Stage 1: fuzzy kNN graph ----
    knn, dist ← exact kNN if n < 4096 else NN-descent(X, k)       # each row includes the point itself
    for each i:
        ρᵢ ← smallest nonzero distance in dist[i]
        σᵢ ← binary search s.t. Σ_{j≠i in knn[i]} exp(−max(0, dist[i,j] − ρᵢ)/σᵢ) = log₂ k
        w(i→j) ← exp(−max(0, dist[i,j] − ρᵢ)/σᵢ)  for j in knn[i], j ≠ i
    W ← Wdir + Wdirᵀ − Wdir ∘ Wdirᵀ                                # fuzzy union, sparse, ≤ n(k−1)·2 entries
    # ---- Stage 2: layout ----
    a, b ← least-squares fit of 1/(1 + a·x^{2b}) to the min_dist/spread target curve
    n_epochs ← 500 if n ≤ 10 000 else 200  (if not given)
    drop edges with w < max(W)/n_epochs
    Y ← spectral embedding of W (normalized Laplacian), scaled to [−10, 10]
    period[e] ← max(W)/w_e for every edge e = (i, j)                # how often to visit e
    for epoch = 1..n_epochs:
        α ← lr · (1 − (epoch−1)/n_epochs)
        for each edge e = (i, j) due this epoch:
            g ← −2ab·d^{2(b−1)}/(1 + a·d^{2b}) · (yᵢ − yⱼ)            # attraction
            yᵢ ← yᵢ + α·clip(g);  yⱼ ← yⱼ − α·clip(g)
            repeat neg_rate times:
                m ← uniform random point
                g ← 2b/((0.001 + d²)(1 + a·d^{2b})) · (yᵢ − y_m)     # repulsion
                yᵢ ← yᵢ + α·clip(g)
    return Y
```

## Complexity

| Phase | Time | Memory |
|---|---|---|
| kNN graph | exact O(n²D); NN-descent empirically ≈ O(n^1.14·D) for fixed k | O(nk) |
| ρ, σ by binary search | O(nk · 64) worst case | O(n) |
| Symmetrization | O(nk) (sparse) | O(nk) |
| Spectral init | sparse eigensolver, O(nk) per matrix–vector product × iterations | O(nk + nd) |
| SGD layout | O(n_epochs · nk · (1 + neg_rate) · d) | O(nk + nd) |
| `transform` (m new points) | kNN query into the index + a short optimization | O(mk) |

With defaults (k = 15, 200 epochs for large n, 5 negatives), the layout does on the order of 200 epochs × 15n edges × 6 updates, a few times 10⁴·n gradient evaluations: linear in n. **t-SNE** needs a normalization over all pairs, handled by Barnes–Hut in O(n log n) or FFT interpolation.

## Correctness intuition and guarantees

- **What is preserved:** the kNN graph. If two points are mutual near neighbors, the attractive term keeps pulling them together until v ≈ w. Points that are not neighbors are pushed apart by negative samples, but only weakly once they are far away: for large d the push shrinks roughly like d^{−(2b+1)} ≈ d^{−2.8}, while the pull shrinks only like 1/d.
- **What is not preserved:** between-cluster distances, cluster sizes and densities. Only the neighbor graph enters the objective, and repulsion is uniform and random.
- **No global optimum.** C(Y) is non-convex, SGD is stochastic, and the result depends on the initialization and the seed. Spectral initialization is a large part of why UMAP's global arrangement is more stable than t-SNE's with random initialization (Kobak & Linderman 2021).
- **Not exactly the stated loss.** Uniform negative sampling with a fixed rate does not give an unbiased gradient of C. The objective actually minimized has a different repulsion weighting (Damrich & Hamprecht 2021; Level 5).

## Defaults worth knowing (`umap-learn`)

| Parameter | Default | Effect |
|---|---|---|
| `n_neighbors` | 15 | Larger values show more global structure; smaller values show finer local detail |
| `min_dist` | 0.1 | Minimum spacing in the layout; 0 makes tight clumps |
| `spread` | 1.0 | Scale of the layout curve, together with `min_dist` |
| `n_components` | 2 | Output dimension |
| `metric` | "euclidean" | Use "cosine" for text embeddings |
| `n_epochs` | None, which means 500 if n ≤ 10 000, else 200 | |
| `learning_rate` | 1.0 | Linearly decayed |
| `negative_sample_rate` | 5 | Repulsion samples per attraction |
| `init` | "spectral" | "pca", "random" and "tswspectral" are also available |
| `local_connectivity` | 1.0 | Number of neighbors assumed at full weight |
| `set_op_mix_ratio` | 1.0 | 1 = fuzzy union, 0 = fuzzy intersection |

## In Python

```python
import umap                                  # pip install umap-learn
from sklearn.datasets import fetch_openml

X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
X = X / 255.0                                # 70 000 × 784, pixel values in [0, 1]

reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2,
                    metric="euclidean", random_state=42)   # seed → single-threaded
emb = reducer.fit_transform(X)               # 70 000 × 2; scatter-plot coloured by y
new_emb = reducer.transform(X[:10])          # place points into the existing map
```

Setting `random_state` makes runs reproducible, but the library then forces `n_jobs=1` (it warns that parallelism is disabled). Omit the seed for speed.

**Versions:** `umap-learn` 0.1 was released in November 2017. Release 0.4 came in April 2020. Release 0.5 (January 2021) added `ParametricUMAP`, `AlignedUMAP` and densMAP (`densmap=True`) and moved neighbor search into the separate `pynndescent` package. 0.5.12 was released in April 2026 and 0.6.0 in November 2026.

## Control flow

```mermaid
flowchart TD
    A["Data X: n points × D features"] --> B{"n < 4096?"}
    B -- yes --> C["Exact pairwise distances → k nearest"]
    B -- no --> D["NN-descent with random-projection-tree start"]
    C --> E["Per point: ρ = nearest distance, σ by binary search to hit log2 k"]
    D --> E
    E --> F["Directed weights exp(−(d − ρ)/σ)"]
    F --> G["Fuzzy union: w = w1 + w2 − w1·w2"]
    G --> H["Fit a, b from min_dist and spread"]
    H --> I["Spectral initialization of the layout"]
    I --> J["Epoch: visit edges in proportion to weight"]
    J --> K["Pull both endpoints together"]
    K --> L["Push the head away from 5 random points"]
    L --> M{"Epochs left?"}
    M -- yes --> N["Decay learning rate linearly"]
    N --> J
    M -- no --> O["Output: n × d embedding"]
```

## Where it sits

- **t-SNE** (earlier in this registry): same neighbor-embedding idea. t-SNE normalizes its similarities into a probability distribution (KL divergence, global normalizer), while UMAP uses unnormalized fuzzy weights and negative sampling. Level 6 explains how close they are.
- **PCA**: often applied first (to about 50 dimensions) to denoise and speed up neighbor search; also a possible initialization.
- **Hierarchical navigable small world graphs (HNSW)**: an alternative approximate kNN index. UMAP's own default is NN-descent.
- **DBSCAN** (and its hierarchical extension HDBSCAN): commonly run on a 5–10-dimensional UMAP embedding with `min_dist=0`, because UMAP concentrates clusters. Interpret such clusters cautiously.
- **k-means, Transformer (self-attention), Contrastive language–image pre-training (CLIP)**: UMAP is the usual way to look at the embedding spaces these produce.

## One-line summary

UMAP builds a symmetric kNN graph with per-point adaptive kernels, then lays it out by SGD on a fuzzy cross-entropy, with edges sampled by weight for attraction and uniform negative samples for repulsion. It costs roughly linear time after the kNN search and preserves local neighborhoods, but not global distances, cluster sizes or densities.
