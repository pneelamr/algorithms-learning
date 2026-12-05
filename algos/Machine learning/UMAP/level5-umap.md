# UMAP — Level 5: Graduate

> **Example problems:** Visualizing handwritten digits (MNIST), Single-cell RNA-seq maps, Exploring clusters of text embeddings  ·  **Type:** Unsupervised — visualization & dimensionality reduction (manifold learning)  ·  **Guarantee:** No global-optimum guarantee (non-convex, stochastic layout); built on an approximate k-NN graph, so it scales to millions of points; keeps more global structure than t-SNE in practice, not provably
> **Used for:** Fast 2-D/3-D maps of high-dimensional data that keep local neighborhoods, and general nonlinear dimensionality reduction
> **Level 5 of 6** — graduate: the fuzzy-simplicial-set construction and what it actually computes, gradient derivations, what negative sampling really optimizes, relation to t-SNE and Laplacian eigenmaps, paradigm, edge cases, complexity. See sibling files for other levels.

---

## 1. Setup and notation

- **Data:** X = {x₁, …, xₙ} in a metric space (ℝᴰ with Euclidean or cosine distance for MNIST and embeddings).
- **Neighbors:** k = `n_neighbors`. Nₖ(i) is the set of k−1 nearest neighbors of i, excluding i.
- **Input graph:** W = (wᵢⱼ) ∈ [0, 1]ⁿˣⁿ, symmetric and sparse with O(nk) nonzeros. Node degree dᵢ = Σⱼ wᵢⱼ, and |E| = number of edges.
- **Embedding:** Y = (y₁, …, yₙ) ∈ ℝⁿˣᵈ, with low-dimensional similarity vᵢⱼ = φ(‖yᵢ − yⱼ‖), where φ(r) = (1 + a r^{2b})⁻¹.

## 2. The construction and what it reduces to

**The paper's motivation (McInnes, Healy & Melville 2018).**

1. **Uniform-sampling assumption.** Assume the data are uniformly distributed on a Riemannian manifold M. Then, in a suitably rescaled local metric, a ball containing the k nearest neighbors of xᵢ has the same volume everywhere. The paper's Lemma 1 formalizes this: under a locally constant metric, geodesic distance from xᵢ is ambient distance divided by a local radius.
2. **Local metric spaces.** So each point carries its own **extended-pseudo-metric space**, in which distances are normalized by a local scale σᵢ and shifted by ρᵢ (local connectivity: the nearest neighbor is at distance 0).
3. **Fuzzy simplicial sets.** Each local metric space is mapped to a fuzzy simplicial set by the fuzzy singular-set functor (adapted from Spivak 2009). The local sets are combined by fuzzy union (the probabilistic t-conorm).
4. **The 1-skeleton.** In practice only the 1-skeleton is used: a weighted graph.

**What the code computes.**

- w_{i→j} = exp(−max(0, dᵢⱼ − ρᵢ)/σᵢ) for j ∈ Nₖ(i), with Σ_{j∈Nₖ(i)} w_{i→j} = log₂ k.
- W = W_dir + W_dirᵀ − W_dir ∘ W_dirᵀ.

This is an adaptive-bandwidth kNN graph with a shifted-exponential kernel. The normalization fixes each node's out-degree at log₂ k. That plays the role of t-SNE's perplexity calibration, but it constrains a **sum** of weights rather than an entropy.

**Status of the theory.** The category-theoretic framing motivates the kernel, the local connectivity and the union. It does not deliver guarantees about the embedding. The guarantees one would want (preservation of topology, of geodesic distances, of cluster structure) are not proven for UMAP's output. Treat the construction as principled feature design for the graph, not as a theorem about the map.

## 3. The layout loss and its gradients

**Fuzzy-set cross-entropy.**

C(Y) = Σ_{i<j} [ wᵢⱼ log(wᵢⱼ/vᵢⱼ) + (1 − wᵢⱼ) log((1 − wᵢⱼ)/(1 − vᵢⱼ)) ] = Σ_{i<j} [ −wᵢⱼ log vᵢⱼ − (1 − wᵢⱼ) log(1 − vᵢⱼ) ] + const.

Let r² = ‖yᵢ − yⱼ‖².

**Attractive term.** −log v = log(1 + a r^{2b}), so

∇_{yᵢ}[−log vᵢⱼ] = (2ab·r^{2(b−1)} / (1 + a r^{2b})) · (yᵢ − yⱼ).

A descent step moves yᵢ toward yⱼ. This is the code's `grad_coeff = −2ab·r^{2(b−1)}/(1 + a r^{2b})` added with a + sign.

**Repulsive term.** 1 − v = a r^{2b}/(1 + a r^{2b}), so −log(1 − v) = log(1 + a r^{2b}) − log a − 2b log r, and

∇_{yᵢ}[−log(1 − vᵢⱼ)] = (2ab·r^{2(b−1)}/(1 + a r^{2b}) − 2b/r²)(yᵢ − yⱼ) = −(2b / (r²(1 + a r^{2b}))) · (yᵢ − yⱼ).

A descent step moves yᵢ away from yⱼ. The code adds 0.001 to r² to keep this finite.

**Asymptotics.** For r → 0, repulsion blows up like r⁻¹ in magnitude (hence the ±4 clip) while attraction vanishes like r^{2b−1}. For r → ∞, attraction decays like 2b/r and repulsion like (2b/a)·r^{−(2b+1)}. The heavy tail of φ (polynomial, as in t-SNE's Student-t) lets dissimilar points sit at moderate distances without paying much loss, which is what separates clusters.

**The a, b curve.** a and b are fitted by least squares to the target ψ(r) = 1 for r < `min_dist` and exp(−(r − `min_dist`)/`spread`) otherwise, on 300 points in [0, 3·`spread`]. Defaults give a ≈ 1.577, b ≈ 0.895 (Level 3 recomputes this). With a = b = 1, φ is the Cauchy kernel.

## 4. What the SGD actually optimizes

**Sampling scheme.**

- Each directed edge (i, j) is visited about wᵢⱼ/w_max times per epoch. Both endpoints get the attractive step, so attraction is an unbiased stochastic version of Σ wᵢⱼ ∇[−log vᵢⱼ], up to a constant factor.
- Each visit with head i draws m = `negative_sample_rate` tails uniformly at random. Only yᵢ receives the repulsive step.

**The consequence (Damrich & Hamprecht 2021).**

- **Repulsion weights.** The expected repulsion on a pair (i, l) is proportional to the heads' degrees times m/n, **not** to (1 − w_il). Heads are sampled in proportion to their degree, and tails uniformly. So UMAP's SGD minimizes an **effective loss** whose repulsive weights depend on node degrees and on m/n. Its optimum does not satisfy vᵢⱼ ≈ wᵢⱼ.
- **Negative sampling is not a sample of the CE gradient.** Repulsion is applied even to sampled points that are actual neighbors, and its total strength is set by m rather than by Σ(1 − w).
- **Implications they draw.** The fine values of wᵢⱼ matter less than the graph's support, and UMAP's high-dimensional "fuzzy" weights are largely not reproduced in the embedding *[their analysis; empirical parts depend on datasets studied]*.

**Contrastive view (Damrich, Böhm, Hamprecht & Kobak 2023).** UMAP's update is **negative sampling** in the word2vec sense, applied to an unnormalized kernel. t-SNE corresponds to **noise-contrastive estimation** with a learned or global normalizer Z. Changing the effective normalization moves continuously between UMAP-like and t-SNE-like embeddings.

**Attraction–repulsion spectrum (Böhm, Berens & Kobak 2022).** Increasing the attraction-to-repulsion ratio moves along a one-parameter family: t-SNE (ratio 1) → t-SNE with exaggeration ≈ 4, visually similar to UMAP → Laplacian eigenmaps (ratio → ∞). This explains UMAP's tighter, more separated clusters as **stronger relative attraction**, not as a property of the fuzzy-set construction.

## 5. Relation to Laplacian eigenmaps and spectral initialization

Laplacian eigenmaps (Belkin & Niyogi 2003) minimize Σ wᵢⱼ‖yᵢ − yⱼ‖² subject to YᵀDY = I and Yᵀ D𝟙 = 0. The solution is the bottom nontrivial generalized eigenvectors of (D − W, D), equivalently of the normalized Laplacian I − D^{−1/2}WD^{−1/2} after a change of variables. UMAP's default initialization is exactly this embedding of its own graph, rescaled to [−10, 10]. Disconnected components are laid out separately and arranged by a meta-embedding.

Since UMAP's attraction-dominant regime approaches eigenmaps (§4), spectral initialization places the optimization near a sensible global arrangement. **Kobak & Linderman (2021)** showed that much of UMAP's reputation for "better global structure" than t-SNE comes from this initialization: t-SNE with PCA or spectral initialization preserves global structure comparably, and UMAP with random initialization loses much of it.

## 6. Design paradigm

UMAP is a **neighbor-embedding / force-directed graph layout** method with a probabilistic loss, optimized by **contrastive SGD**:

- **Graph construction:** adaptive kNN kernels, in the spirit of Isomap, LLE and spectral methods.
- **Loss:** a per-edge binary cross-entropy between graph weights and kernel similarities.
- **Optimizer:** edge sampling plus negative sampling, as in LargeVis (Tang, Liu, Zhang & Mei 2016) and word2vec.

It sits on the same axis as Fruchterman–Reingold and ForceAtlas2 graph drawing; Böhm et al. (2022) place ForceAtlas2 on the same attraction–repulsion spectrum. The design choice that buys speed is dropping the global normalization: every update is local, so the method parallelizes (lock-free, Hogwild-style, when no seed is set) and scales linearly in |E| per epoch.

## 7. Edge cases

- **Duplicate points.** Zero distances would make ρᵢ = 0 and break the kernel. The code takes ρᵢ from the smallest **nonzero** distance. Many exact duplicates still create degenerate kNN sets. Deduplicate first, or accept warnings.
- **Disconnected kNN graph.** Components are placed independently. Their relative positions and spacing carry no information. Small k makes this more likely.
- **Outliers.** Local connectivity guarantees every point at least one full-strength edge, so an outlier is pulled onto its nearest cluster rather than isolated. That's good for readability and bad for anomaly detection.
- **Density.** The per-point normalization deliberately equalizes local density, so dense and sparse clusters look the same size. densMAP (Narayan, Berger & Cho 2021) adds a term preserving local radius.
- **High ambient dimension.** Distance concentration makes kNN noisy. Reduce to about 50 PCA components first (standard in single-cell pipelines). Choose the metric deliberately, e.g. cosine for text embeddings.
- **k relative to n.** With k comparable to n (Level 3's toy), cross-cluster edges are as strong as within-cluster ones, and the layout is a chain rather than islands.
- **Out-of-sample transform.** New points are placed by kNN into the training data, initialized at a weighted average of their neighbors' embeddings, then optimized with the training layout fixed. Points unlike the training data are placed confidently anyway.
- **Reproducibility.** A fixed seed forces single-threaded SGD. Parallel runs differ by race conditions as well as by randomness.
- **Clustering on the embedding.** Running HDBSCAN on a UMAP embedding (low d, `min_dist=0`) is common and often effective, but clusters can be artefacts of k, min_dist and the effective loss. Validate in the original space.

## 8. Practical optimizations

- **Numba-compiled kernels** for neighbor search, kernel calibration and SGD.
- **NN-descent** with random-projection-tree initialization and a `low_memory` mode. Reuse a precomputed kNN graph (`precomputed_knn`) across parameter sweeps over `min_dist`.
- **Edge pruning:** drop edges with w < w_max/n_epochs, since they would be sampled less than once.
- **GPU implementations** (RAPIDS cuML) give large speedups on millions of points.
- **Parametric UMAP** (Sainburg, McInnes & Gentner 2021) trains a neural encoder on the same loss: fast inference, an invertible-ish decoder option and semi-supervised variants.
- **Supervised and semi-supervised UMAP:** combine the data graph with a label graph by fuzzy intersection (`target_weight`).
- **AlignedUMAP:** embeds related datasets (time slices, parameter sweeps) with an alignment penalty.

## 9. Complexity derivation

- **kNN:** exact O(n²D); NN-descent with empirically about O(n^1.14) distance evaluations (Dong, Charikar & Li 2011), O(nk) memory.
- **Calibration:** n binary searches, each up to 64 iterations over k − 1 neighbors: O(64nk).
- **Graph:** symmetrization and pruning are sparse operations, O(nk).
- **Spectral initialization:** Lanczos/ARPACK (or LOBPCG beyond 2 million rows) on a matrix with O(nk) nonzeros. Each matvec costs O(nk), and the iteration count depends on spectral gaps.
- **SGD:** per epoch Σ_e (w_e/w_max) ≤ |E| edge visits, each costing O(d) plus m negative samples at O(d). Total O(n_epochs·|E|·(1 + m)·d) = O(n_epochs·nk·m·d).

Overall the cost is near-linear in n after the kNN graph. The kNN step dominates for large D.

## 10. One SGD visit as state transitions

```mermaid
stateDiagram-v2
    [*] --> Due: epoch counter reaches the next visit time of edge e
    Due --> Attract: compute r² between head i and tail j
    Attract --> Negatives: move i toward j and j toward i, each step clipped to ±4
    Negatives --> Negatives: draw random l and push i away from l (repeat m times)
    Negatives --> Reschedule: next visit time += w_max / w_e
    Reschedule --> [*]
```

## 11. Annotated pseudocode: one epoch

```
Epoch(Y, edges (i, j, w), next, next_neg, period, period_neg, epoch t, α, a, b, γ = 1, m = 5):
    for each edge e = (i, j):
        if next[e] ≤ t:                                  # visited ≈ w_e/w_max times per epoch
            r² ← ‖yᵢ − yⱼ‖²
            c ← −2ab·r^{2(b−1)} / (1 + a·r^{2b})         # attractive coefficient (< 0)
            Δ ← clip(c·(yᵢ − yⱼ), −4, 4)                 # per coordinate
            yᵢ ← yᵢ + α·Δ;  yⱼ ← yⱼ − α·Δ                # both ends move during fit
            next[e] ← next[e] + period[e]                # period = w_max / w_e
            n_neg ← ⌊(t − next_neg[e]) / period_neg[e]⌋  # period_neg = period / m
            repeat n_neg times:
                l ← uniform random vertex                 # may be a true neighbor: biased repulsion (§4)
                r² ← ‖yᵢ − y_l‖²
                if r² > 0: c ← 2γb / ((0.001 + r²)(1 + a·r^{2b}))
                else: skip if l = i, else c ← 0
                yᵢ ← yᵢ + α·clip(c·(yᵢ − y_l), −4, 4)     # only the head moves
            next_neg[e] ← next_neg[e] + n_neg·period_neg[e]
    α ← α₀·(1 − t/n_epochs)                               # linear decay
```

## 12. Synthesis

UMAP is two well-chosen engineering decisions on top of an elegant but non-binding theory. First, a kNN graph with per-point adaptive kernels and fuzzy-union symmetrization. Second, a layout by contrastive SGD on an unnormalized heavy-tailed kernel, which makes every update local and the method linear-time. Its behaviour relative to t-SNE is explained by the attraction–repulsion balance (stronger effective attraction) and by spectral initialization, not by the fuzzy-set formalism. What negative sampling actually optimizes differs from the stated cross-entropy. What the map preserves, neighborhoods, is well supported empirically. What it doesn't preserve (distances between clusters, sizes, densities) follows directly from what enters the loss.
