# t-SNE — Level 4: Undergraduate CS

> **Example problems:** Visualizing MNIST digits in 2D, Single-cell RNA-seq visualization, Word-embedding visualization  ·  **Type:** Unsupervised — nonlinear dimensionality reduction (visualization)  ·  **Guarantee:** Non-convex KL objective → local optima, run-to-run variation; preserves local neighborhoods, not global distances or cluster sizes; O(n²), O(n log n) with Barnes–Hut
> **Used for:** Visualizing high-dimensional data in 2D/3D while keeping similar points close together
> **Level 4 of 6** — undergrad: precise objective and gradient, pseudocode with the standard optimization tricks, Big-O (exact, Barnes–Hut, FFT), choosing perplexity, reading the plot, Python, mermaid. See sibling files for other levels.

---

## Problem statement

Input: points x₁, …, xₙ ∈ ℝᴰ (or just their pairwise distances), a **perplexity** u (typically 5–50), and an output dimension s (2 or 3).

Output: an embedding y₁, …, yₙ ∈ ℝˢ.

**Input affinities (Gaussian, per-point bandwidth).**

p_{j|i} = exp(−‖xᵢ − xⱼ‖² / 2σᵢ²) / Σ_{k≠i} exp(−‖xᵢ − x_k‖² / 2σᵢ²),  p_{i|i} = 0,

where each σᵢ is chosen by binary search so that Perp(Pᵢ) = 2^{H(Pᵢ)} = u, with H(Pᵢ) = −Σⱼ p_{j|i} log₂ p_{j|i}. Then symmetrize:

p_ij = (p_{j|i} + p_{i|j}) / 2n,  so p_ij = p_ji and Σ_{i≠j} p_ij = 1.

**Output affinities (Student-t with one degree of freedom, i.e. Cauchy).**

w_ij = (1 + ‖yᵢ − yⱼ‖²)⁻¹,  Z = Σ_{k≠l} w_kl,  q_ij = w_ij / Z.

**Objective.** Minimize the Kullback–Leibler divergence

C(Y) = KL(P ‖ Q) = Σ_{i≠j} p_ij log(p_ij / q_ij).

**Gradient** (van der Maaten & Hinton 2008):

∂C/∂yᵢ = 4 Σⱼ (p_ij − q_ij) · w_ij · (yᵢ − yⱼ).

## Why these choices (correctness intuition)

**Where the gradient comes from.** Since Σp_ij = 1, C = const − Σ p_ij log w_ij + log Z. The first term gives ∂/∂yᵢ = 4 Σⱼ p_ij w_ij (yᵢ − yⱼ), because −log w_ij = log(1 + ‖yᵢ − yⱼ‖²) has gradient 2w_ij(yᵢ − yⱼ) and each pair appears twice. The second gives −4 Σⱼ q_ij w_ij (yᵢ − yⱼ). Together:

- **Attraction**, 4 Σⱼ p_ij w_ij (yᵢ − yⱼ): springs between input neighbors. Sparse, because p_ij ≈ 0 outside each point's few nearest neighbors.
- **Repulsion**, −(4/Z) Σⱼ w_ij² (yᵢ − yⱼ): every point pushes on every other, like charged particles. Dense: this is the n-body part.

**The KL asymmetry decides what is kept.** A pair with large p and small q (neighbors drawn far apart) costs a lot: p·log(p/q) blows up. A pair with small p and large q (strangers drawn close) costs little. So t-SNE is built to keep **local neighborhoods**, and has no term at all that rewards matching large distances.

**Why the heavy tail (the crowding problem).** In D dimensions a point can have many neighbors at the same moderate distance; in 2D there isn't room for them all. With a Gaussian in the output too (symmetric SNE), the moderate-distance points are squeezed toward the center and clusters merge. The Cauchy kernel decays like 1/d², so a moderate input distance can be represented by a much larger output distance at little cost, which opens gaps between clusters. At long range 1/(1 + d²) ≈ 1/d², so far-apart clusters interact roughly like single points, independent of the map's scale.

**Why symmetrize.** In the conditional version an outlier xᵢ has tiny p_{i|j} for every j, so its position barely affects the cost. With p_ij = (p_{j|i} + p_{i|j})/2n we get Σⱼ p_ij > 1/(2n) for every i, so every point gets placed. The joint form also gives the simpler gradient above.

**Termination and what's guaranteed.** C is bounded below by 0 and smooth, so gradient descent with a small enough step decreases C and approaches a stationary point. C is **non-convex**, so that point is a local minimum that depends on the initialization and the random seed. Nothing is promised about global distances, cluster sizes or densities. Implementations stop after a fixed iteration count or when progress stalls.

## Pseudocode (exact t-SNE with the standard optimization tricks)

```
TSNE(X ∈ ℝⁿˣᴰ, u = 30, s = 2, T = 1000, η = learning rate, α = 12, T_ex = 250):
    # 1. Input affinities
    D² ← squared pairwise distances                     # O(n²D)
    for i in 1..n:
        binary-search βᵢ = 1/(2σᵢ²) so that 2^{H(Pᵢ)} = u   # ~50 halvings per point
        p_{j|i} ← exp(−βᵢ D²ᵢⱼ) / Σ_{k≠i} exp(−βᵢ D²ᵢₖ)
    P ← (P_cond + P_condᵀ) / (2n)

    # 2. Initialization
    Y ← first s principal components of X, rescaled to a tiny spread (std ≈ 1e−4)
        (or i.i.d. N(0, 1e−4) for random init)
    V ← 0 ;  gains ← 1                                    # velocity and per-coordinate gains

    # 3. Gradient descent with momentum
    for t in 1..T:
        E ← α if t ≤ T_ex else 1                          # early exaggeration
        μ ← 0.5 if t ≤ T_ex else 0.8                      # momentum schedule
        W ← [1 / (1 + ‖yᵢ − yⱼ‖²)],  Z ← Σ_{k≠l} W_kl,  Q ← W / Z
        G ← for each i: 4 Σⱼ (E·p_ij − q_ij) W_ij (yᵢ − yⱼ)
        gains ← gains + 0.2 where sign(G) ≠ sign(V), gains × 0.8 elsewhere   # delta-bar-delta
        gains ← max(gains, 0.01)
        V ← μV − η · gains ⊙ G
        Y ← Y + V
    return Y
```

The tricks matter in practice:

- **Early exaggeration** multiplies all p_ij by α for the first iterations. Attraction then dominates, clusters contract and separate before repulsion fine-tunes them. The original paper used α = 4 for 50 iterations; scikit-learn uses α = 12 for 250.
- **Momentum and gains** speed up the long, flat descent.
- **Initialization:** PCA initialization makes runs reproducible and keeps more of the global layout than random starts (Kobak & Linderman 2021).

## Complexity

| Version | Input affinities | Per iteration | Memory |
|---|---|---|---|
| Exact | O(n²D) distances + O(n²) per σ-search pass | O(n²) | O(n²) |
| Barnes–Hut (van der Maaten 2014) | k-NN with k ≈ 3u: O(n log n) with a vantage-point tree (or approximate k-NN) | O(n log n): sparse attraction O(nu), quadtree repulsion | O(nu) |
| FFT-interpolation (FIt-SNE, Linderman et al. 2019) | approximate k-NN | O(n) repulsion via interpolation on a grid + FFT | O(nu + grid) |

With T ≈ 1000 iterations, exact t-SNE costs O(n²(D + T)). **Scale check:** a dense float64 P for all 70,000 MNIST digits has 4.9 × 10⁹ entries, about 39 GB, which is why the exact method is limited to a few thousand points. Barnes–Hut handles all of MNIST on a laptop; FFT-based implementations scale to millions of points. Barnes–Hut needs a quadtree (s = 2) or octree (s = 3), so the fast methods support only s ≤ 3; scikit-learn's Barnes–Hut mode rejects `n_components` ≥ 4.

## Choosing parameters

- **Perplexity u.** The paper's range is 5–50; scikit-learn's default is 30. It must be smaller than n − 1 (the perplexity of a uniform distribution over the other n − 1 points). Small u gives many small, possibly spurious clusters; large u merges clusters and shows more global structure. Look at several values.
- **Learning rate.** If it's too small, the map stays compressed and unconverged; too large and points scatter into a uniform ball. A rule that scales with n works well: η = n/α (Belkina et al. 2019); scikit-learn's `learning_rate='auto'` uses max(n / α / 4, 50).
- **Iterations.** 1,000 is the usual default; large datasets often need more, or a larger learning rate.
- **Preprocessing.** Reduce very high-dimensional data to about 50 dimensions with PCA first. That's faster and removes noise from the distances. Choose the metric deliberately: Euclidean for pixels, cosine for word embeddings.

## Reading a t-SNE plot

- **Trust:** which points are near each other; whether a group is well separated from its surroundings.
- **Don't trust:** cluster sizes (dense clusters get expanded, sparse ones contracted), distances between clusters, or absolute coordinates.
- **Check:** rerun with other perplexities and seeds; color by known labels or features; compute a neighborhood-preservation score such as trustworthiness (`sklearn.manifold.trustworthiness`).

## In Python

```python
from sklearn.datasets import load_digits
from sklearn.manifold import TSNE

X, y = load_digits(return_X_y=True)   # 1,797 handwritten digits, 8×8 = 64 pixels (a small MNIST-like set)
Y = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(X)
# Y: 1797 × 2 coordinates; scatter-plot them coloured by y.
# For full MNIST (70,000 × 784), first reduce to 50 dims with sklearn.decomposition.PCA.
```

Version notes (from the scikit-learn changelogs): `TSNE` was added in 0.15 (July 2014); the Barnes–Hut approximation (`method="barnes_hut"`, today's default) arrived in 0.17 (November 2015); 1.2 (December 2022) changed the defaults to `init="pca"` and `learning_rate="auto"`; 1.5 (May 2024) renamed `n_iter` to `max_iter`. There is no `transform` method: t-SNE can't place new points. **openTSNE** and **FIt-SNE** are faster standalone implementations, and openTSNE can add new points to an existing embedding.

## Control flow

```mermaid
flowchart TD
    A["Data X: n points × D features"] --> B{"D large?"}
    B -- yes --> C["PCA to about 50 dims"]
    B -- no --> D["Pairwise distances (exact) or k-NN graph with k ≈ 3·perplexity"]
    C --> D
    D --> E["Binary-search each σᵢ so that perplexity of Pᵢ = u"]
    E --> F["Symmetrize: p_ij = (p_j|i + p_i|j) / 2n"]
    F --> G["Initialize Y: scaled PCA or tiny random"]
    G --> H["Compute Q with Student-t kernel; gradient = attraction − repulsion"]
    H --> I{"t ≤ exaggeration phase?"}
    I -- yes --> J["Use α·P, momentum 0.5"]
    I -- no --> K["Use P, momentum 0.8"]
    J --> L["Update Y with gains and momentum"]
    K --> L
    L --> M{"t = T or no progress?"}
    M -- no --> H
    M -- yes --> N["Output 2-D/3-D map Y"]
```

## Where it sits

- **PCA** (earlier in this list) is the linear, exact, global counterpart, and the usual preprocessing and initialization step for t-SNE.
- **k-nearest neighbors** supplies the sparse input affinities in every scalable implementation.
- **DBSCAN / HDBSCAN** are often run on t-SNE maps to label islands. That's risky, because t-SNE distorts densities and inter-cluster gaps.
- **UMAP** (McInnes, Healy & Melville 2018) is the main alternative. It optimizes a different, sampled objective and is usually faster; Level 6 explains how close the two are.

## One-line summary

t-SNE turns distances into perplexity-calibrated Gaussian neighbor probabilities, then moves points in 2D so that heavy-tailed Student-t probabilities match them under KL divergence: springs between neighbors, repulsion between everyone. It is optimized by gradient descent with exaggeration and momentum in O(n²) per iteration, or O(n log n) with Barnes–Hut. It preserves neighborhoods, not distances.
