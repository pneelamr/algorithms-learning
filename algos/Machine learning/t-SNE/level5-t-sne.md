# t-SNE — Level 5: Graduate

> **Example problems:** Visualizing MNIST digits in 2D, Single-cell RNA-seq visualization, Word-embedding visualization  ·  **Type:** Unsupervised — nonlinear dimensionality reduction (visualization)  ·  **Guarantee:** Non-convex KL objective → local optima, run-to-run variation; preserves local neighborhoods, not global distances or cluster sizes; O(n²), O(n log n) with Barnes–Hut
> **Used for:** Visualizing high-dimensional data in 2D/3D while keeping similar points close together
> **Level 5 of 6** — graduate: perplexity calibration as a monotone root-find, the KL gradient for general Student-t kernels, invariants, early exaggeration as power iteration on the graph Laplacian, Barnes–Hut and FFT force approximation, edge cases, numerics. See sibling files for other levels.

---

## 1. Setup and notation

Data x₁, …, xₙ ∈ ℝᴰ with squared distances dᵢⱼ² = ‖xᵢ − xⱼ‖². Embedding Y ∈ ℝⁿˣˢ with rᵢⱼ² = ‖yᵢ − yⱼ‖².

- **Input affinities:** a symmetric P with p_ij ≥ 0, p_ii = 0, Σ_{i≠j} p_ij = 1. For t-SNE, p_ij = (p_{j|i} + p_{i|j})/2n, with p_{j|i} ∝ exp(−βᵢ dᵢⱼ²) and βᵢ = 1/(2σᵢ²).
- **Output kernel:** for ν > 0 degrees of freedom, w_ν(r) = (1 + r²/ν)^{−(ν+1)/2}. t-SNE is ν = 1, so w = (1 + r²)⁻¹; symmetric SNE is the Gaussian limit ν → ∞ (up to scaling).
- **Output affinities:** q_ij = w_ij / Z with Z = Σ_{k≠l} w_kl.
- **Cost:** C(Y) = KL(P ‖ Q) = Σ_{i≠j} p_ij log p_ij − Σ_{i≠j} p_ij log q_ij.
- **Graph Laplacian of P:** L_P = diag(P1) − P, which is positive semidefinite, with L_P 1 = 0.

## 2. Perplexity calibration is a well-posed 1-D root-find

Fix i and write πⱼ(β) = exp(−β dᵢⱼ²) / Σ_k exp(−β dᵢₖ²) over the n − 1 other points. In nats, H(β) = log Σ_k e^{−β dᵢₖ²} + β E_π[d²].

**Lemma.** dH/dβ = −β · Var_π(d²) ≤ 0, with strict inequality unless all dᵢⱼ² are equal.

*Proof.* d/dβ log Σ e^{−βd²} = −E_π[d²], and d/dβ E_π[d²] = −Var_π(d²). Substituting gives −E[d²] + E[d²] − β Var(d²). ∎

So the perplexity 2^{H} decreases strictly and continuously from n − 1 (at β = 0) to m (as β → ∞), where m is the number of points tied at the minimum distance. Every target u ∈ (m, n − 1) has a **unique** βᵢ, and bisection on β (or on log β) finds it to tolerance ε in O(log(1/ε)) evaluations. If there are more than u exact duplicates of xᵢ, the target is unreachable and implementations clamp β; deduplicate first. Dense regions get large βᵢ (narrow bandwidth) and sparse regions small βᵢ. That makes P approximately **density-normalized**, which is the root cause of t-SNE's blindness to cluster density.

## 3. The gradient, for any Student-t kernel

**Proposition.** For w_ν as above,

∂C/∂yᵢ = (2(ν+1)/ν) Σⱼ (p_ij − q_ij) · (1 + rᵢⱼ²/ν)⁻¹ · (yᵢ − yⱼ).

For ν = 1 this is 4 Σⱼ (p_ij − q_ij) w_ij (yᵢ − yⱼ).

*Proof.* Using Σp = 1, C = const − Σ_{k≠l} p_kl log w_kl + log Z. Since −log w_kl = ((ν+1)/2) log(1 + r_kl²/ν), we get ∂(−log w_kl)/∂yᵢ = ((ν+1)/ν)(1 + r_kl²/ν)⁻¹(yᵢ − y_l) when k = i (and symmetrically when l = i). Each unordered pair appears twice, so the first term contributes (2(ν+1)/ν) Σⱼ p_ij (1 + rᵢⱼ²/ν)⁻¹(yᵢ − yⱼ). Next, ∂ log Z/∂yᵢ = Z⁻¹ Σ_{k≠l} ∂w_kl/∂yᵢ = Z⁻¹ Σ_{k≠l} w_kl ∂(log w_kl)/∂yᵢ = −(2(ν+1)/ν) Σⱼ q_ij (1 + rᵢⱼ²/ν)⁻¹(yᵢ − yⱼ). Add the two. ∎

**Invariants and symmetries.**

1. **Momentum conservation.** The pair term for (i, j) is the negative of the term for (j, i), so Σᵢ ∂C/∂yᵢ = 0. Gradient descent (with or without momentum) keeps the centroid of Y fixed.
2. **Isometry invariance.** C depends only on the distances rᵢⱼ, so any rotation, reflection or translation of a minimizer is also a minimizer. Run-to-run differences are partly this symmetry and partly genuinely different local minima.
3. **Not scale-invariant.** The kernel has a natural length scale (1 for ν = 1), so maps have a definite size. Under exaggeration they contract; afterwards they expand slowly (with n points, the embedding diameter typically grows with n).
4. **Long-range scale-freeness.** For r ≫ 1, w ≈ r⁻², so the repulsion between two distant groups of m₁ and m₂ points behaves like that between two points of "mass" m₁ and m₂. This is what lets well-separated clusters be placed independently of each other's internal layout.

## 4. The physical view: springs and charges

Split −∂C/∂yᵢ (ν = 1) into

F^attr_i = −4 Σⱼ p_ij w_ij (yᵢ − yⱼ)  and  F^rep_i = (4/Z) Σⱼ w_ij² (yᵢ − yⱼ).

Attraction is a sum over the **sparse** graph P: with k-NN affinities it has O(nu) terms. Repulsion is an all-pairs n-body sum over a kernel w², plus the global normalizer Z = Σ w. Every scalable t-SNE is a fast n-body solver for these two sums:

- **Barnes–Hut** (van der Maaten 2014). Build a quadtree on Y. When computing the force on yᵢ, summarize a cell C of N_C points with center of mass y_C by N_C w(yᵢ, y_C)² (yᵢ − y_C) whenever r_C / ‖yᵢ − y_C‖ < θ, where r_C is the cell's diagonal. That gives O(n log n) per iteration. θ = 0 is exact; θ = 0.5 is the common default. Z is accumulated in the same traversal.
- **FFT interpolation** (FIt-SNE; Linderman, Rachh, Hoskins, Steinerberger & Kluger 2019). The repulsive sums are convolutions of smooth kernels with point masses. Interpolate the masses onto an equispaced grid of Lagrange nodes, convolve with the kernel by FFT, and interpolate back. That gives O(n) per iteration with an error controlled by grid density, and it beats Barnes–Hut once n is above roughly 10⁵ *(crossover point approximate, implementation-dependent)*.

## 5. Early exaggeration is power iteration on the Laplacian

During exaggeration, attraction is multiplied by α and the map starts tiny (std ≈ 10⁻⁴), so rᵢⱼ² ≪ 1 and w_ij ≈ 1. Then

∂C/∂yᵢ ≈ 4α Σⱼ p_ij (yᵢ − yⱼ) − (4/(n(n−1))) Σⱼ (yᵢ − yⱼ) = 4α (L_P Y)ᵢ − (4/(n−1)) (yᵢ − ȳ).

So one gradient step is approximately

Y ← [ I − 4ηα L_P + (4η/(n−1)) (I − 11ᵀ/n) ] Y,

a power iteration with the matrix I − 4ηα L_P plus a small uniform expansion. If P has k nearly disconnected clusters, L_P has k eigenvalues near 0 with near-piecewise-constant eigenvectors. Components of Y along the other eigenvectors decay geometrically, so **each cluster contracts toward a point**, and the cluster positions are given by the bottom eigenvectors. That is spectral clustering / Laplacian eigenmaps.

- **Linderman & Steinerberger (2019)** made this rigorous: under exaggeration, well-clustered data (P approximately block-structured, with a spectral-gap condition) contracts so that each cluster's embedding shrinks into a small region, at a geometric rate in the iteration count *(informal paraphrase of their theorem; see the paper for the exact conditions)*.
- **Arora, Hu & Kothari (2018)** proved that t-SNE with early exaggeration produces a "full visualization" for well-separated, spherical-like clusters, given suitable α and η.
- **Cai & Ma (2022)** analyzed both phases as gradient flows: the exaggeration stage acts as implicit spectral clustering, and the embedding stage expands the clusters.

The same linearization explains the *attraction–repulsion spectrum* (Böhm, Berens & Kobak 2022): keeping exaggeration ρ > 1 throughout moves the result from t-SNE (ρ = 1) toward UMAP-like (ρ ≈ 4) and Laplacian eigenmaps (ρ → ∞), trading local detail for continuity and global structure.

## 6. What the objective does and does not see

- **KL(P ‖ Q) is a recall-type loss.** Missing a true neighbor (p ≫ q) costs a lot; drawing a false neighbor (q ≫ p) costs little. Venna, Peltonen, Nybo, Aidos & Kaski (2010) formalize this: KL(P‖Q) relates to smoothed recall and KL(Q‖P) to smoothed precision; NeRV mixes the two.
- **Density is normalized away** (§2), so cluster areas reflect point counts more than spreads. Density-preserving variants (den-SNE, densMAP; Narayan, Berger & Cho 2021) add a term for the local radius.
- **Global geometry is constrained only through repulsion,** which treats all non-neighbors alike. Distances between clusters are therefore set mainly by the initialization and by α, not by the data. PCA initialization helps (Kobak & Linderman 2021), but it is a heuristic, not a guarantee.
- **The crowding argument, quantitatively.** Matching an input Gaussian similarity at distance d to a Cauchy output similarity at r gives roughly 1 + r² ∝ exp(d²/2σ²), so r grows exponentially in d²/2σ². Moderate input distances are stretched enormously; that is exactly what opens gaps between clusters, and why gap sizes are not metric information.

## 7. Edge cases

- **Perplexity close to n:** if u ≥ n − 1 the search can't be solved. Near that, P becomes almost uniform and the map is a featureless disk.
- **Duplicates and ties:** see §2. Exact duplicates collapse to one location, which is harmless but distorts the per-point perplexities.
- **Numerical underflow:** for large dᵢⱼ², e^{−βd²} underflows. Subtract minⱼ dᵢⱼ² inside the exponent (log-sum-exp), and clip p and q at machine epsilon when evaluating the KL.
- **Very large n with a fixed u:** P becomes very local, clusters fragment, and optimization with the default η stalls in a compressed state. Remedies: η ∝ n, longer or stronger exaggeration, multi-scale or larger perplexity (Kobak & Berens 2019; Belkina et al. 2019).
- **Outliers:** symmetrization guarantees Σⱼ p_ij ≥ 1/(2n), so they get placed, often at the periphery of the cluster they're nearest to.
- **Structure-free data:** low perplexity on pure noise can produce apparent clumps. Validate clusters outside the map.
- **Out-of-sample points:** there is no map x ↦ y. Options: optimize new points against a fixed embedding (openTSNE), learn a parametric map (van der Maaten 2009), or rerun.

## 8. Practical optimizations

- **Sparse P:** k-NN with k = ⌊3u⌋, using a vantage-point tree (exact) or approximate methods such as Annoy, HNSW or NN-descent. Per-point bandwidths are calibrated on those k neighbors only.
- **Initialization:** PCA scaled to std 10⁻⁴ (deterministic, keeps coarse global layout). Random init plus seed averaging is not recommended.
- **Step size:** η = n/α keeps the effective step of the exaggeration phase stable as n grows; gains (delta-bar-delta, Jacobs 1988) and momentum 0.5 → 0.8 are standard.
- **Phases:** early exaggeration (α = 12, 250 iterations in scikit-learn); optionally *late exaggeration* to tighten clusters for very large n.
- **Hardware:** GPU implementations (e.g. t-SNE-CUDA, Chan et al. 2018) reach very large n *(reported speedups depend heavily on hardware and settings)*.

## 9. Complexity derivation

- **Affinities.** Exact: O(n²D) distances plus O(n² log(1/ε)) bisection. Sparse: k-NN at about O(n log n · D) with a VP-tree on moderate D (worse in very high D, hence PCA to about 50 dimensions first), then O(nk log(1/ε)) bisection.
- **Iteration.** Exact: O(n²s) for Q and the gradient. Barnes–Hut: building the tree is O(n log n) (depth O(log n) for non-degenerate inputs); each point visits O(log n) cells for fixed θ, so O(n log n) total; attraction costs O(nk). FFT: O(n p²) for interpolation with p nodes per interval, plus O(M log M) for the FFT on M grid points, which is O(n) when M is fixed.
- **Memory.** Exact O(n²); sparse O(nk).
- **Total.** O(n²(D + T)) exact versus O(n log n · (D + T)) with Barnes–Hut, for T iterations.

## 10. Optimization phases

```mermaid
stateDiagram-v2
    [*] --> Calibrate: k-NN graph, bisect each βᵢ to perplexity u
    Calibrate --> Symmetrize: p_ij = (p_j|i + p_i|j) / 2n
    Symmetrize --> Init: Y = scaled PCA (std 1e-4)
    Init --> Exaggerate: P scaled by α, momentum 0.5
    Exaggerate --> Exaggerate: power-iteration-like contraction of clusters
    Exaggerate --> Embed: after T_ex iterations
    Embed --> Embed: momentum 0.8, clusters expand and refine
    Embed --> [*]: T iterations or stalled KL
```

## 11. Annotated pseudocode: one Barnes–Hut gradient evaluation

```
BH_Gradient(Y ∈ ℝⁿˣ², sparse P (k-NN), θ = 0.5):
    tree ← Quadtree(Y)                           # each cell stores count N_C and center of mass y_C
    # --- attraction: sparse, O(nk) ---
    for (i, j) with p_ij > 0:
        w ← 1 / (1 + ‖yᵢ − yⱼ‖²)
        F_attr[i] += p_ij · w · (yᵢ − yⱼ)
    # --- repulsion and normalizer: n-body, O(n log n) ---
    Ẑ ← 0
    for i in 1..n:
        stack ← [tree.root]
        while stack not empty:
            C ← pop(stack)
            if C is empty or C is the leaf holding only yᵢ: continue
            δ ← yᵢ − y_C ;  r² ← ‖δ‖²
            if C is a leaf or diag(C)² < θ² · r²:  # far enough: treat C as one point of mass N_C
                w ← 1 / (1 + r²)
                Ẑ += N_C · w                     # contributes to Z = Σ_{k≠l} w_kl
                F_rep_raw[i] += N_C · w² · δ
            else:
                push the children of C
    # --- combine: ∂C/∂yᵢ = 4 (F_attr[i] − F_rep_raw[i] / Ẑ) ---
    return 4 · (F_attr − F_rep_raw / Ẑ)
```

The approximation error comes only from the far-field summaries. It goes to zero as θ → 0 and is controlled by the cells' angular size, as in classical Barnes–Hut n-body simulation. Exaggeration multiplies the attraction term by α.

## 12. Synthesis

t-SNE is a two-stage algorithm hiding inside one objective. The calibrated, density-normalized input graph P defines *who must stay together*. The heavy-tailed output kernel gives the room to keep them together in two dimensions. Optimization is non-convex, but it has a well-understood structure: an early phase that acts like power iteration on L_P (spectral clustering), then an expansion phase governed by n-body repulsion. The practical engineering is fast n-body summation (Barnes–Hut, FFT) plus step-size and initialization rules that scale with n. Its outputs are trustworthy about neighborhoods and cluster membership, and largely uninformative about densities and inter-cluster distances, by construction rather than by accident.
