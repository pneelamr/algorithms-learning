# k-means — Level 5: Graduate

> **Example problems:** Customer segmentation, Image color quantization, Document clustering  ·  **Type:** Unsupervised — clustering  ·  **Guarantee:** Lloyd iterations never increase the objective and terminate, but reach a local optimum only; k-means++ seeding is O(log k)-competitive in expectation
> **Used for:** Partitioning unlabeled data into k compact groups around centroids
> **Level 5 of 6** — graduate: equivalent formulations, Lloyd as alternating minimization, hardness, the k-means++ proof, probabilistic and Bregman views, edge cases, accelerated Lloyd. See sibling files for other levels.

---

## 1. Setup and equivalent formulations

Let X ∈ ℝⁿˣᵈ with rows xᵢ, and let 𝒞 = {C₁, …, C_k} be a partition with means μⱼ and sizes nⱼ. The k-means objective is

W(𝒞) = Σⱼ Σ_{i∈Cⱼ} ‖xᵢ − μⱼ‖².

Four equivalent forms, each useful elsewhere:

1. **Centroid form** (above). Optimizing over centres and assignments jointly gives min over μ of Σᵢ minⱼ ‖xᵢ − μⱼ‖²: a piecewise-quadratic, non-convex function of μ ∈ ℝᵏᵈ.
2. **Pairwise form.** W = Σⱼ (1/(2nⱼ)) Σ_{i,l∈Cⱼ} ‖xᵢ − x_l‖². It needs only inner products, hence **kernel k-means**.
3. **ANOVA decomposition.** T = W + B, where T = Σᵢ ‖xᵢ − x̄‖² is fixed and B = Σⱼ nⱼ‖μⱼ − x̄‖². Minimizing within-cluster scatter is the same as maximizing between-cluster scatter.
4. **Trace form.** With the normalized indicator H ∈ ℝⁿˣᵏ (H_{ij} = 1/√nⱼ if i ∈ Cⱼ, else 0), HᵀH = I_k and, for centred X, W = tr(XXᵀ) − tr(HᵀXXᵀH). Relaxing H to *any* orthonormal n × k matrix gives the top-k eigenvectors of the Gram matrix XXᵀ: **PCA is the continuous relaxation of k-means** (Zha, He, Ding, Simon & Gu 2001; Ding & He 2004). For centred data the constant vector always lies in span(H) and is orthogonal to X's columns, so only k − 1 directions do useful work: OPT_k ≥ Σ_{j≥k} σⱼ², the residual of the best rank-(k − 1) approximation. On the Level 3 customers the scatter-matrix eigenvalues are 117 and 67, so OPT₂ ≥ 67; the true OPT₂ is 87.

## 2. Lloyd's algorithm as alternating minimization

Write the joint objective J(c, μ) = Σᵢ ‖xᵢ − μ_{cᵢ}‖² over discrete labels c ∈ [k]ⁿ and continuous centres μ.

- **c-step:** cᵢ ← argminⱼ ‖xᵢ − μⱼ‖² is the exact minimizer over c given μ: a Voronoi partition.
- **μ-step:** μⱼ ← mean(Cⱼ) is the exact minimizer over μ given c, by the bias–variance identity Σ_{x∈S}‖x − z‖² = Σ_{x∈S}‖x − μ_S‖² + |S|‖z − μ_S‖².

This is block-coordinate descent, so J is non-increasing and the algorithm terminates in at most (number of reachable partitions) steps. Fixed points are **centroidal Voronoi tessellations**: each centre is the mean of its own Voronoi cell. Selim & Ismail (1984) show convergence to a KKT point of the (non-smooth) problem, which need not be a local minimum when a point is equidistant from two centres. Bottou & Bengio (1995) interpret Lloyd's update as a Newton step on the centroid-form objective, which explains its fast local convergence.

**Hartigan's method.** Move one point at a time, accounting for the fact that moving x from Cᵢ to Cⱼ also moves both means:

ΔW = nⱼ/(nⱼ + 1) · ‖x − μⱼ‖² − nᵢ/(nᵢ − 1) · ‖x − μᵢ‖².

Accept a move whenever ΔW < 0. Every Hartigan fixed point is a Lloyd fixed point, but not conversely (Telgarsky & Vattani 2010), so Hartigan's method typically ends at lower W.

## 3. Hardness and exact algorithms

- **NP-hard** for k = 2 in general d (Aloise, Deshpande, Hansen & Popat 2009; Dasgupta 2008) and for general k in d = 2 (Mahajan, Nimbhorkar & Varadarajan 2009).
- **Exact in polynomial time for fixed k and d.** Optimal clusters are separated by hyperplanes, so it suffices to enumerate the O(n^{kd}) Voronoi partitions induced by such hyperplanes, giving O(n^{kd+1}) time (Inaba, Katoh & Imai 1994).
- **d = 1** is solvable exactly by dynamic programming over sorted points, because optimal clusters are contiguous intervals: O(kn²) naively, faster with monotone-matrix techniques.
- **Worst-case Lloyd** needs 2^Ω(n) iterations even in the plane (Vattani 2011). Its smoothed complexity is polynomial (Arthur, Manthey & Röglin 2011).

## 4. k-means++ and its O(log k) guarantee

**Seeding.** Choose μ₁ uniformly from the data. Then choose each next centre x with probability D(x)² / Σ_y D(y)², where D(x) is the distance from x to the nearest centre chosen so far.

**Lemma 1 (uniform seeding within an optimal cluster).** If c is drawn uniformly from an optimal cluster A, then by the bias–variance identity

E_c[Σ_{x∈A} ‖x − c‖²] = (1/|A|) Σ_{c∈A} ( OPT(A) + |A|‖c − μ_A‖² ) = 2·OPT(A).

**Lemma 2 (D² seeding within a cluster).** If the new centre is D²-sampled and happens to land in an optimal cluster A not yet covered, the expected cost of A afterwards is ≤ 8·OPT(A). The proof uses the triangle inequality and the power-mean inequality to bound D(a) by D(a₀) plus ‖a − a₀‖.

**Theorem (Arthur & Vassilvitskii 2007).** E[W_seed] ≤ 8(ln k + 2)·OPT.

*Proof idea.* Track the uncovered optimal clusters. D² sampling picks a point from an uncovered cluster with probability proportional to that cluster's share of the current cost, so either the cost is already small, or the next centre likely covers a costly new cluster (paying ≤ 8·OPT(A) by Lemma 2). A potential-function induction over (number of uncovered clusters, number of remaining centres) accumulates a harmonic sum H_k ≤ 1 + ln k. ∎

**Tightness and refinements.**

- The Θ(log k) factor is tight for the seeding: there are instances with expected ratio Ω(log k) (Arthur & Vassilvitskii 2007).
- Oversampling O(k) centres gives an O(1) approximation with more than k centres (a bi-criteria guarantee; Aggarwal, Deshpande & Kannan 2009).
- Following k-means++ with O(k log log k) single-swap local-search steps gives an O(1) approximation in expectation (Lattanzi & Sohler 2019).

## 5. Probabilistic and geometric views

- **Hard-EM limit.** Take a Gaussian mixture with equal weights and shared covariance σ²I. As σ → 0, the E-step responsibilities become one-hot nearest-centre assignments and the M-step becomes the mean update. k-means is "classification EM" for this model, which explains its bias toward equal-size, equal-variance spherical clusters.
- **Bregman divergences.** The arithmetic mean is the optimal cluster representative for *every* Bregman divergence D_φ, and only for those (Banerjee, Guo & Wang 2005). So Lloyd's algorithm works verbatim with KL divergence (for distributions, as in text), Itakura–Saito, and others (Banerjee, Merugu, Dhillon & Ghosh 2005).
- **Kernel k-means = weighted spectral clustering.** With a kernel matrix K, the trace objective max tr(HᵀKH) matches normalized cut under suitable weights (Dhillon, Guan & Kulis 2004).
- **Vector quantization.** Lloyd's algorithm is the Lloyd–Max quantizer design rule: W/n is the mean squared quantization distortion.
- **Statistical consistency.** If the population optimal centres are unique, the empirical optimal centres converge to them almost surely (Pollard 1981), with a CLT at rate n^{−1/2} (Pollard 1982). Excess distortion of empirically optimal centres scales like O(k/√n) independently of dimension in Hilbert space (Biau, Devroye & Lugosi 2008). *These results are about the global empirical optimum, not about what Lloyd's algorithm returns.*

## 6. Edge cases

- **Empty clusters.** They arise when a centre wins no points. Re-seed at the point with the largest current error, or split the largest cluster. Never leave a NaN mean.
- **Ties.** Use a deterministic rule that keeps the current assignment when tied, otherwise the algorithm can oscillate between equal-cost states.
- **Fewer distinct points than k.** The optimum has W = 0 with duplicate centres. Detect it and reduce k.
- **Outliers.** Squared loss lets a single far point capture a centre. Robust alternatives: k-medians (ℓ₁), k-medoids/PAM (Kaufman & Rousseeuw 1990), trimmed k-means (Cuesta-Albertos, Gordaliza & Matrán 1997).
- **Unequal sizes and spreads.** k-means tends to split large or diffuse clusters and merge small tight ones (its implicit equal-variance prior). Use a GMM when cluster shapes differ.
- **Anisotropy and units.** Elongated clusters violate the spherical assumption. Whitening or a Mahalanobis metric helps, and so does standardization when units differ.
- **Non-convex shapes.** Voronoi cells are convex, so rings and moons can't be separated. Use kernel or spectral clustering, or DBSCAN.
- **High-dimensional sparse data.** Use spherical k-means (cosine similarity, unit-norm centres; Dhillon & Modha 2001). Euclidean means of sparse TF-IDF vectors become dense.
- **Numerics.** The expansion ‖x‖² − 2xᵀμ + ‖μ‖² can go slightly negative through cancellation. Clamp at 0, or compute directly near convergence.

## 7. Practical optimizations

- **Triangle-inequality pruning.** Elkan (2003) keeps k lower bounds per point (O(nk) memory) and skips most distance computations. Hamerly (2010) keeps a single lower bound per point, which is better for small d. Yinyang k-means (Ding et al. 2015) groups centres to get something in between.
- **Mini-batch k-means** (Sculley 2010) updates centres with per-centre learning rates 1/count from random batches. It trades a little W for big speedups on large n.
- **Scalable seeding.** k-means|| (Bahmani et al. 2012) oversamples in O(log n) parallel rounds. AFK-MC² (Bachem, Lucic, Hassani & Krause 2016) approximates D² sampling with short Markov chains.
- **Coresets and sketches.** Weighted subsets of size independent of n preserve W for *all* centre sets within 1 ± ε (Har-Peled & Mazumdar 2004; Feldman & Langberg 2011).
- **Dimension reduction.** Random projection to O(log(k/ε)/ε²) dimensions preserves the cost of every k-clustering within 1 ± ε (Makarychev, Makarychev & Razenshteyn 2019).
- **Tree filtering.** A kd-tree over the points lets whole cells be assigned at once (Kanungo et al. 2002).

## 8. Complexity derivation

- **Assignment:** n·k distances at O(d) each gives O(nkd), or one GEMM of X (n × d) with Mᵀ (d × k).
- **Update:** one pass to accumulate sums and counts gives O(nd).
- **Seeding:** k rounds, each updating D(x) against one new centre in O(nd), then sampling by prefix sums in O(n). Total O(nkd).
- **Per run:** O(I · nkd) for I iterations. I is typically small but 2^Ω(n) in the worst case.
- **Hamerly:** the same worst case, but the expected number of full distance scans per point drops sharply once centres stabilize.

## 9. Relationships

```mermaid
flowchart LR
    A["GMM with shared σ²I, σ → 0"] -->|hard EM| B["k-means objective W"]
    B -->|alternating minimization| C["Lloyd: Voronoi assign + centroid update"]
    B -->|single-point moves with exact ΔW| D["Hartigan's method"]
    B -->|relax indicator H to orthonormal| E["PCA / top-k eigenvectors (lower bound on W)"]
    B -->|replace inner products by kernel| F["Kernel k-means = weighted spectral clustering"]
    B -->|replace squared Euclidean by D_φ| G["Bregman k-means (KL for text)"]
    B -->|Ward linkage: greedy merges minimizing ΔW| H["Hierarchical clustering (Ward)"]
```

## 10. Annotated pseudocode: Hamerly-accelerated Lloyd

```
HAMERLY_KMEANS(X, μ₁..μ_k):                       # μ from k-means++
    for each i: aᵢ ← nearest centre; uᵢ ← ‖xᵢ − μ_{aᵢ}‖      # upper bound on own-centre distance
                lᵢ ← distance to second-nearest centre         # lower bound on any other centre
    repeat:
        for each j: sⱼ ← ½ · min_{j′≠j} ‖μⱼ − μ_{j′}‖            # half distance to nearest other centre
        for each i:
            m ← max(s_{aᵢ}, lᵢ)
            if uᵢ ≤ m: continue                   # PRUNE. If uᵢ ≤ s_{aᵢ}: for any j,
                                                  #   ‖x − μⱼ‖ ≥ ‖μⱼ − μ_a‖ − ‖x − μ_a‖ ≥ 2s_a − uᵢ ≥ uᵢ.
                                                  # If uᵢ ≤ lᵢ: every other centre is ≥ lᵢ ≥ uᵢ away.
            uᵢ ← ‖xᵢ − μ_{aᵢ}‖                    # tighten the upper bound (1 distance)
            if uᵢ ≤ m: continue
            recompute all k distances; set aᵢ, uᵢ (nearest), lᵢ (second nearest)
        for each j: μⱼ′ ← mean of points with aᵢ = j;  pⱼ ← ‖μⱼ′ − μⱼ‖;  μⱼ ← μⱼ′
        if all pⱼ = 0: break                      # no centre moved ⇒ assignments are final
        r ← argmax_j pⱼ;  r′ ← index of the second-largest p
        for each i:
            uᵢ ← uᵢ + p_{aᵢ}                     # own centre moved by at most p: bound stays valid
            lᵢ ← lᵢ − (p_{r′} if aᵢ = r else p_r) # others moved by at most max p (excluding own)
    return a, μ
```

**Invariant.** After every step, uᵢ ≥ ‖xᵢ − μ_{aᵢ}‖ and lᵢ ≤ min_{j≠aᵢ} ‖xᵢ − μⱼ‖, by the triangle inequality on centre motion. Pruned points provably keep their assignment, so the output is identical to plain Lloyd from the same seeds, only faster.

## 11. Synthesis

k-means is a non-convex, NP-hard objective with a beautifully simple local method. Lloyd's algorithm is exact block-coordinate descent, whose fixed points are centroidal Voronoi tessellations. k-means++ turns the seeding into an O(log k) approximation, and local search lifts it to O(1). The objective sits at a crossroads: the hard-EM limit of Gaussian mixtures, PCA as its spectral relaxation, the kernel trick giving spectral clustering, and Bregman divergences generalizing the mean. In practice, the decisions that matter are scaling, k, restarts and robustness, not the iteration rule.
