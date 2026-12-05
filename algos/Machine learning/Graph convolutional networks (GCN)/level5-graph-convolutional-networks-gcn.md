# Graph convolutional networks (GCN) — Level 5: Graduate

> **Example problems:** Topic classification of papers in a citation network (Cora), Fraud detection in transaction graphs, Molecular property prediction  ·  **Type:** Semi-supervised — node classification on graphs (neural network)  ·  **Guarantee:** No global-optimum guarantee (non-convex); O(|E|·F) per layer with sparse operations; message passing can distinguish at most what the 1-WL graph-isomorphism test can (Xu et al. 2019; Morris et al. 2019)
> **Used for:** Learning from graph-structured data by repeatedly mixing each node's features with its neighbors'
> **Level 5 of 6** — graduate: spectral derivation from graph signal processing, the renormalization trick, low-pass filtering, the over-smoothing theorem, the 1-WL expressivity bound, edge cases, scalable training. See sibling files for other levels.

---

## 1. Graph signal processing preliminaries

Let G be undirected with adjacency A and degree matrix D.

- **Laplacians.** The combinatorial Laplacian is L = D − A. The symmetric normalized Laplacian is L_sym = I − D^{−1/2} A D^{−1/2} = UΛUᵀ, with eigenvalues 0 = λ₁ ≤ … ≤ λ_N ≤ 2. λ_N = 2 iff some connected component is bipartite.
- **Frequency.** A signal x ∈ ℝᴺ (one feature per node) has graph Fourier transform x̂ = Uᵀx. The quadratic form

  xᵀ L_sym x = Σ_{{i,j}∈E} (xᵢ/√dᵢ − xⱼ/√dⱼ)²   (each undirected edge counted once)

  measures non-smoothness (the "Dirichlet energy"). Eigenvectors with small λ vary slowly over edges (low frequency); those with large λ oscillate (high frequency).
- **Spectral convolution.** A filter g acts as g ⋆ x = U g(Λ) Uᵀ x. This is the graph analogue of "convolution = pointwise multiplication in the Fourier domain".

## 2. From spectral filters to the GCN layer

1. **Spectral networks** (Bruna, Zaremba, Szlam & LeCun 2014) learn g(Λ) = diag(θ) freely: N parameters per filter, O(N²) per application after an O(N³) eigendecomposition, no spatial localization, and no transfer across graphs.
2. **ChebNet** (Defferrard, Bresson & Vandergheynst 2016), following Hammond, Vandergheynst & Gribonval (2011), uses polynomial filters g(Λ) ≈ Σ_{k=0}^{K} θ_k T_k(Λ̃), with Λ̃ = 2Λ/λ_max − I and T_k the Chebyshev polynomials. Because (L^k)ᵢⱼ = 0 when hop-distance(i, j) > k, the filter is **K-localized** and costs O(K|E|) via the three-term recurrence, with no eigendecomposition.
3. **GCN** (Kipf & Welling 2017) takes K = 1 and λ_max ≈ 2:

   g ⋆ x ≈ θ₀x + θ₁(L_sym − I)x = θ₀x − θ₁ D^{−1/2} A D^{−1/2} x.

   Tying θ = θ₀ = −θ₁ to reduce overfitting gives θ (I + D^{−1/2} A D^{−1/2}) x.
4. **Renormalization trick.** I + D^{−1/2}AD^{−1/2} has eigenvalues in [0, 2], so stacking layers multiplies by factors up to 2ˡ, which leads to exploding or vanishing signals. Replace it with Â = D̃^{−1/2} Ã D̃^{−1/2}, where Ã = A + I. Then Â = I − L̃_sym, where L̃_sym is the normalized Laplacian of the self-loop-augmented graph. Its eigenvalues lie in (−1, 1], with the 1 attained by D̃^{1/2}𝟏.
5. **Multi-channel:** H′ = σ(Â H W). Depth recovers larger receptive fields (L layers see L hops), and the nonlinearity makes the stack more than a single polynomial filter.

## 3. GCN as a low-pass filter

Ignoring nonlinearities, L layers apply ÂᴸXW. Spectrally, ÂᴸX = Ũ (I − Λ̃)ᴸ Ũᵀ X: each frequency component λ̃ is scaled by (1 − λ̃)ᴸ.

- **Low frequencies** (λ̃ ≈ 0) pass almost unchanged.
- **High frequencies** with λ̃ near the top of the spectrum would be amplified with alternating sign if λ̃ could reach 2. **Self-loops shrink the largest eigenvalue** of the normalized Laplacian: Wu et al. (2019) prove λ̃_max < λ_max for graphs without isolated nodes. So for a connected graph |1 − λ̃| < 1 on every non-constant component: a genuine low-pass filter.

*On the Level 3 graph,* Â has eigenvalues 1, 0.893, 0.344, 0, 0, 0, −0.237. Two layers scale the corresponding components by 1, 0.797, 0.118, 0, 0, 0 and 0.056. The class signal sits in the smooth direction: 92.6% of the energy of the ±1 label vector (NN = +1, GA = −1) lies on the 0.893 eigenvector. So the labels survive two layers while the rougher components are suppressed.

**Why homophily matters.** If labels are a low-frequency signal on G (homophily), low-pass filtering denoises features in the direction of the labels. Under heterophily, the label signal is high-frequency and a low-pass filter removes it. That's the spectral explanation of GCN's failure on heterophilous graphs.

## 4. Over-smoothing: a theorem

**Proposition (Li, Han & Wu 2018).** Let G be connected and add self-loops. Then

Âᵏ → u uᵀ as k → ∞, with u = D̃^{1/2}𝟏 / ‖D̃^{1/2}𝟏‖,

at geometric rate μᵏ, where μ = max over i ≥ 2 of |μᵢ(Â)| < 1. In particular, ÂᵏX converges to a matrix whose row i is √d̃ᵢ times a fixed vector, so nodes become indistinguishable except for their degree.

*Proof.* Â is symmetric with eigenvalues in [−1, 1], and Â(D̃^{1/2}𝟏) = D̃^{1/2}𝟏, so 1 is an eigenvalue. Â is similar to the random-walk matrix D̃^{−1}Ã of a connected graph, so by Perron–Frobenius the eigenvalue 1 is simple. The self-loops make the walk aperiodic, so −1 is not an eigenvalue. Diagonalizing, Âᵏ = Σᵢ μᵢᵏ uᵢuᵢᵀ → u₁u₁ᵀ, with error ‖Âᵏ − uuᵀ‖₂ = μᵏ. ∎

On the Level 3 graph μ = 0.893: after 20 layers the non-constant part has shrunk to 0.893²⁰ ≈ 0.10, and after 100 layers to about 10⁻⁵. That matches the table in which every NN share converges to 0.594.

**With weights and ReLU** (Oono & Suzuki 2020). Let 𝓜 be the subspace of signals proportional to u (tensored with ℝᶠ), and s the largest singular value of the weight matrices. Then dist(H⁽ˡ⁾, 𝓜) ≤ (s·μ)ˡ · dist(X, 𝓜). If s·μ < 1, deep GCNs lose all information except degree, exponentially fast. Training can increase s, but large weights cause other problems. Cai & Wang (2020) give the same picture in terms of Dirichlet energy decay.

**Remedies:** residual and initial-residual connections (GCNII, Chen et al. 2020); decoupling propagation from transformation, as in APPNP (Gasteiger, Bojchevski & Günnemann 2019), which uses personalized PageRank Z = (1 − α)ÂZ + αH; normalization layers (PairNorm); and DropEdge.

## 5. Expressivity: the 1-WL bound

**1-WL colour refinement:** c⁽ᵗ⁺¹⁾(v) = HASH( c⁽ᵗ⁾(v), {{ c⁽ᵗ⁾(u) : u ∈ N(v) }} ), starting from colours given by the input features.

**Theorem (Xu, Hu, Leskovec & Jegelka 2019; Morris et al. 2019).** For any message-passing network in which hᵥ⁽ᵗ⁺¹⁾ is a function of hᵥ⁽ᵗ⁾ and the multiset {{h_u⁽ᵗ⁾ : u ∈ N(v)}}: if c⁽ᵗ⁾(v) = c⁽ᵗ⁾(w), then hᵥ⁽ᵗ⁾ = h_w⁽ᵗ⁾. The same holds for graph-level readouts of multisets of node colours.

*Proof sketch.* Induction on t. If two nodes share a colour at t + 1, they had equal colours at t and equal multisets of neighbour colours. By induction, their embeddings and their neighbours' embedding multisets are equal, so any function of these agrees. GCN's coefficients 1/√(d̃ᵥd̃_u) depend on degrees, and from round 1 on, colours determine degrees, so the GCN fits the template. ∎

**Consequences.**

- With constant input features, every node of a 6-cycle and every node of two disjoint triangles gets the same embedding, at any depth: all nodes are 2-regular, so 1-WL never splits them.
- Sum aggregation followed by an injective MLP (GIN) reaches 1-WL power. Xu et al. show that mean- and max-style aggregators are strictly weaker, and GCN's degree-normalized aggregation behaves like a weighted mean, so it can lose multiplicity information.
- Going beyond 1-WL requires higher-order (k-WL-style) networks, subgraph or marking schemes, or positional encodings such as Laplacian eigenvectors and random-walk features.

## 6. The semi-supervised view

Classical graph-based semi-supervised learning minimizes ℒ_sup + λ · Σᵢⱼ Aᵢⱼ ‖f(xᵢ) − f(xⱼ)‖², an explicit Laplacian smoothness penalty, as in label propagation (Zhu, Ghahramani & Lafferty 2003) and manifold regularization (Belkin, Niyogi & Sindhwani 2006). Kipf & Welling instead build smoothness **into the architecture** by conditioning f on A. Gradients from the labelled nodes then reach weights shared by every node, and the unlabelled nodes' features shape the representation through Â. On Cora this beats label propagation by 13.5 points (Level 4 table), and Kipf & Welling report larger gaps still to manifold regularization and semi-supervised embedding.

## 7. Edge cases

- **Isolated nodes:** the self-loop gives d̃ = 1, so the node's embedding is just σ(xW). No crash, but also no help from the graph.
- **Directed graphs:** symmetrizing (A + Aᵀ) is the default and discards direction. Direction-aware variants use separate in- and out-aggregations.
- **Weighted and multi-relational graphs:** a weighted A drops straight into Â. For several edge types, R-GCN (Schlichtkrull et al. 2018) learns one W per relation.
- **Hubs:** the 1/√(d̃ᵢd̃ⱼ) weight damps high-degree neighbours. Mean normalization D̃⁻¹Ã and symmetric normalization weight hubs differently, and which works better is an empirical question.
- **Heterophily:** vanilla GCN can fall below an MLP. Separating ego and neighbour embeddings and using higher-order neighbourhoods helps (H2GCN, Zhu et al. 2020), as do learnable polynomial filters that can be high-pass (GPR-GNN, Chien et al. 2021).
- **Long-range dependencies:** information from r hops away must squeeze through bottleneck edges into fixed-size vectors. This is **over-squashing** (Alon & Yahav 2021), linked to negative graph curvature (Topping et al. 2022). More layers make over-smoothing worse while trying to fix it.
- **Feature-less graphs:** one-hot node IDs work transductively only. Inductive alternatives include degree features, random-walk or Laplacian positional encodings, and random features.
- **Evaluation pitfalls:** results on Cora-sized datasets swing with the split (Shchur et al. 2018), and early stopping on the test set inflates results.

## 8. Scalable training

Full-batch training needs Â and every activation in memory. An L-layer model's receptive field grows like (avg degree)ᴸ, so naive mini-batching re-computes huge neighbourhoods. The main fixes:

| Method | Idea |
|---|---|
| GraphSAGE (Hamilton, Ying & Leskovec 2017) | sample a fixed fan-out of neighbours per layer; inductive |
| FastGCN (Chen, Ma & Xiao 2018) | layer-wise importance sampling of nodes |
| VR-GCN (Chen, Zhu & Song 2018) | historical activations as control variates |
| Cluster-GCN (Chiang et al. 2019) | METIS partitions; train on dense subgraph batches |
| GraphSAINT (Zeng et al. 2020) | sample subgraphs; normalize to remove sampling bias |
| SGC / SIGN (Wu et al. 2019; Frasca et al. 2020) | precompute ÂᵏX once; then train an MLP with ordinary mini-batches |

Further practical tips: cache Â for transductive training (PyG's `cached=True`); compute XW before the sparse product (Level 4); and use CSR/CSC formats with scatter-add kernels.

## 9. Complexity derivation

- **Forward, layer l:** the dense product XW costs O(nnz(X)·F′) for sparse X, or O(N·F·F′) for dense X. The sparse product Â(XW) costs O((2|E| + N)·F′).
- **Backward:** the same order, since the gradient of Â H W with respect to H is Âᵀ(∂ℒ/∂H′)Wᵀ and Â is symmetric.
- **Memory:** O(|E| + Σₗ N·Fₗ) for full-batch activations, plus O(Σₗ Fₗ·Fₗ₊₁) parameters.
- **Per epoch on Cora:** about 10⁴ nonzeros in Â × 16 channels for each sparse product, plus 2,708 × 1,433 × 16 multiply-adds if X is treated as dense (far fewer using sparsity: X has 49,216 nonzeros, 18.2 per row, in the original Cora release). This is trivial on any hardware.

## 10. The derivation chain

```mermaid
flowchart LR
    A["Spectral graph convolution: U g(Λ) Uᵀ x (Bruna et al. 2014)"] --> B["Chebyshev polynomial filters, K-localized (Defferrard et al. 2016)"]
    B --> C["K = 1, λmax ≈ 2, tied θ: θ(I + D^-1/2 A D^-1/2)"]
    C --> D["Renormalization: Â = D̃^-1/2 (A + I) D̃^-1/2"]
    D --> E["GCN layer: σ(Â H W) (Kipf & Welling 2017)"]
    E --> F["Linearize and precompute: SGC, Âᴷ X then logistic regression"]
    E --> G["Decouple depth: APPNP / personalized PageRank"]
    E --> H["Learn edge weights: GAT"]
    E --> I["Sum + MLP for 1-WL power: GIN"]
```

## 11. Annotated pseudocode: one sparse GCN layer

```
GCN-LAYER(H ∈ ℝᴺˣᶠ, edges as (src, dst) pairs incl. both directions, W ∈ ℝᶠˣᶠ′):
    # --- normalization (precompute once per graph) ---
    deg[v] ← 1 + |{(u, v) ∈ edges}|                  # +1 for the self-loop
    coef[(u, v)] ← 1 / sqrt(deg[u] · deg[v])          # symmetric normalization
    # --- transform first: cheaper when F′ < F ---
    M ← H W                                           # N × F′
    # --- aggregate: scatter-add messages along edges ---
    out[v] ← M[v] / deg[v]                            # self-loop term: 1/sqrt(d̃v·d̃v) = 1/d̃v
    for (u, v) in edges:                              # vectorized as one scatter-add on GPU
        out[v] ← out[v] + coef[(u, v)] · M[u]         # message from u to v
    return ReLU(out + bias)                           # bias after aggregation, as in PyG
```

*Invariant:* out = ÂHW exactly, because the edge loop together with the self-loop term enumerates every nonzero of Â once. Permuting node IDs permutes the rows of out identically (equivariance).

## 12. Synthesis

The GCN is a first-order polynomial spectral filter, renormalized for numerical stability, made multi-channel and nonlinear, and trained end-to-end from a handful of labels. Its strengths and weaknesses follow from that derivation. Low-pass filtering denoises homophilous signals but erases heterophilous ones and, iterated, collapses everything onto the degree vector. Message passing is cheap and local but bounded by 1-WL. Most of the later literature (Level 6) changes one of these ingredients at a time: learned edge weights, sum aggregation, decoupled propagation, higher-order structure, or global attention.
