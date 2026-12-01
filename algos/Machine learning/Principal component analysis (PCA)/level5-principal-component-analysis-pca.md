# Principal component analysis (PCA) — Level 5: Graduate

> **Example problems:** Visualizing the Iris dataset in 2D, Eigenfaces (face recognition), Gene-expression visualization  ·  **Type:** Unsupervised — dimensionality reduction  ·  **Guarantee:** Exact: top-k covariance eigenvectors give the minimum-squared-error rank-k linear projection (Eckart–Young); O(nd² + d³)
> **Used for:** Compressing many correlated features into a few uncorrelated directions for visualization, denoising, and preprocessing
> **Level 5 of 6** — graduate: formal derivations, Eckart–Young–Mirsky, probabilistic PCA, eigengap stability, edge cases, numerics. See sibling files for other levels.

---

## 1. Setup and notation

Let X ∈ ℝⁿˣᵈ be **centered** (1ᵀX = 0). Write S = XᵀX/(n−1) = VΛVᵀ with λ₁ ≥ … ≥ λ_d ≥ 0, and the thin SVD X = UΣVᵀ, so λⱼ = σⱼ²/(n−1). Let St(d, k) = {W ∈ ℝᵈˣᵏ : WᵀW = I_k} be the Stiefel manifold, and let P_W = WWᵀ be the orthogonal projector onto span(W). V_k denotes the first k columns of V.

## 2. Variance maximization: Rayleigh–Ritz and Ky Fan

**k = 1.** max over ‖w‖ = 1 of wᵀSw. Expand w = Σⱼ cⱼvⱼ with Σⱼ cⱼ² = 1; then wᵀSw = Σⱼ cⱼ²λⱼ ≤ λ₁, with equality at w = v₁ (Rayleigh–Ritz). No calculus is needed.

**General k (Ky Fan 1949).** max over W ∈ St(d, k) of tr(WᵀSW) = λ₁ + … + λ_k, attained at W = V_kR for any R ∈ O(k).

*Proof sketch.* tr(WᵀSW) = tr(S P_W) = Σⱼ λⱼ hⱼ with hⱼ = vⱼᵀP_W vⱼ = ‖P_W vⱼ‖². Each hⱼ ∈ [0, 1] (projection), and Σⱼ hⱼ = tr P_W = k. Maximizing the linear function Σ λⱼhⱼ over that polytope puts weight 1 on the k largest λⱼ. ∎

**Identifiability.** If λ_k > λ_{k+1}, the **subspace** span(V_k) is unique. The individual axes are unique up to sign only when λ₁, …, λ_k are distinct. With ties, any rotation inside the tied eigenspace is equally optimal, so reported "components" are arbitrary there.

## 3. Reconstruction: Pythagoras and Eckart–Young–Mirsky

For W ∈ St(d, k):

Σᵢ ‖xᵢ − P_W xᵢ‖² = ‖X‖_F² − ‖XW‖_F² = (n−1)(tr S − tr WᵀSW).

So minimum error ⇔ maximum variance, and the optimal residual is (n−1) Σ_{j>k} λⱼ = Σ_{j>k} σⱼ². Optimizing the offset as well gives the sample mean, so the best affine k-flat passes through the centroid.

**Eckart–Young–Mirsky (1936; Mirsky 1960).** X_k = U_kΣ_kV_kᵀ minimizes ‖X − B‖ over **all** B with rank ≤ k (not only projections of X), for every unitarily invariant norm. The Frobenius error is (Σ_{j>k} σⱼ²)^{1/2} and the spectral error is σ_{k+1}.

*Proof (Frobenius) via Weyl.* Weyl's inequality gives σ_{i+j−1}(A + B) ≤ σᵢ(A) + σⱼ(B). If rank B ≤ k then σ_{k+1}(B) = 0, so σ_{k+j}(X) ≤ σⱼ(X − B) + σ_{k+1}(B) = σⱼ(X − B). Squaring and summing over j gives ‖X − B‖_F² ≥ Σ_{j>k} σⱼ(X)². ∎ Since XV_kV_kᵀ = X_k, PCA's reconstruction attains the bound.

## 4. Design paradigm: a benign non-convex spectral problem

The feasible set (the Stiefel manifold, or the Grassmannian after quotienting by O(k)) is non-convex. Yet the problem is solved exactly, because its landscape is benign: when λ_k > λ_{k+1}, every local maximum of tr(WᵀSW) on the Grassmannian is global, and the other critical points (spans of other eigenvector sets) are saddles. Baldi & Hornik (1989) proved the analogous result for linear autoencoders with squared loss: no spurious local minima, and the optimum spans the principal subspace (but need not be orthonormal or axis-aligned). PCA is the prototype for "non-convex but tractable" spectral methods, such as spectral clustering and spectral initializations for matrix completion and phase retrieval.

## 5. Probabilistic PCA

Generative model: z ~ N(0, I_k), x = Wz + μ + ε, ε ~ N(0, σ²I_d), so x ~ N(μ, WWᵀ + σ²I). Tipping & Bishop (1999) give the MLE in closed form (with S using the 1/n normalization):

σ²_ML = (1/(d−k)) Σ_{j>k} λⱼ,  W_ML = V_k (Λ_k − σ²_ML I)^{1/2} R, R ∈ O(k).

As σ² → 0, the posterior mean of z becomes the orthogonal projection onto the principal subspace, which is classical PCA. What the likelihood buys you:

- **Model selection.** Minka (2000) derives a Laplace-approximated evidence for k; this is scikit-learn's `n_components='mle'`.
- **EM for missing data**, mixtures of PPCA, and Bayesian PCA (Bishop 1999), which uses ARD priors to prune columns of W.
- **The contrast with factor analysis.** FA replaces σ²I with a diagonal Ψ. FA is equivariant to rescaling individual variables; PCA is equivariant to rotations but **not** to rescaling.

## 6. Statistical stability: the eigengap

The sample covariance Sₙ estimates the population Σ. By the **Davis–Kahan sin Θ theorem** (1970), the angle between the estimated and true principal subspaces satisfies

‖sin Θ(V̂_k, V_k)‖ ≲ ‖Sₙ − Σ‖_op / (λ_k(Σ) − λ_{k+1}(Σ)),

up to a small constant (and a √k factor for the Frobenius version). Yu, Wang & Samworth (2015) give a variant with constant 2 that only needs the **population** eigengap.

For sub-Gaussian data, ‖Sₙ − Σ‖_op ≲ ‖Σ‖_op(√(r/n) + r/n), where r = tr Σ / ‖Σ‖_op is the **effective rank** (Koltchinskii & Lounici 2017). Consequences:

- Small eigengaps mean unstable axes; check them with a bootstrap before interpreting loadings.
- With fixed d and n → ∞, the sample PCs are consistent and asymptotically normal (Anderson 1963).
- When d/n doesn't vanish, that guarantee breaks (the spiked model and BBP transition; see Level 6).

## 7. Edge cases

- **Forgetting to center.** The leading "component" then points roughly at the mean vector. (TruncatedSVD/LSA skips centering on purpose, to keep sparse inputs sparse.)
- **n < d.** rank(X) ≤ n − 1 after centering. Eigendecompose the n × n Gram matrix XXᵀ (Turk & Pentland's eigenfaces trick): if XXᵀu = σ²u, then v = Xᵀu/σ.
- **Scaling.** Covariance PCA and correlation PCA give different answers. Mixed units almost always call for standardization; homogeneous units (pixels, spectra) often don't.
- **Outliers.** Squared loss lets a single gross outlier rotate PC1. Use robust covariance estimates or robust PCA (Level 6).
- **Missing values.** Use PPCA fitted by EM, or iterative low-rank SVD imputation. Mean-imputation biases the covariance.
- **Higher-order structure.** PCA sees only second moments: uncorrelated ≠ independent (that's ICA), and linear ≠ nonlinear (kernel PCA, manifold learning).
- **Sign indeterminacy.** Each axis is defined up to ±. scikit-learn's `svd_flip` fixes signs deterministically so results are reproducible.
- **Leakage.** Fit μ and W on training data only, then apply the transform to validation and test data.

## 8. Numerics and practical optimizations

- **Don't form XᵀX for precision-sensitive work.** κ(XᵀX) = κ(X)², so components with σⱼ/σ₁ ≲ √ε_mach ≈ 10⁻⁸ are lost in double precision. A direct SVD (Golub–Kahan bidiagonalization, LAPACK `gesdd`) keeps them down to σⱼ/σ₁ ≈ ε_mach.
- **Truncated solvers.** Lanczos/ARPACK costs O(nd) per matvec pair, with an iteration count governed by the relative gap. The randomized range finder (Halko, Martinsson & Tropp 2011) needs a constant number of passes over X.
- **Out-of-core.** Incremental PCA (Ross, Lim, Lin & Yang 2008) updates a rank-k SVD in mini-batches.
- **Sparse X.** Center implicitly: apply X − 1μᵀ as an operator inside the matvecs instead of densifying.
- **Whitening.** z ← Λ_k^{−1/2}z gives unit-variance scores. ZCA whitening VΛ^{−1/2}Vᵀ stays closest to the original coordinates.
- **Nonlinear extension.** Kernel PCA (Schölkopf, Smola & Müller 1998) eigendecomposes the doubly centered n × n kernel matrix at O(n³) cost, typically approximated with Nyström.

## 9. Complexity derivation

- **Forming S:** one GEMM XᵀX, about nd² multiply-adds, so O(nd²).
- **Symmetric eigensolver:** Householder tridiagonalization (~4/3 d³ flops) plus a tridiagonal solver, so O(d³).
- **Thin SVD with n ≥ d:** O(nd²) with a larger constant than forming S, but backward stable.
- **Randomized top-k with oversampling p and q power iterations:** O(nd(k+p)(1+2q)) + O((n+d)(k+p)²), with O((n+d)(k+p)) memory beyond X.

## 10. The equivalent views

```mermaid
flowchart LR
    A["Max variance: maximize tr(WᵀSW) with WᵀW = I"] --- B["Top-k eigenvectors of covariance S"]
    C["Min reconstruction: minimize Σ ‖x − WWᵀx‖²"] --- B
    B --- D["Top-k right singular vectors of centered X"]
    D --> E["Best rank-k approximation X_k (Eckart–Young–Mirsky)"]
    B --> F["PPCA maximum-likelihood subspace (Tipping–Bishop), σ² → 0 limit"]
    B --> G["Linear autoencoder optimum spans the same subspace (Baldi–Hornik)"]
```

## 11. Annotated pseudocode: randomized PCA

```
RandomizedPCA(X ∈ ℝⁿˣᵈ, k, p = 10, q = 2):
    μ  ← column means of X
    Xc ← X − 1μᵀ                  # for sparse X, apply this implicitly inside every product
    Ω  ← d × (k+p) Gaussian       # random test matrix; p = oversampling
    Y  ← Xc Ω                     # n × (k+p): samples the column space of Xc
    repeat q times:               # power iterations: singular values become σʲ^(2q+1),
        Y ← orth(Y)               #   which sharpens the gap; re-orthonormalize every step
        Y ← Xc (Xcᵀ Y)            #   so small directions aren't washed out in floating point
    Q  ← orth(Y)                  # n × (k+p) orthonormal basis (QR)
    B  ← Qᵀ Xc                    # (k+p) × d: a small matrix holding Xc's dominant action
    Ũ, Σ, Vᵀ ← SVD(B)             # cheap: O(d(k+p)²)
    W  ← V[:, 1..k]               # principal axes
    λ  ← Σ[1..k]² / (n − 1)       # variances along the axes
    return μ, W, λ
```

*Guarantee (HMT 2011, informal).* The expected spectral error ‖Xc − QQᵀXc‖ is within a modest factor of σ_{k+1}; that factor depends on k, p and the tail singular values, and shrinks quickly as q grows. Use q ≥ 1 when the spectrum decays slowly.

## 12. Synthesis

PCA is a spectral solution to a non-convex problem whose landscape happens to be benign. Variance maximization (Ky Fan), least-squares fitting (Pythagoras) and low-rank approximation (Eckart–Young–Mirsky) all lead to the same top singular subspace. In practice the hard parts are statistical rather than computational: eigengaps decide stability, scaling decides what "variance" means, outliers and high dimensionality break the classical guarantees, and choosing k is a modelling decision that probabilistic PCA turns into model selection.
