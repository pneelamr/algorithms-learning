# Support vector machines — Level 5: Graduate

> **Example problems:** Text classification, Handwritten digit recognition, Protein / gene classification  ·  **Type:** Supervised — maximum-margin classification & regression (kernel)  ·  **Guarantee:** Convex quadratic program → global optimum; margin-based generalization bounds; O(n²)–O(n³) training for kernel SVMs
> **Used for:** Maximum-margin classification, nonlinear via kernels; strong on small-to-medium, high-dimensional data
> **Level 5 of 6** — graduate: Lagrangian duality and KKT, RKHS and the representer theorem, margin and leave-one-out bounds, hinge-loss calibration and consistency, SMO derivation and convergence, variants, edge cases. See sibling files for other levels.

---

## 1. Setup: kernels and RKHS

A symmetric function K: 𝒳 × 𝒳 → ℝ is **positive semidefinite** if every Gram matrix [K(xᵢ, xⱼ)] is PSD. By Moore–Aronszajn, each PSD kernel defines a unique reproducing-kernel Hilbert space ℋ_K of functions on 𝒳. In ℋ_K:

- K(x, ·) ∈ ℋ_K for every x;
- the reproducing property ⟨f, K(x, ·)⟩_ℋ = f(x) holds;
- the canonical feature map φ(x) = K(x, ·) satisfies K(x, z) = ⟨φ(x), φ(z)⟩.

Mercer's theorem gives the spectral version for continuous kernels on compact domains: K(x, z) = Σ_k λ_k e_k(x)e_k(z).

The Gaussian kernel exp(−γ‖x − z‖²) has an infinite-dimensional ℋ_K and is **universal**: ℋ_K is dense in C(𝒳) for compact 𝒳 (Steinwart 2001).

The soft-margin SVM is regularized empirical risk minimization in ℋ_K:

min over f ∈ ℋ_K, b ∈ ℝ of  ½‖f‖²_ℋ + C Σᵢ max(0, 1 − yᵢ(f(xᵢ) + b)).

## 2. Lagrangian duality and KKT

Primal with slacks: min ½‖w‖² + CΣξᵢ s.t. yᵢ(⟨w, φ(xᵢ)⟩ + b) ≥ 1 − ξᵢ and ξᵢ ≥ 0. The Lagrangian, with αᵢ, μᵢ ≥ 0, is

ℒ = ½‖w‖² + CΣξᵢ − Σαᵢ[yᵢ(⟨w, φ(xᵢ)⟩ + b) − 1 + ξᵢ] − Σμᵢξᵢ.

**Stationarity:**

- ∂ℒ/∂w = 0 gives w = Σαᵢyᵢφ(xᵢ);
- ∂ℒ/∂b = 0 gives Σαᵢyᵢ = 0;
- ∂ℒ/∂ξᵢ = 0 gives αᵢ + μᵢ = C, hence 0 ≤ αᵢ ≤ C.

Substituting back eliminates w, ξ and μ and gives the **dual**

max over α of 1ᵀα − ½αᵀQα, where Q_ij = yᵢyⱼK(xᵢ, xⱼ), s.t. 0 ≤ α ≤ C·1 and yᵀα = 0.

This is a concave QP over a box intersected with a hyperplane. Slater's condition holds (take w = 0, b = 0 and ξᵢ = 2), so strong duality holds.

**Complementary slackness:**

- αᵢ[yᵢf(xᵢ) − 1 + ξᵢ] = 0;
- (C − αᵢ)ξᵢ = 0.

These yield the three-way classification of points used at Level 4. b is determined by any free SV (0 < αᵢ < C) as b = yᵢ − Σⱼ αⱼyⱼK(xⱼ, xᵢ). If no SV is free, b lies in an interval, and solvers return its midpoint.

**Uniqueness.** The optimal w (equivalently f) is unique, because the objective is strictly convex in w. The multipliers α need not be unique. Level 3's kernel example is a case in point: four support vectors in a 2-D feature space admit a one-parameter family of α.

## 3. Representer theorem

For any loss L and strictly increasing regularizer Ω, every minimizer of Σᵢ L(yᵢ, f(xᵢ)) + Ω(‖f‖_ℋ) has the form f = Σᵢ βᵢK(xᵢ, ·) (Kimeldorf & Wahba 1971; Schölkopf, Herbrich & Smola 2001).

*Proof.* Decompose f = f_∥ + f_⊥, where f_∥ is in span{K(xᵢ, ·)}. By the reproducing property, f(xᵢ) = ⟨f, K(xᵢ, ·)⟩ = f_∥(xᵢ), so the loss ignores f_⊥, while ‖f‖² = ‖f_∥‖² + ‖f_⊥‖². Hence f_⊥ = 0 at the optimum. ∎

For the hinge loss, the dual tells us more: βᵢ = αᵢyᵢ, and βᵢ = 0 for every point strictly outside the margin. That is **sparsity**, a property of the hinge's flat region, not of the representer theorem itself. Squared loss (kernel ridge regression / LS-SVM) gives dense β.

## 4. Generalization: margin, capacity, leave-one-out

**Radius–margin (fat-shattering).** Hyperplanes that achieve margin γ on points within a ball of radius R have fat-shattering dimension ≤ min(R²/γ², d) + 1 (Vapnik 1995; Shawe-Taylor, Bartlett, Williamson & Anthony 1998). This is the **dimension-free** capacity control that justifies huge feature spaces.

**Rademacher form** (Bartlett & Mendelson 2002). Consider the class {x ↦ ⟨w, φ(x)⟩ : ‖w‖ ≤ Λ}, with K(x, x) ≤ R². With probability ≥ 1 − δ, for every f in the class,

P(y f(x) ≤ 0) ≤ (1/n) Σᵢ 1[yᵢf(xᵢ) < γ] + 2ΛR/(γ√n) + 3√(ln(2/δ)/(2n)).

The SVM objective trades the first term (via the hinge, an upper bound on the γ = 1 ramp) against ‖w‖ = Λ.

**Leave-one-out.** Removing a non-support vector leaves the solution unchanged, and that point is correctly classified. Only SVs can be LOO errors, so

E[LOO error] ≤ E[#SV]/n (Vapnik 1995),

and LOO is an almost-unbiased estimate of the risk at sample size n − 1 (Luntz & Brailovsky 1969). Sharper span bounds exist (Vapnik & Chapelle 2000).

**On Level 3's data.** The minimum enclosing ball of the 8 emails has center (3, 4) and R = √13 ≈ 3.61, and the margin is γ = 1/‖w‖ = 1. So R²/γ² = 13 > d + 1 = 3: in two dimensions the margin bound is the weaker one. It earns its keep when d is huge, as in text. Actual leave-one-out: leaving out H1 or H4 misclassifies it (refit margins −0.33 and −1.0), and leaving out S1 still classifies it correctly (0.67). So LOO error = 2/8 = 0.25 ≤ #SV/n = 3/8.

## 5. The hinge loss: calibration and consistency

Write η(x) = P(Y = 1 | x). The conditional hinge risk η·(1 − t)₊ + (1 − η)·(1 + t)₊ is minimized at t* = sign(2η − 1). So the hinge **targets the Bayes classifier directly** but discards η. That is why SVM scores aren't probabilities and why Platt scaling or isotonic calibration is a separate step.

Hinge loss is **classification-calibrated**. Its ψ-transform is ψ(θ) = |θ|, so

R₀₋₁(f) − R*₀₋₁ ≤ R_hinge(f) − R*_hinge

(Zhang 2004; Bartlett, Jordan & McAuliffe 2006): excess hinge risk controls excess 0-1 risk *linearly*, the best possible comparison.

**Universal consistency.** With a universal kernel and regularization λ_n = 1/(nC_n) → 0 slowly enough, the SVM's risk converges to the Bayes risk for every distribution (Steinwart 2002, 2005). The conditions take the form nλ_n^p → ∞, with p depending on the kernel's entropy numbers. In the C-parameterization this means nC_n → ∞, while C_n itself may shrink. Fast rates need margin/noise conditions such as Tsybakov's, combined with approximation properties of ℋ_K (Steinwart & Scovel 2007).

**Sparsity has a floor.** As n → ∞, #SV/n → at least 2 × Bayes risk for the hinge loss (Steinwart 2003), so on noisy problems the number of support vectors grows linearly with n.

## 6. SMO: derivation and convergence

Fix all but αᵢ, αⱼ. The equality constraint forces yᵢΔαᵢ = −yⱼΔαⱼ, so move along the direction d = yᵢeᵢ − yⱼeⱼ by step t. The dual (minimization form) D(α + td) = D(α) + t·∇Dᵀd + ½t²·dᵀQd, with

dᵀQd = K_ii + K_jj − 2K_ij = ‖φ(xᵢ) − φ(xⱼ)‖² =: η ≥ 0.

So t* = −∇Dᵀd/η = (−yᵢGᵢ + yⱼGⱼ)/η, clipped to keep both multipliers in [0, C]. The clipping box is [L, H] in Platt's notation.

If η = 0 (duplicate points), the objective is linear along d: move to the boundary that decreases it, or skip the pair.

**Working-set selection.**

- *WSS1, the maximal violating pair* (Keerthi, Shevade, Bhattacharyya & Murthy 2001): i = argmax over I_up of −yG and j = argmin over I_low of −yG. The stopping rule m(α) − M(α) < ε is exactly a relaxed KKT condition.
- *WSS2* (Fan, Chen & Lin 2005, used in LIBSVM) chooses j using second-order information (the gain −b²/η).

**Convergence.** Decomposition methods with WSS1 converge to an optimum (Lin 2001; Keerthi & Gilbert 2002), and the rate is linear under non-degeneracy assumptions (Chen, Fan & Lin 2006). The worst-case iteration count is not polynomially bounded in a useful way; practical cost is dominated by kernel evaluations.

## 7. Variants

- **ν-SVM** (Schölkopf, Smola, Williamson & Bartlett 2000) replaces C by ν ∈ (0, 1]. ν upper-bounds the fraction of margin errors and lower-bounds the fraction of SVs, which makes the parameter more interpretable. The solution paths coincide with C-SVM's under reparameterization.
- **Squared-hinge (L2-loss) SVM** is differentiable and LIBLINEAR's default for LinearSVC. **LS-SVM** (Suykens & Vandewalle 1999) replaces inequalities with equalities, giving a linear system with dense α.
- **Support vector regression** uses the ε-insensitive loss max(0, |y − f(x)| − ε). The dual has paired multipliers αᵢ, αᵢ* and the same sparsity pattern.
- **One-class SVM** (Schölkopf, Platt, Shawe-Taylor, Smola & Williamson 2001) separates the data from the origin in feature space to estimate a support region (novelty detection). **SVDD** (Tax & Duin 2004) fits a minimum enclosing ball; with the RBF kernel the two are equivalent.
- **Multiclass.** One-vs-rest; one-vs-one; Crammer–Singer (2001), a single joint QP with margin between the true class score and the best other score. Structural SVMs (Tsochantaridis, Joachims, Hofmann & Altun 2005) extend the last to structured outputs.
- **Regularization path.** The solution is piecewise linear in λ = 1/C, so the full path can be traced at about the cost of one fit (Hastie, Rosset, Tibshirani & Zhu 2004).

## 8. Edge cases

- **Hard margin on non-separable data** is infeasible: the primal has no solution and the dual is unbounded. Always use a finite C in practice.
- **Duplicates with opposite labels** give η = 0 for that pair. Both points end with ξ ≥ 1, and SMO must handle the degenerate direction.
- **All multipliers at bounds** means b is only interval-determined (§2). Small changes in data can move b noticeably.
- **Class imbalance.** The hinge term is dominated by the majority class. Use per-class costs C₊, C₋ (e.g. inversely proportional to class frequency) and threshold-moving.
- **RBF bandwidth extremes.**
  - γ → ∞: K → I, every point becomes an SV and the training set is memorized. A new point far from all training points gets f(x) ≈ b, so prediction collapses to sign(b).
  - γ → 0: K ≈ 1 − γ‖x − z‖², and the model approaches a linear classifier with a huge effective C requirement.
  - Search γ on a log grid around 1/(d·Var(x)), the scikit-learn `gamma="scale"` heuristic.
- **Indefinite "kernels"** (e.g. the sigmoid kernel tanh(a⟨x, z⟩ + r) for many a, r) make the dual non-convex. Solvers still return something, but the optimality guarantees are gone.
- **Feature scaling** changes the geometry (Level 3's units example). TF-IDF with ℓ₂ row normalization is the standard for text and makes the linear kernel a cosine similarity.

## 9. Practical optimizations

- **Kernel caching.** An LRU cache of Q columns, with hit rates driven by the WSS heuristic's locality.
- **Shrinking.** Temporarily remove variables that appear bound at 0 or C (Joachims 1999), then re-check KKT on the full set at the end.
- **Linear SVMs for sparse, high-dimensional text.** Dual coordinate descent with random permutation and shrinking (Hsieh, Chang, Lin, Keerthi & Sundararajan 2008) needs one pass over nnz(X) per epoch. The trust-region Newton method is an alternative for the L2-loss primal.
- **Kernel approximation.** Random Fourier features (Rahimi & Recht 2007) and Nyström (Williams & Seeger 2001) turn kernel SVMs into linear SVMs on D-dimensional features.
- **Warm starts** along a C (or γ) grid, and the regularization path, make cross-validation cheap.
- **Calibration.** Platt scaling via an internal CV, or isotonic regression on held-out decision values.

## 10. Complexity derivation

- **Kernel matrix:** n² evaluations of O(d) each, so O(n²d) time and O(n²) memory, which is prohibitive above ~10⁵ points.
- **Per SMO iteration:** two kernel columns (O(nd) if not cached) plus a gradient update (O(n)). The number of iterations is empirically superlinear in n and grows with C and with the number of bounded SVs. Overall cost is typically between O(n²) and O(n³) kernel operations.
- **Interior-point methods:** O(n³) per Newton step (dense factorization of an n × n system), and O(√n·log(1/ε)) steps in theory.
- **Linear dual CD:** O(nnz) per epoch, with a global linear rate O(log(1/ε)) epochs (Hsieh et al. 2008; Wang & Lin 2014).
- **Pegasos:** Õ(1/(λε)) iterations, independent of n. With λ = 1/(nC), large datasets *need fewer* passes for the same ε in excess regularized loss.
- **Prediction:** O(n_SV·d) per point for kernels, O(d) or O(nnz(x)) for linear.

## 11. Multiplier states (mermaid)

```mermaid
stateDiagram-v2
    [*] --> NonSV: α = 0 (start)
    NonSV --> FreeSV: SMO step raises α (point violates y f(x) ≥ 1)
    FreeSV --> NonSV: α driven back to 0 (point leaves the margin)
    FreeSV --> BoundSV: α reaches C (point inside margin or misclassified)
    BoundSV --> FreeSV: α decreases below C
    NonSV --> BoundSV: clipped step jumps to C
    note right of NonSV: y f(x) ≥ 1 — no influence on w
    note right of FreeSV: y f(x) = 1 — on the margin, pins b
    note right of BoundSV: y f(x) ≤ 1 — slack ξ = 1 − y f(x) ≥ 0
```

## 12. Annotated pseudocode: Platt's analytic pair update

```
TAKE-STEP(i, j):                              # optimize α_i, α_j jointly; others fixed
    if i = j: return false
    E_i ← f(x_i) − y_i ;  E_j ← f(x_j) − y_j  # prediction errors under current α, b
    s ← y_i y_j
    if s = −1:  L ← max(0, α_j − α_i);       H ← min(C, C + α_j − α_i)
    else:       L ← max(0, α_i + α_j − C);   H ← min(C, α_i + α_j)
    if L = H: return false                    # feasible segment is a single point
    η ← K_ii + K_jj − 2K_ij                   # = ‖φ(x_i) − φ(x_j)‖² ≥ 0
    if η > 0:
        α_j^new ← α_j + y_j (E_i − E_j) / η   # unconstrained minimizer along the line
        α_j^new ← clip(α_j^new, L, H)         # box constraints
    else:                                     # η = 0: objective linear on the segment
        evaluate the dual at α_j = L and α_j = H; take the better end (or skip)
    α_i^new ← α_i + s (α_j − α_j^new)         # restore y_i α_i + y_j α_j = const
    update b: if 0 < α_i^new < C use b_i; elif 0 < α_j^new < C use b_j; else (b_i + b_j)/2
        where b_i = b − E_i − y_i(α_i^new − α_i)K_ii − y_j(α_j^new − α_j)K_ij  (and symmetrically b_j)
    update cached errors E_k for all k        # O(n) using kernel columns i and j
    return true
```

## 13. Synthesis

The SVM is regularized risk minimization in an RKHS with the hinge loss. Convexity gives a unique decision function and a duality-gap certificate. The representer theorem plus the hinge's flat region give a sparse kernel expansion over support vectors. Margin-based capacity (R²/γ²) makes the guarantee independent of the feature dimension, which is why kernels and 10⁵-dimensional text features work. Calibration theory says the hinge aims straight at the Bayes classifier, at the cost of no probabilities. The practical limits are all quadratic: n² kernel entries, support vectors that grow linearly with noise, and hyperparameters (C, γ) that must be tuned by cross-validation.
