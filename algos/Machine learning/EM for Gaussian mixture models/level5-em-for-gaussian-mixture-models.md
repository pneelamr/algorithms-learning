# EM for Gaussian mixture models — Level 5: Graduate

> **Example problems:** Separating overlapping populations (e.g. heights of two groups), Speaker identification, Background subtraction in video  ·  **Type:** Unsupervised — soft clustering & density estimation  ·  **Guarantee:** Each EM step never decreases likelihood; local optimum only; likelihood is unbounded if a component collapses onto one point (needs regularization)
> **Used for:** Soft clustering and density estimation with overlapping, elliptical clusters
> **Level 5 of 6** — graduate: EM as ELBO coordinate ascent and MM, M-step derivations, convergence rate, degeneracy, identifiability, k-means limit, edge cases, numerics. See sibling files for other levels.

---

## 1. Setup and notation

Observed x = (x₁, …, xₙ), xᵢ ∈ ℝᵈ; latent z = (z₁, …, zₙ), zᵢ ∈ [K]; parameters θ = (π, μ₁:K, Σ₁:K) ∈ Θ = Δ_{K−1} × ℝ^{Kd} × 𝕊₊₊^{d, K}.

- Complete-data log-likelihood: ℓ_c(θ; x, z) = Σᵢ Σₖ 𝟙[zᵢ = k] (log πₖ + log 𝒩(xᵢ | μₖ, Σₖ)).
- Observed-data log-likelihood: ℓ(θ) = Σᵢ log Σₖ πₖ 𝒩(xᵢ | μₖ, Σₖ).
- The GMM is an exponential family in (x, z) jointly (but not in x alone), with sufficient statistics (𝟙[z = k], 𝟙[z = k]x, 𝟙[z = k]xxᵀ)ₖ.

## 2. EM as coordinate ascent on the ELBO

For any distribution q(z) = ∏ᵢ qᵢ(zᵢ):

ℓ(θ) = F(q, θ) + Σᵢ KL(qᵢ ‖ p(zᵢ | xᵢ, θ)),  F(q, θ) = E_q[ℓ_c(θ; x, z)] + H(q).

Since KL ≥ 0, F is a lower bound (the ELBO).

- **E-step:** maximize F over q with θ fixed. The solution is qᵢ = p(zᵢ | xᵢ, θ), i.e. qᵢ(k) = rᵢₖ, which makes the bound tight.
- **M-step:** maximize F over θ with q fixed, i.e. maximize Q(θ | θ^{(t)}) = Σᵢₖ rᵢₖ (log πₖ + log 𝒩(xᵢ | μₖ, Σₖ)).

Then ℓ(θ^{(t+1)}) ≥ F(q^{(t)}, θ^{(t+1)}) ≥ F(q^{(t)}, θ^{(t)}) = ℓ(θ^{(t)}). ∎

This is the Neal & Hinton (1998) view. It justifies **partial** steps (any increase in F is enough: generalized EM, ECM by Meng & Rubin 1993) and **incremental** E-steps that update one qᵢ at a time.

**Paradigm.** EM is a **minorize–maximize (MM)** algorithm: Q(· | θ^{(t)}) minus a constant minorizes ℓ and touches it at θ^{(t)}. For exponential families it is also mirror ascent on ℓ with the log-partition function as the mirror map, which gives non-asymptotic rates in KL (Kunstner, Kumar & Schmidt 2021) *(stated informally; see the paper for conditions)*.

## 3. M-step derivation

- **Weights.** Maximize Σₖ Nₖ log πₖ subject to Σₖ πₖ = 1. The Lagrangian gives πₖ = Nₖ / n.
- **Means.** ∇_{μₖ} Q = Σᵢ rᵢₖ Σₖ⁻¹(xᵢ − μₖ) = 0, so μₖ = Σᵢ rᵢₖ xᵢ / Nₖ.
- **Covariances.** Write Λₖ = Σₖ⁻¹. Then Q contains (Nₖ/2) log det Λₖ − ½ tr(Λₖ Sₖ) with Sₖ = Σᵢ rᵢₖ (xᵢ − μₖ)(xᵢ − μₖ)ᵀ. Using ∇_Λ log det Λ = Λ⁻¹ and ∇_Λ tr(ΛS) = S gives Σₖ = Sₖ / Nₖ. It is a maximum because −log det is convex in Λ.
- **Constrained families** follow the same way: diagonal → diag(Sₖ)/Nₖ; spherical → tr(Sₖ)/(dNₖ); tied → Σₖ Sₖ / n.

## 4. Convergence theory

- **Stationarity.** Wu (1983): if Q is continuous in both arguments, every limit point of the EM sequence is a stationary point of ℓ, provided the likelihood is bounded on the relevant set. That requires a variance floor or constraints.
- **Rate.** Near a strict local maximum θ*, EM is a fixed-point iteration θ ↦ M(θ) with Jacobian
 DM(θ*) = I_c(θ*)⁻¹ I_m(θ*),
 the **fraction of missing information** (Dempster, Laird & Rubin 1977): complete-data information I_c, missing information I_m = I_c − I_obs. The rate is linear with ratio ρ(DM). When components are well separated, posteriors are nearly one-hot, I_m ≈ 0, and convergence is fast (Xu & Jordan 1996 show EM is gradient ascent preconditioned by a positive-definite projection P(θ), and analyse this regime). Heavy overlap pushes ρ toward 1, so progress crawls.
- **Overspecified models.** Fitting K components when fewer exist (e.g. two Gaussians to one) makes θ* singular: EM slows to sublinear convergence and the statistical rates degrade (e.g. n^{−1/4} instead of n^{−1/2} for the location; Dwivedi et al. 2020) *(rates stated for simple symmetric settings)*.

## 5. Degeneracy, identifiability, model selection

- **Unboundedness.** Set μₖ = xᵢ with Σₖ = εI. The i-th term of ℓ is at least log(πₖ (2πε)^{−d/2}) → ∞ as ε → 0, while the other terms stay bounded below via the other components. So the MLE does not exist over Θ (Kiefer & Wolfowitz 1956; Day 1969).
- **Remedies.**
  - Variance floors (`reg_covar`).
  - Eigenvalue-ratio constraints, under which a constrained MLE exists and is consistent (Hathaway 1985).
  - MAP with a conjugate normal–inverse-Wishart prior, which adds pseudo-scatter to Sₖ (Fraley & Raftery 2007).
  - Rejecting runs where a component collapses.
- **Identifiability.** Finite mixtures of multivariate Gaussians are identifiable up to label permutation (Teicher 1963; Yakowitz & Spragins 1968). **Label switching** is harmless for point estimates but matters for Bayesian posterior summaries (Stephens 2000).
- **Choosing K.**
  - The likelihood-ratio test for K vs K+1 lacks the usual χ² limit, because the null lies on the boundary and parameters become non-identifiable under it (Hartigan 1985). Use a parametric bootstrap instead (McLachlan 1987).
  - BIC (Schwarz 1978) is consistent for the number of components under regularity conditions (Keribin 2000).
  - ICL (Biernacki, Celeux & Govaert 2000) adds an entropy penalty favouring well-separated clusters.

## 6. Relation to k-means and hard EM

Take Σₖ = εI for all k and fixed π. Then rᵢₖ ∝ πₖ exp(−‖xᵢ − μₖ‖² / 2ε). As ε → 0 these become one-hot on argminₖ ‖xᵢ − μₖ‖, and the M-step mean is the cluster average. That is **Lloyd's k-means**.

**Classification EM (CEM)** (Celeux & Govaert 1992) keeps the general covariances but hardens the E-step. It maximizes the *classification* likelihood, which yields biased estimates when components overlap: in Level 3's data, the 172 cm point would be fully assigned to one group. **Stochastic EM** (Celeux & Diebolt 1985) samples zᵢ from rᵢ instead, which helps escape poor stationary points.

## 7. Edge cases

- **Empty or near-empty component (Nₖ → 0).** The M-step divides by Nₖ. Reinitialize the component (e.g. at a poorly explained point) or drop it.
- **d > Nₖ.** Sₖ has rank below d, so it is singular and the floor alone sets its smallest eigenvalues. Use diagonal, tied or low-rank-plus-diagonal covariances: mixtures of factor analyzers (Ghahramani & Hinton 1996) or of probabilistic PCA (Tipping & Bishop 1999).
- **Duplicates and discretized data** (heights rounded to whole cm) invite collapse onto repeated values. Floors must exceed the rounding scale.
- **Feature scaling.** With full covariances the likelihood is affine-equivariant (rescaling a feature transforms the fitted Σₖ accordingly), so scaling matters only through the floor and the initialization. For diagonal or spherical families it changes the model.
- **Outliers.** A single far point can capture a component or inflate a covariance. Use mixtures of multivariate t distributions (McLachlan & Peel 2000) or a uniform "noise" component.
- **Missing coordinates.** EM handles them naturally: condition the Gaussian on the observed coordinates in the E-step and use the conditional expectations of the missing parts in the M-step.
- **Initialization.**
  - k-means / k-means++ centres are standard. Random responsibilities converge more slowly.
  - Multiple restarts are mandatory for K ≥ 3 (§ bad local maxima, Level 6).
  - Symmetric starts (identical components) are fixed points of EM: every rᵢₖ = πₖ forever.

## 8. Numerics and optimizations

- **Log domain.** Compute log πₖ + log 𝒩 and normalize with log-sum-exp. Densities underflow quickly in high d: e^{−‖x−μ‖²/2} at a distance of 40σ is e^{−800} ≈ 10⁻³⁴⁷, below the smallest double.
- **Cholesky everywhere.** log det Σ = 2 Σ log Lⱼⱼ, and the Mahalanobis term is ‖L⁻¹(x − μ)‖². Never form Σ⁻¹ explicitly. Parameterizing by the precision Cholesky factor (as scikit-learn does internally) makes the E-step a matrix multiply.
- **Vectorize the E-step** as (n × d)·(d × d) products per component. Responsibilities are an n × K matrix; with mini-batches, memory is O(bK).
- **Acceleration.** EM's linear rate can be improved by Aitken/SQUAREM extrapolation (Varadhan & Roland 2008), or by switching to quasi-Newton on ℓ near convergence.
- **Scale.**
  - Online/stochastic EM updates running sufficient statistics (Cappé & Moulines 2009).
  - k-d-tree or coreset approximations of the E-step for large n.
  - Split-and-merge moves to escape local optima (Ueda, Nakano, Ghahramani & Hinton 2000).

## 9. Complexity derivation

The E-step needs, for each of the n·K pairs, a triangular solve (d²/2 flops) plus O(d) work: O(nKd²). Factoring K covariances costs K·d³/3. The M-step accumulates K weighted scatter matrices, O(nKd²) (a rank-1 update per point per component, or one GEMM per component). Per iteration that's **O(nKd² + Kd³)** time and O(nK + Kd²) memory. Diagonal covariances reduce it to O(nKd). Total cost = per-iteration cost × iterations × restarts, and the iteration count scales like 1 / (1 − ρ(DM)).

## 10. State view of EM

```mermaid
stateDiagram-v2
    [*] --> Init: θ⁰ from k-means / k-means++ (break symmetry)
    Init --> EStep
    EStep --> MStep: q = p(z | x, θ) makes ELBO tight
    MStep --> Check: θ = argmax Q(θ | θᵗ) in closed form (+ reg·I)
    Check --> EStep: Δℓ ≥ tol
    Check --> Degenerate: some Nk ≈ 0 or Σk near-singular
    Degenerate --> EStep: reinitialize component
    Check --> Done: Δℓ < tol
    Done --> [*]: keep best of n_init runs, then select K by BIC or held-out ℓ
```

## 11. Annotated pseudocode (log-domain, full covariance)

```
EM-GMM(X, K, θ⁰, reg, tol, maxit):
    θ ← θ⁰
    for t = 1..maxit:
        # ---- E-step: O(nKd² + Kd³)
        for k: Lₖ ← chol(Σₖ)                      # fails ⇒ Σₖ not PD ⇒ raise reg or reinit k
                cₖ ← log πₖ − ½(d log 2π) − Σⱼ log (Lₖ)ⱼⱼ
        S[i,k] ← cₖ − ½‖Lₖ⁻¹(xᵢ − μₖ)‖²          # log πₖ𝒩(xᵢ | μₖ, Σₖ)
        ℓᵢ ← logsumexp_k S[i,k];  R[i,k] ← exp(S[i,k] − ℓᵢ)
        ℓ ← Σᵢ ℓᵢ                                 # = log-likelihood at the current θ
        assert ℓ ≥ ℓ_prev − ε                     # monotonicity: a cheap bug detector
        if ℓ − ℓ_prev < tol·|ℓ|: break
        # ---- M-step: O(nKd²)
        Nₖ ← Σᵢ R[i,k]                            # effective counts; Σₖ Nₖ = n
        πₖ ← Nₖ / n
        μₖ ← (Rᵀ X)ₖ / Nₖ
        Σₖ ← (X − μₖ)ᵀ diag(R[:,k]) (X − μₖ) / Nₖ + reg·I
        ℓ_prev ← ℓ
    return θ, R, ℓ
```

*Invariants.* Each row of R sums to 1. Σₖ Nₖ = n. Every Σₖ ⪰ reg·I. ℓ is non-decreasing up to floating-point error, and the reg term is the only thing that can perturb exact monotonicity, since it slightly modifies the M-step.

## 12. Synthesis

EM for GMMs is the canonical latent-variable algorithm. It is coordinate ascent on the ELBO, an MM algorithm with closed-form steps, monotone and simple, and its fixed points are stationary points of a non-concave, unbounded likelihood. In practice, success depends less on the iteration than on the surrounding choices:

- regularization, which turns an ill-posed MLE into a well-posed one;
- initialization and restarts, which decide which basin you land in;
- the covariance family, which sets the bias–variance trade-off;
- model selection for K, where classical testing fails and BIC or ICL take over.

Convergence speed is governed by the overlap between components, through the fraction of missing information.
