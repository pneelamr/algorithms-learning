# EM for Gaussian mixture models — Level 4: Undergraduate CS

> **Example problems:** Separating overlapping populations (e.g. heights of two groups), Speaker identification, Background subtraction in video  ·  **Type:** Unsupervised — soft clustering & density estimation  ·  **Guarantee:** Each EM step never decreases likelihood; local optimum only; likelihood is unbounded if a component collapses onto one point (needs regularization)
> **Used for:** Soft clustering and density estimation with overlapping, elliptical clusters
> **Level 4 of 6** — undergrad: precise model, E- and M-step formulas, pseudocode, covariance families, Big-O, monotonicity, choosing K, Python, mermaid. See sibling files for other levels.

---

## Problem statement

Input: data x₁, …, xₙ ∈ ℝᵈ and a number of components K.

Model: each point is drawn by first picking a hidden label zᵢ ∈ {1, …, K} with P(zᵢ = k) = πₖ, then drawing xᵢ ~ 𝒩(μₖ, Σₖ). The marginal density is the **mixture**

p(x | θ) = Σₖ πₖ 𝒩(x | μₖ, Σₖ),  θ = {πₖ, μₖ, Σₖ}, with πₖ ≥ 0, Σₖ πₖ = 1, Σₖ ≻ 0.

Goal: the maximum-likelihood estimate

θ̂ = argmax_θ ℓ(θ),  ℓ(θ) = Σᵢ log Σₖ πₖ 𝒩(xᵢ | μₖ, Σₖ).

The log of a sum doesn't separate, so there's no closed form. If the labels zᵢ were observed, the complete-data log-likelihood Σᵢ log π_{zᵢ} + log 𝒩(xᵢ | μ_{zᵢ}, Σ_{zᵢ}) *would* separate into per-component Gaussian fits. **EM** (Dempster, Laird & Rubin 1977) exploits that by alternating two steps:

- **E-step:** compute the posterior label probabilities (**responsibilities**)
 rᵢₖ = πₖ 𝒩(xᵢ | μₖ, Σₖ) / Σⱼ πⱼ 𝒩(xᵢ | μⱼ, Σⱼ).
- **M-step:** refit each component to the data weighted by rᵢₖ. With Nₖ = Σᵢ rᵢₖ:
 πₖ = Nₖ / n,  μₖ = (1/Nₖ) Σᵢ rᵢₖ xᵢ,  Σₖ = (1/Nₖ) Σᵢ rᵢₖ (xᵢ − μₖ)(xᵢ − μₖ)ᵀ.

## Pseudocode

```
EM-GMM(X ∈ ℝⁿˣᵈ, K, tol, max_iter, reg = 1e-6):
    initialize μ₁..μ_K (k-means or k-means++ centres), Σₖ ← sample covariance, πₖ ← 1/K
    prev ← −∞
    repeat up to max_iter times:
        # E-step (log domain to avoid underflow)
        for k = 1..K:
            Lₖ ← cholesky(Σₖ)                                  # O(d³)
            log_detₖ ← 2 Σ log diag(Lₖ)
        for i = 1..n, k = 1..K:
            m ← ‖Lₖ⁻¹ (xᵢ − μₖ)‖²                              # Mahalanobis via triangular solve, O(d²)
            sᵢₖ ← log πₖ − ½ (d log 2π + log_detₖ + m)
        for i = 1..n:
            ℓᵢ ← logsumexp_k sᵢₖ;   rᵢₖ ← exp(sᵢₖ − ℓᵢ)
        ℓ ← Σᵢ ℓᵢ
        if ℓ − prev < tol: break
        prev ← ℓ
        # M-step
        for k = 1..K:
            Nₖ ← Σᵢ rᵢₖ
            πₖ ← Nₖ / n
            μₖ ← Σᵢ rᵢₖ xᵢ / Nₖ
            Σₖ ← Σᵢ rᵢₖ (xᵢ − μₖ)(xᵢ − μₖ)ᵀ / Nₖ + reg · I   # floor prevents collapse
    return π, μ, Σ, r, ℓ
```

**Covariance families** trade flexibility for parameters and stability:

| Type | Σₖ | Parameters per component | Cluster shapes |
|---|---|---|---|
| full | any SPD matrix | d(d+1)/2 | ellipsoids, any orientation |
| diag | diagonal | d | axis-aligned ellipsoids |
| spherical | σₖ²I | 1 | balls of different sizes |
| tied | one Σ shared by all k | d(d+1)/2 in total | same ellipse everywhere (boundaries become linear) |

## Complexity

| Step | Full covariance | Diagonal |
|---|---|---|
| Cholesky factorizations | O(Kd³) | O(Kd) |
| E-step (all responsibilities) | O(nKd²) | O(nKd) |
| M-step | O(nKd²) | O(nKd) |
| **Per iteration** | **O(nKd² + Kd³)** | **O(nKd)** |
| Memory | O(nK + Kd²) | O(nK + Kd) |

The number of iterations isn't bounded in advance. Convergence is linear, and slow when components overlap heavily (Level 5). Restarts (n_init) multiply the total.

## Correctness intuition

- **Monotone ascent.** For any distribution q over labels, Jensen's inequality gives ℓ(θ) ≥ Σᵢ Σₖ qᵢₖ log [πₖ 𝒩(xᵢ | μₖ, Σₖ) / qᵢₖ], a lower bound that becomes tight when q = r. The E-step makes the bound tight at the current θ; the M-step maximizes the bound in closed form. So ℓ(θ_new) ≥ bound(θ_new) ≥ bound(θ_old) = ℓ(θ_old).
- **Termination.** ℓ is non-decreasing. If covariances are floored, ℓ is bounded above, so the sequence converges. The limit is a **stationary point** (usually a local maximum, possibly a saddle), not the global maximum.
- **Why the floor matters.** Without it, ℓ is unbounded: put μₖ = xᵢ and let Σₖ → 0. Level 3 shows the log-score climbing from −27.93 (the sensible fit) to −21.42 as one bell shrinks to width 0.001 cm.

**Check against Level 3.** One EM iteration on the eight heights moves the centres from (160, 180) to (161.92, 177.74) and raises ℓ from −28.971 to −28.010. The fixed point is μ = (161.30, 177.58), σ = (3.85, 4.64), π = (0.496, 0.504), ℓ = −27.926.

## Choosing K

- **BIC** = −2ℓ + p ln n, where p = number of free parameters: (K − 1) + Kd + K·d(d+1)/2 for full covariances. Smaller is better. It is the usual default (Fraley & Raftery's mclust in R uses it).
- **Level 3 data, worked:** K = 1 has p = 2 and BIC = −2(−29.099) + 2 ln 8 = **62.36**. K = 2 has p = 5 and BIC = −2(−27.926) + 5 ln 8 = **66.25**. BIC prefers **one** component: eight points can't justify five parameters. With hundreds of heights from two overlapping groups, the second component would pay for itself.
- **AIC** (−2ℓ + 2p) penalizes less, so it tends to choose more components.
- **Held-out log-likelihood** is direct and assumption-free, at the cost of a validation split.
- **Bayesian GMMs** with a Dirichlet (or Dirichlet-process) prior on π can switch off unneeded components automatically.

## In Python

Pure Python, one dimension, matching Level 3:

```python
import math

def log_normal(x, mu, var):
    return -0.5 * (math.log(2 * math.pi * var) + (x - mu) ** 2 / var)

def logsumexp(vals):
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals))

def em_gmm_1d(xs, mus, variances, weights, tol=1e-8, max_iter=500, reg=1e-6):
    K, n, prev = len(mus), len(xs), -math.inf
    for it in range(max_iter):
        # E-step: responsibilities in log space; also the log-likelihood
        R, ll = [], 0.0
        for x in xs:
            lp = [math.log(weights[k]) + log_normal(x, mus[k], variances[k]) for k in range(K)]
            lse = logsumexp(lp)
            ll += lse
            R.append([math.exp(v - lse) for v in lp])
        if ll - prev < tol:
            break
        prev = ll
        # M-step: weighted counts, means, variances (floored by reg)
        Nk = [sum(r[k] for r in R) for k in range(K)]
        weights = [Nk[k] / n for k in range(K)]
        mus = [sum(r[k] * x for r, x in zip(R, xs)) / Nk[k] for k in range(K)]
        variances = [sum(r[k] * (x - mus[k]) ** 2 for r, x in zip(R, xs)) / Nk[k] + reg
                     for k in range(K)]
    return mus, variances, weights, ll, it

heights = [156, 160, 163, 166, 172, 176, 179, 184]
mus, vs, ws, ll, iters = em_gmm_1d(heights, [160, 180], [36, 36], [0.5, 0.5])
print([round(m, 2) for m in mus], [round(math.sqrt(v), 2) for v in vs],
      [round(w, 3) for w in ws], round(ll, 3))
# [161.3, 177.58] [3.85, 4.64] [0.496, 0.504] -27.926
```

With scikit-learn:

```python
from sklearn.mixture import GaussianMixture
import numpy as np

X = np.array([156, 160, 163, 166, 172, 176, 179, 184], dtype=float).reshape(-1, 1)
gm = GaussianMixture(n_components=2, covariance_type="full", n_init=5, random_state=0).fit(X)
print(gm.means_.ravel())          # ≈ [161.3 177.6]  (component order may differ)
print(gm.predict_proba([[172]]))  # ≈ 0.95 for the taller component
print(gm.bic(X))                  # compare against n_components=1
```

`GaussianMixture` (and `BayesianGaussianMixture`) arrived in scikit-learn 0.18 (Sep 2016), replacing the older `GMM` class, which was deprecated in 0.18 and scheduled for removal in 0.20. Its defaults are k-means initialization, `reg_covar=1e-6` added to the covariance diagonals, and a convergence tolerance on the per-sample average log-likelihood. Because that tolerance stops early, the printed means can differ from the fully converged values in the second decimal.

## Control flow

```mermaid
flowchart TD
    A["Data X (n × d), number of components K"] --> B["Initialize μ by k-means/k-means++; Σ = data covariance; π = 1/K"]
    B --> C["E-step: log πk + log N(xi | μk, Σk) for all i, k"]
    C --> D["Responsibilities r_ik via log-sum-exp; log-likelihood ℓ"]
    D --> E{"ℓ gain < tol or max iterations?"}
    E -- no --> F["M-step: Nk = Σ r_ik; πk = Nk/n; μk = weighted mean; Σk = weighted covariance + reg·I"]
    F --> C
    E -- yes --> G{"More restarts (n_init)?"}
    G -- yes --> B
    G -- no --> H["Keep the run with the highest ℓ; output π, μ, Σ, r; compare K by BIC"]
```

## Guarantees

- **Monotone:** ℓ never decreases. The limit is a stationary point; **no global-optimum guarantee**, and bad local maxima exist even for well-separated components when K ≥ 3 (Level 6).
- **Unbounded likelihood:** the global "maximum" of the unregularized problem is a degenerate spike. Regularize (variance floor, prior) or constrain the covariances.
- **Identifiable up to relabelling:** finite Gaussian mixtures are identifiable up to permuting the components (Teicher 1963; Yakowitz & Spragins 1968).
- **Soft output:** rᵢₖ is a calibrated posterior *if* the model is right, i.e. the data really is a Gaussian mixture.

## Where it sits

- **k-means** (earlier in this list) is the hard, equal-spherical limit. Fix Σₖ = σ²I and πₖ = 1/K and let σ → 0: responsibilities become one-hot nearest-centre assignments and the M-step becomes "average the cluster", which is Lloyd's algorithm. k-means is also the standard initializer for EM.
- **Hidden Markov models (Baum–Welch)** (previous entry) are the same EM with a Markov chain over the labels instead of i.i.d. labels. GMM emissions per state give the classic speech-recognition GMM-HMM.
- **Naive Bayes / Gaussian classifiers:** if the labels were known, the M-step alone is Gaussian discriminant analysis (QDA, or Gaussian Naive Bayes with diagonal Σ). EM is that model with the labels missing.
- **PCA:** mixtures of probabilistic PCA (Tipping & Bishop 1999) constrain each Σₖ to low rank plus noise, which helps when d is large.
- **DBSCAN** (later in the list) is the density-based alternative: no shape assumptions and no K, but no probabilities either.

## One-line summary

EM for Gaussian mixtures alternates soft assignment (posterior responsibilities) with weighted Gaussian refitting. Each O(nKd² + Kd³) iteration never lowers the likelihood, but it converges only to a local optimum and needs covariance regularization, sensible initialization and a criterion such as BIC to choose K.
