# Logistic regression — Level 5: Graduate

> **Example problems:** Spam detection, Credit default prediction, Disease diagnosis (yes / no)  ·  **Type:** Supervised — probabilistic classification (linear)  ·  **Guarantee:** Convex negative log-likelihood → global optimum (unique with L2 regularization); unregularized weights diverge on separable data
> **Used for:** Predicting class probabilities with an interpretable linear model; the default baseline for binary classification
> **Level 5 of 6** — graduate: GLM view, existence and uniqueness (Albert–Anderson), optimization rates and IRLS, MLE asymptotics and inference, implicit bias on separable data, generative vs discriminative, regularization and Bayesian views, edge cases, numerics. See sibling files for other levels.

---

## 1. Setup: a generalized linear model

Data (xᵢ, yᵢ), xᵢ ∈ ℝᵈ (intercept included as a constant coordinate), yᵢ ∈ {0, 1}, design matrix X ∈ ℝⁿˣᵈ. The Bernoulli distribution is an exponential family in its natural parameter z = log(p/(1−p)):

  P(y | z) = exp( y·z − A(z) ),  A(z) = log(1 + e^z),  A′(z) = σ(z),  A″(z) = σ(z)(1 − σ(z)).

Logistic regression sets z = wᵀx, i.e. it is the **GLM with the canonical (logit) link** (Nelder & Wedderburn 1972). The negative log-likelihood is

  ℓ(w) = Σᵢ [ A(wᵀxᵢ) − yᵢ wᵀxᵢ ],  ∇ℓ = Xᵀ(σ(Xw) − y),  ∇²ℓ = XᵀS(w)X,  S = diag(σᵢ(1 − σᵢ)).

Canonical links give these clean forms: the gradient is linear in the sufficient statistic Xᵀy, and the observed and expected Fisher information coincide (Newton = Fisher scoring).

## 2. Existence and uniqueness of the MLE

**Theorem (Albert & Anderson 1984).** Exactly one of three cases holds for the data:

1. **Complete separation:** ∃ w with yᵢ = 1 ⇒ wᵀxᵢ > 0 and yᵢ = 0 ⇒ wᵀxᵢ < 0. Then inf ℓ = 0 and the MLE does not exist.
2. **Quasi-complete separation:** ∃ w ≠ 0 with the same inequalities non-strict (some points on the hyperplane), and no complete separation. The MLE does not exist; ℓ decreases along w to a positive limit.
3. **Overlap:** neither. Then the MLE exists, and it is unique when X has full column rank.

*Proof sketch.* If w separates (weakly), then along cw every term A(cwᵀxᵢ) − yᵢcwᵀxᵢ is non-increasing in c, and strictly decreasing for points off the hyperplane: no finite minimizer. Under overlap, for every direction v ≠ 0 some point has the "wrong" sign of vᵀxᵢ relative to its label, and its term grows linearly in c along cv. So ℓ is coercive, a minimizer exists, and full rank makes ∇²ℓ ≻ 0, hence strict convexity and uniqueness. ∎

With an L2 penalty (λ/2)‖w‖², ℓ + penalty is λ-strongly convex: a unique minimizer always exists.

**Phase transition for existence.** For Gaussian features with n, d → ∞ at d/n → κ, the MLE exists with high probability iff κ is below a threshold depending on the signal strength; for pure noise (w* = 0) the threshold is κ = 1/2, which is Cover's (1965) function-counting result (Candès & Sur 2020).

## 3. Optimization

**Smoothness.** σ(1 − σ) ≤ 1/4, so ∇²ℓ ⪯ ¼XᵀX: ℓ is Lip-smooth with Lip = λ_max(XᵀX)/4. Gradient descent with η = 1/Lip gives ℓ(w_t) − ℓ* = O(Lip‖w₀ − w*‖²/t); with an L2 penalty the rate is linear, (1 − λ/(Lip + λ))ᵗ.

**Not strongly convex without a penalty.** σ(1 − σ) → 0 as |wᵀx| grows, so the curvature vanishes far from the origin. That is why the separable case (§5) is slow, and why condition numbers depend on how confident the fit is.

**Newton / IRLS.** w ← w − (XᵀSX)⁻¹Xᵀ(p − y), equivalently a weighted least-squares solve with weights S and working response z = Xw + S⁻¹(y − p). Locally quadratic. Pure Newton can overshoot from a poor start; **damped Newton** (backtracking line search) converges globally. Logistic loss is not self-concordant in the standard sense, but Bach (2010) shows it satisfies a *generalized* self-concordance (|f‴| ≤ ‖x‖·f″ along lines) that yields Newton-type and statistical analyses with explicit constants.

**Large-scale solvers.** L-BFGS (the scikit-learn default), trust-region Newton-CG (LIBLINEAR), and finite-sum variance-reduced methods (SAG, Le Roux, Schmidt & Bach 2012; SAGA, Defazio, Bach & Lacoste-Julien 2014; SDCA, Shalev-Shwartz & Zhang 2013) get linear convergence for strongly convex finite sums at O(d) per step. For L1 penalties, coordinate descent along a regularization path (glmnet; Friedman, Hastie & Tibshirani 2010) dominates.

## 4. Statistical theory and inference

**Asymptotics.** If the model is correct with true w* and d is fixed, then √n(ŵ − w*) → N(0, I(w*)⁻¹), with Fisher information I(w) = E[σ(wᵀx)(1 − σ(wᵀx))xxᵀ]. Plug-in standard errors are √diag((XᵀŜX)⁻¹). Under misspecification ŵ converges to the KL projection of the truth onto the model, with the **sandwich** covariance H⁻¹ΣH⁻¹.

**Tests.** Wald (ŵⱼ/seⱼ), likelihood ratio (deviance difference ~ χ²), and score tests are asymptotically equivalent; the LR test is the most reliable in small samples, and Wald fails badly near separation (Hauck–Donner effect: the standard error explodes faster than the estimate).

**On the Level 3 data**, the curvature at the optimum gives se(ŵ) = 0.765. The Wald 95% interval for the money-word weight is 0.931 ± 1.500 = (−0.57, 2.43), so for the odds multiplier e^w it is (0.57, 11.4). The likelihood-ratio statistic is 2(4.159 − 2.972) = 2.37 on 1 df, p ≈ 0.12. Six emails fit a sensible model but are not evidence that money words matter. The point estimate is only as good as n allows.

**High dimensions break the classical picture.** When d/n is not small, the MLE is biased *outward* (|ŵⱼ| inflated), its variance exceeds I⁻¹, and the LR statistic is no longer χ². Sur & Candès (2019) give the corrected limits (Level 6).

## 5. Implicit bias on separable data

Without regularization on separable data, gradient descent with a small fixed step drives ℓ → 0 with ‖w_t‖ ~ log t, and the **direction converges to the L2 maximum-margin separator**:

  w_t / ‖w_t‖ → ŵ_SVM / ‖ŵ_SVM‖,  ŵ_SVM = argmin ‖w‖ s.t. yᵢwᵀxᵢ ≥ 1 (labels ±1),

at the slow rate O(1/log t) (Soudry, Hoffer, Nacson, Gunasekar & Srebro 2018). Intuition: as ‖w‖ grows, each loss term behaves like e^(−margin), so the gradient is dominated by the examples with the smallest margin, the support vectors.

**On Level 3's "too clean" variant** (E relabelled as spam), the bias is part of w, so the limit is the max-margin direction for (w, b) jointly: minimizing w² + b² subject to w + b ≤ −1 and 3w + b ≥ 1 gives (w, b) = (1, −2), threshold x = 2. Gradient descent's thresholds −b/w after 10², 10³, 10⁴ and 10⁵ steps are 1.40, 1.77, 1.87, 1.90: creeping toward 2 at a logarithmic pace. This is the prototype for the implicit-regularization story of overparameterized neural networks trained with cross-entropy.

## 6. Generative vs. discriminative

If class-conditional densities are Gaussian with a **shared** covariance (LDA), or come from any exponential family with a shared dispersion, the posterior P(y = 1 | x) is *exactly* logistic in x. LDA fits it via the joint likelihood (means, covariance, priors); logistic regression fits the conditional likelihood directly and assumes nothing about P(x).

- **Efficiency.** When the Gaussian model is true, LDA is more efficient; Efron (1975) found logistic regression's asymptotic relative efficiency to be roughly one-half to two-thirds of LDA's for typical class separations.
- **Robustness.** When it is false, logistic regression still targets the best linear-logit approximation of P(y | x), while LDA can be badly biased.
- **Sample complexity.** Ng & Jordan (2001): naive Bayes approaches *its* asymptotic error with O(log d) samples, logistic regression needs O(d), but logistic regression's asymptotic error is no worse and usually better. Generative wins small, discriminative wins large.

## 7. Regularization, Bayesian views, calibration

- **L2 (ridge)** = MAP under a Gaussian prior w ~ N(0, λ⁻¹I). Guarantees existence and shrinks toward 0.
- **L1 (lasso)** = MAP under a Laplace prior. Sparse solutions; consistent support recovery under incoherence-type conditions. **Elastic net** mixes both for correlated features.
- **Firth's penalty** (Firth 1993) maximizes ℓ + ½ log det I(w) (the Jeffreys prior). It removes the O(1/n) bias of the MLE and always yields finite estimates under separation (Heinze & Schemper 2002).
- **Bayesian logistic regression** has no conjugate prior. Options are the Laplace approximation (Gaussian at the MAP with covariance H⁻¹), variational bounds (Jaakkola & Jordan 2000), MCMC, and Pólya–Gamma data augmentation (Polson, Scott & Windle 2013), which makes Gibbs sampling exact and simple.
- **Proper scoring.** Log loss is a strictly proper scoring rule: its expectation is minimized by reporting the true conditional probability. That is why a well-specified logistic model gives calibrated probabilities, and why *Platt scaling* (Platt 1999) fits a one-feature logistic regression on top of another classifier's scores to calibrate them.

## 8. Edge cases

- **Separation** (common with many features, rare categories or small n): diverging coefficients, huge Wald standard errors, solver "convergence" warnings. Use L2, Firth, or report the separation itself.
- **Case-control / rebalanced sampling.** Sampling on y changes only the intercept: slopes stay consistent, and the intercept shifts by log of the sampling-rate ratio (Prentice & Pyke 1979). Correct it before reporting probabilities (King & Zeng 2001 for rare events).
- **Class imbalance.** The MLE is fine; the 0.5 threshold usually isn't. Choose t from costs or a precision–recall target rather than reweighting by reflex.
- **Collinearity.** Coefficients become unstable while predictions stay fine. Penalize or drop redundant features before interpreting.
- **Feature scaling** changes nothing for the unpenalized MLE (it is equivariant), but it changes the L1/L2 solutions and the conditioning of first-order solvers. Standardize before penalizing.
- **Non-linearity.** Interactions, splines and binning are the classical fixes; kernel logistic regression and GAMs are the principled ones.

## 9. Numerics

- Compute the loss as **softplus(z) − y·z**, with softplus(z) = max(z, 0) + log1p(e^(−|z|)), and σ as e^z/(1 + e^z) for z < 0. The naïve log(1 − σ(z)) returns log 0 = −∞ for z ≥ 37 in double precision, because σ(z) rounds to exactly 1 (and naïve 1/(1 + e^(−z)) overflows e^(−z) for z < −709).
- Multiclass: use **log-sum-exp** with the max subtracted.
- IRLS weights pᵢ(1 − pᵢ) underflow near separation. Clamp them, or use the Cholesky of XᵀSX + εI.

## 10. Complexity derivation

- **Gradient:** two matrix–vector products, Xw and Xᵀ(p − y): 2nd multiply-adds, O(nd) (O(nnz) sparse).
- **Hessian:** XᵀSX is a weighted Gram matrix, nd² multiply-adds; Cholesky d³/3. Newton = O(nd² + d³) per iteration, and a handful of iterations suffice.
- **Iteration counts:** GD O(κ log 1/ε) with κ = (Lip + λ)/λ; accelerated GD O(√κ log 1/ε); SAGA O((n + Lip_max/λ) log 1/ε) single-example steps, where Lip_max = maxᵢ‖xᵢ‖²/4.

## 11. Where it lives

```mermaid
flowchart LR
    A["Bernoulli exponential family"] --> B["GLM with canonical logit link"]
    B --> C["Logistic regression: convex NLL"]
    D["LDA / Gaussian naive Bayes, shared variance"] -- "posterior has the same form" --> C
    C -- "λ‖w‖² penalty" --> E["Unique MAP; Gaussian prior"]
    C -- "‖w‖₁ penalty" --> F["Sparse logistic (lasso)"]
    C -- "separable data, GD, λ = 0" --> G["Direction → hard-margin SVM"]
    C -- "K classes" --> H["Softmax regression"]
    H -- "learned features" --> I["Output layer of a neural network"]
    C -- "fit on another model's scores" --> J["Platt calibration"]
```

## 12. Annotated pseudocode: damped Newton with stable loss

```
FIT-LOGISTIC(X ∈ ℝⁿˣᵈ, y ∈ {0,1}ⁿ, λ ≥ 0, tol):
    w ← 0                                      # ℓ(0) = n·log 2; also a good start for Newton
    f ← Σᵢ softplus(xᵢᵀw) − yᵢ xᵢᵀw + (λ/2)‖w‖²   # softplus computed stably (§9)
    loop:
        p ← σ(Xw)                              # stable sigmoid
        g ← Xᵀ(p − y) + λ w                    # O(nd)
        if ‖g‖∞ < tol: return w
        H ← Xᵀ diag(p(1 − p)) X + λ I          # O(nd²); positive definite if λ > 0 or full rank
        Δ ← solve(H, g) by Cholesky            # O(d³); add εI if the factorization fails (near separation)
        s ← 1
        while f(w − sΔ) > f − ½ s gᵀΔ:         # Armijo backtracking: guarantees global convergence
            s ← s / 2
        w ← w − sΔ;  f ← f(w)
        # once close, s = 1 is always accepted → quadratic convergence
        # if λ = 0 and ‖w‖ keeps growing while f → 0: data are separable — stop and report
```

## 13. Synthesis

Logistic regression is the canonical-link GLM for binary outcomes: convex, solved globally by Newton/IRLS or first-order methods, and equipped with a full classical inference theory. Its two famous failure modes are structural rather than numerical. Separation means the MLE doesn't exist, which regularization or Firth corrects, and where unregularized gradient descent quietly computes a max-margin SVM instead. High dimensionality biases the MLE and invalidates χ² inference. Against generative models it trades sample efficiency for robustness to misspecification.
