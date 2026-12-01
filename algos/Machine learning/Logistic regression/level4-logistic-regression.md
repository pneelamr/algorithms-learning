# Logistic regression — Level 4: Undergraduate CS

> **Example problems:** Spam detection, Credit default prediction, Disease diagnosis (yes / no)  ·  **Type:** Supervised — probabilistic classification (linear)  ·  **Guarantee:** Convex negative log-likelihood → global optimum (unique with L2 regularization); unregularized weights diverge on separable data
> **Used for:** Predicting class probabilities with an interpretable linear model; the default baseline for binary classification
> **Level 4 of 6** — undergrad: precise model and loss, gradient and Hessian, gradient descent and Newton/IRLS pseudocode, Big-O, convexity and the separable case, multiclass, Python, mermaid. See sibling files for other levels.

---

## Problem statement

Input: n labelled examples (xᵢ, yᵢ) with feature vectors xᵢ ∈ ℝᵈ and labels yᵢ ∈ {0, 1}, stacked as X ∈ ℝⁿˣᵈ and y ∈ {0, 1}ⁿ. Optionally a regularization strength λ ≥ 0.

**Model.** P(y = 1 | x) = σ(wᵀx + b), where σ(z) = 1 / (1 + e^(−z)). Equivalently, the **log-odds are linear**:

  log [ P(y = 1 | x) / P(y = 0 | x) ] = wᵀx + b.

**Fitting = maximum likelihood.** Treat each label as a coin flip with probability pᵢ = σ(wᵀxᵢ + b). Maximizing the likelihood Πᵢ pᵢ^{yᵢ}(1 − pᵢ)^{1−yᵢ} is the same as minimizing the **negative log-likelihood (log loss, cross-entropy)**:

  L(w, b) = Σᵢ [ −yᵢ log pᵢ − (1 − yᵢ) log(1 − pᵢ) ] + (λ/2)‖w‖².

With labels written as ±1 instead, each term becomes log(1 + e^(−yᵢzᵢ)): a smooth function of the **margin** yᵢzᵢ.

Output: (w, b), and for any new x a probability p(x) = σ(wᵀx + b) and a decision 𝟙[p(x) ≥ t] for a chosen threshold t (0.5 by default).

To lighten notation, fold b into w by appending a constant feature 1 to every x (and don't regularize that coordinate).

## Gradient and Hessian

Two identities do all the work: **σ′(z) = σ(z)(1 − σ(z))** and **d/dz [−y log σ(z) − (1 − y) log(1 − σ(z))] = σ(z) − y**. By the chain rule:

- **Gradient:** ∇L = Σᵢ (pᵢ − yᵢ) xᵢ + λw = **Xᵀ(p − y) + λw**.
- **Hessian:** ∇²L = Σᵢ pᵢ(1 − pᵢ) xᵢxᵢᵀ + λI = **XᵀSX + λI**, with S = diag(pᵢ(1 − pᵢ)).

The gradient is "error times input", the same shape as least squares' Xᵀ(Xw − y), with the prediction passed through σ.

## Correctness intuition: convexity

Every pᵢ(1 − pᵢ) > 0, so vᵀ(XᵀSX)v = Σᵢ pᵢ(1 − pᵢ)(xᵢᵀv)² ≥ 0 for every v: the Hessian is positive semidefinite, so **L is convex**. Consequences:

- **Every local minimum is global.** Gradient descent cannot get stuck in a bad valley; the starting point only affects speed.
- **With λ > 0 the loss is strictly convex** (Hessian ⪰ λI) and coercive, so there is **exactly one minimizer**.
- **With λ = 0 a minimizer may not exist.** If some w separates the classes (yᵢ = 1 ⇔ wᵀxᵢ > 0), then L(c·w) → 0 as c → ∞, but no finite w reaches 0. The weights diverge, as Level 3's "too clean" example showed. The same happens under *quasi-complete* separation, where a hyperplane separates the classes except for ties lying on it. Under *overlap* (no nonzero w with wᵀxᵢ ≥ 0 for every positive and ≤ 0 for every negative; Albert & Anderson 1984) and full-rank X, the unregularized minimizer exists and is unique.
- **Stationarity = moment matching.** With an intercept and λ = 0, ∇L = 0 says Σᵢ (pᵢ − yᵢ)xᵢ = 0: predicted and observed feature totals agree, including Σpᵢ = Σyᵢ.

## Pseudocode

```
LOGISTIC-GD(X ∈ ℝⁿˣᵈ, y ∈ {0,1}ⁿ, λ, η, tol):        # X has a column of 1s for the bias
    w ← 0 ∈ ℝᵈ
    repeat:
        p ← σ(X w)                     # n probabilities            O(nd)
        g ← Xᵀ(p − y) + λ w            # gradient (don't penalize the bias coordinate)   O(nd)
        w ← w − η g                    # converges for η ≤ 1/Lip, Lip = λ_max(XᵀX)/4 + λ
    until ‖g‖ < tol
    return w

LOGISTIC-NEWTON (IRLS)(X, y, λ, tol):
    w ← 0
    repeat:
        p ← σ(X w)
        g ← Xᵀ(p − y) + λ w
        H ← Xᵀ diag(p ⊙ (1 − p)) X + λ I                 # O(nd²)
        w ← w − H⁻¹ g                  # solve the d×d system by Cholesky, O(d³)
    until ‖g‖ < tol
    return w

PREDICT(w, x, t = 0.5):   p ← σ(wᵀx);  return (p, p ≥ t)
```

The Newton step can be rewritten as a **weighted least-squares** problem, w_new = (XᵀSX)⁻¹XᵀS·z with "working response" z = Xw + S⁻¹(y − p). That's why statisticians call it *iteratively reweighted least squares* (IRLS): each iteration is a least-squares fit with weights pᵢ(1 − pᵢ).

**On the Level 3 data** (X = [0, 1, 3, 3, 4, 5] plus a bias column), Newton from w = b = 0 gives:

| Iteration | w | b | Log loss | ‖gradient‖ |
|---|---|---|---|---|
| 1 | 0.692 | −1.846 | 3.0285 | 3.8 × 10⁻¹ |
| 2 | 0.891 | −2.437 | 2.9736 | 3.8 × 10⁻² |
| 3 | 0.930 | −2.559 | 2.9722 | 9.8 × 10⁻⁴ |
| 4 | 0.931 | −2.564 | 2.9722 | 1.2 × 10⁻⁶ |
| 5 | 0.931 | −2.564 | 2.9722 | 2.0 × 10⁻¹² |

The number of correct digits roughly doubles per iteration (**quadratic convergence**). Gradient descent with η = 0.05 needed about 1,000 steps for the same answer. Here λ_max(XᵀX) ≈ 64.4, so 1/Lip ≈ 0.062: η = 0.05 is safe, while Level 3's η = 0.3 exceeds 2/Lip ≈ 0.124 and oscillates.

## Complexity

| Method | Cost per iteration | Iterations to accuracy ε | Memory |
|---|---|---|---|
| Batch gradient descent | O(nd) | O(κ log(1/ε)) with λ > 0 (κ = condition number); O(1/ε) without | O(nd) data + O(d) |
| Stochastic GD (one example per step) | O(d) | O(1/ε) steps (strongly convex, decaying step) | O(d) |
| Newton / IRLS | O(nd² + d³) | O(log log(1/ε)) once close | O(d²) |
| L-BFGS (m stored pairs) | O(nd + md) | superlinear in practice | O(md) |
| Prediction | O(d) per example | | |

Sparse data (text, with nnz nonzeros) replaces nd by nnz in every first-order cost. Newton wins for d up to a few thousand; first-order and quasi-Newton methods win beyond that.

## Multiclass: softmax regression

For K classes give each class its own weight vector w_k and use the **softmax**:

  P(y = k | x) = exp(w_kᵀx) / Σⱼ exp(wⱼᵀx).

The loss is the categorical cross-entropy, the gradient for class k is Σᵢ (pᵢₖ − 𝟙[yᵢ = k]) xᵢ, and the loss is still convex. One w_k is redundant (adding the same vector to all of them changes nothing), which regularization or fixing w_K = 0 resolves. With K = 2, softmax reduces exactly to the sigmoid model with w = w₁ − w₂. The alternative, **one-vs-rest** (K separate binary models), is simpler but its probabilities don't sum to 1.

## Guarantees

- **Global optimum** of a convex objective; **unique** with λ > 0 or under overlap with full-rank X.
- **Diverges on separable data** without regularization: ‖w‖ grows like log t under gradient descent, and the direction converges to the hard-margin SVM direction (Level 5).
- **Calibration at the optimum (unregularized, with intercept):** average predicted probability = observed positive rate, overall and along every feature. This does not make every individual probability calibrated if the model is misspecified.
- **Linear decision boundary** {x : wᵀx + b = log(t / (1 − t))}. Nonlinear boundaries need engineered features (polynomials, interactions, splines) or kernels.
- **Optimizes likelihood, not accuracy.** The fitted boundary need not minimize the number of training mistakes.

## In Python

```python
from sklearn.linear_model import LogisticRegression

X = [[0], [1], [3], [3], [4], [5]]       # money words per email (Level 3)
y = [0, 0, 1, 1, 0, 1]                   # 1 = spam

clf = LogisticRegression(C=1e6).fit(X, y)     # C = 1/λ; huge C ≈ unregularized
print(clf.coef_, clf.intercept_)              # ≈ [[0.93]] [-2.56]
print(clf.predict_proba([[2], [6]])[:, 1])    # ≈ [0.33 0.95]

clf = LogisticRegression().fit(X, y)          # default C = 1.0: L2 penalty ½‖w‖² + 1.0·Σ loss
print(clf.coef_, clf.intercept_)              # ≈ [[0.64]] [-1.73]   (weight shrunk toward 0)
```

scikit-learn **regularizes by default** (L2 with C = 1.0, where C is the *inverse* strength), which surprises people expecting the textbook MLE. Its default solver changed from `liblinear` to `lbfgs` in release 0.22 (Dec 2019); the `newton-cholesky` solver (Newton's method with a Cholesky solve, good when n ≫ d) arrived in 1.2 (Dec 2022). For statistical inference (standard errors, p-values), statsmodels' `Logit` fits the unpenalized MLE.

## Control flow

```mermaid
flowchart TD
    A["Labelled data (xᵢ, yᵢ), yᵢ ∈ {0,1}"] --> B["Standardize features; add bias column"]
    B --> C["w ← 0"]
    C --> D["pᵢ ← σ(wᵀxᵢ) for all i"]
    D --> E["g ← Xᵀ(p − y) + λw"]
    E --> F{"‖g‖ < tol?"}
    F -- no --> G{"Solver"}
    G -- "gradient descent" --> H["w ← w − η g"]
    G -- "Newton / IRLS" --> I["H ← XᵀSX + λI; w ← w − H⁻¹g"]
    H --> D
    I --> D
    F -- yes --> J["Output w"]
    J --> K["New x: p = σ(wᵀx); predict 1 if p ≥ threshold t"]
```

## Where it sits

- **Perceptron** (earlier in this list): same linear score, but a hard step instead of σ and updates only on mistakes. Logistic regression is the smooth, probabilistic version, and it converges even when the data are not separable.
- **Naive Bayes** (next in the list): the *generative* twin. Gaussian naive Bayes with shared variances yields exactly a logistic-regression-shaped posterior, but fits it by counting instead of by optimizing the conditional likelihood (Level 5 compares them).
- **Multilayer perceptron**: a stack of logistic-style units; its output layer for binary classification *is* a logistic regression on learned features.
- **Support vector machines**: replace log loss with hinge loss; both are convex surrogates for the 0–1 loss.
- **Gradient boosting**: for classification it minimizes this same log loss, with trees instead of a linear score.

## One-line summary

Logistic regression models the log-odds as a linear function, fits it by minimizing the convex log loss (gradient Xᵀ(p − y), Hessian XᵀSX), and so finds the global optimum with gradient methods at O(nd) per step or Newton/IRLS at O(nd² + d³) per step, provided the classes overlap or the weights are regularized.
