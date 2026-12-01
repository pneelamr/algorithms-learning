# AdaBoost — Level 4: Undergraduate CS

> **Example problems:** Face detection (Viola–Jones), Binary classification with decision stumps, Spam filtering  ·  **Type:** Supervised — boosting (sequential ensemble of weak learners)  ·  **Guarantee:** Training error ≤ exp(−2γ²T) if every weak learner beats chance by γ (Freund–Schapire 1997); sensitive to label noise
> **Used for:** Combining many weak learners into a strong classifier by reweighting misclassified examples
> **Level 4 of 6** — undergrad: precise statement, pseudocode, the α and reweighting derivation, training-error bound, Big-O with stumps, Viola–Jones cascade, Python, mermaid. See sibling files for other levels.

---

## Problem statement

**Input:**

- n labelled examples (xᵢ, yᵢ), yᵢ ∈ {−1, +1};
- a **weak learner** 𝓛 that, given a distribution D over the examples, returns a hypothesis h: 𝒳 → {−1, +1} from a class ℋ (e.g. decision stumps) with weighted error ε = Σᵢ D(i)·1[h(xᵢ) ≠ yᵢ];
- a number of rounds T.

**Weak-learning assumption:** every returned h has ε_t ≤ ½ − γ for some edge γ > 0 ("better than chance on every reweighting").

**Output:** the weighted-majority classifier H(x) = sign(F_T(x)), where F_T(x) = Σ_{t=1}^T α_t h_t(x).

## Pseudocode (discrete AdaBoost; Freund & Schapire 1997)

```
ADABOOST(X, y, 𝓛, T):
    D₁(i) ← 1/n  for i = 1..n
    for t = 1..T:
        h_t ← 𝓛(X, y, D_t)                          # weak hypothesis for the current weights
        ε_t ← Σ_i D_t(i) · 1[h_t(x_i) ≠ y_i]          # weighted error
        if ε_t ≥ 1/2: stop                          # no edge left (or flip h_t)
        if ε_t = 0:  α_t ← large constant; output; stop   # perfect weak hypothesis
        α_t ← ½ ln((1 − ε_t) / ε_t)                 # vote strength
        for i = 1..n:
            D_{t+1}(i) ← D_t(i) · exp(−α_t y_i h_t(x_i))   # ×e^{α} if wrong, ×e^{−α} if right
        Z_t ← Σ_i D_{t+1}(i);  D_{t+1} ← D_{t+1} / Z_t      # renormalize; Z_t = 2√(ε_t(1 − ε_t))
    return F(x) = Σ_t α_t h_t(x);  H(x) = sign F(x)
```

**Weak learner for stumps.** For each feature j, sort the examples by x_{·j} and sweep the candidate thresholds. Maintain the cumulative weighted count of positives and negatives on each side, which gives the weighted error of both polarities for every threshold in one O(n) pass. Return the best (j, threshold, polarity).

## Correctness intuition

**Why that α?** After reweighting, Z_t(α) = (1 − ε)e^{−α} + εe^{α}. Setting dZ/dα = 0 gives e^{2α} = (1 − ε)/ε, so **α = ½ ln((1 − ε)/ε)**. At that α, **Z_t = 2√(ε_t(1 − ε_t)) < 1** whenever ε_t ≠ ½. AdaBoost picks α to shrink the normalizer as much as possible.

**Why "exactly half"?** After the update, the misclassified examples carry total mass εe^{α}/Z = ε·√((1−ε)/ε) / (2√(ε(1−ε))) = **½**. So h_t has error exactly ½ under D_{t+1}, and the next round cannot simply re-pick it.

**Unrolling the weights.** D_{T+1}(i) = exp(−yᵢF_T(xᵢ)) / (n ∏_t Z_t). Since the D's sum to 1,

(1/n) Σᵢ exp(−yᵢF_T(xᵢ)) = ∏_t Z_t.

**Training-error bound.** 1[yF ≤ 0] ≤ exp(−yF), so

training error ≤ ∏_t Z_t = ∏_t 2√(ε_t(1 − ε_t)) = ∏_t √(1 − 4γ_t²) ≤ **exp(−2 Σ_t γ_t²)**, where γ_t = ½ − ε_t.

With a uniform edge γ, the training error falls **exponentially in T**, and it is zero once exp(−2γ²T) < 1/n, i.e. **T > ln n / (2γ²)**.

**Check against Level 3.** ε = (0.2, 0.1875, 0.1538) gives Z = (0.8, 0.781, 0.722), ∏Z = **0.451** and exp(−2Σγ²) = **0.541**. The actual training error after 3 rounds is 0.

**Termination.** It always terminates after T rounds (or earlier when ε_t ≥ ½). There is no convergence criterion: T is a hyperparameter, usually chosen by validation error.

## Complexity (stumps as weak learners)

| Step | Time | Space |
|---|---|---|
| Presort each feature (once) | O(d·n log n) | O(d·n) indices |
| Best stump per round (weighted sweep over presorted order) | O(d·n) | O(1) extra |
| Reweight + normalize per round | O(n) | O(n) |
| **Training total** | **O(d·n log n + T·d·n)** | O(d·n + T) |
| Predict one example | O(T) comparisons | O(T) model |

With depth-k trees as weak learners, each round costs one tree fit, about O(k·d·n) with presorting. AdaBoost is inherently **sequential across rounds**, but the per-round search parallelizes across features.

## Viola–Jones: AdaBoost as feature selection

- **Features.** Haar-like rectangle features: sums of pixel intensities in adjacent rectangles, subtracted (e.g. "eye band minus cheek band"). A 24 × 24 detection window has well over 100,000 of them.
- **Integral image.** II(x, y) = Σ_{x′≤x, y′≤y} I(x′, y′) is computed in one pass. Any rectangle sum then takes **4 lookups**, so every feature costs O(1) at any scale.
- **Weak learner = one stump on one feature.** Each AdaBoost round therefore *selects a feature*. A few hundred rounds pick the few hundred most useful features out of the 100,000+.
- **Attentional cascade.** A chain of boosted classifiers of increasing size. Each stage's threshold on F(x) is lowered so that it keeps nearly all faces, and a window is rejected as soon as any stage says no. If each of 10 stages detects 99% of faces and passes 30% of non-faces, the cascade detects 0.99¹⁰ ≈ **90.4%** of faces with a false-positive rate of 0.3¹⁰ ≈ **5.9 × 10⁻⁶**. Most windows are rejected after evaluating only a handful of features, which is what made real-time detection possible.

## Known guarantees

- **Training error → 0 exponentially fast** under the weak-learning assumption (bound above).
- **Generalization:** VC-style bounds grow with T (Freund & Schapire 1997), but the margin bound (Schapire, Freund, Bartlett & Lee 1998) depends on the **distribution of margins** yF(x)/Σα and not on T. This explains why test error often keeps falling after training error hits 0 (Level 5).
- **Exponential loss:** AdaBoost is coordinate descent on (1/n) Σ exp(−yᵢF(xᵢ)) over the span of ℋ (Breiman 1998; Friedman, Hastie & Tibshirani 2000).
- **Not guaranteed:** robustness to label noise. The exponential loss puts unbounded weight on persistently misclassified points (Level 3's mislabelled N3), and Long & Servedio (2010) show convex-potential boosters can be defeated by random classification noise.

## In Python

Pure Python, reproducing Level 3:

```python
import math

def stump_predict(stump, x):
    feature, threshold, polarity = stump
    return polarity if x[feature] > threshold else -polarity

def best_stump(X, y, w):
    """Exhaustive search over (feature, midpoint threshold, polarity); returns (weighted error, stump)."""
    best = None
    for f in range(len(X[0])):
        vals = sorted(set(x[f] for x in X))
        cuts = [vals[0] - 0.5] + [(a + b) / 2 for a, b in zip(vals, vals[1:])] + [vals[-1] + 0.5]
        for t in cuts:
            for pol in (1, -1):
                err = sum(wi for wi, xi, yi in zip(w, X, y) if stump_predict((f, t, pol), xi) != yi)
                if best is None or err < best[0] - 1e-12:
                    best = (err, (f, t, pol))
    return best

def adaboost(X, y, T):
    n = len(X)
    w = [1.0 / n] * n
    ensemble = []
    for t in range(T):
        eps, h = best_stump(X, y, w)
        if eps >= 0.5:                     # weak learner no better than chance: stop
            break
        eps = max(eps, 1e-12)              # guard: a perfect stump would give α = ∞
        alpha = 0.5 * math.log((1 - eps) / eps)
        w = [wi * math.exp(-alpha * yi * stump_predict(h, xi)) for wi, xi, yi in zip(w, X, y)]
        Z = sum(w)
        w = [wi / Z for wi in w]           # renormalize: misclassified mass becomes exactly 1/2
        ensemble.append((alpha, h))
        print(f"round {t+1}: stump {h}  eps={eps:.4f}  alpha={alpha:.4f}  Z={Z:.4f}")
    return ensemble

def predict(ensemble, x):
    score = sum(alpha * stump_predict(h, x) for alpha, h in ensemble)
    return (1 if score > 0 else -1), score

# (eye-band contrast, nose-bridge contrast) for 5 faces and 5 non-faces (Level 3)
X = [(2, 9), (5, 8), (7, 2), (8, 2), (9, 2), (2, 2), (3, 3), (4, 1), (5, 2), (6, 3)]
y = [1, 1, 1, 1, 1, -1, -1, -1, -1, -1]
model = adaboost(X, y, T=3)
# round 1: stump (0, 6.5, 1)  eps=0.2000  alpha=0.6931  Z=0.8000
# round 2: stump (1, 5.5, 1)  eps=0.1875  alpha=0.7332  Z=0.7806
# round 3: stump (1, 1.5, 1)  eps=0.1538  alpha=0.8524  Z=0.7216
print([predict(model, x)[0] for x in X])      # all ten correct
print(predict(model, (7, 1)))                 # (-1, -0.892...): strong eyes but no bridge → non-face
```

With scikit-learn:

```python
from sklearn.ensemble import AdaBoostClassifier

clf = AdaBoostClassifier(n_estimators=3).fit(X, y)   # default weak learner: DecisionTreeClassifier(max_depth=1)
print(clf.predict(X), clf.estimator_weights_)
```

Two differences from the pure-Python version, worked out by re-implementing the criterion rather than by running scikit-learn:

- **Different stump choice.** scikit-learn's stumps choose splits by weighted **Gini impurity**, not weighted error. On Level 3's data that gives the same first two stumps, but in round 3 Gini picks a split whose two leaves both say "face" (a constant hypothesis, error 0.192) instead of "n > 1.5". All ten training windows are still classified correctly.
- **Doubled weights.** The library uses the multiclass **SAMME** rule α = ln((1 − ε)/ε) + ln(K − 1) (Zhu, Zou, Rosset & Hastie 2009). For K = 2 that is exactly twice the α above, which leaves the sign of every vote and the normalized reweighting unchanged.

The real-valued variant `algorithm="SAMME.R"` was deprecated in scikit-learn 1.4 and removed in 1.6. The `algorithm` parameter itself was then deprecated in 1.6 and is slated for removal in 1.8, leaving SAMME as the only algorithm.

## Control flow

```mermaid
flowchart TD
    A["Training set, weights D(i) = 1/n"] --> B["Weak learner: best stump under D (sweep sorted features)"]
    B --> C["Weighted error ε_t"]
    C --> D{"ε_t < 1/2?"}
    D -- no --> K["Stop: no edge"]
    D -- yes --> E["α_t = ½ ln((1 − ε_t)/ε_t)"]
    E --> F["Reweight: wrong × e^α, right × e^−α; normalize by Z_t"]
    F --> G["Add α_t h_t to F(x)"]
    G --> H{"t < T and validation error still improving?"}
    H -- yes --> B
    H -- no --> I["Output H(x) = sign(Σ α_t h_t(x))"]
    K --> I
    I --> J["Viola–Jones: lower the stage threshold for ~99% detection; chain stages into a cascade"]
```

## Where it sits

- **Decision trees (CART)** supply the usual weak learners: stumps (depth 1) or small trees. AdaBoost over stumps is an additive model with no feature interactions; depth-k trees allow k-way interactions.
- **Random forest** (later in this registry) also combines trees, but by **bagging**: independent trees on bootstrap samples, equal votes, run in parallel. It attacks variance, while boosting attacks bias, sequentially.
- **Gradient boosting** (later) generalizes AdaBoost from the exponential loss to any differentiable loss by fitting each new tree to the negative gradient.
- **Logistic regression** relates through the loss: LogitBoost minimizes the logistic loss stagewise. AdaBoost's exponential loss has the same population minimizer up to a factor of 2: F* = ½ ln(P(y = 1|x) / P(y = −1|x)).
- **Support vector machines** maximize an ℓ₂ margin over features. AdaBoost (approximately) maximizes an ℓ₁ margin over weak hypotheses.

## One-line summary

AdaBoost repeatedly fits a weak hypothesis to reweighted data, gives it vote α = ½ ln((1 − ε)/ε), and multiplies misclassified weights so that they make up half the total. Its training error falls below exp(−2Σγ_t²), and with stumps it costs O(d·n log n + T·d·n).
