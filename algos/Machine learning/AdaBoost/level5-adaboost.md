# AdaBoost — Level 5: Graduate

> **Example problems:** Face detection (Viola–Jones), Binary classification with decision stumps, Spam filtering  ·  **Type:** Supervised — boosting (sequential ensemble of weak learners)  ·  **Guarantee:** Training error ≤ exp(−2γ²T) if every weak learner beats chance by γ (Freund–Schapire 1997); sensitive to label noise
> **Used for:** Combining many weak learners into a strong classifier by reweighting misclassified examples
> **Level 5 of 6** — graduate: weak-to-strong learning, the training-error proof, exponential-loss coordinate descent, the minimax/game view, margin bounds and their controversy, consistency, confidence-rated and multiclass variants, edge cases, optimizations. See sibling files for other levels.

---

## 1. Setup and notation

- **Hypotheses.** ℋ ⊆ {−1, +1}^𝒳 is the weak hypothesis class, with VC dimension d_ℋ.
- **Edge.** For a distribution D on the sample S = {(xᵢ, yᵢ)}ᵢ₌₁ⁿ, the edge of h is γ_D(h) = ½ Σᵢ D(i)yᵢh(xᵢ) = ½ − ε_D(h).
- **Combined classifier.** After T rounds, F_T = Σ_t α_th_t and the normalized combination is f = F_T / ‖α‖₁ ∈ conv(ℋ).
- **Margin.** The (ℓ₁-normalized) margin of example i is ρᵢ = yᵢf(xᵢ) ∈ [−1, 1], and the minimum margin is ρ_min = minᵢ ρᵢ.

## 2. Weak learnability equals strong learnability

In the PAC model, a class is **weakly learnable** if some algorithm achieves error ≤ ½ − γ, for every distribution, with probability ≥ 1 − δ. It is **strongly learnable** if error ε is achievable for every ε > 0.

- Kearns & Valiant (1988/1994) asked whether the two notions coincide.
- Schapire (1990) proved they do with a recursive majority-of-three construction.
- Freund (1995) gave the optimal non-adaptive **boost-by-majority**, which needs γ in advance.
- AdaBoost (Freund & Schapire 1995/1997) is the **adaptive** version: it needs no γ, and each round automatically exploits whatever edge γ_t the weak learner happens to deliver.

## 3. Training-error bound (full proof)

Let D_{t+1}(i) = D_t(i)·exp(−α_tyᵢh_t(xᵢ)) / Z_t. Unrolling from D₁ = 1/n:

D_{T+1}(i) = exp(−yᵢF_T(xᵢ)) / (n ∏_t Z_t).

Summing over i and using Σᵢ D_{T+1}(i) = 1:

(1/n) Σᵢ exp(−yᵢF_T(xᵢ)) = ∏_t Z_t. (★)

Since 1[u ≤ 0] ≤ e^{−u}, the training error is at most ∏_t Z_t.

For h_t ∈ {±1}, Z_t(α) = (1 − ε_t)e^{−α} + ε_te^{α}. Minimizing over α gives α_t = ½ ln((1 − ε_t)/ε_t) and Z_t = 2√(ε_t(1 − ε_t)) = √(1 − 4γ_t²) ≤ exp(−2γ_t²), using 1 − x ≤ e^{−x}. Hence

**err_S(H) ≤ exp(−2 Σ_t γ_t²)**. ∎

On Level 3's data the identity (★) checks numerically: (1/10) Σᵢ exp(−yᵢF₃(xᵢ)) = 0.4506 = 0.8 × 0.7806 × 0.7216.

**Margin version** (Schapire, Freund, Bartlett & Lee 1998). The same argument with 1[u ≤ θ‖α‖₁] ≤ exp(−u + θ‖α‖₁) gives

P_S(yf(x) ≤ θ) ≤ ∏_t 2√(ε_t^{1−θ}(1 − ε_t)^{1+θ}).

If every ε_t ≤ ½ − γ, the right side → 0 for θ < γ (roughly). AdaBoost therefore drives **all** training margins above about γ, not merely above 0.

## 4. AdaBoost is coordinate descent on the exponential loss

Consider L(F) = (1/n) Σᵢ exp(−yᵢF(xᵢ)) over F ∈ span(ℋ). At F_{t−1}, define wᵢ ∝ exp(−yᵢF_{t−1}(xᵢ)), which is exactly D_t.

- **Steepest coordinate.** The directional derivative along h is −Σᵢ wᵢyᵢh(xᵢ) ∝ −(1 − 2ε_w(h)). So the steepest coordinate is the h with the smallest weighted error: what the weak learner returns.
- **Line search.** An exact line search along h gives α = ½ ln((1 − ε)/ε).

This is **forward stagewise additive modelling** (Breiman 1998; Friedman, Hastie & Tibshirani 2000; Mason, Baxter, Bartlett & Frean 2000, "AnyBoost").

**Population minimizer.** argmin_F E[e^{−YF(X)} | X = x] = ½ ln(η(x)/(1 − η(x))), with η(x) = P(Y = 1 | x). This is half the log-odds, so a link σ(2F) recovers probabilities in principle. In practice, boosted scores are poorly calibrated (Niculescu-Mizil & Caruana 2005) and need Platt or isotonic calibration.

**Rate.** Mukherjee, Rudin & Schapire (2013) show that, with no assumptions about the infimum being attained, AdaBoost's exponential loss comes within ε of its infimum in at most C/ε rounds, with a data-dependent constant C. Relative to any comparator of ℓ₁-norm B, the round count is polynomial in B and 1/ε, and they show polynomial dependence is necessary. *Constants and exponents as I recall them.*

## 5. The game-theoretic view

Consider the zero-sum game in which the booster picks a distribution D over examples, the weak learner picks h ∈ ℋ, and the payoff is the edge Σᵢ D(i)yᵢh(xᵢ). By von Neumann's minimax theorem,

min_D max_{h∈ℋ} Σᵢ D(i)yᵢh(xᵢ) = max_{λ∈Δ(ℋ)} minᵢ yᵢ Σ_h λ_h h(xᵢ).

The left side is 2γ*, twice the best edge guaranteed on every reweighting. The right side is ρ*, the maximum ℓ₁ margin achievable by a convex combination of weak hypotheses.

So the **weak-learning assumption with edge γ is equivalent to the data being separable by conv(ℋ) with ℓ₁ margin 2γ**. AdaBoost is the booster running a multiplicative-weights (Hedge) update against a best-responding weak learner (Freund & Schapire 1996/1999). This is the same duality that gives the minimax theorem its algorithmic proof.

The ℓ₁ geometry contrasts with SVMs. The SVM maximizes margin with an ℓ₂ bound on the weights over features. Boosting maximizes margin with an ℓ₁ bound over hypotheses, which favours sparse combinations.

## 6. Margin theory and its controversy

**The margin bound** (Schapire et al. 1998). With probability ≥ 1 − δ, for all f ∈ conv(ℋ) and θ > 0,

P_𝒟(yf(x) ≤ 0) ≤ P_S(yf(x) ≤ θ) + O(√(d_ℋ log²(n/d_ℋ)/(nθ²) + log(1/δ)/n)).

The bound is independent of T. Since AdaBoost keeps raising small margins after the training error reaches 0, it explains the classic observation that test error keeps falling.

**Level 3 illustration.** The minimum margin is 0.252 after 3 rounds and 0.219 after 10, then rises to 0.303 after 20, 0.321 after 50 and 0.330 after 200, with training error 0 throughout. The rise is real but not monotone.

**Does AdaBoost maximize the margin?** No, not in general.

- Rudin, Daubechies & Schapire (2004) exhibit cyclic dynamics in which AdaBoost converges to a margin strictly below ρ*.
- Variants that provably approach ρ* exist: arc-gv (Breiman 1999), AdaBoost* (Rätsch & Warmuth 2005), and LP-based LPBoost (Demiriz, Bennett & Shawe-Taylor 2002), which gives the exact ρ* for finite ℋ.

**Breiman's challenge.** Breiman (1999) showed that arc-gv achieves larger minimum margins than AdaBoost yet *higher* test error, casting doubt on the margin explanation. Two responses:

- Reyzin & Schapire (2006) traced the effect to arc-gv choosing more complex trees.
- Later work argued that the **margin distribution** (e.g. average or median margin, the "equilibrium margin"), not the minimum, is the right statistic, and gave sharper bounds (Wang, Sugiyama, Jing, Yang, Zhou & Feng 2011; Gao & Zhou 2013).

Grønlund, Kamma, Larsen, Mathiasen & Nelson (2019) prove lower bounds showing that the best known margin-based generalization bound for voting classifiers is tight up to a log factor. *The margin story is now considered largely vindicated for the margin distribution, but debates about its explanatory sufficiency continue.*

## 7. Statistical consistency

- **Unlimited rounds.** AdaBoost run for T → ∞ rounds on noisy data drives the exponential loss to its empirical infimum. That can mean interpolating the noise.
- **Early stopping.** Consistency (risk → Bayes risk) holds with early stopping, e.g. T_n = n^{1−ν} for some ν ∈ (0, 1), for weak-learner classes with appropriate approximation and complexity (Bartlett & Traskin 2007). Related results appear in Jiang (2004) and, for regularized or shrunk boosting, Zhang & Yu (2005).
- **The "statistical view" itself is disputed.** Mease & Wyner (2008) present examples where AdaBoost with large T and deep trees does *not* overfit, contrary to the loss-minimization intuition. Wyner, Olson, Bleich & Mease (2017) argue that AdaBoost behaves like a self-averaging, interpolating classifier, similar to random forests. *This interpretation is debated.*

## 8. Variants

- **Real AdaBoost / confidence-rated predictions** (Schapire & Singer 1999). The weak hypothesis outputs h: 𝒳 → ℝ, and one minimizes Z_t = Σᵢ D(i)exp(−yᵢh(xᵢ)) directly. For a domain-partitioning h with blocks X_j, the optimal value on block j is ½ ln(W₊ʲ/W₋ʲ), giving Z = 2Σ_j √(W₊ʲW₋ʲ). This is the basis of the deprecated SAMME.R.
- **Gentle AdaBoost** takes Newton steps by weighted least squares and is more stable. **LogitBoost** minimizes the logistic loss by Newton steps (both Friedman, Hastie & Tibshirani 2000).
- **Noise-tolerant boosters** bound the weights: MadaBoost (Domingo & Watanabe 2000), BrownBoost (Freund 2001), smooth boosting (Servedio 2003). Under random classification noise, *every* convex-potential booster can fail (Long & Servedio 2010). Non-convex potentials are needed for provable robustness.
- **Multiclass.** AdaBoost.M1 requires ε < ½ per round, which is too strict for K > 2. AdaBoost.M2 uses pseudo-loss (Freund & Schapire 1997). AdaBoost.MH reduces to K binary problems (Schapire & Singer 1999). SAMME adds ln(K − 1) to α so that it needs only better-than-1/K accuracy (Zhu, Zou, Rosset & Hastie 2009). Mukherjee & Schapire (2013) characterize the minimal weak-learning condition for multiclass.
- **Soft margin / regularization.** LPBoost (ν-soft margin LP), TotalBoost (Warmuth, Liao & Rätsch 2006), SoftBoost (Warmuth, Glocer & Rätsch 2007), and shrinkage α ← ν·α (Friedman 2001), which slows fitting and usually improves test error.
- **Asymmetric / cost-sensitive** variants: Viola & Jones (2002) for cascades in which false negatives cost more.

## 9. Edge cases

- **ε_t = 0.** α = ∞, so the weak learner alone separates the data. Return it, or cap α. This happens when the weak learner is too strong, e.g. deep trees at round 1, and makes AdaBoost pointless.
- **ε_t > ½.** Use −h_t, which has edge |γ_t|. ε_t = ½ exactly means no edge: stop.
- **Conflicting duplicates** (same x, different y). No hypothesis can fix both. Their weights converge toward a fixed share and the edge γ_t → 0, so progress stalls. This is the deterministic version of label noise.
- **Label noise.** The weight on a persistently misclassified point grows like exp(yᵢ·(margin deficit)). In Level 3's experiment, one flipped label reached 0.285 of the total weight within 9 rounds, and the ensemble had fitted it by round 10.
- **Class imbalance.** The uniform initial D treats both classes equally per example. Use asymmetric initial weights or cost-sensitive α, and tune the decision threshold on F rather than using 0 (as in cascade stages).
- **Numerical issues.** Weights can underflow over thousands of rounds. Keep log-weights, or renormalize every round (as written).
- **Weak learner too weak.** Edges γ_t → 0 shrink the guaranteed decrease of the exponential loss to γ_t². On high-dimensional problems with uninformative features, stumps may need very many rounds.

## 10. Practical optimizations

- **Presort once** (O(dn log n)), then each stump search is an O(dn) weighted sweep. With binned or histogram features (as in modern GBDT libraries), each search is O(d·bins) after an O(n·d) histogram pass.
- **Weight trimming** (Friedman, Hastie & Tibshirani 2000): train each round only on the examples that carry the top (1 − β) of the weight mass (e.g. β = 0.1). This often removes 90%+ of examples late in training at little cost to accuracy.
- **Feature subsampling** per round (stochastic boosting) speeds up the search and adds regularization.
- **Shrinkage + early stopping** on a validation set: the standard bias-variance control.
- **Viola–Jones engineering.** Integral images give O(1) rectangle sums. The cascade has per-stage detection and false-positive targets, and bootstrapping draws hard negatives for later stages from the false positives of earlier ones. Feature evaluations at test time concentrate on the rare face-like windows.

## 11. Complexity derivation

- **Per round:** a weak-learner search plus an O(n) reweight. For stumps with presorted indices the search is O(dn), since each feature's sorted sweep updates prefix sums of D·y.
- **Total:** O(dn log n + T·dn) time and O(dn + T) memory. Prediction is O(T).
- **Viola–Jones:** let F be the number of candidate features (10⁵+). Each round's exhaustive search costs O(F·n) given presorted feature values. That is why feature-selection training was slow (hours to days in 2001) while detection is fast: the expected number of features evaluated per window is small because of early rejection.
- **Rounds to zero training error:** T ≥ ln n / (2γ²) suffices under edge γ. Level 3's three rounds needed far fewer than the bound's ⌈ln 10 / (2 · 0.3²)⌉ = 13.

## 12. Two views of one loop (mermaid)

```mermaid
flowchart LR
    subgraph Game["Game view: Hedge vs best response"]
        D["Booster: distribution D_t over examples"] -->|"weak learner best-responds"| H["h_t with edge γ_t"]
        H -->|"multiplicative weights: D ∝ D · e^(−α y h)"| D
    end
    subgraph Opt["Optimization view: coordinate descent"]
        F["F_(t−1) in span(ℋ)"] -->|"steepest coordinate = min weighted error h"| C["direction h_t"]
        C -->|"exact line search α_t = ½ ln((1−ε)/ε)"| F
    end
    Game -. "same iterates: D_t ∝ exp(−y F_(t−1))" .- Opt
```

## 13. Annotated pseudocode: Real AdaBoost with domain-partitioning stumps

```
REAL-ADABOOST(S, T, ε_smooth = 1/(2n)):
    D(i) ← 1/n
    F ← 0
    for t = 1..T:
        best ← ∞
        for each feature j and threshold θ:                 # partition into blocks L = {x_j ≤ θ}, R = {x_j > θ}
            for block b in {L, R}:
                W₊ᵇ ← Σ_{i ∈ b, y_i = +1} D(i);  W₋ᵇ ← Σ_{i ∈ b, y_i = −1} D(i)
            Z ← 2 Σ_b √(W₊ᵇ W₋ᵇ)                            # minimized normalizer for this partition
            if Z < best: best ← Z; keep (j, θ, W±)
        define h_t(x) = ½ ln((W₊ᵇ + ε_smooth) / (W₋ᵇ + ε_smooth)) for the block b containing x
                                                            # real-valued confidence; smoothing avoids ±∞
        D(i) ← D(i) · exp(−y_i h_t(x_i));  normalize      # no separate α: it is folded into h_t
        F ← F + h_t
    return sign(F(x))     # and σ(2F(x)) as an (uncalibrated) probability estimate
```

The minimized Z = 2Σ_b √(W₊ᵇW₋ᵇ) is exactly the Bhattacharyya-style impurity that Real AdaBoost uses to choose the split. Choosing splits by Gini (scikit-learn's trees) or by weighted error (discrete AdaBoost) gives slightly different stumps, as Level 4 shows.

## 14. Synthesis

AdaBoost is three algorithms in one:

- a **PAC booster** that turns any edge γ into exponentially small training error;
- **coordinate descent** on the exponential loss over the span of a hypothesis class;
- the **Hedge** player in a zero-sum game whose value is the maximum ℓ₁ margin.

Its generalization is best explained by the margin distribution, not the number of rounds. Its weakness follows from the same exponential loss: persistent mistakes (label noise) get exponentially growing weight. Its legacy runs through gradient boosting, which keeps the stagewise additive structure and swaps in better-behaved losses.
