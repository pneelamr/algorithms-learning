# Naive Bayes — Level 5: Graduate

> **Example problems:** Spam filtering, Document / sentiment classification, Medical diagnosis from symptoms  ·  **Type:** Supervised — probabilistic classification (generative)  ·  **Guarantee:** Closed-form fit in one pass, O(nd); Bayes-optimal only if features are conditionally independent given the class
> **Used for:** Fast probabilistic classification with many features, especially text
> **Level 5 of 6** — graduate: generative model and MLE/Bayesian estimates, Bayes decision theory, why it works under dependence, generative vs discriminative rates, calibration, text-specific corrections, relaxing independence, edge cases, semi-supervised EM. See sibling files for other levels.

---

## 1. The generative model

Let Y ∈ [K] and X = (X₁, …, X_d). Naive Bayes posits the factorization

  p(x, y) = π_y Πⱼ p_j(xⱼ | y; θ_{yj}),

a directed graphical model in which Y is the only parent of every Xⱼ. Equivalently, **Xⱼ ⟂ Xₖ | Y** for all j ≠ k; the features need **not** be marginally independent, and generally aren't.

**Maximum likelihood.** The joint log-likelihood separates:

  ℓ(π, θ) = Σᵢ log π_{yᵢ} + Σⱼ Σᵢ log p_j(xᵢⱼ | yᵢ; θ_{yᵢj}),

so π and each (class, feature) block θ_{cj} are estimated independently. Maximizing Σ_c n_c log π_c subject to Σ_c π_c = 1 (Lagrange multiplier) gives π̂_c = n_c/n. For the multinomial event model, maximizing Σⱼ N_cj log θ_cj subject to Σⱼ θ_cj = 1 gives θ̂_cj = N_cj/N_c. Every estimate is a closed-form sufficient statistic, so training costs one pass over the data.

**Bayesian estimates.** With a Dirichlet(α, …, α) prior on θ_c, the posterior is Dirichlet(N_c1 + α, …, N_cV + α). Its mean, (N_cj + α)/(N_c + Vα), is Lidstone smoothing, and α = 1 is Laplace's rule of succession. The full Bayesian predictive for a new document integrates θ out and gives a Dirichlet-compound-multinomial (Pólya) likelihood rather than a product of point estimates. This matters for repeated words (§6).

## 2. Decision theory

With a loss matrix L(c, c′) (the cost of predicting c′ when the truth is c), the Bayes rule picks argmin_{c′} Σ_c L(c, c′) P(c | x). For two classes with costs C_FP and C_FN this is a threshold on the posterior, P(spam | x) ≥ C_FP / (C_FP + C_FN), which is why spam filters run at thresholds far above 0.5 (losing a real email costs much more than seeing one spam).

**Plug-in bound.** If η(x) = P(Y = 1 | x) and NB estimates η̂, then the excess 0–1 risk of thresholding η̂ at ½ satisfies R(ĥ) − R* ≤ 2 E|η̂(X) − η(X)|. Calibration error bounds classification error, but not conversely. NB can classify well with badly calibrated η̂, because only the *side* of ½ matters.

## 3. Why it works when independence fails

- **Zero-one loss is forgiving.** Domingos & Pazzani (1997) showed NB is optimal under 0–1 loss on a region of distributions far larger than the conditionally independent ones: it only needs sign(log-odds) to be right.
- **Dependencies can cancel.** Zhang (2004) shows that what matters is how dependencies *distribute* across classes. If they push both classes' likelihoods by similar factors, or in opposite directions across features, the argmax is unaffected.
- **Bias–variance.** NB has very few effective degrees of freedom per parameter, so its variance is low. Its bias, from the wrong independence model, is often small relative to the variance a richer model would pay at realistic n (Friedman 1997; Hand & Yu 2001, "Idiot's Bayes, not so stupid after all?").

**A case where it fails outright.** Let X₁, X₂ be fair coins and Y = X₁ XOR X₂. Each class-conditional marginal P(Xⱼ | Y) is uniform, so NB's posterior equals the prior for every input: chance accuracy, though Y is a deterministic function of X. Any interaction that is invisible in the one-feature marginals is invisible to NB.

## 4. Generative vs. discriminative: Ng & Jordan

Bernoulli NB and logistic regression on binary features parameterize **the same family** of posteriors, P(y | x) = σ(wᵀx + b). They differ only in how they fit it: NB maximizes the joint likelihood p(x, y), logistic regression the conditional likelihood p(y | x).

**Theorem (Ng & Jordan 2001, informal).** Let ε_NB,∞ and ε_LR,∞ be the asymptotic errors.

1. ε_LR,∞ ≤ ε_NB,∞: in the limit the discriminative fit is never worse within the family, and strictly better when the NB model is wrong.
2. Logistic regression approaches ε_LR,∞ with n = O(d) samples (a VC-type bound), and order-d samples are needed in the worst case.
3. NB approaches ε_NB,∞ with n = O(log d) samples, because each of its d parameters is a one-dimensional mean estimated at rate √(1/n), and a union bound costs only log d.

Hence the familiar empirical crossover: **NB wins at small n, logistic regression at large n.** Later work disputed how general the crossover is (Xue & Titterington 2008), so treat it as a tendency, not a law.

## 5. Calibration: systematic overconfidence

Duplicate feature j k times and its log-likelihood-ratio contribution is multiplied by k. More generally, positively correlated evidence is over-counted, so NB's log-odds are inflated and posteriors cluster near 0 and 1.

From Level 3: log-odds("free money") = ln 0.75 + ln 4.60 + ln 1.725 = 1.784 (p = 0.856). Repeating both words exactly doubles the evidence term: −0.288 + 2 × 2.071 = 3.855 (p = 0.979), with no new information.

Ranking quality (AUC) is often fine; probability quality isn't. Fixes: Platt scaling or isotonic regression on held-out data (Zadrozny & Elkan 2001, 2002), or a single learned "temperature" on the log-odds.

## 6. Text-specific corrections

Rennie, Shih, Teevan & Karger (2003) list the systematic errors of multinomial NB on text, with fixes:

- **Skewed class sizes** bias the weights toward the bigger class. **Complement NB** estimates each class's parameters from all *other* classes' documents, which have similar amounts of data, and negates them.
- **Weight-magnitude errors** let classes whose words are more dependent dominate. Normalize the per-class weight vectors.
- **Burstiness.** Once a rare word appears in a document it tends to repeat, which the multinomial (independent draws) badly underestimates. Fixes include log(1 + tf) transforms, idf weighting, and length normalization. A principled alternative is the Dirichlet-compound-multinomial (Madsen, Kauchak & Elkan 2005), the Bayesian predictive of §1.
- **Hybrids.** NB log-count ratios used as feature weights inside a linear SVM or logistic regression (*NBSVM*, Wang & Manning 2012) form a strong sentiment baseline.

For spam specifically, Metsis, Androutsopoulos & Paliouras (2006) compared NB event models on realistic corpora; boolean-attribute variants did well.

## 7. Relaxing independence (semi-naive Bayes)

- **Feature selection** (Langley & Sage 1994): drop redundant features, which removes double counting at the source.
- **TAN** (Friedman, Geiger & Goldszmidt 1997): give each feature at most one other feature as an extra parent, choosing a maximum-weight spanning tree on conditional mutual information I(Xⱼ; Xₖ | Y), learnable in O(d²n).
- **AODE** (Webb, Boughton & Wang 2005): average all one-dependence estimators that share a single "super-parent", avoiding model selection.
- **Weighted NB / log-linear fitting**: learn per-feature weights discriminatively, which is logistic regression with NB-informed features.

## 8. Edge cases

- **Zero counts:** smoothing is mandatory. For Gaussian NB, a zero-variance feature in one class yields infinite density; use a variance floor.
- **Unseen features at test time** carry no evidence and are skipped. A vocabulary drifting over time silently weakens the model.
- **Missing values** are handled gracefully: omitting feature j from the product is exact marginalization under the model. Few classifiers do this so naturally.
- **Continuous features with non-Gaussian shapes** (skewed, multimodal): use kernel density estimates per class (John & Langley 1995) or supervised discretization; a Gaussian fitted to a bimodal feature can invert its evidence.
- **Document length:** multinomial log-odds scale with length, so long documents get extreme posteriors. Bernoulli NB counts absent words as evidence, which also degrades on long documents.
- **Class imbalance:** the prior handles base rates correctly; problems come from the parameter skew in §6.
- **Numerics:** always work in log space and normalize with log-sum-exp.

## 9. Complexity derivation

- **Training:** each nonzero xᵢⱼ updates one counter, so O(nnz(X)) plus O(Kd) to normalize (O(nd) for dense Gaussian features: one pass for means, and one more, or Welford's update, for variances).
- **Prediction:** for multinomial, s_c = log π_c + Σ_{j∈supp(x)} xⱼ log θ_cj, so O(K·nnz(x)). For Bernoulli, precompute Σⱼ log(1 − θ_cj) per class and correct only the present words, again O(K·nnz(x)).
- **Memory:** O(Kd) parameters, independent of n.
- **TAN:** O(d²n) to compute conditional mutual information, plus O(d² log d) for the spanning tree.

## 10. Graphical view

```mermaid
flowchart TD
    Y(("Class Y"))
    subgraph F ["Features: independent of each other given Y"]
        X1(("X₁: 'free'"))
        X2(("X₂: 'money'"))
        X3(("X₃: 'lunch'"))
        Xd(("X_d: …"))
    end
    Y --> X1
    Y --> X2
    Y --> X3
    Y --> Xd
    X1 -. "TAN: one extra feature-to-feature edge per feature" .-> X2
```

## 11. Annotated pseudocode: semi-supervised NB with EM

Unlabelled documents are cheap; NB's generative model can use them by treating their labels as hidden (Nigam, McCallum, Thrun & Mitchell 2000).

```
EM-NB(labelled L = {(x, y)}, unlabelled U = {x}, α, λ_U ∈ [0,1], iters):
    θ, π ← TRAIN-MNB(L, α)                      # start from the labelled data only
    repeat iters times (or until the likelihood stops rising):
        # E-step: soft labels for unlabelled docs under the current model
        for x in U:
            r[x][c] ← P(c | x; θ, π)            # log-sum-exp normalized posteriors
        # M-step: weighted counts. Labelled docs count fully,
        # unlabelled docs fractionally (λ_U down-weights them if the model is misspecified)
        N_cj ← Σ_{(x,y)∈L, y=c} xⱼ  +  λ_U Σ_{x∈U} r[x][c] · xⱼ
        n_c  ← |{(x,y) ∈ L : y = c}| + λ_U Σ_{x∈U} r[x][c]
        θ_cj ← (N_cj + α) / (Σ_k N_ck + αV);   π_c ← n_c / Σ_k n_k
    return θ, π
    # Each iteration never decreases the (λ-weighted, smoothed) objective (EM monotonicity).
    # If the NB model fits the data poorly, unlabelled data can HURT; hence λ_U < 1
    # or mixture-of-multinomials-per-class extensions.
```

This is exactly EM for a mixture of multinomials, the discrete sibling of *EM for Gaussian mixture models* later in this list.

## 12. Synthesis

Naive Bayes is the maximum-likelihood (or Dirichlet-Bayesian) fit of a generative model in which the class d-separates the features. That buys closed-form estimation, O(nnz) training, graceful handling of missing data, and O(log d) sample complexity. The price is model bias: double-counted evidence (overconfidence), blindness to interactions (XOR), and text-specific skew. These are repaired by calibration, Complement NB and TF transforms, semi-naive structures, or by handing the same linear family to a discriminative learner.
