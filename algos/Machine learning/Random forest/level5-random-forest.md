# Random forest — Level 5: Graduate

> **Example problems:** Credit risk / loan default, Feature-importance ranking, Medical diagnosis  ·  **Type:** Supervised — bagging (parallel ensemble of decision trees)  ·  **Guarantee:** No optimality guarantee; generalization error converges as trees → ∞, bounded by tree strength and correlation (Breiman 2001)
> **Used for:** Robust, low-tuning classification and regression by averaging many decorrelated decision trees
> **Level 5 of 6** — graduate: convergence and Breiman's bound with proof, bias–variance of averaging, the adaptive-nearest-neighbour view, consistency, OOB and importance theory, edge cases, optimizations. See sibling files for other levels.

---

## 1. Setup and notation

Data Dₙ = {(Xᵢ, Yᵢ)}ᵢ₌₁ⁿ are i.i.d. copies of (X, Y) ∈ 𝒳 × 𝒴. A **randomized tree** is a predictor h(x; Θ, Dₙ), where Θ ~ P_Θ is independent of Dₙ and encodes the resampling (bootstrap or subsample of size aₙ) and the feature subsets drawn at each node. A **forest** of size B uses i.i.d. Θ₁, …, Θ_B:

- regression: f̂_B(x) = (1/B) Σᵦ h(x; Θᵦ, Dₙ);
- classification: Ĉ_B(x) = argmax_k (1/B) Σᵦ 1[h(x; Θᵦ, Dₙ) = k].

The **infinite forest** f̄(x) = E_Θ[h(x; Θ, Dₙ)] is the B → ∞ limit. Write L_b(x) for the leaf of tree b containing x and N_b(Xᵢ) for the bootstrap multiplicity of point i in tree b.

## 2. Convergence in B and Breiman's strength–correlation bound

**Theorem (Breiman 2001, Thm 1.2).** As B → ∞, almost surely in Θ₁, Θ₂, …,

PE\*_B → P_{X,Y}( P_Θ(h(X;Θ) = Y) − max_{j≠Y} P_Θ(h(X;Θ) = j) < 0 ).

*Proof idea.* For fixed (x, y), (1/B)Σ 1[h(x;Θᵦ) = j] → P_Θ(h(x;Θ) = j) by the SLLN. Because a tree is a piecewise-constant function on finitely many cells, a countable union of null sets suffices. ∎ So increasing B never causes overfitting; it only removes Monte Carlo noise.

**Margin, strength, correlation.** Let mr(X, Y) = P_Θ(h = Y) − max_{j≠Y} P_Θ(h = j) be the margin of the infinite forest and s = E_{X,Y}[mr] its **strength**. Define the raw margin of one tree, rmg(Θ, X, Y) = 1[h = Y] − 1[h = ĵ(X, Y)], where ĵ is the strongest wrong class, so mr = E_Θ[rmg]. Let ρ̄ be the mean correlation between rmg(Θ, ·) and rmg(Θ′, ·) for independent Θ, Θ′, weighted by their standard deviations.

**Theorem (Breiman 2001, Thm 2.3).** If s > 0, then **PE\* ≤ ρ̄ (1 − s²) / s²**.

*Proof.* PE\* = P(mr < 0) ≤ Var(mr)/s² by Chebyshev's inequality. Write Var(mr) = E_{Θ,Θ′}[Cov_{X,Y}(rmg(Θ), rmg(Θ′))] = ρ̄ (E_Θ sd(Θ))² ≤ ρ̄ E_Θ[Var(Θ)] by Jensen. Finally E_Θ[Var(Θ)] ≤ E_Θ[E(rmg(Θ)²)] − s² ≤ 1 − s², since |rmg| ≤ 1. ∎

The bound is loose in practice, but it gives the design principle: **maximize strength, minimize correlation**. Decreasing m lowers both s and ρ̄, so the best m is interior. That's why √p is a default to tune, not a law.

## 3. Bias–variance for regression forests

For squared loss and fixed x, with σ²(x) = Var_{Θ,D}(h(x; Θ, D)) and ρ(x) = Corr(h(x;Θ,D), h(x;Θ′,D)) for independent Θ, Θ′ on the **same** D:

**Var(f̂_B(x)) = ρ(x) σ²(x) + (1 − ρ(x)) σ²(x) / B**, and **E f̂_B(x) = E h(x; Θ, D)**.

So the forest has exactly the bias of one randomized tree and strictly less variance whenever ρ < 1. **Averaging never hurts under convex loss:** by Jensen, (f̄(x) − y)² ≤ E_Θ[(h(x;Θ) − y)²] pointwise, so the infinite forest's risk is at most the average tree's risk. (The analogous statement fails for 0–1 loss, where majority votes of weak voters can be worse than an individual voter, which is why classification analysis goes through margins.)

The randomization therefore trades a small **bias** increase (each tree sees fewer points and fewer candidate features) for a **variance** decrease through a lower ρ. Hastie, Tibshirani & Friedman (2009, §15.4) give numerical decompositions showing exactly this trade as m varies.

## 4. Design paradigm: perturb-and-average, i.e. adaptive local averaging

**Perturb-and-combine.** Bagging (Breiman 1996) stabilizes an *unstable* procedure, one where small data changes cause large output changes. Bühlmann & Yu (2002) make this precise: around hard thresholds, bagging smooths an indicator into a probit-like function and reduces variance by a constant factor. CART is the textbook unstable learner (see the Decision trees entry).

**Forests as weighted nearest neighbours.** For regression,

f̂_B(x) = Σᵢ Wᵢ(x) Yᵢ, with Wᵢ(x) = (1/B) Σᵦ N_b(Xᵢ) 1[Xᵢ ∈ L_b(x)] / Σⱼ N_b(Xⱼ) 1[Xⱼ ∈ L_b(x)].

The weights are non-negative, sum to 1, and are large for training points that often share a leaf with x. Lin & Jeon (2006) call these **potential nearest neighbours**: the neighbourhood adapts to the data, stretching along irrelevant directions and shrinking along relevant ones. This view underlies **quantile regression forests** (Meinshausen 2006: use the weights to estimate the conditional distribution, not just the mean), forest kernels, and generalized random forests (Level 6).

## 5. Consistency: what's proven

- **Simplified forests.** Biau, Devroye & Lugosi (2008) prove consistency of purely random forests, where splits are independent of the labels, under the classical conditions (cells shrink, each leaf holds many points). They also show that some greedy-split forests are inconsistent, and that averaging can make an inconsistent rule consistent. Biau (2012) analyses a "centred" forest that adapts to sparsity: its rate depends on the number of relevant features S, not on p. *(The model there is stylized.)*
- **Breiman's algorithm.** Scornet, Biau & Vert (2015) prove L² consistency of Breiman's CART-split forests for **additive** regression functions with Gaussian noise, using subsampling with aₙ → ∞. For fully grown trees they also need aₙ log n / n → 0, so that the subsamples differ enough. Consistency of the exact bootstrap, fully grown algorithm for general regression functions remains open.
- **Asymptotic normality.** With subsampling, a forest is an incomplete, infinite-order **U-statistic**. Mentch & Hooker (2016) and Wager & Athey (2018) derive CLTs. Wager & Athey require **honesty**, meaning the samples used to choose splits differ from those used to estimate leaf values, plus regularity of splits. They obtain asymptotically Gaussian, pointwise-consistent estimates with variance estimable by the **infinitesimal jackknife** (Wager, Hastie & Efron 2014).

## 6. Out-of-bag estimation

Point i is out-of-bag for tree b with probability (1 − 1/n)ⁿ → e⁻¹ ≈ 0.368. The OOB prediction f̂^OOB(Xᵢ) averages only those trees, so the OOB error is a **cross-validation-like estimate with no refitting** (Breiman 1996b, "Out-of-bag estimation").

- It is roughly unbiased for the error of a forest of about 0.37B trees trained on bootstrap samples of the same size. For small B it is **pessimistic**: each OOB vote uses fewer trees than the deployed forest.
- Rows aren't independent under temporal or grouped structure, so OOB, like naive CV, leaks optimistic information there. Use blocked or grouped validation instead.
- Using OOB error to tune m and leaf size is common. It introduces mild selection bias, like any tuning on a validation estimate.

## 7. Variable importance: what the numbers mean

- **MDI.** Imp_j = (1/B) Σᵦ Σ_{t ∈ b: split on j} p(t) Δi(t). For **totally randomized** trees with categorical features and entropy impurity, Louppe, Wehenkel, Sutera & Geurts (2013) show the MDI values sum to the mutual information I(X; Y) and decompose over conditional mutual informations. Irrelevant features get exactly zero in the infinite-sample limit. With **greedy** splits on finite samples, MDI is biased toward features offering more cut points (Strobl et al. 2007), as Level 3's simulation showed (income at 18%).
- **Permutation importance (MDA).** VI_j = E[L(Y, f(X̃^{(j)}))] − E[L(Y, f(X))], where X̃^{(j)} permutes column j. It measures reliance of the fitted model, not relevance in the population. Under correlated features, permutation creates off-support points, so the importance reflects extrapolation (Hooker, Mentch & Zhou 2021). Conditional permutation (Strobl et al. 2008) or drop-and-refit / leave-one-covariate-out schemes target conditional relevance.
- **SHAP for trees** (Lundberg et al. 2020) gives exact Shapley attributions in polynomial time for tree ensembles. It is now the default for *local* explanations.

## 8. Edge cases

- **Sparse signals in high dimension.** With p = 1000 features of which 5 are relevant and m = 31 ≈ √p, a node sees **no** relevant feature with probability C(995, 31)/C(1000, 31) ≈ **0.854**, so most splits are noise. Increase m, pre-screen features, or use enriched feature sampling.
- **Class imbalance.** Votes favour the majority class. Options are class weights, **balanced random forests** (Chen, Liaw & Breiman 2004, which down-sample the majority class within each bootstrap), or thresholding p̂ instead of taking the argmax.
- **Extrapolation.** Leaf means are convex combinations of training labels, so a regression forest's predictions stay inside [min Yᵢ, max Yᵢ] and are flat beyond the data's range in x. This matters for trends and time series.
- **High-cardinality categoricals.** These carry the same split-selection bias as many-valued numerics. Use one-hot encoding, target encoding with cross-fitting, or category-aware splitting (partitions by ordered mean response for binary targets).
- **Missing values.** Breiman's proximity-based imputation, CART surrogate splits, or "missing goes to the better side" (as in modern GBDT libraries) are the options. Behaviour varies by implementation.
- **Ties and duplicates.** A node with identical feature vectors but mixed labels can't be split, so the leaf stays impure. Report leaf frequencies, not a hard label.
- **Small n.** There is little variance to remove and the bias cost of randomization dominates. Level 3: 12 borrowers, forest OOB 10/12 against a single tree's 11/12 leave-one-out.

## 9. Practical optimizations

- **Histogram / binned splits.** Quantize each feature to ≤ 256 bins once, so a split search costs O(m · (n_node + bins)) instead of a sort.
- **Subsampling without replacement** (aₙ < n) instead of the bootstrap. It's faster, gives better-behaved theory, and with aₙ ≈ 0.632n it behaves similarly to bootstrapping.
- **Extremely randomized trees** (Geurts, Ernst & Wehenkel 2006) draw thresholds at random and use the full sample, giving further decorrelation and faster training at a small bias cost.
- **Parallelism.** Trees are independent, so training is embarrassingly parallel across trees, and within a tree across features at a node.
- **Memory.** Cap `max_leaf_nodes` or `min_samples_leaf`. Fully grown forests store about 0.632n leaves per tree.
- **Incremental B.** Warm-starting adds trees until the OOB error plateaus.

## 10. Bias–variance knobs

```mermaid
flowchart LR
    M["Smaller m (features per split)"] --> R["Lower tree correlation ρ"]
    M --> S["Weaker trees: higher bias, lower strength s"]
    L["Larger leaves / shallower trees"] --> V["Lower per-tree variance σ²"]
    L --> S
    A["Smaller subsample aₙ"] --> R
    A --> S
    R --> F["Forest variance ρσ² + (1 − ρ)σ²/B"]
    V --> F
    B2["More trees B"] --> F
    S --> E["Forest bias = single randomized tree bias"]
    F --> T["Test error = bias² + variance + noise: tune m, leaf size by OOB or CV"]
    E --> T
```

## 11. Annotated pseudocode: OOB error and OOB permutation importance

```
OOB-Evaluate(forest {h_b, InBag_b}, D, loss L):
    votes[i] ← empty for all i                        # running OOB aggregates
    for b = 1 … B:
        for i ∉ InBag_b:                              # ≈ 0.368 n points per tree
            votes[i].add(h_b(x_i))
    err ← mean over i with votes[i] non-empty of L(y_i, aggregate(votes[i]))
    # ↑ points that are in every bag (probability ≈ 0.632^B each) are skipped

    for each feature j:                               # Breiman's per-tree variant
        Δ_j ← 0
        for b = 1 … B:
            O ← OOB rows of tree b
            e₀ ← error of h_b on O
            O' ← O with column j permuted among the rows of O   # breaks the x_j–y link only
            Δ_j ← Δ_j + (error of h_b on O' − e₀)
        VI_j ← Δ_j / B                                # optionally z-score by its sd over trees
    return err, VI
```

*Cost.* O(B · 0.37n · depth) for the error and O(p · B · 0.37n · depth) for importance, with no refitting. *Caveat.* Permuting within the OOB rows of each tree keeps the marginal of x_j but not its dependence on other features, which gives the extrapolation issue of §7.

## 12. Complexity derivation

- **Node split search.** O(m · s log s) for s samples at the node, by sorting; O(m · s) with presorting or histograms.
- **Per tree.** Summed over a level of a balanced tree, the node sizes add to about aₙ. With depth O(log aₙ), that gives O(m · aₙ log² aₙ), or O(m · aₙ log aₙ) with presorting. A degenerate chain costs O(m · aₙ²).
- **Forest.** B independent trees: O(B · m · n log n) typical, with a wall-clock time of that divided by the number of cores.
- **Prediction.** O(B · depth). **Memory:** O(B · min(aₙ, 2^depth)) nodes.

## 13. Synthesis

A random forest is a Monte Carlo approximation, converging almost surely in B, to an infinite average of randomized greedy trees. Averaging keeps the trees' bias and divides out the uncorrelated part of their variance. Feature subsampling and resampling buy decorrelation at a small bias cost, which is Breiman's strength-versus-correlation trade-off. Seen as adaptive nearest neighbours, it yields conditional quantiles, kernels and honest, asymptotically normal estimates. Its importance scores are useful but must be read with their biases in mind. Full consistency of the exact algorithm is still unproven.
