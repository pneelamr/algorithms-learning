# LightGBM — Level 5: Graduate

> **Example problems:** Click-through-rate prediction for ads, Credit default prediction, Learning to rank for search  ·  **Type:** Supervised — gradient-boosted decision trees (histogram-based)  ·  **Guarantee:** Stagewise greedy boosting, no global optimum; histogram split finding costs O(#bins·d) per node instead of O(n·d); GOSS sampling comes with an approximation-error bound (Ke et al. 2017)
> **Used for:** Fast, memory-efficient gradient boosting on large tabular datasets
> **Level 5 of 6** — graduate: Newton boosting as functional optimization, sufficient statistics, the GOSS error bound, EFB hardness, categorical and missing-value splits, distributed histograms, edge cases. See sibling files for other levels.

---

## 1. Setup and notation

Data (xᵢ, yᵢ), i = 1..n, xᵢ ∈ 𝒳 = 𝒳₁ × … × 𝒳_d. Loss ℓ(y, F) convex and twice differentiable in F (log-loss, squared error, Poisson, LambdaRank's pairwise surrogate…). Empirical risk R(F) = Σᵢ ℓ(yᵢ, F(xᵢ)). The hypothesis class is

𝓕 = { F₀ + Σₜ η fₜ : fₜ ∈ 𝒯_L },

where 𝒯_L is the set of regression trees with at most L leaves whose splits are axis-aligned thresholds on bin boundaries (numeric) or subsets (categorical). For a tree f with leaf map q: 𝒳 → {1..L} and values w ∈ ℝᴸ, f(x) = w_{q(x)}. Write gᵢ, hᵢ for the first and second derivatives of ℓ(yᵢ, ·) at the current Fᵢ, and for a row set I write G(I) = Σ_{i∈I} gᵢ and H(I) = Σ_{i∈I} hᵢ.

## 2. Design paradigm: Newton boosting on sufficient statistics

**Functional Newton step.** Round t minimizes the regularized second-order model

Q(f) = Σᵢ [gᵢ f(xᵢ) + ½ hᵢ f(xᵢ)²] + ½λ‖w‖²

over f ∈ 𝒯_L. For a fixed partition {Iⱼ}, Q separates into Σⱼ [Gⱼwⱼ + ½(Hⱼ + λ)wⱼ²], so

wⱼ* = −Gⱼ/(Hⱼ + λ), Q* = −½ Σⱼ Gⱼ²/(Hⱼ + λ).

Splitting leaf I into I_L ∪ I_R lowers Q* by ½·gain(I_L, I_R), gain = G_L²/(H_L+λ) + G_R²/(H_R+λ) − G²/(H+λ) ≥ 0 when λ = 0 (by Cauchy–Schwarz, (a+b)²/(c+d) ≤ a²/c + b²/d). This is "Newton boosting" (Friedman, Hastie & Tibshirani 2000 for LogitBoost; Chen & Guestrin 2016), as opposed to gradient boosting's least-squares fit to −g followed by a line search.

**Sufficient statistics.** For any candidate split, gain depends on the rows only through (G, H, count) on each side. So the split-search problem over a node reduces to computing, for each column c and each bin b, the triple (G, H, n) of rows with bin b. That's the **histogram**. Everything LightGBM does is a way to get these triples cheaply:

- **binning** shrinks the support of each column to ≤ B values;
- **subtraction** reuses parent statistics, since (G, H, n) are additive over disjoint row sets;
- **GOSS** estimates them from a subsample (importance sampling);
- **EFB** shares one histogram among several sparse features;
- **distributed training** all-reduces histograms instead of moving rows;
- **quantized training** stores g and h as low-bit integers so histograms accumulate in integer arithmetic.

**Growth policy.** Finding the best tree in 𝒯_L is NP-hard in general (Hyafil & Rivest 1976 for optimal decision trees), so trees are grown greedily. Leaf-wise growth is best-first search on the gain: at each step it takes the split with the largest objective decrease among all current leaves. For a fixed L it reaches a lower Q than level-wise growth along the same greedy path, which is why it needs explicit capacity controls (`num_leaves`, `max_depth`, `min_data_in_leaf`, `min_sum_hessian_in_leaf`, λ).

## 3. Histograms: what binning costs

LightGBM picks at most B boundaries per numeric feature from a sample of `bin_construct_sample_cnt` = 200 000 values, aiming at roughly equal counts per bin (distinct values with many repeats get their own bin; `min_data_in_bin` = 3). Then:

- **Exactness given the bins.** The histogram scan returns the best split among bin boundaries, exactly.
- **Approximation.** Restricting thresholds to ≈ 1/B-quantiles changes the achievable gain by at most the gain mass that falls strictly inside one bin. With B = 255 that's typically negligible relative to sampling noise; XGBoost's *weighted* quantile sketch (Chen & Guestrin 2016) makes the analogous statement precise with hessian-weighted ε-approximate quantiles.
- **Regularization side effect.** Coarser bins limit the number of distinct thresholds, which acts like a mild capacity control. Very small B (e.g. 15–63) is sometimes used deliberately.

## 4. GOSS: importance sampling for the gain

Ke et al. analyse the first-order **variance gain** (hessians set to 1), which for split d on feature j over the full data is

V_j(d) = (1/n) [ (Σ_{xᵢⱼ ≤ d} gᵢ)² / n_l(d) + (Σ_{xᵢⱼ > d} gᵢ)² / n_r(d) ].

GOSS keeps the set A of the top a·n rows by |gᵢ| and a uniform sample B of size b·n from Aᶜ, and estimates

Ṽ_j(d) = (1/n) [ (Σ_{A_l} gᵢ + ((1−a)/b) Σ_{B_l} gᵢ)² / n_l(d) + (Σ_{A_r} gᵢ + ((1−a)/b) Σ_{B_r} gᵢ)² / n_r(d) ].

**Theorem (Ke et al. 2017, Thm 3.2, informal).** With probability ≥ 1 − δ,

|Ṽ_j(d) − V_j(d)| ≤ C²_{a,b} ln(1/δ) · max{1/n_l(d), 1/n_r(d)} + 2·D·C_{a,b} √(ln(1/δ)/n),

where C_{a,b} = ((1−a)/√b) · max_{i∈Aᶜ} |gᵢ| and D = max(ḡ_l(d), ḡ_r(d)), the larger mean absolute gradient of the two sides. *(Constants as stated in the paper; check the original before relying on them.)*

*Proof idea.* Σ_{B} gᵢ·(1−a)/b is an unbiased estimate of Σ_{Aᶜ} gᵢ; each summand is bounded by max_{Aᶜ}|gᵢ| (the reason for keeping the large gradients exactly is to make this bound small). A Bernstein/Hoeffding bound controls the deviation of each side's sum; propagating it through the square-over-count gives the two terms.

**Reading the bound.** If the split isn't extremely unbalanced (n_l, n_r ≳ √n), the second term dominates and the error decays as O(1/√n). The error is smallest when the discarded gradients are small, which is exactly what ranking by |g| ensures. Ke et al. also argue that the extra randomness can improve generalization, like stochastic gradient boosting (Friedman 2002).

**Implementation details** (from LightGBM's `goss.hpp`): rows are ranked by |gᵢ·hᵢ| (summed over classes), not |gᵢ|; both g and h of sampled rows are multiplied by (n − top_k)/other_k; and sampling is skipped for the first ⌊1/η⌋ iterations, while gradients are still large everywhere.

## 5. EFB: bundling is graph colouring

Call features j, k **exclusive** if no row has both non-zero. Partitioning features into the fewest exclusive bundles is exactly **graph colouring** on the conflict graph (vertices = features, edges = co-occurring non-zeros), so it's NP-hard (Ke et al., Thm 4.1, by reduction from colouring) and hard to approximate. EFB therefore:

1. weights edges by conflict counts and orders features by degree (or, cheaper, by non-zero count);
2. greedily assigns each feature to the first bundle whose total conflicts stay ≤ γn (γ = `max_conflict_rate`, default 0);
3. merges a bundle by **offsetting bin ranges**: feature k's bins are shifted past those of earlier members, so a threshold on the bundle reproduces a threshold on one member (the shared zero bin is the only overlap).

Complexity: O(d²) to build the graph naively (fine for thousands of features, done once), O(n_nz) to merge. The payoff: histogram building drops from O(n·d) to O(n·#bundles) on dense storage, or to O(n_nz) with sparse-aware building. With γ > 0, rows in conflict are assigned to one member only, adding a small error; the paper says the accuracy cost is O([(1−γ)n]^(−2/3)), citing earlier work *(not re-derived here)*.

## 6. Categorical and missing-value splits

**Categorical features** (k categories). If k ≤ `max_cat_to_onehot` (4), try each one-vs-rest split. Otherwise:

1. compute (G_c, H_c) per category; drop categories with < `min_data_per_group` (100) rows into the "other" side;
2. sort categories by G_c/(H_c + `cat_smooth`) (cat_smooth = 10);
3. scan prefixes of that order (up to `max_cat_threshold` = 32 categories on one side), scoring with an extra `cat_l2` (10) penalty.

For λ = 0 and no smoothing, sorting by G_c/H_c and scanning prefixes finds the **optimal binary partition** of the categories in O(k log k) instead of O(2ᵏ). That's Fisher's (1958) result for weighted least squares, which the second-order objective is (Breiman et al. 1984 give the classification analogue). Smoothing and the size limits are regularizers against high-cardinality overfitting, which is the problem CatBoost attacks differently (target statistics with ordered boosting).

**Missing values.** With `use_missing`, NaNs (and optionally zeros, `zero_as_missing`) are excluded from the scan, and every candidate threshold is scored twice, with the missing mass sent left and sent right. The better direction becomes the node's **default direction**. Cost: one extra scan per feature, O(B).

## 7. Distributed and accelerated training

- **Feature-parallel** (`tree_learner="feature"`): each worker holds all rows for a subset of features, finds local best splits, and the global best is broadcast. It still needs every row's split decision on every worker.
- **Data-parallel** (`"data"`): rows are partitioned; each worker builds local histograms, then a **reduce-scatter** sums them so each worker owns the global histograms for a subset of features. Communication per node is O(B·d), independent of n, and the subtraction trick halves it.
- **Voting-parallel** (`"voting"`, PV-Tree; Meng et al. 2016): each worker votes its local top-k features (`top_k` = 20); only the 2k globally most-voted features' histograms are aggregated, so communication is O(B·k).
- **GPU:** an OpenCL histogram kernel (Zhang, Si & Hsieh, arXiv 2017) and a CUDA learner rewritten for 4.0.0.
- **Quantized gradients** (Shi et al. 2022; `use_quantized_grad`, 4.0.0): gᵢ, hᵢ are stochastically rounded to `num_grad_quant_bins` (4) levels, so histogram accumulation uses small integers. Stochastic rounding keeps each quantized gradient unbiased; `quant_train_renew_leaf` recomputes leaf values from full-precision gradients.

## 8. Edge cases

- **Vanishing hessians.** For log-loss, hᵢ = pᵢ(1−pᵢ) → 0 as predictions saturate, so −G/H can explode on pure leaves; `min_sum_hessian_in_leaf` (1e-3) and λ bound it. Our Level 3 example put +3.0 on a 2-row leaf.
- **Losses without useful hessians.** For L1, quantile and MAPE, the second-order model is degenerate. LightGBM grows the tree using gradients, then **renews** each leaf's output to the appropriate (weighted) quantile of the residuals in that leaf (`RenewTreeOutput` in the source).
- **Imbalanced classes.** `is_unbalance` / `scale_pos_weight` reweight gradients. They help ranking metrics but distort probability calibration, which matters for CTR bidding.
- **Monotone constraints.** `monotone_constraints` with methods `basic` (the default), `intermediate` and `advanced` trade accuracy for compute when enforcing monotonic response, e.g. default risk non-decreasing in debt ratio.
- **Distribution shift in bins.** Bin edges are fixed at training time; values outside the training range fall into the extreme bins, so trees saturate (no extrapolation).
- **Determinism.** Multithreaded floating-point summation order can change results; `deterministic=true` (with `force_row_wise` or `force_col_wise`) makes runs reproducible.
- **Leakage through early stopping.** The validation set used to pick the number of rounds is no longer a clean test set.
- **Ranking.** For `lambdarank`, gᵢ and hᵢ come from pairwise λ-gradients weighted by |ΔNDCG|, truncated to the top `lambdarank_truncation_level` (30) positions; histograms and growth are unchanged.

## 9. Complexity derivation

Let s = |S| (rows after GOSS), d' columns after EFB, B bins, L leaves, depth D_t of tree t.

- **Gradients:** O(n) per round (all rows, since GOSS ranks them).
- **GOSS selection:** O(n) expected (linear-time selection of the top a·n, then sampling).
- **Histograms:** each row contributes to the histogram of every node on its root-to-leaf path *that is built directly*. With subtraction, only the smaller child is built, and a row lies in the smaller child at most ⌊log₂ s⌋ times, so the total is O(s·d'·min(D_t, log s)) per tree, against O(s·d'·D_t) without subtraction.
- **Split search:** O(B·d') per leaf; at most 2(L−1) + 1 leaves are scored, so O(L·B·d').
- **Partitioning rows:** O(s·D_t) to route rows to children.
- **Memory:** n·d' bytes for bins (B ≤ 256), plus a pool of up to L histograms of size O(B·d'·3) floats (`histogram_pool_size` caps it).

Per round: O(n + s·d'·log s + L·B·d'). Against pre-sorted exact greedy, O(n·d) per depth level, the gains are multiplicative: s/n from GOSS, d'/d from EFB, and an O(n) → O(B) search per node.

## 10. One node, from rows to decision

```mermaid
flowchart LR
    A["Rows in node (GOSS-weighted g, h)"] --> B{"Smaller child of its parent?"}
    B -- yes --> C["Build histogram: one pass over rows × bundled columns"]
    B -- no --> D["Histogram = parent − sibling (B × d' subtractions)"]
    C --> E["Per column: unbundle bin ranges"]
    D --> E
    E --> F{"Column type"}
    F -- numeric --> G["Prefix scan over bins; missing mass tried left and right"]
    F -- categorical --> H["Sort categories by G/(H + cat_smooth); prefix scan"]
    G --> I["Best (column, threshold, default direction, gain)"]
    H --> I
    I --> J{"Largest gain among all leaves, gain > 0, leaves < L?"}
    J -- yes --> K["Split: route rows, children enter the queue"]
    J -- no --> L["Leaf value −G/(H + λ), or renewed quantile for L1-type losses"]
```

## 11. Annotated pseudocode: one numeric feature's split scan

```
ScanNumeric(hist[0..B−1] of (G, H, n),  miss = (G_m, H_m, n_m),  λ, min_leaf, min_hess):
    G_tot ← Σ_b hist[b].G + G_m;  H_tot ← Σ_b hist[b].H + H_m;  n_tot ← Σ_b hist[b].n + n_m
    parent ← G_tot² / (H_tot + λ)
    best ← (gain = 0, none)
    for dir in {missing→left, missing→right}:              # two passes = learned default direction
        (G_L, H_L, n_L) ← (G_m, H_m, n_m) if dir = left else (0, 0, 0)
        for b = 0 .. B−2:                                   # threshold between bin b and b+1
            (G_L, H_L, n_L) += hist[b]                      # running prefix sums: O(1) per bin
            (G_R, H_R, n_R) ← totals − left                 # additivity again
            if n_L < min_leaf or n_R < min_leaf: continue   # capacity control
            if H_L < min_hess or H_R < min_hess: continue   # avoids exploding −G/H on saturated leaves
            gain ← G_L²/(H_L+λ) + G_R²/(H_R+λ) − parent    # Newton decrease ×2
            if gain > best.gain: best ← (gain, threshold b, dir)
    return best                                             # O(B) per feature, independent of n
```

With L1 regularization (α > 0), each G is soft-thresholded first: G ← sign(G)·max(|G| − α, 0). With `path_smooth`, leaf outputs are shrunk toward the parent's output in proportion to leaf size, which also changes the gain.

## 12. Synthesis

LightGBM keeps gradient boosting's statistical model (a greedy Newton step in the space of L-leaf trees) and attacks only its cost. The key fact is that the split gain is a function of additive (G, H, n) sums. Binning bounds the support of those sums, subtraction reuses them, GOSS estimates them by importance sampling with a provable error bound, EFB shares them across exclusive features (an NP-hard packing done greedily), and distributed training ships them instead of rows. The price is a few approximations that rarely matter at scale (bin edges, sampling noise, conflict errors) and one that does matter on small data: best-first growth, which needs explicit capacity limits.
