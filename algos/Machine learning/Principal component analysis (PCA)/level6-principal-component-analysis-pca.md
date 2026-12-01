# Principal component analysis (PCA) — Level 6: Researcher / frontier

> **Example problems:** Visualizing the Iris dataset in 2D, Eigenfaces (face recognition), Gene-expression visualization  ·  **Type:** Unsupervised — dimensionality reduction  ·  **Guarantee:** Exact: top-k covariance eigenvectors give the minimum-squared-error rank-k linear projection (Eckart–Young); O(nd² + d³)
> **Used for:** Compressing many correlated features into a few uncorrelated directions for visualization, denoising, and preprocessing
> **Level 6 of 6** — researcher: high-dimensional theory, sparse / robust / streaming / private PCA, choosing k, open problems, references, related problems. See sibling files for other levels.

---

## 1. Position: solved classically, open at the edges

PCA is the oldest method in this registry's machine learning list (Pearson 1901; Hotelling 1933). Signal processing knows it as the Karhunen–Loève transform. For fixed d and n → ∞, the theory is complete: sample eigenvalues and eigenvectors are consistent and asymptotically normal (Anderson 1963), and computation reduces to a dense SVD. Current research sits where that picture breaks:

- d comparable to or larger than n;
- components that are structured (sparse);
- data that is corrupted, streaming, distributed or private;
- structure that isn't linear.

**Map of the field.** How the lines of work in this file connect:

```mermaid
flowchart TD
    CORE["Classical PCA: Pearson 1901, Hotelling 1933; fixed d, n → ∞ theory (Anderson 1963)"]
    CORE --> HD["High-dimensional: spiked model (Johnstone 2001), BBP transition (2005)"]
    HD --> SHR["Eigenvalue shrinkage (2018), singular-value threshold 4/√3 (2014)"]
    CORE --> SP["Sparse PCA: SDP relaxation 2007, SPCA 2006"]
    SP --> GAP["Computational–statistical gap via planted clique (Berthet–Rigollet 2013)"]
    CORE --> ROB["Robust PCA"]
    ROB --> PCP["Sparse corruptions: principal component pursuit (2011)"]
    ROB --> ADV["Adversarial rows: robust statistics (2016)"]
    CORE --> STR["Streaming and sketching: Oja 1982 → near-optimal Oja (2016); Frequent Directions; randomized SVD (2011)"]
    CORE --> PRIV["Private PCA (2013–14), fair PCA (2018)"]
    CORE --> NL["Nonlinear successors: kernel PCA 1998, autoencoders 1989 / 2006, ICA, NMF"]
    NL --> VIS["Manifold learning and t-SNE / UMAP, usually run on PCA-reduced inputs"]
```

## 2. High-dimensional PCA: the spiked model and the BBP transition

**Model.** Johnstone's (2001) spiked covariance model is Σ = I + Σⱼ θⱼvⱼvⱼᵀ, studied in the proportional regime d/n → γ ∈ (0, ∞).

**Null case.** The top sample eigenvalue converges to the Marchenko–Pastur edge (1 + √γ)², with Tracy–Widom fluctuations (Johnstone 2001).

**BBP transition.** This is Baik, Ben Arous & Péché (2005) for complex data, extended to real data by Baik & Silverstein (2006), with eigenvector results by Paul (2007). For a single spike θ:

- if **θ ≤ √γ**, the top sample eigenvalue sticks to the bulk edge and |⟨v̂, v⟩|² → 0. The sample PC is asymptotically **uninformative**.
- if **θ > √γ**, then λ̂ → (1 + θ)(1 + γ/θ), and |⟨v̂, v⟩|² → (1 − γ/θ²) / (1 + γ/θ) < 1. The estimate is informative but **inconsistent**.

**Consequences.**

- Classical PCA is not consistent in high dimensions without extra structure.
- Eigenvalues should be shrunk, not used raw (Donoho, Gavish & Johnstone 2018 derive optimal shrinkers per loss function).
- Singular-value hard thresholding has a principled optimum: for an n × n matrix with known noise level σ, threshold at (4/√3)·√n·σ (Gavish & Donoho 2014).

## 3. Sparse PCA and computational–statistical gaps

If the leading eigenvector v is s-sparse, information-theoretically n ≳ s log d samples suffice for estimation. Minimax rates come from Vu & Lei (2013), Cai, Ma & Wu (2013) and Birnbaum et al. (2013). Polynomial-time methods, however, seem to need n ≳ s² log d; examples are diagonal thresholding (Johnstone & Lu 2009) and SDP relaxation (d'Aspremont, El Ghaoui, Jordan & Lanckriet 2007).

Berthet & Rigollet (2013) reduced planted clique to sparse PC detection, which gave one of the first reduction-based **computational–statistical gaps** for a natural statistics problem. Low-degree-polynomial analyses later sharpened the picture and give subexponential-time algorithms that interpolate across the gap (Ding, Kunisky, Wein & Bandeira, arXiv 2019). In practice, elastic-net SPCA (Zou, Hastie & Tibshirani 2006) and truncated power methods dominate.

## 4. Robust PCA: two different problems

- **Sparse gross corruptions of entries.** Model X = L + E with L low-rank and E sparse. *Principal component pursuit*, min ‖L‖_* + λ‖E‖₁, recovers L exactly under incoherence (Candès, Li, Ma & Wright 2011; Chandrasekaran, Sanghavi, Parrilo & Willsky 2011). Non-convex alternating projections achieve the same with far less computation (Netrapalli et al. 2014).
- **Adversarially corrupted rows (an ε-fraction of outliers).** Since 2016, algorithmic robust statistics (Diakonikolas, Kamath, Kane, Li, Moitra & Stewart 2016; Lai, Rao & Vempala 2016) gives polynomial-time covariance (hence subspace) estimators whose error doesn't grow with d. This was the first efficient escape from the √d-type degradation of earlier estimators.

## 5. Streaming, sketching, randomized and distributed PCA

- **Oja's rule** (1982) is stochastic gradient ascent on the Rayleigh quotient: w ← normalize(w + η x(xᵀw)). It reaches near-optimal sample complexity for top-1, matching matrix Bernstein (Jain, Jin, Kakade, Netrapalli & Sidford 2016). Allen-Zhu & Li (2017) extend this to gap-free, top-k rates. VR-PCA (Shamir 2015) adds variance reduction for exponential convergence on finite data.
- **Frequent Directions** (Liberty 2013; Ghashami, Liberty, Phillips & Woodruff 2016) keeps a deterministic ℓ × d sketch B with ‖XᵀX − BᵀB‖₂ ≤ ‖X − X_k‖_F² / (ℓ − k).
- **Randomized numerical linear algebra.** Range finders (Halko, Martinsson & Tropp 2011) and block Krylov methods (Musco & Musco 2015) give gap-independent (1 + ε) low-rank guarantees with Õ(1/√ε) iterations.
- **Distributed PCA.** Averaging local projectors in one shot attains centralized rates under mild conditions (Fan, Wang, Wang & Zhu 2019).

## 6. Privacy and fairness

- **Differentially private PCA.** Chaudhuri, Sarwate & Sinha (2013) use the exponential mechanism and are near-optimal. Dwork, Talwar, Thakurta & Zhang (2014) ("Analyze Gauss") perturb XᵀX with Gaussian noise and prove optimal utility bounds.
- **Fair PCA.** Samadi, Tantipongpipat, Morgenstern, Singh & Vempala (2018) equalize reconstruction loss across groups. Their SDP-based solution costs at most one extra dimension.

## 7. Nonlinear and learned successors

- **Kernel PCA** (Schölkopf, Smola & Müller 1998) is PCA in an RKHS. At scale it is approximated with Nyström (Williams & Seeger 2001) or random features.
- **Autoencoders.** A linear autoencoder with squared loss learns the principal subspace (Baldi & Hornik 1989); deep autoencoders generalize it (Hinton & Salakhutdinov 2006).
- **Manifold learning and visualization.** Isomap (Tenenbaum, de Silva & Langford 2000), LLE (Roweis & Saul 2000), t-SNE (2008) and UMAP (2018) are usually run on PCA-reduced inputs.
- **ICA** (Comon 1994; Hyvärinen & Oja 2000) replaces uncorrelatedness with independence. **NMF** (Lee & Seung 1999) trades optimality for non-negative, parts-based interpretability.
- **Deep learning.** PCA and SVD are routine probes of learned representations, and the premise behind low-rank fine-tuning and its SVD-based initializations. *These are applications rather than new theory of PCA.*

## 8. Choosing k remains unsettled in practice

There are many rules, with no consensus:

- Kaiser's eigenvalue > 1 on the correlation matrix: widely used and widely criticized.
- Cattell's scree test (1966).
- Horn's parallel analysis (1965), which compares against eigenvalues of permuted or noise data.
- Minka's (2000) Bayesian evidence.
- Cross-validation (Wold 1978), which must be done element-wise; naive row-wise CV leaks.
- The Gavish–Donoho threshold.

## 9. Open problems

1. **The sparse PCA gap.** Is s² log d truly necessary for polynomial time, beyond planted-clique and low-degree evidence? Can the full phase diagram be made precise in s, n, d and signal strength?
2. **Streaming k-PCA.** Can optimal memory, optimal sample complexity and gap-free rates be achieved at the same time, with matching lower bounds?
3. **Robust + sparse + high-dimensional together.** What are the optimal error and computation under adversarial contamination when the component is also sparse?
4. **Heteroskedastic and missing-not-at-random noise.** The diagonal of XᵀX is biased under heteroskedastic noise; HeteroPCA (Zhang, Cai & Wu 2022) corrects it. Optimal methods for structured missingness are open.
5. **Inference for eigenvectors.** We still need sharp entrywise (ℓ∞) perturbation theory and valid confidence regions in high dimensions; Abbe, Fan, Wang & Zhong (2020) is a key step.
6. **Interpretability vs optimality.** Sparse, non-negative and rotated (varimax) variants buy readability at a cost in variance, and there is no principled optimum for that trade-off.
7. **Private PCA beyond the basics.** Utility under user-level and continual-release privacy, and for heavy-tailed data.

## 10. References (seminal → modern)

- Pearson, K. (1901). *On lines and planes of closest fit to systems of points in space.* (Least-squares view.)
- Hotelling, H. (1933). *Analysis of a complex of statistical variables into principal components.* (Variance view; the name.)
- Eckart, C. & Young, G. (1936). *The approximation of one matrix by another of lower rank.*
- Ky Fan (1949). *On a theorem of Weyl concerning eigenvalues of linear transformations.*
- Anderson, T. W. (1963). *Asymptotic theory for principal component analysis.*
- Davis, C. & Kahan, W. M. (1970). *The rotation of eigenvectors by a perturbation. III.*
- Oja, E. (1982). *Simplified neuron model as a principal component analyzer.*
- Baldi, P. & Hornik, K. (1989). *Neural networks and principal component analysis: learning from examples without local minima.*
- Turk, M. & Pentland, A. (1991). *Eigenfaces for recognition.*
- Schölkopf, B., Smola, A. & Müller, K.-R. (1998). *Nonlinear component analysis as a kernel eigenvalue problem.*
- Tipping, M. & Bishop, C. (1999). *Probabilistic principal component analysis.*
- Minka, T. (2000). *Automatic choice of dimensionality for PCA.*
- Johnstone, I. (2001). *On the distribution of the largest eigenvalue in principal components analysis.*
- Baik, J., Ben Arous, G. & Péché, S. (2005). *Phase transition of the largest eigenvalue for nonnull complex sample covariance matrices.*
- Zou, H., Hastie, T. & Tibshirani, R. (2006). *Sparse principal component analysis.*
- Paul, D. (2007). *Asymptotics of sample eigenstructure for a large dimensional spiked covariance model.*
- Halko, N., Martinsson, P.-G. & Tropp, J. (2011). *Finding structure with randomness.*
- Candès, E., Li, X., Ma, Y. & Wright, J. (2011). *Robust principal component analysis?*
- Berthet, Q. & Rigollet, P. (2013). *Complexity theoretic lower bounds for sparse principal component detection.*
- Gavish, M. & Donoho, D. (2014). *The optimal hard threshold for singular values is 4/√3.*
- Jain, P., Jin, C., Kakade, S., Netrapalli, P. & Sidford, A. (2016). *Streaming PCA: matching matrix Bernstein and near-optimal finite sample guarantees for Oja's algorithm.*
- Diakonikolas, I. et al. (2016). *Robust estimators in high dimensions without the computational intractability.*
- Allen-Zhu, Z. & Li, Y. (2017). *First efficient convergence for streaming k-PCA.*
- Samadi, S. et al. (2018). *The price of fair PCA: one extra dimension.*
- Abbe, E., Fan, J., Wang, K. & Zhong, Y. (2020). *Entrywise eigenvector analysis of random matrices with low expected rank.*
- Jolliffe, I. T. (2002). *Principal Component Analysis*, 2nd ed. (Standard monograph.)

## 11. Links to related problems

- **In this registry (machine learning):**
  - *EM for Gaussian mixture models:* PPCA is a latent-Gaussian model fitted in closed form or by EM; mixtures of PPCA bridge the two.
  - *k-means:* the continuous relaxation of the cluster-indicator problem is solved by principal components (Ding & He 2004).
  - *Multilayer perceptron:* a linear autoencoder recovers the PCA subspace.
  - *Support vector machines:* the kernel trick is shared with kernel PCA.
  - *t-SNE:* usually applied after PCA.
  - *Isolation Forest:* PCA reconstruction error is a competing anomaly score.
- **Supervised cousins:** Fisher's linear discriminant (LDA), canonical correlation analysis (CCA), partial least squares (PLS).
- **Low-rank family:** SVD, matrix completion, spectral clustering, factor analysis, ICA, NMF, Karhunen–Loève / proper orthogonal decomposition in physics and engineering.

*Uncertainty flags:* the BBP formulas above are for the single-spike, real-Gaussian, proportional-asymptotic case; multi-spike and non-Gaussian versions differ in details. Whether the sparse-PCA gap is "real" rests on average-case hardness conjectures (planted clique, low-degree), not on proof. Attributions for robust high-dimensional estimation span several near-simultaneous 2016 papers. The deep-learning connections in §7 are applications rather than results about PCA itself.
