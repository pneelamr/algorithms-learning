# t-SNE — Level 6: Researcher / frontier

> **Example problems:** Visualizing MNIST digits in 2D, Single-cell RNA-seq visualization, Word-embedding visualization  ·  **Type:** Unsupervised — nonlinear dimensionality reduction (visualization)  ·  **Guarantee:** Non-convex KL objective → local optima, run-to-run variation; preserves local neighborhoods, not global distances or cluster sizes; O(n²), O(n log n) with Barnes–Hut
> **Used for:** Visualizing high-dimensional data in 2D/3D while keeping similar points close together
> **Level 6 of 6** — researcher: scalable n-body algorithms, clustering guarantees for early exaggeration, the attraction–repulsion and contrastive unification with UMAP, kernel and objective variants, global structure, evaluation and critiques, open problems, references, related problems. See sibling files for other levels.

---

## 1. Position: a heuristic that became infrastructure

Stochastic neighbor embedding (Hinton & Roweis 2002) matched conditional Gaussian neighbor distributions. t-SNE (van der Maaten & Hinton 2008) made three changes: a symmetric joint P, a Cauchy output kernel against crowding, and a practical optimizer (early exaggeration, momentum, gains). Its 2D map of MNIST became the canonical demonstration of nonlinear visualization.

Since then, research has moved along four lines:

1. **Scale:** n-body approximations take it from thousands to millions of points.
2. **Theory:** why the optimizer finds clusters at all.
3. **Unification:** t-SNE, UMAP, Laplacian eigenmaps and contrastive learning turn out to sit on one spectrum.
4. **Faithfulness:** what a t-SNE map can and cannot be trusted to show, especially in single-cell biology, where it (and later UMAP) became a default figure (viSNE, Amir et al. 2013).

```mermaid
flowchart LR
    SNE["SNE 2002"] --> TSNE["t-SNE 2008"]
    TSNE --> PAR["Parametric t-SNE 2009"]
    TSNE --> BH["Barnes–Hut t-SNE 2013–14"]
    BH --> FIT["FIt-SNE 2019 (FFT)"]
    BH --> OPEN["openTSNE"]
    TSNE --> HT["Heavy-tailed kernels 2009 / 2019"]
    TSNE --> UMAP["UMAP 2018"]
    UMAP --> SPEC["Attraction–repulsion spectrum 2022"]
    TSNE --> SPEC
    SPEC --> CON["Contrastive NE view 2023"]
    LE["Laplacian eigenmaps"] --> SPEC
```

## 2. Scalable algorithms

- **Barnes–Hut-SNE** (van der Maaten 2013 arXiv/ICLR workshop; JMLR 2014): VP-tree k-NN for P, quadtree repulsion, O(n log n) per iteration. Yang, Peltonen & Kaski (2013) independently proposed tree-based approximations for neighbor-embedding objectives.
- **FIt-SNE** (Linderman et al. 2019): approximate k-NN (Annoy), polynomial interpolation plus FFT for repulsion (O(n) per iteration), and practical schedules (late exaggeration, η = n/α). Demonstrated on more than a million single-cell transcriptomes.
- **openTSNE** (Poličar, Stražar & Zupan; *J. Statistical Software*, 2024 *[year from memory]*): a modular implementation of BH and FFT gradients that can embed new points into an existing map.
- **GPU:** t-SNE-CUDA (Chan, Rao, Huang & Canny 2018) and RAPIDS cuML implementations.
- **Sampling-based optimization:** UMAP-style negative sampling can also optimize t-SNE-like objectives (Damrich et al. 2023), which removes the normalizer Z and parallelizes trivially.
- **Lower bound on work:** every exact gradient evaluation is an n-body sum. Ω(n) per iteration is trivial and O(n) is attained approximately (FFT). The open cost is the number of iterations needed as n grows, and that has no satisfactory theory.

## 3. Why it finds clusters: theory of early exaggeration

- **Linearized dynamics.** With a tiny initialization and exaggeration α, gradient descent is approximately power iteration with I − 4ηαL_P (Level 5), so the map aligns with the bottom eigenvectors of the affinity Laplacian.
- **Linderman & Steinerberger (2019).** Under a spectral-gap / well-clusteredness condition on P, early exaggeration contracts each cluster into a small region of the plane.
- **Arora, Hu & Kothari (2018).** For data from well-separated, spherically symmetric-like clusters, t-SNE with early exaggeration and suitable (α, η) provably yields a "full visualization": points of each cluster end up together and different clusters apart.
- **Cai & Ma (2022).** A gradient-flow analysis of both phases: early exaggeration acts as implicit spectral clustering; the later phase expands clusters, with implicit regularization from the initialization.
- **Continuum and mean-field limits.** Treating the embedding as a density evolving under attraction–repulsion yields PDE/variational descriptions of t-SNE's equilibria (e.g. Steinerberger & Zhang 2022 on "forceful colorings"; Auffinger & Fletcher 2023 on equilibrium distributions). *[Uncertain: exact titles, venues and scope from memory; treat as pointers.]*

## 4. The neighbor-embedding spectrum and UMAP

- **Attraction–repulsion spectrum** (Böhm, Berens & Kobak 2022). Multiply attraction by ρ throughout the optimization. ρ = 1 is t-SNE; ρ ≈ 4 is visually close to UMAP; as ρ → ∞ the result converges to Laplacian eigenmaps. Larger ρ gives more continuity and global structure, smaller ρ more discrete clusters. Force-directed graph layouts such as ForceAtlas2 fit on the same axis.
- **UMAP's effective loss** (Damrich & Hamprecht 2021). UMAP's negative-sampling optimization does not minimize its stated fuzzy cross-entropy; the effective objective has a different, stronger repulsion balance. That explains much of its visual difference from t-SNE without appeal to the topological motivation.
- **Contrastive view** (Damrich, Böhm, Hamprecht & Kobak 2023). t-SNE corresponds to noise-contrastive estimation with a learned normalizer Z, and UMAP to negative sampling with fixed normalization. Interpolating between them reproduces the spectrum, and links neighbor embedding to self-supervised contrastive learning (InfoNCE). A follow-up uses contrastive learning on image augmentations to produce t-SNE-like 2D maps directly from pixels (t-SimCNE; Böhm, Berens & Kobak 2023) *[venue from memory]*.

## 5. Kernels, divergences and objectives

- **Heavy tails as a knob.** HSSNE (Yang, King, Xu & Oja 2009) generalized the output kernel. Kobak, Linderman, Steinerberger, Kluger & Berens (ECML PKDD 2019) use w = (1 + r²/α)^{−α}: α < 1 (heavier than Cauchy) reveals finer sub-clusters, while α → ∞ approaches SNE's Gaussian.
- **Precision vs recall.** NeRV (Venna et al. 2010) mixes KL(P‖Q) and KL(Q‖P). Elastic embedding (Carreira-Perpiñán 2010) separates attraction and repulsion terms with a trade-off weight. Divergence families (f-divergences, α-β divergences) have been explored, with mixed practical uptake.
- **Multi-scale affinities.** Averaging P across several perplexities (Lee, Peluffo-Ordóñez & Verleysen 2015; Kobak & Berens 2019) keeps both local and coarser structure.
- **Density preservation.** den-SNE and densMAP (Narayan, Berger & Cho 2021) add a term matching local radii, restoring information that perplexity calibration normalizes away.

## 6. Global structure, initialization and alternatives

- **Initialization is critical.** Kobak & Linderman (2021) showed that much of the "UMAP preserves global structure better than t-SNE" claim came from UMAP's spectral initialization versus t-SNE's random one. With matched (PCA or spectral) initialization, the two are similar in global faithfulness.
- **Triplet and mid-range methods:** TriMap (Amid & Warmuth 2019) and PaCMAP (Wang, Huang, Rudin & Shaposhnik 2021) add mid-range or far pairs to the loss to retain more global layout. PHATE (Moon et al. 2019) uses diffusion potentials for continuous trajectories.
- **Parametric and out-of-sample:** parametric t-SNE (van der Maaten 2009) trains a network to minimize the t-SNE loss; parametric UMAP (Sainburg, McInnes & Gentner 2021) does the same for UMAP. openTSNE optimizes new points against a fixed reference embedding.

## 7. Faithfulness, evaluation and critique

- **Practitioner guidance:** Wattenberg, Viégas & Johnson (2016) show that cluster sizes and distances can be meaningless, that perplexity changes the topology, and that noise can look clustered. Kobak & Berens (2019) give a recipe for single-cell data: PCA init, η = n/12, multi-scale perplexity, exaggeration for large n.
- **Critique:** Chari & Pachter (2023) quantify large distortions of local and global distances in t-SNE and UMAP embeddings of single-cell data. They argue such maps should not be used for quantitative inference. Responses accept the distortion but defend the maps as exploratory tools (e.g. Lause, Berens & Kobak 2024 *[authors and year from memory]*).
- **Metrics:** trustworthiness and continuity (Venna & Kaski 2001/2006), k-NN preservation, rank correlations of distances, and cluster-separability scores. These measure different things, and no single metric captures "good visualization".
- **Inevitable distortion.** Low-dimensional embeddings must distort. For example, n mutually equidistant points need n − 1 dimensions to embed isometrically, and k-NN graphs of high-dimensional data generally can't be realized as k-NN graphs in ℝ². What is open is which distortions a method *chooses*, and whether that choice can be stated and controlled.

## 8. Open problems

1. **Convergence theory for the full pipeline.** We have guarantees for the exaggeration phase on idealized clustered data. There are no comparable results for the expansion phase, for realistic (non-clustered, manifold-like) P, or for iteration counts as a function of n.
2. **What is preserved, formally?** A precise characterization of which properties of P (cluster membership, k-NN sets, graph cuts) are provably preserved by minimizers of KL(P‖Q) in ℝ², with rates.
3. **Hyperparameters without folklore.** Principled selection of perplexity, exaggeration and degrees of freedom, possibly by stability or by trading neighborhood precision against recall.
4. **Uncertainty quantification.** Confidence statements about a map (are two islands *really* separate?) under resampling, noise and random initialization.
5. **Global faithfulness at scale.** Methods with provable control of between-cluster geometry that keep t-SNE's local resolution and O(n) cost.
6. **Statistical inference on embeddings.** When, if ever, downstream analyses such as clustering or trajectory inference on 2D coordinates are valid, versus working on the k-NN graph P directly.
7. **Bridging to representation learning.** Turning the contrastive equivalence into end-to-end visualization of raw data (images, sequences) with guarantees, instead of a two-stage "embed, then visualize" pipeline.

## 9. References (seminal → modern)

- Hinton, G. & Roweis, S. (2002). *Stochastic neighbor embedding.* NIPS.
- van der Maaten, L. & Hinton, G. (2008). *Visualizing data using t-SNE.* JMLR 9.
- van der Maaten, L. (2009). *Learning a parametric embedding by preserving local structure.* AISTATS.
- Yang, Z., King, I., Xu, Z. & Oja, E. (2009). *Heavy-tailed symmetric stochastic neighbor embedding.* NIPS.
- Carreira-Perpiñán, M. Á. (2010). *The elastic embedding algorithm for dimensionality reduction.* ICML.
- Venna, J., Peltonen, J., Nybo, K., Aidos, H. & Kaski, S. (2010). *Information retrieval perspective to nonlinear dimensionality reduction for data visualization.* JMLR.
- Amir, E. D. et al. (2013). *viSNE enables visualization of high dimensional single-cell data…* Nature Biotechnology.
- van der Maaten, L. (2014). *Accelerating t-SNE using tree-based algorithms.* JMLR 15.
- Wattenberg, M., Viégas, F. & Johnson, I. (2016). *How to use t-SNE effectively.* Distill.
- Arora, S., Hu, W. & Kothari, P. (2018). *An analysis of the t-SNE algorithm for data visualization.* COLT.
- McInnes, L., Healy, J. & Melville, J. (2018). *UMAP: Uniform manifold approximation and projection for dimension reduction.* arXiv.
- Linderman, G. & Steinerberger, S. (2019). *Clustering with t-SNE, provably.* SIAM J. Mathematics of Data Science.
- Linderman, G., Rachh, M., Hoskins, J., Steinerberger, S. & Kluger, Y. (2019). *Fast interpolation-based t-SNE for improved visualization of single-cell RNA-seq data.* Nature Methods.
- Kobak, D. & Berens, P. (2019). *The art of using t-SNE for single-cell transcriptomics.* Nature Communications.
- Belkina, A. et al. (2019). *Automated optimized parameters for t-distributed stochastic neighbor embedding improve visualization and analysis of large datasets.* Nature Communications.
- Kobak, D., Linderman, G., Steinerberger, S., Kluger, Y. & Berens, P. (2019). *Heavy-tailed kernels reveal a finer cluster structure in t-SNE visualisations.* ECML PKDD.
- Kobak, D. & Linderman, G. (2021). *Initialization is critical for preserving global data structure in both t-SNE and UMAP.* Nature Biotechnology.
- Damrich, S. & Hamprecht, F. (2021). *On UMAP's true loss function.* NeurIPS.
- Narayan, A., Berger, B. & Cho, H. (2021). *Assessing single-cell transcriptomic variability through density-preserving data visualization.* Nature Biotechnology.
- Wang, Y., Huang, H., Rudin, C. & Shaposhnik, Y. (2021). *Understanding how dimension reduction tools work…* JMLR.
- Böhm, J. N., Berens, P. & Kobak, D. (2022). *Attraction-repulsion spectrum in neighbor embeddings.* JMLR.
- Cai, T. T. & Ma, R. (2022). *Theoretical foundations of t-SNE for visualizing high-dimensional clustered data.* JMLR.
- Damrich, S., Böhm, J. N., Hamprecht, F. & Kobak, D. (2023). *From t-SNE to UMAP with contrastive learning.* ICLR.
- Chari, T. & Pachter, L. (2023). *The specious art of single-cell genomics.* PLOS Computational Biology.

## 10. Links to related problems

- **In this registry (machine learning):**
  - *PCA:* the standard preprocessing and initialization step; the global linear counterpart.
  - *k-nearest neighbors:* sparse P is a calibrated k-NN graph; k-NN preservation is the natural quality metric.
  - *DBSCAN / hierarchical clustering / k-means:* often run on t-SNE coordinates. That's risky; clustering the k-NN graph directly is usually sounder.
  - *EM for Gaussian mixture models:* Gaussian conditional affinities are mixture "responsibilities" with per-point bandwidths.
  - *Multilayer perceptron:* parametric t-SNE trains an MLP on the t-SNE loss; t-SNE is the standard probe of hidden representations.
  - *Isolation Forest:* an unrelated objective, but both are routinely applied to the same embeddings (e.g. spotting outliers that sit between islands).
- **Outside the registry:** MDS and Sammon mapping (distance-preserving), Isomap and LLE (manifold learning), Laplacian eigenmaps and spectral clustering (the ρ → ∞ limit), UMAP, PHATE, TriMap, PaCMAP, force-directed graph drawing, and contrastive self-supervised learning.

*Uncertainty flags:* the clustering guarantees in §3 hold under idealized cluster models; the paraphrases here are informal. The mean-field references in §3 and the openTSNE and t-SimCNE venues and years are from memory. The "ρ ≈ 4 ≈ UMAP" correspondence is empirical and depends on UMAP's parameters. FIt-SNE vs Barnes–Hut crossover points depend on implementation and hardware.
