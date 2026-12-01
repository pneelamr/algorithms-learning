# k-means — Level 6: Researcher / frontier

> **Example problems:** Customer segmentation, Image color quantization, Document clustering  ·  **Type:** Unsupervised — clustering  ·  **Guarantee:** Lloyd iterations never increase the objective and terminate, but reach a local optimum only; k-means++ seeding is O(log k)-competitive in expectation
> **Used for:** Partitioning unlabeled data into k compact groups around centroids
> **Level 6 of 6** — researcher: approximation and hardness, coresets and dimension reduction, beyond-worst-case and statistical recovery, k-means inside deep learning, fairness/privacy/explainability, open problems, references, related problems. See sibling files for other levels.

---

## 1. Position: the most-used clustering method, still theoretically open

The objective goes back to Steinhaus (1956) and Lloyd's 1957 Bell Labs memo (published 1982), and was popularized by MacQueen (1967). Jain's (2010) survey "50 years beyond k-means" documents its dominance in practice. Despite that, basic theoretical questions remain open:

- How well can the objective be approximated in polynomial time?
- How small can a coreset be?
- How many iterations does Lloyd's algorithm really need?
- When does a simple heuristic provably recover "true" clusters?

Meanwhile k-means has become infrastructure inside other systems: vector search indexes, tokenizers for images and audio, and self-supervised learning.

**Map of the field.** How the lines of work in this file connect:

```mermaid
flowchart TD
    KM["k-means objective: Steinhaus 1956, Lloyd 1957 / 1982, MacQueen 1967"]
    KM --> APX["Approximation: local search 9 + ε (2004) → ≈ 6.357 (2017) → ≈ 5.9 (2022)"]
    KM --> HARD["Hardness: APX-hard (2015), inapproximability ≈ 1.0013–1.07"]
    APX --- GAP["Open: the gap between ≈ 1.07 and ≈ 5.9"]
    HARD --- GAP
    KM --> PTAS["PTAS for fixed k (2004) or fixed d (2016)"]
    KM --> CORE["Coresets: 2004 → independent of n and d (2011–13) → near-optimal size (2021)"]
    KM --> SEED["Seeding: k-means++ Θ(log k), k-means‖ (2012), local search to O(1) (2019)"]
    KM --> BWC["Beyond worst case: stability (2006), Gaussian mixtures (2010), Peng–Wei SDP (2007)"]
    KM --> INF["Inside ML: IVF and product quantization (2011), VQ-VAE 2017, HuBERT 2021, DeepCluster 2018 → SwAV 2020"]
    KM --> CON["Constrained: fair (2017), private (2020), explainable threshold trees (2020)"]
```

## 2. Approximation algorithms and hardness

**Upper bounds (polynomial time, Euclidean, k part of input).**

- Local search with single swaps gives 9 + ε (Kanungo et al. 2004).
- A primal-dual approach gives ≈ 6.357 (Ahmadian, Norouzi-Fard, Svensson & Ward 2017/2020).
- Refinements bring this to roughly 5.9 (Cohen-Addad, Esfandiari, Mirrokni & Narayanan 2022). *Flag: the exact constant in the latest improvements may have moved again; check recent STOC/FOCS/SODA proceedings.*
- In general metrics (centres restricted to data points), constant factors are also known, with different constants.

**PTAS regimes.**

- **Fixed k:** (1 + ε)-approximation in time linear in n and exponential in k/ε (Kumar, Sabharwal & Sen 2004/2010), via sampling and the "superset sampling" idea.
- **Fixed d:** local search with ε^{−O(d)} swaps is a PTAS (Cohen-Addad, Klein & Mathieu 2016/2019; Friggstad, Rezapour & Salavatipour 2016/2019).

**Hardness.**

- Euclidean k-means is APX-hard when both k and d are large (Awasthi, Charikar, Krishnaswamy & Sinop 2015), with explicit inapproximability constants just above 1, such as 1.0013 (Lee, Schmidt & Wright 2017).
- Later work raised the constant under stronger hypotheses (Cohen-Addad & Karthik C. S. 2019). *Flag: the constants are small (≈ 1.01–1.07 depending on the assumption) and differ by paper and hypothesis.*

**The gap between ≈ 1.07 and ≈ 5.9 is one of the main open problems in clustering theory.**

## 3. Coresets, sketches and dimension reduction

- **Coresets.** A weighted subset S with cost_S(μ) ∈ (1 ± ε)·cost_X(μ) for *every* centre set μ. Sizes have dropped from exponential in d (Har-Peled & Mazumdar 2004) to sizes independent of n and d (Feldman & Langberg 2011; Feldman, Schmidt & Sohler 2013/2020) and near-optimal Õ(k·ε^{−4})-type bounds (Cohen-Addad, Saulpic & Schwiegelshohn 2021), with nearly matching lower bounds (Cohen-Addad, Larsen, Saulpic & Schwiegelshohn 2022). *Flag: the best exponents of k and ε differ between papers and keep improving.*
- **Dimension reduction.** Projecting onto O(k/ε²) principal directions or random directions preserves the cost of all k-clusterings (Cohen, Elder, Musco, Musco & Persu 2015). Makarychev, Makarychev & Razenshteyn (2019) improved this to O(log(k/ε)/ε²) dimensions, independent of n.
- **Streaming and distributed.** Merge-and-reduce coresets give one-pass algorithms. k-means|| (Bahmani et al. 2012) gives O(log n)-round parallel seeding, and mini-batch methods (Sculley 2010) give online updates.

## 4. Beyond worst case: when does k-means find the truth?

- **Stability and separation.** If every near-optimal clustering is close to the optimal one (Ostrovsky, Rabani, Schulman & Swamy 2006/2012), or if the instance is stable under multiplicative perturbations (Bilu–Linial-style stability), then seeding-plus-Lloyd or simple algorithms provably find near-optimal solutions.
- **Mixture models.** For well-separated Gaussian mixtures, spectral projection followed by Lloyd's algorithm recovers the clusters when the separation is about √k standard deviations, up to log factors (Kumar & Kannan 2010; Awasthi & Sheffet 2012). Lu & Zhou (2016) give mis-clustering rates for Lloyd's algorithm that decay exponentially in the signal-to-noise ratio.
- **Convex relaxations.** The Peng–Wei (2007) SDP relaxation of k-means recovers planted clusters exactly in the stochastic ball model, with "relax, no need to round" guarantees (Awasthi, Bandeira, Charikar, Krishnaswamy, Villar & Ward 2015). Under sub-Gaussian mixtures its error decays exponentially in the separation (Mixon, Villar & Ward 2017; Fei & Chen 2018; Giraud & Verzelen 2019).
- **Smoothed analysis.** Lloyd's algorithm has polynomial smoothed complexity (Arthur, Manthey & Röglin 2011), but the polynomial's degree is large. *A tight smoothed bound is open.*

## 5. Seeding and local search refinements

- k-means++ is Θ(log k)-competitive in expectation. Lower-bound instances show that is tight, even with high probability (Brunsch & Röglin 2013).
- **Greedy k-means++** (sample several candidates per step and keep the best) is the scikit-learn default. Its theoretical guarantee is *worse* in the worst case than plain k-means++ (Bhattacharya, Eube, Röglin & Schmidt 2020). *Flag: recalled; the result concerns specific candidate counts.*
- **Local search after seeding.** O(k log log k) swap steps give an O(1) approximation (Lattanzi & Sohler 2019), with improved constants and step counts by Choo, Grunau, Portmann & Rozhoň (2020).
- **Fast seeding.** MCMC-based AFK-MC² (Bachem et al. 2016) and tree-embedding methods give sublinear-in-nk seeding with provable guarantees.

## 6. k-means inside modern machine learning

- **Vector search.** Inverted-file indexes (IVF) partition the database with k-means, and product quantization learns sub-codebooks with k-means (Jégou, Douze & Schmid 2011). These are the core of FAISS-style billion-scale search (see *k-nearest neighbors*, Level 6).
- **Discrete tokenization.** VQ-VAE (van den Oord, Vinyals & Kavukcuoglu 2017) learns a codebook whose EMA update is a streaming k-means step. HuBERT (Hsu et al. 2021) uses k-means on acoustic features to create pseudo-labels for self-supervised speech pre-training.
- **Deep clustering.**
  - DEC (Xie, Girshick & Farhadi 2016) jointly refines embeddings and soft cluster assignments.
  - DeepCluster (Caron, Bojanowski, Joulin & Douze 2018) alternates k-means on features with training on the resulting pseudo-labels.
  - SwAV (Caron et al. 2020) replaces k-means with online equal-partition (Sinkhorn) assignments to avoid collapse.
  - *Theory explaining when such alternation avoids degenerate solutions is limited.*
- **Data curation.** Clustering embeddings and sampling across clusters is used to balance and deduplicate pre-training corpora. This is an active applied area where k-means is the standard primitive.

## 7. Constrained variants: fairness, privacy, explainability

- **Fair clustering.** Fairlets (Chierichetti, Kumar, Lattanzi & Vassilvitskii 2017) introduced balance constraints for k-center and k-median; extensions to k-means and fair coresets followed (e.g. Schmidt, Schwiegelshohn & Sohler 2019; Bera, Chakrabarty, Flores & Negahbani 2019). Socially fair k-means minimizes the maximum group cost (Ghadiri, Samadi & Vempala 2021; Abbasi, Bhaskara & Venkatasubramanian 2021).
- **Differential privacy.** Private k-means with approximation ratios approaching the best non-private ones plus additive error is achievable (e.g. Ghazi, Kumar & Manurangsi 2020). *Flag: the precise trade-offs depend on the model (central versus local) and the parameters.*
- **Explainable clustering.** A threshold tree with k leaves, so each cluster is described by axis-aligned cuts, costs at most an O(k²) factor for k-means and O(k) for k-medians (Dasgupta, Frost, Moshkovitz & Rashtchian 2020). Subsequent work tightened these to near-optimal polylogarithmic-in-k factors for k-medians and roughly O(k) for k-means. *Flag: exact current bounds are recalled.*

## 8. Open problems

1. **Approximability.** Close the gap between the ≈ 1.07 inapproximability and the ≈ 5.9 approximation for Euclidean k-means. Is there a (1 + ε) algorithm in time exponential in only one of k or d with a polynomial dependence on the other?
2. **Lloyd's complexity.** Find a tight smoothed bound on the number of iterations, and characterize the instances where Lloyd's algorithm converges in O(log n) steps.
3. **Coreset size.** Pin down the optimal dependence on k and ε for Euclidean k-means coresets.
4. **Seeding.** Find the exact approximation constant achievable by k-means++ plus a small number of local-search steps, and whether there's a simple, practical O(1)-approximate seeding in near-linear time.
5. **Choosing k.** Consistent, computationally efficient model selection for k with finite-sample guarantees. The elbow, silhouette and gap heuristics lack such guarantees.
6. **Recovery thresholds.** Exact separation thresholds at which Lloyd's algorithm (not just SDPs) recovers mixtures from a reasonable initialization, in high dimensions.
7. **Deep clustering theory.** When does alternating representation learning and clustering avoid collapse, and what does it converge to?

## 9. References (seminal → modern)

- Steinhaus, H. (1956). *Sur la division des corps matériels en parties.*
- Lloyd, S. (1957 memo; 1982). *Least squares quantization in PCM.* IEEE Trans. Information Theory.
- Forgy, E. (1965). *Cluster analysis of multivariate data: efficiency versus interpretability of classifications.*
- MacQueen, J. (1967). *Some methods for classification and analysis of multivariate observations.*
- Hartigan, J. & Wong, M. (1979). *Algorithm AS 136: a k-means clustering algorithm.*
- Pollard, D. (1981). *Strong consistency of k-means clustering.* Annals of Statistics.
- Selim, S. & Ismail, M. (1984). *K-means-type algorithms: a generalized convergence theorem and characterization of local optimality.*
- Inaba, M., Katoh, N. & Imai, H. (1994). *Applications of weighted Voronoi diagrams and randomization to variance-based k-clustering.*
- Kanungo, T. et al. (2004). *A local search approximation algorithm for k-means clustering.*
- Ding, C. & He, X. (2004). *K-means clustering via principal component analysis.*
- Banerjee, A., Merugu, S., Dhillon, I. & Ghosh, J. (2005). *Clustering with Bregman divergences.* JMLR.
- Arthur, D. & Vassilvitskii, S. (2007). *k-means++: the advantages of careful seeding.*
- Aloise, D., Deshpande, A., Hansen, P. & Popat, P. (2009). *NP-hardness of Euclidean sum-of-squares clustering.*
- Jain, A. K. (2010). *Data clustering: 50 years beyond K-means.*
- Sculley, D. (2010). *Web-scale k-means clustering.*
- Arthur, D., Manthey, B. & Röglin, H. (2011). *Smoothed analysis of the k-means method.* JACM.
- Vattani, A. (2011). *k-means requires exponentially many iterations even in the plane.*
- Feldman, D. & Langberg, M. (2011). *A unified framework for approximating and clustering data.*
- Bahmani, B. et al. (2012). *Scalable k-means++.*
- Awasthi, P., Charikar, M., Krishnaswamy, R. & Sinop, A. K. (2015). *The hardness of approximation of Euclidean k-means.*
- Cohen, M., Elder, S., Musco, C., Musco, C. & Persu, M. (2015). *Dimensionality reduction for k-means clustering and low rank approximation.*
- Lattanzi, S. & Sohler, C. (2019). *A better k-means++ algorithm via local search.*
- Makarychev, K., Makarychev, Y. & Razenshteyn, I. (2019). *Performance of Johnson–Lindenstrauss transform for k-means and k-medians clustering.*
- Ahmadian, S., Norouzi-Fard, A., Svensson, O. & Ward, J. (2020). *Better guarantees for k-means and Euclidean k-median by primal-dual algorithms.* SIAM J. Computing.
- Dasgupta, S., Frost, N., Moshkovitz, M. & Rashtchian, C. (2020). *Explainable k-means and k-medians clustering.*
- Cohen-Addad, V., Saulpic, D. & Schwiegelshohn, C. (2021). *A new coreset framework for clustering.*

## 10. Links to related problems

- **In this registry (machine learning):**
  - *EM for Gaussian mixture models:* the soft, covariance-aware generalization; k-means is its hard-EM, σ → 0 limit, and is the usual GMM initializer.
  - *Hierarchical agglomerative clustering (Ward):* greedy merges on the same objective.
  - *PCA:* the spectral relaxation and the standard preprocessing step.
  - *k-nearest neighbors:* nearest-centroid classification, and k-means-built IVF indexes for neighbor search.
  - *DBSCAN:* density-based, with no k and arbitrary shapes.
  - *t-SNE:* a common way to visualize clusters, which can mislead about cluster sizes and distances.
- **Facility location family:** k-median, k-center, facility location, and capacitated or fair variants.
- **Quantization:** Lloyd–Max scalar quantization, vector quantization, product quantization, centroidal Voronoi tessellations in meshing and numerical PDEs.
- **Spectral methods:** spectral clustering, which runs k-means on eigenvector embeddings, and kernel k-means.

*Uncertainty flags:* approximation and inapproximability constants (§2), coreset exponents (§3), the greedy k-means++ result (§5) and the fairness, privacy and explainability bounds (§7) are recalled and change frequently; check the latest proceedings before quoting them. Dates for papers with both conference and journal versions are given as conference/journal where known.
