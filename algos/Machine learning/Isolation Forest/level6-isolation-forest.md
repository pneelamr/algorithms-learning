# Isolation Forest — Level 6: Researcher / frontier

> **Example problems:** Credit-card fraud detection, Network intrusion detection, Sensor fault detection  ·  **Type:** Unsupervised — anomaly detection (tree ensemble)  ·  **Guarantee:** No formal accuracy guarantee; score from expected path length normalized by c(ψ); O(t·ψ log ψ) training, independent of n
> **Used for:** Unsupervised anomaly detection by how quickly random splits isolate a point
> **Level 6 of 6** — researcher: split-rule and mechanism variants, streaming, theory, explanation and feedback, calibration, open problems, references, related problems. See sibling files for other levels.

---

## 1. Position: a strong default with thin theory

Isolation Forest (Liu, Ting & Zhou 2008; journal version 2012) introduced the **isolation principle**: score a point by how easily random partitioning separates it, with no distance, density or model of normal data. Three things made it a default baseline:

- sublinear training cost, O(tψ log ψ);
- invariance to per-feature affine rescaling;
- competitive accuracy.

Large benchmarks keep it in that role. ADBench (Han, Hu, Huang, Jiang & Zhao 2022: 30 algorithms, 57 tabular datasets) finds **no unsupervised method that wins across datasets**, and iForest remains among the standard strong baselines. *(Exact rankings vary by dataset family and metric; check the paper before quoting a rank.)*

Its theory is much thinner than its use. The normalizer c(n) comes from random binary search trees. Beyond that, the results are an exact 1D identity, bounds for extreme points and Monte Carlo error control (all Level 5). There is no accepted characterization of *what population quantity* the score estimates in d dimensions. Research has moved along five axes: the split rule, the isolation mechanism, streaming, representations, and theory or explanation.

```mermaid
flowchart TD
    A["iForest (2008): axis-parallel random cuts, depth as score"] --> B["Split rule"]
    A --> C["Isolation mechanism"]
    A --> D["Streaming"]
    A --> E["Representation"]
    A --> F["Theory, explanation, calibration"]
    B --> B1["SCiForest (2010): random hyperplanes + split criterion"]
    B --> B2["Extended IF (TKDE 2021): random-slope hyperplanes"]
    B --> B3["PIDForest (2019): sparsity-seeking splits"]
    C --> C1["iNNE (2018): nearest-neighbour hyperspheres"]
    C --> C2["Isolation kernels: similarity from random partitions"]
    D --> D1["HS-Trees (2011)"]
    D --> D2["RRCF (2016): range-weighted cuts, insert and delete"]
    D --> D3["Online iForest (ICML 2024)"]
    E --> E1["Deep IF (TKDE 2023): random neural representations"]
    E --> E2["Functional IF (2019): curves"]
    F --> F1["GIF (2020): path length as a crude mixture coefficient"]
    F --> F2["DIFFI (2023): depth-based feature importance"]
    F --> F3["Conformal p-values for outlier testing"]
```

## 2. Changing the split rule

Level 5 identified three structural blind spots:

- **axis-parallel artefacts**, including "ghost" regions and blindness to anomalies in holes;
- **dilution** of the score by irrelevant features;
- **clustered anomalies** that mask one another.

Each variant below targets some of them.

- **SCiForest** (Liu, Ting & Zhou 2010) aims at *clustered* anomalies, dense groups that sit close to normal data. It splits on random hyperplanes over a few features and picks among candidate hyperplanes with a dispersion-reduction criterion. It keeps iForest's ability to find scattered anomalies. *(The exact criterion, "Sdgain", is from memory of the paper.)*
- **Extended Isolation Forest (EIF)** (Hariri, Carrasco Kind & Brunner; arXiv 2018, IEEE TKDE 2021) cuts with hyperplanes of random slope. An "extension level" interpolates from axis-parallel cuts (standard iForest) to fully oblique ones. It removes the banded artefacts in score maps, and the authors report no appreciable difference in convergence or compute time.
- **PIDForest** (Gopalan, Sharan & Wieder, NeurIPS 2019) defines **partial identification**: an anomaly can be told apart from most points by a few attribute values. Its PIDScore is the *minimum density over all subcubes containing the point*. Trees choose splits that seek sparse boxes instead of cutting at random. As a by-product, each flag comes with an explanation: the features and ranges that are rare in the data.
- **Implementations** such as the `isotree` library combine several of these choices: oblique splits, pooled-gain split selection and density-style scoring. *(Feature details are version-dependent and not verified here.)*

## 3. Other isolation mechanisms

- **iNNE** (Bandaragoda, Ting, Albrecht, Liu, Zhu & Wells, *Computational Intelligence* 2018) replaces trees with **hyperspheres**. Each sampled point gets a ball whose radius is the distance to its nearest neighbour in the sample; a query is scored by the relative size of the smallest ball that covers it. This addresses local anomalies, multimodal data and axis-parallel bias, in linear time and constant space.
- **Mass estimation** (Ting, Zhou, Liu & Tan, ~2010; journal 2013) recasts isolation-style partitioning as estimating *mass*, a count of points in random regions, rather than density. Mass is the conceptual basis for "short path ⇔ low local mass". *(Venue and year details from memory.)*
- **Isolation kernels** (Ting, Zhu & Zhou, KDD 2018) define a data-dependent similarity: two points are similar if random partitions built on data samples tend to put them in the same cell. The *Isolation Distributional Kernel* (Ting, Xu, Washio & Zhou, KDD 2020) lifts this to compare distributions, which enables group-anomaly detection. *(Both from memory; not re-verified here.)*

## 4. Streaming and drift

- **Half-Space Trees** (Tan, Ting & Liu, IJCAI 2011) build random, data-independent half-space splits over the feature ranges and score streaming data by mass in reference windows.
- **Robust Random Cut Forest (RRCF)** (Guha, Mishra, Roy & Schrijvers, ICML 2016):
  - **Range-weighted cuts:** the cut dimension is drawn with probability proportional to its *range*, the Mondrian-process rule. This makes trees reasonably robust to irrelevant low-range features.
  - **Exact updates:** trees support exact insertion and deletion, so a tree updated on a sliding window has the same distribution as one rebuilt from scratch.
  - **Score:** *displacement*, the change in total tree complexity when the point is removed, extended to *collusive displacement* (CoDisp), which accounts for groups of masking points.
  - **Deployment:** RRCF is deployed in AWS analytics services. A Python implementation is the `rrcf` package.
- **Sliding-window retraining** (e.g. iForestASD, Ding & Fei 2013) simply refits on recent windows when a drift test fires. *(Citation details from memory.)*
- **Online Isolation Forest** (Leveni, Weigert Cassales, Pfahringer, Bifet & Boracchi, ICML 2024) updates its trees incrementally rather than retraining periodically. It is reported on par with online alternatives and close to periodically retrained offline detectors.

## 5. Representations: making isolation see more

- **Deep Isolation Forest** (Xu, Pang, Wang & Wang, IEEE TKDE 2023) maps data through many **randomly initialized** neural networks and runs axis-parallel isolation in each random representation. This yields effectively nonlinear partitions, catches "hard" anomalies hidden in nonlinear subspaces, and removes iForest's artefact regions. The authors report gains on tabular, graph and time-series data.
- **Functional Isolation Forest** (Staerman, Mozharovskyi, Clémençon & d'Alché-Buc, ACML 2019) isolates curves by projecting them onto randomly drawn dictionary functions and cutting the projections. *(Venue from memory.)*
- **Feature engineering beats split rules in practice.** In card fraud, per-cardholder aggregates (spend in the last hour or day, distance from usual merchants) usually matter more than the detector. Aggregation is standard in the fraud literature; Whitrow et al. (2009) is a commonly cited example. *(Citation from memory.)*

## 6. Theory frontier

- **What path length estimates.** Buschjäger, Honysz & Morik (DSAA 2020; journal version *Randomized outlier detection with trees*, IJDSA 2020) argue that isolation-based methods implicitly fit a **mixture of distributions**, with average path length as a *crude approximation of the mixture coefficient*. Their **Generalized Isolation Forest (GIF)** estimates those coefficients directly. The analysis frames iForest as a (rough) density-type estimator, not a distribution-free principle.
- **The ψ → ∞ limit is subtle.** By the Level 5 identity, a 1D uniform null gives boundary scores → 2^{−1/2} and interior scores → slightly below 0.5. In general, h̄_ψ(x) − c(ψ) seems to converge to a functional that mixes local log-density with global geometry (gap structure out to the range ends). *(This is a derivation sketch from the 1D identity, not a published theorem.)*
- **Data depth.** Isolation scores order points from "central" to "outlying" much like a statistical depth function. Follow-up work on functional and multivariate data studies isolation-based depths and their properties. *(Which depth axioms hold, such as affine invariance, monotonicity along rays and vanishing at infinity, is only partly settled; iForest's saturation beyond the bounding box, Level 5 §8, violates "vanishing at infinity".)*
- **No free lunch.** Without labels, "anomaly" is a modelling choice, not a fixed target. ADBench's finding of no universal winner fits that view, and so do the many complementary detectors: kNN distance, LOF, one-class SVM, LODA, COPOD/ECOD, Deep SVDD.

## 7. Explanation, feedback and calibration

- **Explanations.**
  - **DIFFI** (Carletti, Terzi & Susto; arXiv 2020, *Engineering Applications of AI* 2023) gives global and local feature importance from how splits at shallow depths isolate anomalies versus inliers. It reports SHAP-level quality at far lower cost.
  - **SHAP's TreeExplainer** can also be applied to scikit-learn's `IsolationForest`. *(Support details are version-dependent.)*
- **Analyst feedback.** Active anomaly discovery reweights an iForest's leaves, or nodes, from analyst labels, so each review improves the next batch (Das et al. 2016–2017; Siddiqui et al. KDD 2018). *(Author lists and venues from memory.)* ADBench reports that a small fraction of labelled anomalies lets semi-supervised methods beat the best unsupervised ones. *(Magnitude from memory.)* This matches fraud practice: once labels accumulate, unsupervised scores become features for a supervised model.
- **Calibration.** Level 5 showed that s > 0.5 is not a test. **Conformal outlier detection** turns any score into valid p-values using a held-out set of clean calibration points, and multiple-testing control then gives an FDR guarantee over a batch of flags (Bates, Candès, Lei, Romano & Sesia, *Annals of Statistics* 2023). The guarantee needs the calibration data to be exchangeable with the test inliers, which drift breaks in fraud.

## 8. Fraud-specific realities

- **Labels arrive late and partially.** Chargebacks take weeks, and only investigated transactions are labelled, so labels are both delayed and selection-biased. Dal Pozzolo, Boracchi, Caelen, Alippi & Bontempi (2018) model this "verification latency" and the resulting drift. *(Venue: IEEE TNNLS, from memory.)*
- **Adversaries adapt.** iForest assumes anomalies are "few and different". An adaptive fraudster attacks exactly that assumption with low-amount purchases at ordinary hours, as in Level 3's $29 example, which scored lowest of all. Robustness of unsupervised detectors to adaptive camouflage is largely unstudied.
- **The benchmark dataset** (Dal Pozzolo et al. 2015; 492 frauds in 284,807 transactions) has PCA-transformed features. Results on it say little about feature engineering, which dominates in deployment.

## 9. Open problems

1. **The population target.** What does h̄_ψ(x) − c(ψ) converge to in d dimensions? Under which densities does the score rank points by density, or recover level sets, so that top-k detection is consistent?
2. **Calibration without clean data.** We have conformal guarantees when clean calibration data exist. What can be guaranteed when the training data are contaminated at an unknown rate, or drift?
3. **High dimension and irrelevant features.** Level 5 showed scores dilute roughly in proportion to d over the number of informative features. Can split choices be adapted to the data without labels, without losing O(ψ log ψ) cost or inviting masking?
4. **Holes and local anomalies.** Which cheap partitioning schemes provably detect anomalies inside the data's convex hull or next to dense clusters, as iNNE and oblique splits attempt? What do they lose on scattered anomalies?
5. **Streaming under drift.** Online iForest and RRCF are empirically strong. Bounds on detection delay and false-alarm rate under specified drift models are missing.
6. **Mixed and structured data.** We lack principled isolation for categorical, set-valued, text, graph and sequence features, beyond encoding them as numbers.
7. **Faithful explanations.** DIFFI, SHAP and PIDForest's boxes can disagree. What makes an explanation of an isolation score *correct*?
8. **Adversarial robustness.** What is the cost to an attacker of lowering a target's score below the review threshold, and can randomized partitioning certify any robustness?
9. **Evaluation validity.** Benchmarks often build anomalies from down-sampled classes. How well rankings on those transfer to semantic anomalies, such as new fraud patterns, is unclear.

## 10. References (seminal → modern)

- Breunig, M., Kriegel, H.-P., Ng, R. & Sander, J. (2000). *LOF: identifying density-based local outliers.* SIGMOD.
- Ramaswamy, S., Rastogi, R. & Shim, K. (2000). *Efficient algorithms for mining outliers from large data sets.* SIGMOD.
- Schölkopf, B., Platt, J., Shawe-Taylor, J., Smola, A. & Williamson, R. (2001). *Estimating the support of a high-dimensional distribution.* Neural Computation. (One-class SVM.)
- Liu, F. T., Ting, K. M. & Zhou, Z.-H. (2008). *Isolation Forest.* ICDM.
- Roy, D. & Teh, Y. W. (2008). *The Mondrian process.* NIPS.
- Chandola, V., Banerjee, A. & Kumar, V. (2009). *Anomaly detection: a survey.* ACM Computing Surveys.
- Liu, F. T., Ting, K. M. & Zhou, Z.-H. (2010). *On detecting clustered anomalies using SCiForest.* ECML PKDD.
- Tan, S. C., Ting, K. M. & Liu, F. T. (2011). *Fast anomaly detection for streaming data.* IJCAI. (Half-Space Trees.)
- Liu, F. T., Ting, K. M. & Zhou, Z.-H. (2012). *Isolation-based anomaly detection.* ACM TKDD 6(1).
- Ting, K. M., Zhou, G.-T., Liu, F. T. & Tan, S. C. (2013). *Mass estimation.* Machine Learning. *(Details from memory.)*
- Dal Pozzolo, A., Caelen, O., Johnson, R. & Bontempi, G. (2015). *Calibrating probability with undersampling for unbalanced classification.* (Source of the card-fraud dataset.)
- Emmott, A., Das, S., Dietterich, T., Fern, A. & Wong, W.-K. (2015). *Systematic construction of anomaly detection benchmarks from real data.* arXiv:1503.01158.
- Guha, S., Mishra, N., Roy, G. & Schrijvers, O. (2016). *Robust random cut forest based anomaly detection on streams.* ICML.
- Pevný, T. (2016). *Loda: lightweight on-line detector of anomalies.* Machine Learning.
- Bandaragoda, T. R., Ting, K. M., Albrecht, D., Liu, F. T., Zhu, Y. & Wells, J. R. (2018). *Isolation-based anomaly detection using nearest-neighbor ensembles.* Computational Intelligence 34(4).
- Ting, K. M., Zhu, Y. & Zhou, Z.-H. (2018). *Isolation kernel and its effect on SVM.* KDD. *(From memory.)*
- Ruff, L. et al. (2018). *Deep one-class classification.* ICML. (Deep SVDD.)
- Gopalan, P., Sharan, V. & Wieder, U. (2019). *PIDForest: anomaly detection via partial identification.* NeurIPS.
- Staerman, G., Mozharovskyi, P., Clémençon, S. & d'Alché-Buc, F. (2019). *Functional Isolation Forest.* ACML. *(Venue from memory.)*
- Buschjäger, S., Honysz, P.-J. & Morik, K. (2020). *Generalized Isolation Forest: some theory and more applications.* DSAA; *Randomized outlier detection with trees*, IJDSA.
- Hariri, S., Carrasco Kind, M. & Brunner, R. J. (2021). *Extended Isolation Forest.* IEEE TKDE 33(4). (arXiv 2018.)
- Han, S., Hu, X., Huang, H., Jiang, M. & Zhao, Y. (2022). *ADBench: anomaly detection benchmark.* NeurIPS Datasets & Benchmarks.
- Li, Z., Zhao, Y. et al. (2022). *ECOD: unsupervised outlier detection using empirical cumulative distribution functions.* IEEE TKDE.
- Bates, S., Candès, E., Lei, L., Romano, Y. & Sesia, M. (2023). *Testing for outliers with conformal p-values.* Annals of Statistics.
- Carletti, M., Terzi, M. & Susto, G. A. (2023). *Interpretable anomaly detection with DIFFI: depth-based feature importance of Isolation Forest.* Engineering Applications of AI 119.
- Xu, H., Pang, G., Wang, Y. & Wang, Y. (2023). *Deep isolation forest for anomaly detection.* IEEE TKDE 35(12).
- Leveni, F., Weigert Cassales, G., Pfahringer, B., Bifet, A. & Boracchi, G. (2024). *Online Isolation Forest.* ICML.
- *Anomaly detection based on isolation mechanisms: a survey* (2024). arXiv:2403.10802.

**Software.**

- scikit-learn `IsolationForest`: since 0.18, September 2016.
- `eif`: the EIF authors' package.
- `rrcf`: Robust Random Cut Forest.
- `inne`: iNNE.
- `isotree`: many variants.
- PyOD: a unified API over dozens of detectors.

## 11. Links to related problems

- **In this registry (machine learning):**
  - *Decision trees (CART)* and *Random forest:* the recursive-partitioning and randomized-ensemble machinery, minus labels and split criteria. Random-forest *proximities* give another outlier measure.
  - *k-nearest neighbors:* kNN-distance and LOF are the distance and density alternatives, slower but better at local anomalies.
  - *DBSCAN:* noise points as a by-product of density clustering.
  - *EM for Gaussian mixture models:* likelihood-based scores, and the mixture view behind GIF.
  - *Principal component analysis:* reconstruction-error scores that catch anomalies breaking *correlations*, which axis-parallel iForest misses.
  - *Support vector machines:* the one-class SVM boundary method; isolation kernels plug into SVMs.
  - *Gradient boosting:* the supervised successor once fraud labels exist, often with isolation scores as features.
  - *t-SNE:* visual triage of flagged points.
  - *k-means:* distance to the nearest centroid as a crude score.
- **Combinatorial and algorithmic roots:** random binary search trees and randomized quicksort (c(n)), random projection trees, the Mondrian process, k-d trees.
- **Statistics:** data depth (Tukey and successors), extreme-value theory for thresholds, conformal inference, change-point and drift detection for streams.

*Uncertainty flags:*

- Items marked "from memory" were not re-checked against the papers.
- ADBench's per-method rankings are not quoted, on purpose.
- The ψ → ∞ remark in §6 is a derivation sketch, not a published result.
- The scikit-learn version is verified against its API notes and release notes. Other libraries' feature lists are not version-pinned.
