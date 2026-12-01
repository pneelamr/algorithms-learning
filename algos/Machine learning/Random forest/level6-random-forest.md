# Random forest — Level 6: Researcher / frontier

> **Example problems:** Credit risk / loan default, Feature-importance ranking, Medical diagnosis  ·  **Type:** Supervised — bagging (parallel ensemble of decision trees)  ·  **Guarantee:** No optimality guarantee; generalization error converges as trees → ∞, bounded by tree strength and correlation (Breiman 2001)
> **Used for:** Robust, low-tuning classification and regression by averaging many decorrelated decision trees
> **Level 6 of 6** — researcher: consistency and rate theory, honest / causal forests and inference, importance estimands, variants, forests vs boosting vs deep learning, open problems, references, related problems. See sibling files for other levels.

---

## 1. Position: the default strong baseline, with theory still catching up

Random forests come out of several converging lines:

- Ho's (1995) "random decision forests" and random subspace method (1998);
- Amit & Geman's (1997) randomized trees for shape recognition;
- Breiman's bagging (1996);
- Dietterich's (2000) randomized C4.5.

Breiman (2001) unified them, added out-of-bag estimation, permutation importance and proximities, and the paper became one of the most cited in machine learning.

Empirically, forests are a strong default for tabular data. In a large benchmark of 179 classifiers on 121 UCI datasets, random forests ranked at or near the top (Fernández-Delgado et al. 2014). On medium-sized tabular benchmarks, tree ensembles still typically beat deep networks (Grinsztajn, Oyallon & Varoquaux 2022), with tuned gradient boosting usually ahead of forests. Theoretically, the algorithm practitioners actually run (bootstrap, CART splits, fully grown trees, m = √p) still lacks a general consistency proof (Biau & Scornet 2016). The research frontier spans:

- statistical theory: consistency, rates, why randomization helps;
- inference and causal estimation;
- trustworthy importance and interpretation;
- algorithmic variants: oblique, online, rotation, extremely randomized;
- the position of forests relative to boosting and tabular deep learning.

## 2. Statistical theory

**Consistency.**

- **Stylized forests.** Purely random forests (Biau, Devroye & Lugosi 2008) and centred forests (Biau 2012), with rates depending on the number of relevant features.
- **Breiman's CART-split forests.** Proven consistent for additive models with subsampling (Scornet, Biau & Vert 2015).
- **High-dimensional, sparse settings.** Chi, Vossler, Fan & Lv (2022) analyse rates for CART-split forests under sparsity-type conditions. *(Conditions are technical; check the paper before relying on specifics.)*
- **CART itself.** Single CART trees are now understood in high-dimensional additive models (Klusowski & Tian 2024), which feeds back into forest analysis.

**Minimax rates.** Mondrian forests, whose splits come from a Mondrian process independent of the labels, achieve minimax-optimal rates for Lipschitz functions, and for C² functions when trees are aggregated (Mourtada, Gaïffas & Scornet 2020). This is one of the cleanest results showing that **averaging itself** improves rates beyond any single tree. Whether greedy CART-split forests attain comparable adaptive rates is open.

**Why does randomization help?**

- Mentch & Zhou (2020) argue that feature subsampling acts as **implicit regularization**. It lowers the forest's effective degrees of freedom, so small m helps most at low signal-to-noise ratio, and it explains why forests sometimes beat bagging and sometimes don't.
- Wyner, Olson, Bleich & Mease (2017) frame forests and AdaBoost as **interpolating** classifiers that are "spiky-smooth": they fit training data exactly, yet the averaging localizes the effect of noisy points.
- Connections to benign overfitting and double descent in tree ensembles are under active study. *(Claims in this area are recent and partly contested.)*

**Forest kernels.** The connection function K_B(x, z) = P_Θ(x and z share a leaf) defines a data-adaptive kernel. Scornet (2016) studies **kernel-based random forests** (KeRF) and their consistency. Forest kernels give similarity measures for clustering, imputation and two-sample tests.

## 3. Inference, uncertainty and causal estimation

- **Honest forests and CLTs.** Wager & Athey (2018) show that honest, subsampled forests are asymptotically Gaussian and centred at the truth, with variance estimated by the infinitesimal jackknife (Wager, Hastie & Efron 2014). Mentch & Hooker (2016) give U-statistic CLTs and hypothesis tests.
- **Causal forests and generalized random forests.** Athey, Tibshirani & Wager (2019) recast forests as adaptive kernels for **local estimating equations**, θ(x) solving Σᵢ αᵢ(x) ψ_θ(Oᵢ) = 0. This yields heterogeneous treatment effects, quantile regression and instrumental-variable estimates with confidence intervals (the `grf` package). Local linear forests (Friedberg et al. 2021) correct the boundary bias of the leaf-average kernel.
- **Distributional targets.** Quantile regression forests (Meinshausen 2006) and distributional random forests (Ćevid et al. 2022) estimate whole conditional distributions. Random survival forests (Ishwaran, Kogalur, Blackstone & Lauer 2008) handle censored outcomes.
- **Conformal prediction.** OOB residuals give near-free split-conformal-style intervals (Johansson et al. 2014). Jackknife+-after-bootstrap (Kim, Xu & Barber 2020) gives distribution-free coverage guarantees for bagged ensembles without refitting.

## 4. Importance and interpretability

- **Debiasing MDI.** MDI's preference for high-cardinality features comes from in-sample split selection. Corrections include using OOB samples to compute impurity decreases (Li, Wang, Basu, Kumbier & Yu 2019) and "actual impurity reduction" (Nembrini, König & Wright 2018).
- **What importance should measure.** Permutation importance extrapolates under dependence (Hooker, Mentch & Zhou 2021). Conditional permutation (Strobl et al. 2008), leave-one-covariate-out (Lei et al. 2018) and knockoff-based schemes target different, well-defined estimands. Choosing the estimand is a modelling decision, not a technicality.
- **Interactions and rules.** Iterative random forests (Basu, Kumbier, Brown & Yu 2018) recover stable high-order interactions in genomics. SIRUS (Bénard, Biau, da Veiga & Scornet 2021) extracts a short, stable rule list from a forest. Born-again tree ensembles (Vidal & Schiffer 2020) compute a single decision tree that reproduces a forest's decision function exactly, at a potentially large size.
- **Feature selection.** Boruta (Kursa & Rudnicki 2010) compares each feature's importance with that of permuted "shadow" copies.
- **Local explanations.** TreeSHAP (Lundberg et al. 2020) gives exact Shapley values for tree ensembles in polynomial time.
- **The counter-position.** Rudin (2019) argues that high-stakes decisions such as credit and medicine should use inherently interpretable models (sparse rules, optimal trees) rather than explained black boxes. The accuracy gap between optimal sparse trees and forests is often small on tabular data, though not always.

## 5. Algorithmic variants

- **Extremely randomized trees** (Geurts, Ernst & Wehenkel 2006): random thresholds and no bootstrap. Often equally accurate and faster.
- **Oblique forests:** Breiman's Forest-RC (random linear combinations), rotation forests (Rodríguez, Kuncheva & Alonso 2006, using PCA on feature subsets per tree), and sparse projection oblique randomer forests (SPORF; Tomita et al. 2020). These help when the decision boundaries are not axis-aligned.
- **Online and streaming:** Mondrian forests (Lakshminarayanan, Roy & Teh 2014) support exact online updates. Adaptive random forests (Gomes et al. 2017) add drift detection for evolving streams.
- **Unsupervised and anomaly detection:** Isolation Forest (Liu, Ting & Zhou 2008) and unsupervised forests via synthetic-contrast classification (Breiman & Cutler's proximity approach).
- **Neural hybrids:** deep neural decision forests (Kontschieder et al. 2015) and cascade "deep forests" (Zhou & Feng 2017). *(Performance claims for these vary across benchmarks.)*
- **Systems:** `ranger` (Wright & Ziegler 2017), histogram-based split finding, GPU training and inference, and compiled tree inference for low latency.

## 6. Forests vs. boosting vs. tabular deep learning

- **Gradient-boosted trees** (next in this list) typically beat forests after tuning on large tabular datasets. Forests remain preferred when tuning budget is limited, when noise is heavy, when OOB estimates or uncertainty are wanted, or when honest inference is the goal.
- **Tabular deep learning:** benchmarks repeatedly find tree ensembles competitive or better on medium-sized tabular data (Shwartz-Ziv & Armon 2022; Grinsztajn et al. 2022). Proposed reasons are irregular target functions, uninformative features and non-rotation-invariant data. Prior-fitted tabular foundation models (TabPFN; Hollmann et al. 2023, 2025) report beating tuned tree ensembles on **small** datasets. *(This comparison is moving quickly and depends on dataset size and benchmark choice.)*

## 7. The family at a glance

```mermaid
flowchart TD
    C["CART trees (Breiman et al. 1984)"] --> BG["Bagging (Breiman 1996)"]
    H["Random subspace / random decision forests (Ho 1995, 1998)"] --> RF["Random forests (Breiman 2001)"]
    AG["Randomized trees (Amit & Geman 1997)"] --> RF
    BG --> RF
    RF --> ET["Extra-Trees (2006)"]
    RF --> OB["Oblique: Forest-RC, rotation forest 2006, SPORF 2020"]
    RF --> QRF["Quantile RF 2006; random survival forests 2008"]
    RF --> HON["Honest / causal forests 2018; GRF 2019"]
    RF --> IF["Isolation Forest 2008"]
    RF --> MF["Mondrian forests 2014: online, minimax rates 2020"]
    RF --> IMP["Importance: MDI bias 2007; conditional 2008; SHAP 2020"]
    C --> GB["Gradient boosting (Friedman 2001): sequential, bias-reducing"]
```

## 8. Open problems

1. **Consistency of the exact algorithm.** Prove (or refute) consistency of Breiman's bootstrap, fully grown, CART-split forest with m < p for general regression functions. Existing proofs need additivity, subsampling or simplified splits.
2. **Adaptive rates for greedy forests.** Do data-dependent CART splits achieve minimax or sparsity-adaptive rates, as Mondrian forests do non-adaptively? What is the precise role of m?
3. **Theory of randomization.** A quantitative account of when feature subsampling beats bagging, linking the degrees-of-freedom view, interpolation and strength–correlation into predictive results.
4. **Inference without honesty.** Honesty sacrifices half the data for splitting. Is valid inference possible for adaptive, non-honest forests, and at what cost?
5. **Importance estimands under dependence.** Which population quantity should forest importance estimate, and how do we get efficient estimators with confidence intervals for it?
6. **Extrapolation and shift.** Leaf averages can't extrapolate. Principled ways to combine forests with parametric trend models, or to detect and handle covariate shift, are only partly developed.
7. **Interpretability frontier.** What is the true accuracy cost of replacing a forest with an optimal sparse tree or rule list, and for which data-generating processes is it near zero?
8. **When do trees beat neural networks?** A predictive (not post-hoc) characterization of the tabular problems where tree ensembles win.

## 9. References (seminal → modern)

- Breiman, L., Friedman, J., Olshen, R. & Stone, C. (1984). *Classification and Regression Trees.*
- Ho, T. K. (1995). *Random decision forests.* ICDAR.
- Breiman, L. (1996). *Bagging predictors.* Machine Learning.
- Breiman, L. (1996b). *Out-of-bag estimation.* Technical report.
- Amit, Y. & Geman, D. (1997). *Shape quantization and recognition with randomized trees.*
- Ho, T. K. (1998). *The random subspace method for constructing decision forests.* IEEE TPAMI.
- Dietterich, T. (2000). *An experimental comparison of three methods for constructing ensembles of decision trees: bagging, boosting, and randomization.*
- Breiman, L. (2001). *Random forests.* Machine Learning 45.
- Liaw, A. & Wiener, M. (2002). *Classification and regression by randomForest.* R News.
- Bühlmann, P. & Yu, B. (2002). *Analyzing bagging.*
- Chen, C., Liaw, A. & Breiman, L. (2004). *Using random forest to learn imbalanced data.* Technical report.
- Lin, Y. & Jeon, Y. (2006). *Random forests and adaptive nearest neighbors.*
- Meinshausen, N. (2006). *Quantile regression forests.*
- Geurts, P., Ernst, D. & Wehenkel, L. (2006). *Extremely randomized trees.*
- Rodríguez, J., Kuncheva, L. & Alonso, C. (2006). *Rotation forest: a new classifier ensemble method.*
- Strobl, C., Boulesteix, A.-L., Zeileis, A. & Hothorn, T. (2007). *Bias in random forest variable importance measures.*
- Strobl, C. et al. (2008). *Conditional variable importance for random forests.*
- Biau, G., Devroye, L. & Lugosi, G. (2008). *Consistency of random forests and other averaging classifiers.*
- Ishwaran, H., Kogalur, U., Blackstone, E. & Lauer, M. (2008). *Random survival forests.*
- Liu, F. T., Ting, K. M. & Zhou, Z.-H. (2008). *Isolation forest.*
- Hastie, T., Tibshirani, R. & Friedman, J. (2009). *The Elements of Statistical Learning*, 2nd ed., ch. 15.
- Kursa, M. & Rudnicki, W. (2010). *Feature selection with the Boruta package.*
- Biau, G. (2012). *Analysis of a random forests model.*
- Louppe, G., Wehenkel, L., Sutera, A. & Geurts, P. (2013). *Understanding variable importances in forests of randomized trees.*
- Fernández-Delgado, M. et al. (2014). *Do we need hundreds of classifiers to solve real world classification problems?*
- Wager, S., Hastie, T. & Efron, B. (2014). *Confidence intervals for random forests: the jackknife and the infinitesimal jackknife.*
- Lakshminarayanan, B., Roy, D. & Teh, Y. W. (2014). *Mondrian forests: efficient online random forests.*
- Johansson, U., Boström, H., Löfström, T. & Linusson, H. (2014). *Regression conformal prediction with random forests.*
- Scornet, E., Biau, G. & Vert, J.-P. (2015). *Consistency of random forests.* Annals of Statistics.
- Kontschieder, P. et al. (2015). *Deep neural decision forests.*
- Biau, G. & Scornet, E. (2016). *A random forest guided tour.* TEST.
- Mentch, L. & Hooker, G. (2016). *Quantifying uncertainty in random forests via confidence intervals and hypothesis tests.*
- Scornet, E. (2016). *Random forests and kernel methods.*
- Wright, M. & Ziegler, A. (2017). *ranger: a fast implementation of random forests for high dimensional data in C++ and R.*
- Wyner, A., Olson, M., Bleich, J. & Mease, D. (2017). *Explaining the success of AdaBoost and random forests as interpolating classifiers.*
- Gomes, H. M. et al. (2017). *Adaptive random forests for evolving data stream classification.*
- Zhou, Z.-H. & Feng, J. (2017). *Deep forest.*
- Wager, S. & Athey, S. (2018). *Estimation and inference of heterogeneous treatment effects using random forests.* JASA.
- Basu, S., Kumbier, K., Brown, J. & Yu, B. (2018). *Iterative random forests to discover predictive and stable high-order interactions.*
- Nembrini, S., König, I. & Wright, M. (2018). *The revival of the Gini importance?*
- Lei, J. et al. (2018). *Distribution-free predictive inference for regression.*
- Athey, S., Tibshirani, J. & Wager, S. (2019). *Generalized random forests.* Annals of Statistics.
- Li, X., Wang, Y., Basu, S., Kumbier, K. & Yu, B. (2019). *A debiased MDI feature importance measure for random forests.*
- Rudin, C. (2019). *Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead.*
- Mentch, L. & Zhou, S. (2020). *Randomization as regularization: a degrees of freedom explanation for random forest success.*
- Mourtada, J., Gaïffas, S. & Scornet, E. (2020). *Minimax optimal rates for Mondrian trees and forests.*
- Tomita, T. et al. (2020). *Sparse projection oblique randomer forests.*
- Lundberg, S. et al. (2020). *From local explanations to global understanding with explainable AI for trees.*
- Kim, B., Xu, C. & Barber, R. F. (2020). *Predictive inference is free with the jackknife+-after-bootstrap.*
- Vidal, T. & Schiffer, M. (2020). *Born-again tree ensembles.*
- Bénard, C., Biau, G., da Veiga, S. & Scornet, E. (2021). *SIRUS: stable and interpretable rule set for classification.*
- Hooker, G., Mentch, L. & Zhou, S. (2021). *Unrestricted permutation forces extrapolation.*
- Friedberg, R., Tibshirani, J., Athey, S. & Wager, S. (2021). *Local linear forests.*
- Ćevid, D., Michel, L., Näf, J., Bühlmann, P. & Meinshausen, N. (2022). *Distributional random forests.*
- Chi, C.-M., Vossler, P., Fan, Y. & Lv, J. (2022). *Asymptotic properties of high-dimensional random forests.*
- Grinsztajn, L., Oyallon, E. & Varoquaux, G. (2022). *Why do tree-based models still outperform deep learning on typical tabular data?*
- Shwartz-Ziv, R. & Armon, A. (2022). *Tabular data: deep learning is not all you need.*
- Hollmann, N. et al. (2023). *TabPFN: a transformer that solves small tabular classification problems in a second.* ICLR; and (2025) *Accurate predictions on small data with a tabular foundation model.* Nature.
- Klusowski, J. & Tian, P. (2024). *Large scale prediction with decision trees.* JASA.

## 10. Links to related problems

- **In this registry (machine learning):**
  - *Decision trees (CART):* the base learner. Forests fix its instability at the cost of readability.
  - *AdaBoost* and *Gradient boosting:* sequential tree ensembles that reduce bias, where forests reduce variance. Wyner et al. analyse forests and AdaBoost side by side as interpolators.
  - *k-nearest neighbors:* forests are adaptive potential-nearest-neighbour estimators (Lin & Jeon 2006).
  - *Support vector machines:* forest kernels (KeRF) connect forests to kernel methods.
  - *Principal component analysis:* rotation forests apply PCA to random feature subsets per tree.
  - *Isolation Forest:* the unsupervised, anomaly-scoring descendant.
  - *Logistic regression:* the interpretable baseline, and the usual calibration reference for forest vote shares.
- **Statistics:** U-statistics, the jackknife, conformal prediction, semiparametric and causal estimation, local likelihood.
- **Credit scoring practice:** scorecards (logistic regression on binned features) remain the regulatory norm in many settings. Forests and boosting are used with explanation layers, which links to the interpretability debate (§4).

*Uncertainty flags:* the high-dimensional rate results (Chi et al. 2022) and the double-descent/benign-overfitting connections are summarized at a high level and may not capture their exact conditions. Deep-forest and tabular-foundation-model performance claims are benchmark-dependent and changing quickly. The "near the top" benchmark ranking (Fernández-Delgado et al. 2014) has been critiqued for evaluation details. I cite no library versions here beyond those verified at Level 4.
