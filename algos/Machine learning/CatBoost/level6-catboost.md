# CatBoost — Level 6: Researcher / frontier

> **Example problems:** Customer churn prediction with categorical features, Search ranking, Demand forecasting  ·  **Type:** Supervised — gradient-boosted decision trees (ordered boosting, categorical features)  ·  **Guarantee:** Stagewise greedy boosting, no global optimum; ordered boosting and ordered target statistics remove the prediction shift of plain target encoding (Prokhorenkova et al. 2018); symmetric (oblivious) trees predict in O(depth)
> **Used for:** Gradient boosting that handles categorical features natively without target leakage
> **Level 6 of 6** — researcher: leakage-free estimation as a principle, categorical encoding research, oblivious-tree lineage, uncertainty and Bayesian views of boosting, GBDTs vs tabular deep learning and foundation models, open problems, references, related problems. See sibling files for other levels.

---

## 1. Position

CatBoost is one of the three dominant gradient-boosted decision tree (GBDT) libraries, with XGBoost (Chen & Guestrin 2016) and LightGBM (Ke et al. 2017). Its distinctive research contribution is conceptual rather than computational. It named and formalized **prediction shift**, a target leakage present in standard GBDT implementations, and gave a single remedy (the ordering principle) for both categorical encoding and gradient estimation. The library also popularized **oblivious trees** as the default base learner outside Yandex's earlier internal systems.

**Map of the field.**

```mermaid
flowchart TD
    GB["Gradient boosting: Friedman 2001, stochastic GB 2002"] --> XGB["XGBoost 2016: second-order, regularized"]
    GB --> LGB["LightGBM 2017: histograms, GOSS, EFB"]
    GB --> CB["CatBoost 2017–18: ordered TS, ordered boosting, oblivious trees"]
    TE["Target encoding: Micci-Barreca 2001"] --> CB
    OBL["Oblivious trees / decision tables: Langley–Sage 1994, Kohavi–Li 1995"] --> CB
    CB --> MVS["Minimal variance sampling 2019"]
    CB --> UNC["Uncertainty: SGLB, virtual ensembles 2021"]
    OBL --> NODE["NODE 2020: differentiable oblivious ensembles"]
    CB --> BENCH["Tabular benchmarks: GBDT vs deep learning (2021–23)"]
    BENCH --> PFN["Tabular foundation models: TabPFN (2023, 2025)"]
    TE --> CF["Cross-fitted target encoding: sklearn TargetEncoder (2023)"]
```

## 2. Leakage-free estimation as a general principle

The ordering principle belongs to a family of "honest" estimators that never let a data point influence a quantity used to evaluate or train on that same point:

- **Prequential evaluation** (Dawid 1984) and online-to-batch conversion: predict each point from its past.
- **Stacking** (Wolpert 1992): out-of-fold base-model predictions as meta-features.
- **Honest trees** (Athey & Imbens 2016; Wager & Athey 2018): one subsample chooses splits and another estimates leaf values, giving valid inference for causal forests.
- **Cross-fitting** in double/debiased ML (Chernozhukov et al. 2018): nuisance functions for a row come from folds excluding it.

CatBoost's twist is to apply honesty **inside an iterative fit** at an O(s) overhead, with a theorem showing that a Θ(1/n) bias is removed in a toy model (Prokhorenkova et al. 2018, Thm. 1).

**What the theory does not yet give:**

- a general characterization of prediction-shift bias for deep trees, many iterations and general losses;
- a variance analysis of ordered estimates, whose early-position noise is the price of unbiasedness;
- a statement of when the bias–variance trade favours Ordered over Plain mode. The library's CPU default of Plain suggests that at scale it usually doesn't *(interpretation, not a documented rationale)*.

## 3. Categorical encoding research

- **Smoothed target encoding.** Micci-Barreca (2001) introduced empirical-Bayes shrinkage of category means toward the prior, essentially CatBoost's (sum + a·p)/(count + a).
- **Regularized and cross-fitted encodings.** Pargent, Pfisterer, Thomas & Bischl (2022) benchmarked encoders for high-cardinality features. Regularized target encoding (cross-fitting plus smoothing) performed best overall in their study. scikit-learn added `TargetEncoder` with internal cross-fitting in release 1.3 (June 2023).
- **String-similarity encodings.** Cerda, Varoquaux & Kégl (2018) proposed similarity encoding, and Cerda & Varoquaux (2022) min-hash and Gamma-Poisson factorization encoders for "dirty" categories, where variants like "Sr. Engineer" and "Senior Engineer" should share information. TS-based encoders treat them as unrelated.
- **Learned embeddings.** Entity embeddings (Guo & Berkhahn 2016) learn a vector per category inside a neural net. They transfer to GBDTs as features, but leakage control is then the user's problem.
- **Open:** optimal encoding under distribution shift (new categories, drifting rates); principled combination search (CatBoost's greedy concatenation is a heuristic with no optimality guarantee); and interaction of TS noise with split selection, where noisy encodings can win splits by chance.

## 4. Oblivious trees: lineage and descendants

- **Early work.** Oblivious decision trees and graphs were studied by Langley & Sage (1994) and by Kohavi & Li (1995), and decision tables by Kohavi (1995).
- **In ranking.** Oblivious trees appear in learning-to-rank systems, e.g. Gulin, Kuralenok & Pavlov (2011, YetiRank, Yahoo! LTR challenge) and Ferov & Modrý (2016, LambdaMART with oblivious trees). Yandex's earlier MatrixNet is widely reported to have used them *[secondary sources; no primary paper]*.
- **Boosted decision tables.** Lou & Obukhov (2017) emphasize scoring efficiency.
- **Differentiable versions.** NODE (Popov, Morozov & Babenko 2020) replaces hard splits with entmax-relaxed oblivious trees trained end-to-end, one of the first deep tabular models competitive with GBDTs on some benchmarks.
- **Theory gap.** Generalization bounds that exploit the oblivious constraint, which gives far fewer structures (Level 5 §5), are not well developed. Most GBDT theory treats generic trees.

## 5. Uncertainty and Bayesian views of boosting (Yandex research line)

- **SGLB** (Ustimenko & Prokhorenkova 2021): stochastic gradient Langevin boosting. Adding calibrated noise turns boosting into a sampler with a convergence result for a regularized objective; the paper reports global-convergence properties even for multimodal losses *[check the exact assumptions]*. Exposed as `langevin=True`.
- **Ensembles and virtual ensembles** (Malinin, Prokhorenkova & Ustimenko 2021): separate knowledge and data uncertainty in GBDTs, with a cheap "virtual ensemble" built from slices of a single SGLB model.
- **GBDT as Gaussian-process inference** (Ustimenko, Beliakov & Prokhorenkova 2023): a kernel view of a randomized boosting variant, with posterior sampling *[recent; scope of the equivalence is specific to their randomized setup]*.
- **Minimal variance sampling** (Ibragimov & Gusev 2019): row sampling that minimizes the variance of the split-score estimate; CatBoost's `MVS` bootstrap type.

## 6. GBDTs vs tabular deep learning and foundation models

- **Benchmarks through 2023.**
  - Gorishniy et al. (2021) found that no deep architecture universally beat tuned GBDTs; FT-Transformer and ResNet baselines were competitive.
  - Shwartz-Ziv & Armon (2022) reported that XGBoost beat the then-new deep tabular models on datasets not chosen by the models' authors.
  - Grinsztajn, Oyallon & Varoquaux (2022) attributed tree models' edge on medium-sized data (around 10k rows) to irregular target functions and uninformative features.
  - McElfresh et al. (2023) found the GBDT-vs-NN gap often smaller than hyperparameter tuning effects, with GBDTs better on irregular, skewed or heavy-tailed data.
  - CatBoost is frequently among the strongest *default* (untuned) baselines in these studies *[setting-dependent]*.
- **Tabular foundation models.** TabPFN (Hollmann, Müller, Eggensperger & Hutter 2023) is a transformer pre-trained on synthetic data that does in-context prediction. It was initially limited to about 1 000 rows. TabPFN v2 (Hollmann et al. 2025, *Nature*) extends it to about 10 000 rows and reports beating tuned GBDT baselines, including CatBoost, in that regime *[the authors' claims; independent replications vary by benchmark]*. Whether such models displace GBDTs at larger n, or with high-cardinality categoricals, is open.
- **Modern MLPs and ensembles.** RealMLP (Holzmüller et al. 2024) and TabM (Gorishniy et al. 2025) narrow the gap with careful defaults *[recent]*.

## 7. Open problems

1. **Theory of prediction shift beyond the toy model.** What is the bias for depth-d trees, T iterations, shrinkage α and general convex losses, and how does it scale with n, T and tree capacity?
2. **Bias–variance of ordering.** What are the optimal number and use of permutations, and are there alternatives (cross-fitted supporting models, analytic leave-one-out corrections) with the same bias removal and lower variance?
3. **Categorical features at scale.** Leakage-free encodings for streaming data with drifting category frequencies and new categories, and for hierarchical categories (city → region → country).
4. **Feature-combination search.** Greedy concatenation is myopic. Can one get guarantees for interaction discovery among categorical features, given the combinatorial explosion?
5. **Calibration and uncertainty.** SGLB and virtual ensembles exist; their reliability under distribution shift, and their cost-quality trade-off against conformal methods, are under-studied.
6. **GBDTs and foundation models.** Can in-context tabular models handle millions of rows and thousands of categories? Should GBDTs be distilled into them or combined with them?
7. **Fairness and leakage in temporal settings.** `has_time` handles order, but leakage through group structure (the same customer in many rows) needs group-aware permutations or cross-fitting, and principled tooling is thin.

## 8. References (seminal → modern)

- Friedman, J. (2001). *Greedy function approximation: a gradient boosting machine.*
- Friedman, J. (2002). *Stochastic gradient boosting.*
- Micci-Barreca, D. (2001). *A preprocessing scheme for high-cardinality categorical attributes in classification and prediction problems.*
- Dawid, A. P. (1984). *Present position and potential developments: some personal views. Statistical theory: the prequential approach.*
- Wolpert, D. (1992). *Stacked generalization.*
- Langley, P. & Sage, S. (1994). *Oblivious decision trees and abstract cases.*
- Kohavi, R. & Li, C.-H. (1995). *Oblivious decision trees, graphs, and top-down pruning.*
- Breiman, L. (2001). *Using iterated bagging to debias regressions.*
- Gulin, A., Kuralenok, I. & Pavlov, D. (2011). *Winning the transfer learning track of Yahoo!'s learning to rank challenge with YetiRank.*
- Chen, T. & Guestrin, C. (2016). *XGBoost: a scalable tree boosting system.*
- Ke, G. et al. (2017). *LightGBM: a highly efficient gradient boosting decision tree.*
- Lou, Y. & Obukhov, M. (2017). *BDT: gradient boosted decision tables for high accuracy and scoring efficiency.*
- Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V. & Gulin, A. (2018). *CatBoost: unbiased boosting with categorical features.* NeurIPS.
- Dorogush, A. V., Ershov, V. & Gulin, A. (2018). *CatBoost: gradient boosting with categorical features support.*
- Chernozhukov, V. et al. (2018). *Double/debiased machine learning for treatment and structural parameters.*
- Wager, S. & Athey, S. (2018). *Estimation and inference of heterogeneous treatment effects using random forests.*
- Cerda, P., Varoquaux, G. & Kégl, B. (2018). *Similarity encoding for learning with dirty categorical variables.*
- Ibragimov, B. & Gusev, G. (2019). *Minimal variance sampling in stochastic gradient boosting.*
- Popov, S., Morozov, S. & Babenko, A. (2020). *Neural oblivious decision ensembles for deep learning on tabular data.*
- Ustimenko, A. & Prokhorenkova, L. (2021). *SGLB: stochastic gradient Langevin boosting.*
- Malinin, A., Prokhorenkova, L. & Ustimenko, A. (2021). *Uncertainty in gradient boosting via ensembles.*
- Gorishniy, Y., Rubachev, I., Khrulkov, V. & Babenko, A. (2021). *Revisiting deep learning models for tabular data.*
- Pargent, F., Pfisterer, F., Thomas, J. & Bischl, B. (2022). *Regularized target encoding outperforms traditional methods in supervised machine learning with high cardinality features.*
- Grinsztajn, L., Oyallon, E. & Varoquaux, G. (2022). *Why do tree-based models still outperform deep learning on typical tabular data?*
- Shwartz-Ziv, R. & Armon, A. (2022). *Tabular data: deep learning is not all you need.*
- Hollmann, N., Müller, S., Eggensperger, K. & Hutter, F. (2023). *TabPFN: a transformer that solves small tabular classification problems in a second.*
- McElfresh, D. et al. (2023). *When do neural nets outperform boosted trees on tabular data?*
- Hollmann, N. et al. (2025). *Accurate predictions on small data with a tabular foundation model.* Nature.

## 9. Links to related problems

- **In this registry (machine learning):**
  - *Gradient boosting*: the framework; CatBoost modifies estimation, not the stagewise idea.
  - *LightGBM* (previous entry): the speed-first alternative. Its categorical handling (sorting categories by gradient statistics) is fast but leak-prone on high-cardinality features.
  - *Decision trees (CART)* and *Random forest*: base-learner lineage. Honest forests share the ordering principle's motivation.
  - *AdaBoost*: the original boosting algorithm, before the functional-gradient view.
  - *Shapley additive explanations (SHAP)*: TreeSHAP explanations of CatBoost models. Oblivious trees make the exact computation especially simple.
  - *Logistic regression* with target-encoded features: the same leakage issues apply.
- **Neighbouring problems:**
  - Learning to rank (YetiRank, LambdaMART).
  - Causal inference with cross-fitting.
  - Online learning and prequential evaluation.
  - Feature engineering for high-cardinality and "dirty" categories.
  - Tabular foundation models.

*Uncertainty flags:* the claim that MatrixNet used oblivious trees rests on secondary sources. SGLB's convergence properties and the GBDT–GP equivalence hold under the specific randomized variants analysed in those papers. Benchmark conclusions about GBDTs vs deep or foundation models depend on dataset selection, tuning budget and dataset size, and TabPFN v2's comparisons are the authors' own. The interpretation of the CPU Plain-mode default is mine, not documented.
