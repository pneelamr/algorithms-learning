# Decision trees (CART) — Level 6: Researcher / frontier

> **Example problems:** Loan approval / credit risk, Titanic survival prediction, House-price regression  ·  **Type:** Supervised — classification & regression (rule-based)  ·  **Guarantee:** Greedy top-down splits, no global optimality (optimal tree learning is NP-complete, Hyafil–Rivest 1976); O(d·n log n) per level with presorting
> **Used for:** Learning interpretable if-then rules; the base learner for random forests and boosting
> **Level 6 of 6** — researcher: optimal sparse trees, learning theory of top-down induction, statistical theory, differentiable and oblique variants, tabular ML, interpretability, open problems, references. See sibling files for other levels.

---

## 1. Position: a classical method at the centre of tabular ML

**Lineage.** Tree induction predates CART:

- AID (Morgan & Sonquist 1963), the first regression tree;
- THAID (Messenger & Mandell 1972);
- CHAID (Kass 1980), with χ²-test splitting;
- CART (Breiman, Friedman, Olshen & Stone 1984), which added binary splits, impurity functions, surrogate splits and, crucially, **cost-complexity pruning with cross-validation**;
- in machine learning, ID3 (Quinlan 1986) and C4.5 (Quinlan 1993), with information gain or gain ratio, multiway nominal splits and error-based pruning;
- in statistics, unbiased-selection methods: QUEST (Loh & Shih 1997), GUIDE (Loh 2002), conditional inference trees (Hothorn, Hornik & Zeileis 2006).

Loh (2014) surveys the fifty-year history.

**Today.** Single trees matter for **interpretability** (credit, medicine, policy). CART-style trees are the base learners of the strongest general-purpose tabular methods: random forests and gradient-boosted trees (XGBoost, LightGBM, CatBoost). Research divides into:

1. **optimal** rather than greedy trees;
2. **learning theory** of top-down induction;
3. **statistical theory** of CART's data-adaptive partitions;
4. **differentiable and hybrid** trees;
5. the **interpretability and fairness** questions that decision rules raise in high-stakes uses like lending.

**Map of the field.** How the lines of work in this file connect:

```mermaid
flowchart TD
    AID["AID 1963 → THAID 1972 → CHAID 1980"] --> CART["CART 1984: binary splits, impurity, cost-complexity pruning"]
    ID3["ID3 1986 → C4.5 1993"] -.- CART
    CART --> UNB["Unbiased split selection: QUEST 1997, GUIDE 2002, conditional inference trees 2006"]
    CART --> ENS["Ensembles: random forests, gradient boosting (XGBoost, LightGBM, CatBoost)"]
    ENS --> TAB["Tabular benchmarks: trees vs deep nets (2022), TabPFN (2023)"]
    CART --> OPT["Optimal trees: NP-hard (1976) → MIP 2017, DL8.5 and GOSDT 2020, MurTree 2022"]
    OPT --> RASH["Rashomon sets of near-optimal trees (2022)"]
    CART --> LT["Learning theory: top-down induction as boosting (Kearns–Mansour 1996)"]
    CART --> STAT["Statistics: consistency (2015, 2024), honest and causal trees (2016–18)"]
    CART --> EXT["Extensions: oblique, model trees (M5, MOB), soft and differentiable trees (HME 1994, NODE 2019)"]
    CART --> INT["Interpretability: adverse-action reasons, Rudin 2019, fairness constraints"]
```

## 2. Optimal decision trees

Greedy CART can be far from the best tree of its size, and the NP-hardness of exact minimization (Hyafil & Rivest 1976; inapproximability: Sieling 2008) once made optimal trees seem out of reach. Since about 2017, solver and search advances have made **optimal sparse trees** practical for small depths:

- **Mixed-integer optimization.** Optimal classification trees (Bertsimas & Dunn 2017), including oblique variants. Binary-feature MIP formulations such as BinOCT (Verwer & Zhang 2019) scale better.
- **Dynamic programming with caching / branch-and-bound.**
  - DL8 (Nijssen & Fromont 2007) and DL8.5 (Aglin, Nijssen & Schaus 2020).
  - OSDT (Hu, Rudin & Seltzer 2019) and GOSDT (Lin, Zhong, Hu, Rudin & Seltzer 2020), which optimize regularized objectives (misclassification + λ · leaves) with analytic bounds that prune the search.
  - MurTree (Demirović et al. 2022), with specialized depth-2 solvers.
- **Scaling tricks.** Threshold guessing from a reference boosted ensemble (McTavish et al. 2022) shrinks the candidate-split set while provably bounding the loss in accuracy *(bound relative to the reference model)*.
- **The Rashomon set.** Instead of one optimum, enumerate *all* near-optimal sparse trees (Xin et al. 2022) to study variable importance and the stability of explanations across equally good models.

**Typical finding.** Optimal depth-3 to depth-5 trees on binarized features often match or beat greedy trees of the same size, and sometimes approach ensembles on simple tabular tasks. Runtime grows quickly with depth and the number of binary features *(empirical; strongly dataset-dependent)*.

## 3. Learning theory of top-down induction

- **Boosting view.** Kearns & Mansour (1996; JCSS 1999) show that greedy top-down induction with Gini, entropy or the √(p(1−p)) criterion of Dietterich, Kearns & Mansour (1996) behaves as a boosting algorithm under a weak-learning hypothesis at every node. The bounds explain why Gini and entropy outperform misclassification as split criteria.
- **Guarantees and limits for greedy.** Blanc, Lange & Tan (2020) prove that top-down induction ε-approximates monotone targets with trees only quasi-polynomially larger than the optimal size. They also exhibit inherent limitations: targets on which impurity-based greedy induction must build much larger trees than optimal *(uniform distribution over the Boolean cube; exact bounds in the paper)*.
- **Proper learning.** Ehrenfeucht & Haussler (1989) learn size-s trees in time n^{O(log s)}. Blanc, Lange, Qiao & Tan (2021) give almost-polynomial-time *proper* learning under the uniform distribution with queries *(model details technical)*. Koch, Strassle & Tan (2023) prove hardness results for properly learning decision trees, narrowing the gap.
- **Random forests** inherit part of this theory but add their own questions, such as the role of feature subsampling and honest estimation (see the Random forest entry).

## 4. Statistical theory of CART

- **Consistency.** Classical results need cells that shrink while holding growing counts (Gordon & Olshen 1984; Nobel 1996). CART's label-driven splits make this non-trivial.
  - Scornet, Biau & Vert (2015) prove consistency of Breiman's random forests, built on CART splits, for additive regression.
  - Klusowski & Tian (2024) give oracle inequalities and consistency for CART itself in high-dimensional additive settings, with rates that depend on sparsity rather than ambient dimension *(conditions apply)*.
- **Limits.** Tan, Agarwal & Yu (2022) prove generalization lower bounds for *any* tree fitted to data from additive models, a formal reason boosting (sums of trees) beats single trees there. Smooth functions of many variables remain a weak spot of axis-aligned partitions.
- **Inference.** Honest trees, which use separate samples for splitting and estimating, permit asymptotically normal leaf and forest estimates (Wager & Athey 2018). Causal trees (Athey & Imbens 2016) split on treatment-effect heterogeneity, which turns CART's machinery to causal inference.
- **Instability.** Explanations from a single tree can change drastically under resampling. Rashomon-set analyses (§2) and stability selection quantify this, but there is no standard practice.

## 5. Extensions of the model class

- **Oblique trees** split on linear combinations: OC1 (Murthy, Kasif & Salzberg 1994), HHCART, and MIP-based optimal oblique trees. They are more accurate per node but less interpretable and costlier to search.
- **Model trees.** Leaves hold linear or other models: M5 (Quinlan 1992), model-based recursive partitioning (MOB; Zeileis, Hothorn & Hornik 2008).
- **Soft, probabilistic and differentiable trees.**
  - Hierarchical mixtures of experts (Jordan & Jacobs 1994).
  - Soft decision trees (Irsoy, Yıldız & Alpaydın 2012), including trees distilled from neural nets (Frosst & Hinton 2017).
  - Deep neural decision forests (Kontschieder et al. 2015).
  - NODE (Popov, Morozov & Babenko 2019).
  - These train end-to-end by gradient descent at the cost of hard, readable rules.
- **Other targets.** Survival trees and forests, quantile regression forests (Meinshausen 2006), multi-output trees, and ranking trees.
- **Constraints.** Monotonicity (needed in credit scoring), fairness-aware splitting (e.g. Kamiran, Calders & Pechenizkiy 2010) and differentially private tree induction *(an active area; many variants)*.

## 6. Trees vs deep learning on tabular data

Large benchmark studies find tree ensembles still outperform or match deep networks on typical medium-sized tabular datasets. Grinsztajn, Oyallon & Varoquaux (2022) attribute this to irregular target functions, uninformative features and the lack of rotation invariance, which suits axis-aligned splits. Shwartz-Ziv & Armon (2022) reach similar conclusions.

**Tabular foundation models.** TabPFN (Hollmann et al. 2023; an extended version in *Nature*, 2025) are transformers pretrained on synthetic data that do in-context prediction. They report competitive or better accuracy than tuned boosted trees on small datasets *(claims are benchmark- and size-dependent; independent replication is ongoing)*. Whether such models displace trees beyond small data is open, and single CART trees remain the interpretable baseline either way.

## 7. Interpretability, credit and regulation

Loan approval is the archetypal setting where a readable model matters:

- **Adverse-action reasons.** US fair-lending rules require lenders to give specific reasons for adverse actions, which is natural to read off a tree's path. The EU debate over a "right to explanation" under the GDPR (e.g. Wachter, Mittelstadt & Floridi 2017) raises similar demands *(legal interpretation varies; not legal advice)*.
- **Interpretable models instead of explained black boxes.** Rudin (2019) argues for inherently interpretable models such as sparse optimal trees in high-stakes decisions, rather than post-hoc explanations.
- **Open tension.** Small trees are readable but can encode proxies for protected attributes. Fairness constraints during induction, and auditing whole Rashomon sets rather than one tree, are research directions.

## 8. Open problems

1. **Scalable optimal trees.** Exact or certified-near-optimal trees beyond depth ~5 with continuous features and hundreds of thousands of rows. Tight bounds on the accuracy gap between greedy and optimal trees on realistic distributions.
2. **Theory of greedy induction.** Which data distributions make top-down impurity-based induction provably near-optimal, and can cheap lookahead close the XOR-type failures without exponential cost?
3. **Statistical theory under realistic conditions.** Rates and inference for CART on non-additive, dependent or high-dimensional data; honest-vs-adaptive trade-offs.
4. **Stability of explanations.** Quantifying and controlling how much a tree's rules change under resampling, and reporting Rashomon-set uncertainty in practice.
5. **Fair and monotone trees with guarantees.** Optimal or near-optimal trees under group-fairness and monotonicity constraints, with generalization bounds.
6. **Unbiased, efficient split selection** for mixed-type, high-cardinality data that keeps CART's speed while removing selection bias (cf. GUIDE, conditional inference).
7. **Where single trees still win.** Characterizing tasks where a small interpretable tree is near the accuracy of ensembles or tabular foundation models, which is the regime where interpretability is free.

## 9. References (seminal → modern)

- Morgan, J. & Sonquist, J. (1963). *Problems in the analysis of survey data, and a proposal.* (AID.)
- Fisher, W. D. (1958). *On grouping for maximum homogeneity.*
- Hyafil, L. & Rivest, R. (1976). *Constructing optimal binary decision trees is NP-complete.*
- Kass, G. (1980). *An exploratory technique for investigating large quantities of categorical data.* (CHAID.)
- Breiman, L., Friedman, J., Olshen, R. & Stone, C. (1984). *Classification and Regression Trees.*
- Quinlan, J. R. (1986). *Induction of decision trees.* (ID3.) — (1993). *C4.5: Programs for Machine Learning.*
- Ehrenfeucht, A. & Haussler, D. (1989). *Learning decision trees from random examples.*
- Jordan, M. I. & Jacobs, R. (1994). *Hierarchical mixtures of experts and the EM algorithm.*
- Murthy, S., Kasif, S. & Salzberg, S. (1994). *A system for induction of oblique decision trees.*
- Breiman, L. (1996). *Heuristics of instability and stabilization in model selection.*
- Kearns, M. & Mansour, Y. (1999). *On the boosting ability of top-down decision tree learning algorithms.*
- Loh, W.-Y. & Shih, Y.-S. (1997). *Split selection methods for classification trees.* — Loh (2002). *Regression trees with unbiased variable selection and interaction detection.* (GUIDE.)
- Hothorn, T., Hornik, K. & Zeileis, A. (2006). *Unbiased recursive partitioning: a conditional inference framework.*
- Strobl, C., Boulesteix, A.-L., Zeileis, A. & Hothorn, T. (2007). *Bias in random forest variable importance measures.*
- Sieling, D. (2008). *Minimization of decision trees is hard to approximate.*
- Loh, W.-Y. (2014). *Fifty years of classification and regression trees.*
- Scornet, E., Biau, G. & Vert, J.-P. (2015). *Consistency of random forests.*
- Athey, S. & Imbens, G. (2016). *Recursive partitioning for heterogeneous causal effects.*
- Bertsimas, D. & Dunn, J. (2017). *Optimal classification trees.*
- Wager, S. & Athey, S. (2018). *Estimation and inference of heterogeneous treatment effects using random forests.*
- Rudin, C. (2019). *Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead.*
- Hu, X., Rudin, C. & Seltzer, M. (2019). *Optimal sparse decision trees.*
- Lin, J., Zhong, C., Hu, D., Rudin, C. & Seltzer, M. (2020). *Generalized and scalable optimal sparse decision trees.*
- Aglin, G., Nijssen, S. & Schaus, P. (2020). *Learning optimal decision trees using caching branch-and-bound search.*
- Blanc, G., Lange, J. & Tan, L.-Y. (2020). *Top-down induction of decision trees: rigorous guarantees and inherent limitations.*
- Demirović, E. et al. (2022). *MurTree: optimal decision trees via dynamic programming and search.*
- Grinsztajn, L., Oyallon, E. & Varoquaux, G. (2022). *Why do tree-based models still outperform deep learning on typical tabular data?*
- Tan, Y. S., Agarwal, A. & Yu, B. (2022). *A cautionary tale on fitting decision trees to data from additive models.*
- Xin, R. et al. (2022). *Exploring the whole Rashomon set of sparse decision trees.*
- Hollmann, N. et al. (2023). *TabPFN: a transformer that solves small tabular classification problems in a second.*
- Klusowski, J. & Tian, P. (2024). *Large scale prediction with decision trees.*

## 10. Links to related problems

- **In this registry (machine learning):**
  - *Random forest:* bagged CART trees with random feature subsets; fixes instability.
  - *Gradient boosting:* stagewise sums of small CART regression trees; the leading tabular method.
  - *AdaBoost:* boosting stumps, the depth-1 trees; the Kearns–Mansour view makes tree growth itself a boosting process.
  - *Isolation Forest:* random (criterion-free) trees; path length as an anomaly score.
  - *k-nearest neighbors:* the other classic nonparametric local averager; trees learn the neighbourhoods adaptively.
  - *Logistic regression:* the linear, smooth-boundary alternative; logistic model trees combine both.
  - *Naive Bayes:* another fast, interpretable baseline with opposite assumptions (independence vs interactions).
  - *Multilayer perceptron:* soft and differentiable trees and hierarchical mixtures of experts sit between the two.
- **Combinatorial optimization:** optimal tree learning as MIP, SAT and DP, linking to branch-and-bound and the registry's combinatorial domain.
- **Rule learning:** decision lists and rule sets (CORELS, RIPPER), and falling rule lists, which are close cousins in interpretable ML.
- **Causal inference:** causal trees and forests for heterogeneous treatment effects.

*Uncertainty flags:* claims about optimal-tree scalability (§2) and trees vs deep learning or tabular foundation models (§6) are empirical and benchmark-dependent. The learning-theory statements in §3 summarize results with specific distributional assumptions (often uniform over the Boolean cube). Consistency results in §4 hold under structural assumptions such as additivity. The legal notes in §7 are context, not legal interpretation.
