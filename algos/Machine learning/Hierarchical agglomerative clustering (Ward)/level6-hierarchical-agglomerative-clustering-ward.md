# Hierarchical agglomerative clustering (Ward) — Level 6: Researcher / frontier

> **Example problems:** Gene-expression / phylogenetic trees, Customer segmentation, Document taxonomy  ·  **Type:** Unsupervised — clustering (hierarchical)  ·  **Guarantee:** Deterministic greedy merges, each the smallest possible increase in within-cluster variance; hierarchy is not globally optimal; O(n²) memory, O(n² log n)+ time
> **Used for:** Building a tree (dendrogram) of nested clusters without choosing the number of clusters up front
> **Level 6 of 6** — researcher: approximation guarantees for Ward, objective functions for hierarchies, statistical consistency and selective inference, scalable and parallel HAC, constrained and continuous relaxations, open problems, references, related problems. See sibling files for other levels.

---

## 1. Position: a 1963 heuristic with a 2010s theory revival

Ward (1963) framed agglomeration as greedy optimization of an objective; the minimum-variance instance became one of the most used clustering methods in the sciences. In genomics and ecology it is a standard choice behind clustered heatmaps, alongside average linkage, which Eisen, Spellman, Brown & Botstein (1998) popularized for expression data. Algorithmically it is settled at O(n²) by the nearest-neighbour chain (Level 5).

For decades, theory treated hierarchical clustering as a procedure without an objective. Since about 2016, three lines have changed that:

- **objective functions for whole hierarchies** and approximation algorithms for them;
- **worst-case and beyond-worst-case analyses of Ward itself** as a hierarchical k-means heuristic;
- **statistical guarantees**: consistency of cluster trees, and valid inference after clustering.

Separately, **scale** has pushed HAC into parallel and graph-based settings with billions of points.

**Map of the field.** How the lines of work in this file connect:

```mermaid
flowchart TD
    W["Ward 1963: greedy minimum-variance merges"] --> NNC["Nearest-neighbour chain: exact, O(n²)"]
    W --> APX["As a k-means heuristic: 2-approximation when well separated, Ω((3/2)ᵈ) worst case (2019)"]
    W --> OBJ["Objectives for whole hierarchies: Dasgupta 2016"]
    OBJ --> SC["Recursive sparsest cut O(√log n); no constant factor under SSE (2017)"]
    OBJ --> AVG["Average linkage: 1/3 for the revenue dual (2017)"]
    W --> STAT["Statistics: cluster trees (Hartigan 1981), selective p-values (Gao, Bien and Witten 2020 / 2024)"]
    W --> SCALE["Scale: approximate subquadratic HAC (2019); ParHAC 2022 and TeraHAC 2024 for average linkage"]
    W --> VAR["Variants: contiguity-constrained Ward, hyperbolic relaxations (2019–20), model-based agglomeration (1998)"]
```

*Note on the running example:* Ward builds *similarity trees* of genes or samples. Evolutionary (phylogenetic) trees are normally built with neighbour-joining (Saitou & Nei 1987), UPGMA under a molecular clock, or likelihood/Bayesian methods. Ward has no evolutionary model, and its tree should not be read as ancestry.

## 2. How good is Ward as a k-means heuristic?

- **Großwendt, Röglin & Schmidt (2019)** gave the first approximation analysis of Ward:
  - Ward's k-clustering is a **2-approximation** for k-means when the optimal k-clustering is *well separated*, and it **recovers the optimum exactly** if the clusters are also balanced, in any dimension;
  - without separation there are instances in ℝᵈ where the ratio is **Ω((3/2)ᵈ)**;
  - for d = 1 Ward is an O(1)-approximation.
- **Complete linkage** for k-center is Θ(log k)-approximate in general, O(1) for fixed d (Ackermann, Blömer, Kuntze & Sohler 2014), the analogous analysis for a sibling linkage.
- **Hierarchies that are good at every k.** For k-median-type objectives, incremental/hierarchical solutions within a constant factor of optimal at every level exist and can be computed (Lin, Nagarajan, Rajaraman & Williamson 2010). For the squared k-means objective, the "price of hierarchy" is less favourable and has been studied more recently (e.g. Arutyunova & Röglin 2022). *Exact bounds for k-means hierarchies are recalled loosely here; check the papers.*

## 3. Objectives for hierarchies

- **Dasgupta (2016)** proposed a cost for a tree T on a similarity graph: Σ_{(i,j)} w_ij · |leaves(T[i ∨ j])|, where i ∨ j is the lowest common ancestor. Similar points should be separated low in the tree.
- **Approximations.** Recursive sparsest cut gives O(√log n) (Charikar & Chatziafratis 2017; Cohen-Addad, Kanade, Mallmann-Trenn & Mathieu 2019). No constant factor is possible under the Small-Set-Expansion hypothesis (Charikar & Chatziafratis 2017; Roy & Pokutta 2016).
- **Dual "revenue" objective.** Moseley & Wang (2017) showed that **average linkage** is a 1/3-approximation for its maximization dual. Cohen-Addad et al. (2019) characterize *admissible* objectives, those for which the generating tree is optimal on "ground-truth" inputs.
- **Where Ward fits.** Ward is not known to optimize any of these; its natural objective is *hierarchical k-means* (sum or worst case over k of SSE_k / OPT_k), analysed in §2. Building a unified theory that covers linkage-based methods actually used in practice is ongoing.

## 4. Statistics: consistency and inference

- **Cluster trees.** For density-based hierarchies, Hartigan (1981) defined consistency and showed single linkage is only *fractionally* consistent. Robust single linkage achieves rates (Chaudhuri & Dasgupta 2010), and Eldridge, Belkin & Wang (2015) introduced the merge-distortion metric. Ward targets a different population object, the nested k-means partitions of the distribution, and its consistency theory is much less developed. Pollard's (1981) k-means consistency applies to each fixed k, not to Ward's greedy path.
- **Selective inference.** Testing whether two clusters found by HAC have different means "double dips": the same data chose the clusters. Gao, Bien & Witten (2024, JASA; arXiv 2020) derive exact selective p-values for clusters from hierarchical clustering with squared-Euclidean linkages, including Ward. This fixes the anti-conservative naive t-tests common in single-cell analyses.
- **Branch stability.** Multiscale bootstrap p-values for dendrogram branches (`pvclust`; Suzuki & Shimodaira 2006) and consensus clustering are the practical tools. Their formal guarantees are approximate.

## 5. Scale: subquadratic, parallel, and graph HAC

- **Fine-grained barriers.** Exact HAC in high dimension inherits closest-pair-type hardness, so subquadratic algorithms must approximate. Abboud, Cohen-Addad & Houdrouge (2019) give subquadratic *approximate* HAC (including Ward-like and average linkage) in high dimension via LSH-style nearest-neighbour search. *Approximation notions differ across papers: merging any pair within a (1 + ε) factor of the current best is the common one.*
- **Parallel and graph HAC.** For average linkage on sparse similarity graphs, ParHAC (Dhulipala, Eisenstat, Łącki, Mirrokni & Shi 2022) achieves polylogarithmic depth for (1 + ε)-approximate HAC, and TeraHAC (Dhulipala et al. 2024) scales to trillion-edge graphs. Ward-specific parallel analogues are less developed, because Ward's centroid updates do not localize on a sparse graph as neatly.
- **Two-stage / coreset Ward.** k-means++ or streaming coresets → exact Ward on weighted centroids is common practice. Its error relative to full Ward is controlled only heuristically.

## 6. Constrained and continuous variants

- **Contiguity-constrained Ward** merges only spatial neighbours (Lebart 1978; Murtagh 1985 survey). In neuroimaging, spatially constrained Ward is a strong, fast parcellation method (Thirion, Varoquaux, Dohmatob & Poline 2014); recursive nearest agglomeration (ReNA; Hoyos-Idrobo, Varoquaux, Kahn & Thirion 2019) trades exactness for linear-time compression.
- **Continuous relaxations of trees.** Embedding points in hyperbolic space and decoding a tree turns hierarchical clustering into gradient-based optimization (Monath et al. 2019; Chami, Gu, Chatziafratis & Ré 2020, which relaxes Dasgupta's objective). These allow end-to-end learning of representations and hierarchies together.
- **Model-based hierarchical agglomeration** (Fraley 1998) generalizes Ward to other Gaussian covariance families, and initializes EM for mixture models in `mclust`.

## 7. Open problems

1. **Tight worst-case ratio of Ward.** Close the gap between the Ω((3/2)ᵈ) lower bound and known upper bounds in general dimension, and characterize the separation conditions under which Ward is O(1)-approximate.
2. **Price of hierarchy for k-means.** What is the best ratio max_k SSE_k(T)/OPT_k achievable by any single hierarchy T, and can Ward or a modified greedy rule attain it?
3. **Statistical theory for Ward.** Define the population Ward hierarchy and prove consistency and rates, ideally with uncertainty quantification for merge heights.
4. **Scalable *exact-criterion* Ward.** Parallel or subquadratic algorithms with provable (1 + ε)-approximate Ward merges, matching what ParHAC/TeraHAC give for average linkage.
5. **Cut selection with guarantees.** Turn selective-inference p-values, stability or gap heuristics into a principled, valid choice of k from the tree.
6. **Robustness.** Ward is sensitive to outliers, which form late singleton merges and distort SSE. What is the right robust analogue (trimmed SSE, median-based centroids) with a monotone dendrogram and an NN-chain-compatible update?
7. **Learned metrics.** Ward on deep embeddings works well empirically. When does jointly learning the embedding and the hierarchy provably help over two-stage pipelines?

## 8. References (seminal → modern)

- Ward, J. H. (1963). *Hierarchical grouping to optimize an objective function.* JASA.
- Lance, G. & Williams, W. (1967). *A general theory of classificatory sorting strategies. I. Hierarchical systems.* Computer Journal.
- Johnson, S. C. (1967). *Hierarchical clustering schemes.* Psychometrika.
- Wishart, D. (1969). *An algorithm for hierarchical classifications.* Biometrics.
- Jardine, N. & Sibson, R. (1971). *Mathematical Taxonomy.*
- Milligan, G. (1979). *Ultrametric hierarchical clustering algorithms.* Psychometrika.
- Hartigan, J. (1981). *Consistency of single linkage for high-density clusters.* JASA.
- Benzécri, J.-P. (1982). *Construction d'une classification ascendante hiérarchique par la recherche en chaîne des voisins réciproques.* Cahiers de l'Analyse des Données.
- Murtagh, F. (1983). *A survey of recent advances in hierarchical clustering algorithms.* Computer Journal.
- Saitou, N. & Nei, M. (1987). *The neighbor-joining method.* Mol. Biol. Evol.
- Fraley, C. (1998). *Algorithms for model-based Gaussian hierarchical clustering.* SIAM J. Sci. Comput.
- Eisen, M., Spellman, P., Brown, P. & Botstein, D. (1998). *Cluster analysis and display of genome-wide expression patterns.* PNAS.
- Suzuki, R. & Shimodaira, H. (2006). *Pvclust: an R package for assessing the uncertainty in hierarchical clustering.* Bioinformatics.
- Chaudhuri, K. & Dasgupta, S. (2010). *Rates of convergence for the cluster tree.* NeurIPS.
- Lin, G., Nagarajan, C., Rajaraman, R. & Williamson, D. (2010). *A general approach for incremental approximation and hierarchical clustering.* SIAM J. Comput.
- Müllner, D. (2011). *Modern hierarchical, agglomerative clustering algorithms.* arXiv:1109.2378.
- Müllner, D. (2013). *fastcluster: fast hierarchical, agglomerative clustering routines for R and Python.* JSS.
- Murtagh, F. & Legendre, P. (2014). *Ward's hierarchical agglomerative clustering method: which algorithms implement Ward's criterion?* J. Classification.
- Ackermann, M., Blömer, J., Kuntze, D. & Sohler, C. (2014). *Analysis of agglomerative clustering.* Algorithmica.
- Dasgupta, S. (2016). *A cost function for similarity-based hierarchical clustering.* STOC.
- Charikar, M. & Chatziafratis, V. (2017). *Approximate hierarchical clustering via sparsest cut and spreading metrics.* SODA.
- Moseley, B. & Wang, J. (2017). *Approximation bounds for hierarchical clustering: average linkage, bisecting k-means, and local search.* NeurIPS.
- Großwendt, A., Röglin, H. & Schmidt, M. (2019). *Analysis of Ward's method.* SODA.
- Cohen-Addad, V., Kanade, V., Mallmann-Trenn, F. & Mathieu, C. (2019). *Hierarchical clustering: objective functions and algorithms.* JACM.
- Abboud, A., Cohen-Addad, V. & Houdrouge, H. (2019). *Subquadratic high-dimensional hierarchical clustering.* NeurIPS.
- Chami, I., Gu, A., Chatziafratis, V. & Ré, C. (2020). *From trees to continuous embeddings and back: hyperbolic hierarchical clustering.* NeurIPS.
- Dhulipala, L., Eisenstat, D., Łącki, J., Mirrokni, V. & Shi, J. (2022). *Hierarchical agglomerative graph clustering in poly-logarithmic depth.* NeurIPS.
- Gao, L., Bien, J. & Witten, D. (2024). *Selective inference for hierarchical clustering.* JASA.

## 9. Links to related problems

- **In this registry (machine learning):**
  - *k-means:* same SSE objective. Ward gives a nested family of k-means solutions and a common initializer; k-means++ seeding plus Lloyd refines any Ward cut.
  - *Principal component analysis:* standard preprocessing; PCA also relaxes the k-means indicator problem (Ding & He 2004), linking it to Ward's objective.
  - *EM for Gaussian mixture models:* model-based hierarchical agglomeration (Ward as its spherical case) initializes EM.
  - *DBSCAN:* density-based alternative; HDBSCAN builds a hierarchy from density levels, closer to Hartigan's cluster tree than to Ward.
  - *Isolation Forest, decision trees:* other tree-structured partitions, built top-down rather than bottom-up.
- **Beyond the registry:** single/complete/average linkage (UPGMA), minimum spanning trees (single linkage), bisecting k-means (divisive counterpart), neighbour-joining and phylogenetics, Dasgupta-cost hierarchical clustering, spectral clustering, ultrametric fitting.

*Uncertainty flags:* the Großwendt–Röglin–Schmidt bounds are summarized from memory: the separation and balance conditions are technical, and the constants should be checked. The k-means price-of-hierarchy literature (§2) and the subquadratic approximate-HAC results (§5) are described at the level of "what kind of result exists", not exact statements. Gao–Bien–Witten's method covers specific linkages under a Gaussian model with known or estimated variance.
