# Hierarchical navigable small world graphs (HNSW) — Level 6: Researcher / frontier

> **Example problems:** Semantic search over text embeddings, Image similarity search, Retrieval for retrieval-augmented generation (RAG)  ·  **Type:** Unsupervised — approximate nearest-neighbor search (graph index)  ·  **Guarantee:** No formal recall guarantee (approximate); search cost grows roughly logarithmically with n in practice (Malkov & Yashunin); O(n·M) memory for M links per node
> **Used for:** Fast approximate nearest-neighbor search over millions of embedding vectors
> **Level 6 of 6** — researcher: the ANN landscape, the graph-index family, theory and its gaps, the hierarchy debate, filtered / dynamic / disk / GPU / quantized search, open problems, references, related problems. See sibling files for other levels.

---

## 1. Position: an empirical champion without a theorem

Approximate nearest-neighbor (ANN) search has three classical families:

- **Hashing (LSH)**, with the cleanest worst-case theory.
- **Space partitioning** (k-d trees, random-projection trees, inverted files over k-means cells).
- **Quantization** (product quantization and its descendants), which compresses vectors.

**Proximity-graph methods** came from the metric-space and small-world literature. NSW (Malkov et al. 2014) built a navigable graph by plain incremental insertion. HNSW (Malkov & Yashunin, arXiv 2016; IEEE TPAMI 2020) added skip-list layering and RNG-style pruning. On in-memory benchmarks such as ANN-Benchmarks (Aumüller, Bernhardsson & Faithfull 2020), graph methods have sat at or near the top of the recall-vs-throughput frontier for most datasets since then. HNSW became the default in-memory index of the embedding/RAG era: it ships in hnswlib, FAISS, pgvector (since 0.5.0, 2023-08-28) and most vector databases.

The tension that drives research is that **HNSW has essentially no worst-case guarantees, while the methods with guarantees (LSH) lose badly in practice.** Most frontier work is about closing that gap, or about extending graphs to settings the original design ignored: disks, GPUs, filters, updates and compressed vectors.

**Map of the field.**

```mermaid
flowchart TD
    SW["Small worlds: Watts–Strogatz 1998, Kleinberg 2000 (greedy routing)"] --> NSW["NSW: Malkov et al. 2014"]
    RNG["Proximity graphs: RNG (Toussaint 1980), Delaunay, monotonic search networks (1988)"] --> NSW
    SL["Skip lists: Pugh 1990"] --> HNSW["HNSW: arXiv 2016, TPAMI 2020"]
    NSW --> HNSW
    HNSW --> NSG["NSG / MRNG: Fu et al. 2019"]
    HNSW --> VAM["Vamana / DiskANN: 2019 (α-pruning, SSD)"]
    VAM --> FRESH["FreshDiskANN 2021 (updates), Filtered-DiskANN 2023"]
    HNSW --> ACORN["ACORN 2024 (predicate-agnostic filtering)"]
    HNSW --> GPU["GPU graphs: CAGRA 2023–24"]
    PQ["Quantization: PQ 2011, ScaNN 2020, RaBitQ 2024"] --> HYB["Hybrids: HNSW + PQ/SQ, IVF + graph (SPANN 2021)"]
    HNSW --> HYB
    LSH["LSH theory: Indyk–Motwani 1998 → data-dependent 2015"] --> THEORY["Graph theory: Laarhoven 2018, Prokhorenkova–Shekhovtsov 2020, Indyk–Xu 2023"]
    HNSW --> THEORY
    THEORY --> HUB["Is the hierarchy needed? hubness, flat graphs (2019–24)"]
```

## 2. The graph-index family

| Method | Key idea | Notes |
|---|---|---|
| NSW (2014) | incremental insertion; early links become long-range "highways" | polylog-ish hops, but high-degree hubs and slow on low-dimensional data |
| **HNSW** (2016/2020) | skip-list layers + RNG heuristic + beam search | strong default; memory-resident |
| NSG (2019) | approximate MRNG built on a kNN graph; single navigating node | lower degree, fast queries; static |
| Vamana / DiskANN (2019) | α-pruning (α > 1) for long edges; graph + PQ codes in RAM, full vectors on SSD | billion points on one machine |
| SPANN (2021) | inverted-file posting lists on disk with a graph over the centroids | memory-disk hybrid |
| CAGRA (2023–24) | fixed-degree graph built and searched on the GPU | very high batch throughput |

Surveys and comparisons: Wang, Xu, Yue & Wang (PVLDB 2021) evaluate 13 graph-based methods; the NeurIPS'21 big-ann-benchmarks competition (Simhadri et al. 2022) compared billion-scale systems under fixed hardware budgets.

## 3. Theory: what is known

- **LSH baseline.** For c-approximate near neighbors in ℓ₂, data-independent LSH achieves query time n^{ρ} with ρ = 1/c² (Andoni & Indyk 2006), which is optimal for that class. Data-dependent hashing improves this to ρ = 1/(2c² − 1) (Andoni & Razenshteyn 2015). *[Exponents as recalled; lower-order terms omitted.]*
- **Hardness.** Under fine-grained assumptions (SETH / orthogonal vectors), exact or very-high-accuracy NN in dimension ω(log n) can't be done in truly subquadratic total time for n queries, and Rubinstein (2018) extends hardness to some approximate regimes. Every practical method relies on data being easier than the worst case.
- **Graph methods on random data.** Laarhoven (2018) analyzes greedy search on kNN-style graphs for uniformly random points on the sphere and obtains time-space trade-offs comparable to hashing. Prokhorenkova & Shekhovtsov (2020) analyze plain kNN graphs on uniform spherical data in both the dense (d ≪ log n) and sparse (d ≫ log n) regimes. They show that adding long-range edges shortens greedy paths and that beam search helps, giving formal support for two of HNSW's design choices. *[Regime boundaries and rates as recalled.]*
- **Worst case.** Indyk & Xu (NeurIPS 2023) gave the first worst-case analysis of popular implementations:
  - **Positive:** Vamana with "slow" preprocessing and α > 1 returns ((α+1)/(α−1) + ε)-approximate neighbors in O(log Δ)-type step counts on data of bounded doubling dimension.
  - **Negative:** there are instances on which HNSW, NSG and fast-preprocessing DiskANN need to scan a constant fraction of the data for any reasonable approximation.

  *[Construction details as recalled.]*
- **Monotone search.** On MRNG-type graphs (Fu et al. 2019), greedy search for a query that is *in the dataset* follows a monotone path. For general queries, only Delaunay-type supergraphs guarantee exactness (Level 5).

**The gap.** There is no theorem explaining why HNSW reaches 95–99% recall in O(log n)-like time on real embeddings. Candidate explanations are low intrinsic (doubling) dimension, clustered structure, and favorable query distributions, but none has been turned into a predictive bound.

## 4. The hierarchy debate

Malkov & Yashunin showed that the hierarchy matters a lot in low dimension: flat NSW degraded on low-dimensional data, while HNSW stayed logarithmic. Several later studies report that on **high-dimensional** real embeddings a well-built **flat** graph matches HNSW's recall-vs-throughput at a lower memory cost. These include Lin & Zhao (arXiv 2019) and Munyampirwa, Lakshman & Coleman (arXiv 2024, "Down with the hierarchy: the 'H' in HNSW stands for 'hubs'"). The proposed explanation is **hubness**: in high dimension a small set of points appears in many kNN lists (Radovanović, Nanopoulos & Ivanović 2010), and those hubs act as a natural highway layer. *[These are empirical claims from preprints; the effect depends on dimension and dataset.]*

The Level 3 synthetic experiment is consistent with this picture at small scale: at d = 32 the hierarchy improved recall@1 from 96.0% to 98.5% at ef = 20, but from 13.5% to 35.5% for pure greedy search (ef = 1).

## 5. Systems frontiers

- **Filtered search.** Queries carry predicates ("only documents I may see", "price < 50"). Post-filtering wastes work and loses recall when filters are selective, and pre-filtering disconnects the graph. Filtered-DiskANN (Gollapudi et al. 2023) builds label-aware graphs. ACORN (Patel, Kraft, Guestrin & Zaharia, SIGMOD 2024) densifies an HNSW-style graph so that the subgraph induced by an arbitrary predicate stays navigable.
- **Updates and deletions.** HNSW's mark-and-skip deletion slowly degrades recall. FreshDiskANN (Singh et al. 2021) gives a deletion-consolidation procedure that repairs in-neighbors and keeps recall stable over long update streams. A general theory of maintaining navigability under churn is missing.
- **Disk and billion scale.** DiskANN (Subramanya et al. 2019) keeps PQ codes in RAM and the graph plus full vectors on SSD, with a few round-trips per query. SPANN (Chen et al. 2021) uses a memory-resident centroid graph with disk posting lists.
- **GPUs.** Beam search is sequential and memory-latency bound, which suits CPUs. GPU designs (CAGRA, Ootomo et al. 2023/ICDE 2024) use fixed-degree graphs and batch many queries to keep the hardware busy.
- **Compression.** Product quantization (Jégou, Douze & Schmid 2011), anisotropic quantization for inner product (ScaNN; Guo et al. 2020), and RaBitQ (Gao & Long, SIGMOD 2024), which comes with a theoretical error bound for its distance estimates. Graphs are traversed on compressed codes and the final candidates re-ranked exactly.
- **Out-of-distribution queries.** Cross-modal retrieval (text queries against image embeddings) puts queries off the data manifold, and recall drops at fixed ef. Query-aware graph construction, e.g. RoarGraph (Chen et al., PVLDB 2024), builds edges from sample queries. *[Recent; details as recalled.]*
- **Learned routing and termination.** Learning to route (Baranchuk, Persiyanov, Sinitsin & Babenko, ICML 2019), learned adaptive early termination (Li, Zhang, Andersen & He, SIGMOD 2020), and cache-friendly graph reordering (Coleman et al., NeurIPS 2022).
- **Inner-product search.** ip-NSW (Morozov & Babenko, NeurIPS 2018) builds graphs directly for MIPS, an alternative to the ℓ₂ reduction of Bachrach et al. (2014).

## 6. Open problems

1. **Explaining practice.** Which measurable property of a dataset (doubling dimension, hubness, local intrinsic dimension, cluster structure) predicts the recall-vs-work curve of HNSW? Can it be estimated cheaply before building?
2. **Guarantees for practical builds.** Is there a construction as fast as HNSW's incremental insertion with Indyk–Xu-type guarantees on doubling data? Can HNSW itself be shown to work under natural random-data or smoothed-analysis models?
3. **Lower bounds for graph search.** What are the best time-space trade-offs achievable by *any* navigable graph in high dimension, beyond uniform random instances?
4. **Is the hierarchy necessary?** Characterize exactly when layers help (dimension, clusteredness, ef regime), and whether hubs provably substitute for them.
5. **Dynamic navigability.** Bounded-degradation insert/delete schemes, with theory, for streaming corpora.
6. **Filtered and hybrid queries.** Recall guarantees for arbitrary predicates, and combining sparse (lexical) and dense scores in one index.
7. **Out-of-distribution and multi-vector queries,** e.g. late-interaction retrieval, where one document is many vectors.
8. **Tuning without ground truth.** Estimating recall online and choosing ef per query adaptively with calibrated confidence.

## 7. References (seminal → modern)

- Toussaint, G. (1980). *The relative neighbourhood graph of a finite planar set.* Pattern Recognition.
- Dearholt, D., Gonzales, N. & Kurup, G. (1988). *Monotonic search networks for computer vision databases.*
- Pugh, W. (1990). *Skip lists: a probabilistic alternative to balanced trees.* CACM.
- Arya, S. & Mount, D. (1993). *Approximate nearest neighbor queries in fixed dimensions.* SODA.
- Indyk, P. & Motwani, R. (1998). *Approximate nearest neighbors: towards removing the curse of dimensionality.* STOC.
- Watts, D. & Strogatz, S. (1998). *Collective dynamics of 'small-world' networks.* Nature.
- Kleinberg, J. (2000). *The small-world phenomenon: an algorithmic perspective.* STOC.
- Navarro, G. (2002). *Searching in metric spaces by spatial approximation.* VLDB Journal.
- Andoni, A. & Indyk, P. (2006). *Near-optimal hashing algorithms for approximate nearest neighbor in high dimensions.* FOCS.
- Radovanović, M., Nanopoulos, A. & Ivanović, M. (2010). *Hubs in space: popular nearest neighbors in high-dimensional data.* JMLR.
- Jégou, H., Douze, M. & Schmid, C. (2011). *Product quantization for nearest neighbor search.* IEEE TPAMI.
- Malkov, Y., Ponomarenko, A., Logvinov, A. & Krylov, V. (2014). *Approximate nearest neighbor algorithm based on navigable small world graphs.* Information Systems.
- Bachrach, Y. et al. (2014). *Speeding up the Xbox recommender system using a Euclidean transformation for inner-product spaces.* RecSys.
- Andoni, A. & Razenshteyn, I. (2015). *Optimal data-dependent hashing for approximate near neighbors.* STOC.
- **Malkov, Y. & Yashunin, D. (2016 arXiv; 2020 IEEE TPAMI).** *Efficient and robust approximate nearest neighbor search using hierarchical navigable small world graphs.*
- Laarhoven, T. (2018). *Graph-based time-space trade-offs for approximate near neighbors.* SoCG.
- Morozov, S. & Babenko, A. (2018). *Non-metric similarity graphs for maximum inner product search.* NeurIPS.
- Rubinstein, A. (2018). *Hardness of approximate nearest neighbor search.* STOC.
- Fu, C., Xiang, C., Wang, C. & Cai, D. (2019). *Fast approximate nearest neighbor search with the navigating spreading-out graph.* PVLDB.
- Subramanya, S. J. et al. (2019). *DiskANN: fast accurate billion-point nearest neighbor search on a single node.* NeurIPS.
- Baranchuk, D. et al. (2019). *Learning to route in similarity graphs.* ICML.
- Aumüller, M., Bernhardsson, E. & Faithfull, A. (2020). *ANN-Benchmarks: a benchmarking tool for approximate nearest neighbor algorithms.* Information Systems.
- Prokhorenkova, L. & Shekhovtsov, A. (2020). *Graph-based nearest neighbor search: from practice to theory.* ICML.
- Guo, R. et al. (2020). *Accelerating large-scale inference with anisotropic vector quantization.* ICML.
- Wang, M., Xu, X., Yue, Q. & Wang, Y. (2021). *A comprehensive survey and experimental comparison of graph-based approximate nearest neighbor search.* PVLDB.
- Chen, Q. et al. (2021). *SPANN: highly-efficient billion-scale approximate nearest neighbor search.* NeurIPS.
- Singh, A. et al. (2021). *FreshDiskANN: a fast and accurate graph-based ANN index for streaming similarity search.* arXiv.
- Simhadri, H. V. et al. (2022). *Results of the NeurIPS'21 challenge on billion-scale approximate nearest neighbor search.* PMLR.
- Gollapudi, S. et al. (2023). *Filtered-DiskANN: graph algorithms for approximate nearest neighbor search with filters.* WWW.
- Indyk, P. & Xu, H. (2023). *Worst-case performance of popular approximate nearest neighbor search implementations: guarantees and limitations.* NeurIPS.
- Patel, L., Kraft, P., Guestrin, C. & Zaharia, M. (2024). *ACORN: performant and predicate-agnostic search over vector embeddings and structured data.* SIGMOD.
- Gao, J. & Long, C. (2024). *RaBitQ: quantizing high-dimensional vectors with a theoretical error bound for approximate nearest neighbor search.* SIGMOD.
- Munyampirwa, B., Lakshman, V. & Coleman, B. (2024). *Down with the hierarchy: the 'H' in HNSW stands for 'hubs'.* arXiv.

## 8. Links to related problems

- **In this registry (machine learning):**
  - *k-nearest neighbors:* HNSW is the standard way to make kNN classification and regression scale.
  - *PCA:* dimensionality reduction before indexing; also the rotation step in optimized product quantization.
  - *k-means:* the coarse quantizer of IVF indexes, and the codebook learner inside product quantization.
  - *t-SNE / UMAP:* consume approximate kNN graphs.
  - *DBSCAN:* range queries over an index.
  - *Transformer, BERT, CLIP:* produce the embeddings that HNSW indexes, for text search, image search and RAG.
- **Data structures:** skip lists (the layering), k-d trees and cover trees (exact NN in low dimension), LSH.
- **Graph theory:** Delaunay triangulations, relative neighborhood and Gabriel graphs, small-world networks, greedy routing in sensor networks.
- **Combinatorial optimization (this registry):** the TSP entries' nearest-neighbor heuristics and k-nearest-neighbor candidate lists (as used inside Lin–Kernighan-style local search) need the same queries at scale.

*Uncertainty flags:* complexity exponents for LSH, regime boundaries in Prokhorenkova & Shekhovtsov, and the Indyk–Xu constructions are stated as recalled, not re-derived. The hierarchy-vs-hubs findings come from preprints and depend on dataset and dimension. ANN-Benchmarks rankings change as implementations evolve; "at or near the top" describes the general picture, not any specific chart. Library facts (pgvector 0.5.0 date; hnswlib and FAISS defaults) were checked against their changelogs and source in December 2026.
