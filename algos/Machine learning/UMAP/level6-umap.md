# UMAP — Level 6: Researcher / frontier

> **Example problems:** Visualizing handwritten digits (MNIST), Single-cell RNA-seq maps, Exploring clusters of text embeddings  ·  **Type:** Unsupervised — visualization & dimensionality reduction (manifold learning)  ·  **Guarantee:** No global-optimum guarantee (non-convex, stochastic layout); built on an approximate k-NN graph, so it scales to millions of points; keeps more global structure than t-SNE in practice, not provably
> **Used for:** Fast 2-D/3-D maps of high-dimensional data that keep local neighborhoods, and general nonlinear dimensionality reduction
> **Level 6 of 6** — researcher: the neighbor-embedding unification, what is and isn't proven, faithfulness and its critics, variants and competitors, applications, open problems, references, related problems. See sibling files for other levels.

---

## 1. Position

Within a few years of its 2018 preprint, UMAP (McInnes, Healy & Melville 2018; software paper McInnes, Healy, Saul & Großberger 2018) became the default 2-D map in single-cell genomics (Becht et al. 2019) and a standard tool for inspecting learned embeddings. Its adoption rested on three practical advantages over the t-SNE implementations of the time: speed at millions of points, an out-of-sample `transform`, and a more stable global arrangement.

Research since then has been largely **explanatory and critical**:

- what objective UMAP actually optimizes;
- why it differs from t-SNE;
- what a UMAP map can be trusted to show.

**Map of the field.**

```mermaid
flowchart TD
    SPEC["Spectral and manifold methods: Isomap, LLE 2000; Laplacian eigenmaps 2003; diffusion maps 2006"] --> UMAP["UMAP 2018: fuzzy kNN graph + negative-sampling layout"]
    SNE["SNE 2002 → t-SNE 2008 → Barnes–Hut 2014 / FIt-SNE 2019"] --> UMAP
    LV["LargeVis 2016: edge sampling + negative sampling"] --> UMAP
    UMAP --> VAR["Variants: Parametric UMAP, densMAP (2021), AlignedUMAP, supervised UMAP"]
    UMAP --> EXPL["What it optimizes: effective loss (2021), attraction–repulsion spectrum (2022), contrastive unification (2023)"]
    UMAP --> INIT["Initialization explains global structure (Kobak–Linderman 2021)"]
    UMAP --> CRIT["Faithfulness critiques in single-cell biology (2023)"]
    UMAP --> ALT["Competitors: TriMap 2019, PaCMAP 2021, PHATE 2019"]
    EXPL --> TSNEU["t-SNE and UMAP on one spectrum"]
```

## 2. The neighbor-embedding unification

Three lines of work have largely dissolved the idea that UMAP's behaviour stems from its topological construction.

1. **The effective loss** (Damrich & Hamprecht 2021). The negative-sampling SGD does not minimize the stated fuzzy cross-entropy. Its expected repulsion depends on node degrees and the negative-sampling rate, so the embedding does not reproduce the input weights. The paper argues that the graph's support matters far more than its weights.
2. **The attraction–repulsion spectrum** (Böhm, Berens & Kobak 2022). Neighbor embeddings form a one-parameter family indexed by the attraction/repulsion ratio. t-SNE is at ratio 1, UMAP resembles t-SNE with exaggeration around 4, and Laplacian eigenmaps is the limit. ForceAtlas2 sits at a different point on the same family. Stronger attraction gives tighter clusters and more visible continuous structure; weaker attraction gives finer local detail.
3. **Contrastive learning** (Damrich, Böhm, Hamprecht & Kobak 2023). t-SNE is equivalent to noise-contrastive estimation with a learned normalizer, and UMAP to negative sampling with a fixed one. Varying the normalization interpolates between them, and the same lens connects neighbor embeddings to self-supervised contrastive representation learning.

**Initialization** (Kobak & Linderman 2021). With matched initialization (PCA or spectral), t-SNE and UMAP preserve global structure comparably. UMAP's apparent global advantage came mostly from its default spectral initialization versus t-SNE's random one.

Together these suggest one family of methods with two knobs that matter most: the **attraction–repulsion balance** and the **initialization**. The fuzzy-simplicial-set machinery mainly determines the kNN kernel *[this summarizes the cited authors' interpretation; McInnes et al. present the topological view as the method's foundation]*.

## 3. What is proven

- **For t-SNE**, there are cluster-recovery results in the early-exaggeration regime:
  - Arora, Hu & Kothari (2018);
  - Linderman & Steinerberger (2019);
  - Cai & Ma (2022), who analyse the stages of the t-SNE optimization for clustered data.
- **For UMAP**, comparable guarantees for the actual algorithm (negative sampling, fixed epoch schedule, clipping) are not established *[to my knowledge as of 2026]*. The attraction-dominated limit connects to spectral embeddings, for which consistency results exist (Laplacian eigenmaps / spectral clustering converge to Laplace–Beltrami eigenfunctions under manifold sampling assumptions). There is no theorem saying UMAP's 2-D output inherits them.
- **The construction itself.** Lemma 1 of McInnes et al. (a locally constant metric makes geodesic distance proportional to ambient distance within a normalized ball) is sound under its assumption. The assumption, that data are uniformly distributed on the manifold, is imposed by construction rather than tested.

## 4. Faithfulness and its critics

- **What is reliably preserved:** kNN relations. Evaluations typically find high kNN recall and trustworthiness (Venna & Kaski 2001).
- **What is not preserved:**
  - inter-cluster distances;
  - cluster sizes and densities (the per-point normalization removes density by design; densMAP adds it back);
  - continuity: continuous trajectories can break into islands.
- **Single-cell critique.** Chari & Pachter (2023), "The specious art of single-cell genomics", argue that t-SNE/UMAP maps distort distances so much that biological conclusions drawn from them are unsafe. They show near-arbitrary shapes can be produced with similar local preservation. Responses argue that such maps are for visualization, not inference *[active debate]*.
- **Evaluation practice.** Common local measures are trustworthiness and continuity, kNN preservation and co-ranking matrices (Lee & Verleysen 2009). Global measures include rank correlation of pairwise distances and random-triplet accuracy (used in PaCMAP's evaluation, Wang, Huang, Rudin & Shaposhnik 2021). No single metric captures "faithful", and reported rankings of methods depend on the metric.
- **Double dipping.** Clustering on a UMAP embedding and then testing differences between those clusters on the same data inflates significance. Selective-inference corrections are an open applied problem.

## 5. Variants, extensions and competitors

| Method | Idea | Note |
|---|---|---|
| Parametric UMAP (Sainburg, McInnes & Gentner 2021) | Neural encoder trained on the UMAP loss | Fast inference; semi-supervised; optional reconstruction loss |
| densMAP (Narayan, Berger & Cho 2021) | Adds a term matching local radius in input vs embedding | Restores density information |
| AlignedUMAP (in `umap-learn` 0.5) | Joint embeddings of related datasets with an alignment penalty | Time series of embeddings, parameter sweeps |
| Supervised / semi-supervised UMAP | Fuzzy intersection with a label graph | Metric learning flavour |
| Non-Euclidean outputs | `output_metric` such as haversine or hyperbolic | Spherical or hyperbolic maps |
| GPU UMAP (RAPIDS cuML; Nolet et al. 2021) | GPU kNN and SGD | Large speedups on millions of points |
| LargeVis (Tang et al. 2016) | Edge sampling + negative sampling for a t-SNE-like loss | UMAP's direct algorithmic predecessor |
| TriMap (Amid & Warmuth 2019) | Triplet constraints | Better global structure on some data |
| PaCMAP (Wang et al. 2021) | Near, mid-near and far pairs with a phased schedule | Designed to balance local and global |
| PHATE (Moon et al. 2019) | Diffusion potential distances | Trajectories and continuous structure |
| openTSNE / FIt-SNE (Linderman et al. 2019) | FFT-accelerated t-SNE with `transform` | Closes most of UMAP's speed gap |

## 6. Applications that shaped the method

- **Single-cell atlases.** The common workflow is PCA (about 50 components) → kNN graph → Leiden clustering → UMAP for display (Scanpy, Seurat). UMAP is downstream of the clustering, and the same kNN graph often feeds both.
- **Population genetics.** Diaz-Papkovich, Anderson-Trocmé, Ben-Eghan & Gravel (2019) used UMAP to reveal fine population structure in large genomic cohorts.
- **Topic modelling on embeddings.** In BERTopic (Grootendorst 2022), document embeddings go through UMAP (to about 5 dimensions) and then HDBSCAN, then a class-based TF-IDF. UMAP serves as general dimensionality reduction here, not visualization.
- **Embedding inspection** for language and vision models, typically with cosine metric and interactive tools.

## 7. Open problems

1. **Guarantees for the algorithm as run.** Cluster-recovery, connectivity or topology-preservation theorems for UMAP with negative sampling, clipping and a finite epoch schedule.
2. **Choosing hyperparameters without looking.** k, `min_dist` and the effective attraction–repulsion balance change the qualitative picture. Principled, data-driven selection with stability guarantees is lacking.
3. **Multiscale faithfulness.** No current method preserves local neighborhoods, mesoscale geometry and global distances together in 2-D. Characterize the trade-off and its lower bounds; some distortion is unavoidable by dimension arguments.
4. **Uncertainty for embeddings.** Per-point or per-region confidence (bootstrap, ensembles, perturbation stability) that is cheap and standardized.
5. **Inference after embedding.** Valid statistical testing for clusters found on embeddings, given that the selection used the same data.
6. **Streaming and dynamic data.** Incremental graph updates and layouts that stay comparable over time without re-running from scratch.
7. **Understanding negative sampling.** A full account of the effective objective's minimizers, and of how m, k and n interact with layout geometry.

## 8. References (seminal → modern)

- Tenenbaum, J., de Silva, V. & Langford, J. (2000). *A global geometric framework for nonlinear dimensionality reduction.* (Isomap.)
- Roweis, S. & Saul, L. (2000). *Nonlinear dimensionality reduction by locally linear embedding.*
- Venna, J. & Kaski, S. (2001). *Neighborhood preservation in nonlinear projection methods: an experimental study.*
- Belkin, M. & Niyogi, P. (2003). *Laplacian eigenmaps for dimensionality reduction and data representation.*
- Coifman, R. & Lafon, S. (2006). *Diffusion maps.*
- van der Maaten, L. & Hinton, G. (2008). *Visualizing data using t-SNE.*
- Spivak, D. (2009). *Metric realization of fuzzy simplicial sets.* (Unpublished manuscript.)
- Lee, J. & Verleysen, M. (2009). *Quality assessment of dimensionality reduction: rank-based criteria.*
- Dong, W., Charikar, M. & Li, K. (2011). *Efficient k-nearest neighbor graph construction for generic similarity measures.* (NN-descent.)
- Jacomy, M., Venturini, T., Heymann, S. & Bastian, M. (2014). *ForceAtlas2, a continuous graph layout algorithm.*
- Tang, J., Liu, J., Zhang, M. & Mei, Q. (2016). *Visualizing large-scale and high-dimensional data.* (LargeVis.)
- McInnes, L., Healy, J. & Melville, J. (2018). *UMAP: uniform manifold approximation and projection for dimension reduction.* arXiv:1802.03426.
- McInnes, L., Healy, J., Saul, N. & Großberger, L. (2018). *UMAP: uniform manifold approximation and projection.* JOSS.
- Arora, S., Hu, W. & Kothari, P. (2018). *An analysis of the t-SNE algorithm for data visualization.*
- Becht, E. et al. (2019). *Dimensionality reduction for visualizing single-cell data using UMAP.* Nature Biotechnology.
- Amid, E. & Warmuth, M. (2019). *TriMap: large-scale dimensionality reduction using triplets.*
- Moon, K. et al. (2019). *Visualizing structure and transitions in high-dimensional biological data.* (PHATE.)
- Linderman, G. et al. (2019). *Fast interpolation-based t-SNE for improved visualization of single-cell RNA-seq data.* (FIt-SNE.)
- Linderman, G. & Steinerberger, S. (2019). *Clustering with t-SNE, provably.*
- Diaz-Papkovich, A. et al. (2019). *UMAP reveals cryptic population structure and phenotype heterogeneity in large genomic cohorts.*
- Kobak, D. & Linderman, G. (2021). *Initialization is critical for preserving global data structure in both t-SNE and UMAP.*
- Damrich, S. & Hamprecht, F. (2021). *On UMAP's true loss function.*
- Sainburg, T., McInnes, L. & Gentner, T. (2021). *Parametric UMAP embeddings for representation and semisupervised learning.*
- Narayan, A., Berger, B. & Cho, H. (2021). *Assessing single-cell transcriptomic variability through density-preserving data visualization.* (densMAP.)
- Wang, Y., Huang, H., Rudin, C. & Shaposhnik, Y. (2021). *Understanding how dimension reduction tools work: an empirical approach to deciphering t-SNE, UMAP, TriMap, and PaCMAP.*
- Böhm, J. N., Berens, P. & Kobak, D. (2022). *Attraction-repulsion spectrum in neighbor embeddings.*
- Cai, T. T. & Ma, R. (2022). *Theoretical foundations of t-SNE for visualizing high-dimensional clustered data.*
- Grootendorst, M. (2022). *BERTopic: neural topic modeling with a class-based TF-IDF procedure.*
- Damrich, S., Böhm, J. N., Hamprecht, F. & Kobak, D. (2023). *From t-SNE to UMAP with contrastive learning.*
- Chari, T. & Pachter, L. (2023). *The specious art of single-cell genomics.*

## 9. Links to related problems

- **In this registry (machine learning):**
  - *t-SNE*: the closest relative. Its Level 6 covers the same unification from the t-SNE side.
  - *Principal component analysis (PCA)*: standard pre-reduction, a possible initialization, and the linear baseline that UMAP's nonlinearity is measured against.
  - *k-nearest neighbors* and *Hierarchical navigable small world graphs (HNSW)*: the kNN graph is UMAP's input, and approximate kNN indexes make it scale.
  - *DBSCAN*: its hierarchical descendant HDBSCAN is the usual clusterer on UMAP outputs.
  - *k-means* and *Hierarchical agglomerative clustering (Ward)*: alternatives for clustering the embedding, with the same double-dipping caveat.
  - *Graph convolutional networks (GCN)*: also operate on kNN or similarity graphs with normalized Laplacians.
  - *Transformer (self-attention)*, *BERT*, *Contrastive language–image pre-training (CLIP)*: their embedding spaces are what UMAP is most often used to inspect. CLIP's contrastive objective is a cousin of UMAP's negative sampling.
- **Neighbouring problems:**
  - Force-directed graph drawing.
  - Spectral clustering and Laplacian eigenmaps.
  - Metric multidimensional scaling.
  - Topological data analysis (Mapper, persistent homology), which shares UMAP's topological motivation.
  - Self-supervised contrastive learning (word2vec negative sampling, InfoNCE).

*Uncertainty flags:* the claim that no cluster-recovery guarantees exist for UMAP's actual algorithm reflects my reading of the literature through 2026 and could be outdated. Damrich & Hamprecht's and Böhm et al.'s conclusions are interpretations backed by experiments on specific datasets. The "UMAP ≈ t-SNE with exaggeration about 4" correspondence is approximate and visual, not an identity. The single-cell faithfulness debate (Chari & Pachter and responses) is unresolved.
