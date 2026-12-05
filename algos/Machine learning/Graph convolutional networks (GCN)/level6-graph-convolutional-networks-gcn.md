# Graph convolutional networks (GCN) — Level 6: Researcher / frontier

> **Example problems:** Topic classification of papers in a citation network (Cora), Fraud detection in transaction graphs, Molecular property prediction  ·  **Type:** Semi-supervised — node classification on graphs (neural network)  ·  **Guarantee:** No global-optimum guarantee (non-convex); O(|E|·F) per layer with sparse operations; message passing can distinguish at most what the 1-WL graph-isomorphism test can (Xu et al. 2019; Morris et al. 2019)
> **Used for:** Learning from graph-structured data by repeatedly mixing each node's features with its neighbors'
> **Level 6 of 6** — researcher: the message-passing family, expressivity beyond 1-WL, over-smoothing vs over-squashing, heterophily, graph transformers, generalization theory, scale, applications, evaluation critiques, open problems, references, related problems. See sibling files for other levels.

---

## 1. Position: the paper that made GNNs mainstream

Neural networks on graphs predate the GCN. The "graph neural network" of Gori, Monfardini & Scarselli (2005) and Scarselli et al. (2009) iterated a contraction map to a fixed point. Spectral CNNs (Bruna et al. 2014) and ChebNet (Defferrard et al. 2016) imported graph signal processing. Kipf & Welling (ICLR 2017) reduced the spectral machinery to one sparse matrix product per layer, σ(ÂHW). That layer was simple, fast and strong on Cora/Citeseer/Pubmed, and it became the default baseline for a field that grew explosively.

Gilmer et al. (2017) then reframed GCN, GraphSAGE and their relatives as **message passing neural networks (MPNNs)**:

hᵥ′ = UPDATE(hᵥ, AGG{ MSG(hᵥ, h_u, e_uv) : u ∈ N(v) }).

GCN is the MPNN with a linear message, degree-normalized sum aggregation and a shared linear-plus-ReLU update. Almost every later development modifies one of those three choices, the graph the messages travel on, or the depth.

**Map of the field.**

```mermaid
flowchart TD
    GNN["Recursive GNN: Gori et al. 2005, Scarselli et al. 2009"] --> MP["Message passing view: Gilmer et al. 2017"]
    SPEC["Spectral CNN 2014 → ChebNet 2016"] --> GCN["GCN: Kipf & Welling 2017"]
    GCN --> MP
    GCN --> SAGE["GraphSAGE 2017: sampling, inductive"]
    GCN --> GAT["GAT 2018: learned attention weights"]
    GCN --> SIMP["SGC 2019, APPNP 2019: decoupled propagation"]
    MP --> GIN["GIN 2019: 1-WL power (sum + MLP)"]
    GIN --> HO["Beyond 1-WL: k-GNNs 2019, PPGN 2019, subgraph GNNs 2022, positional encodings"]
    GCN --> DEPTH["Depth pathologies: over-smoothing 2018–20, over-squashing 2021–23, rewiring"]
    GCN --> HET["Heterophily: Geom-GCN 2020, H2GCN 2020, GPR-GNN 2021, benchmark critique 2023"]
    GAT --> GT["Graph transformers: Graphormer 2021, GraphGPS 2022"]
    MP --> EQ["Geometric / E(3)-equivariant GNNs for molecules: SchNet 2017, EGNN 2021, NequIP and MACE 2022"]
    SAGE --> SCALE["Web scale: PinSage 2018, Cluster-GCN 2019, GraphSAINT 2020, OGB 2020"]
```

## 2. Architectural descendants

| Model | Change relative to GCN | Reference |
|---|---|---|
| GraphSAGE | sampled neighbours, concatenate self and aggregated neighbours, inductive | Hamilton, Ying & Leskovec 2017 |
| GAT | attention coefficients α_uv learned from features replace the fixed 1/√(d̃ᵤd̃ᵥ) | Veličković et al. 2018 |
| R-GCN | one weight matrix per edge type | Schlichtkrull et al. 2018 |
| GIN | sum aggregation + MLP update; provably 1-WL-expressive | Xu et al. 2019 |
| SGC | drop the nonlinearities: logistic regression on ÂᴷX | Wu et al. 2019 |
| APPNP | personalized-PageRank propagation after an MLP; depth without over-smoothing | Gasteiger, Bojchevski & Günnemann 2019 |
| PNA | several aggregators with degree scalers | Corso et al. 2020 |
| GCNII | initial residual + identity mapping; 64-layer GCNs that still work | Chen et al. 2020 |
| GPR-GNN | learnable polynomial filter (can be high-pass) | Chien et al. 2021 |

## 3. Expressivity beyond 1-WL

- **The ceiling.** MPNNs are bounded by 1-WL (Xu et al. 2019; Morris et al. 2019). 1-WL can't distinguish regular graphs of equal degree, can't count cycles in general, and can't detect many substructures (Chen, Chen, Villar & Bruna 2020).
- **Higher-order networks.** k-GNNs mirror k-WL (Morris et al. 2019), and PPGN reaches 3-WL power with O(n³) cost (Maron, Ben-Hamu, Serviansky & Lipman 2019). Their cost grows as n^k.
- **Subgraph GNNs** run an MPNN on many marked or deleted-node subgraphs (e.g. ESAN; Bevilacqua et al. 2022). They are strictly more expressive than 1-WL, and a broad class of them is bounded by 3-WL (Frasca et al. 2022).
- **Random node features** make MPNNs universal in a probabilistic sense (Sato, Yamada & Kashima 2021; Abboud et al. 2021), at the cost of invariance holding only in expectation.
- **Positional encodings** from Laplacian eigenvectors or random walks add global position. Sign and basis ambiguities of eigenvectors need care (SignNet/BasisNet, Lim et al. 2023).
- **Logical characterization.** Barceló et al. (2020) show that the node classifiers expressible by aggregate-combine GNNs (with readout) match a fragment of first-order logic with counting.
- **Depth/width trade-offs.** Loukas (2020) proves lower bounds: MPNNs need depth × width to grow polynomially in n for problems such as cycle detection and diameter estimation.

**A quantitative frontier.** 1-WL equivalence is binary. Recent work measures expressivity by which **homomorphism counts** of small patterns an architecture can compute, which gives a finer hierarchy. *[An active 2023–24 line of work; specific hierarchy results are recalled rather than re-checked.]*

## 4. Depth: over-smoothing and over-squashing

- **Over-smoothing.** Representations converge toward the degree-weighted constant (Li, Han & Wu 2018), exponentially in depth when weights are bounded (Oono & Suzuki 2020; Cai & Wang 2020). Rusch, Bronstein & Mishra (2023) survey the definitions, which differ subtly (Dirichlet-energy decay vs distance to a subspace) and are not always equivalent.
- **Over-squashing.** Information from an exponentially growing r-hop ball must pass through a fixed-width vector. Alon & Yahav (2021) showed this blocks long-range tasks. Topping et al. (2022) tied it to negative Ricci curvature of bottleneck edges and proposed curvature-based **rewiring**. Di Giovanni et al. (2023) bound the sensitivity ∂h_v/∂x_u through powers of Â, which makes the depth/width/topology trade-off explicit.
- **The tension.** Adding edges or depth relieves over-squashing but accelerates over-smoothing. Graph transformers sidestep both by attending globally, at O(n²) cost or with sparse or linear attention.
- **Practical status.** Residual connections, normalization, jumping knowledge, and decoupled propagation make moderately deep GNNs trainable, but on most node-classification benchmarks 2–4 layers remain competitive.

## 5. Heterophily

GCN's low-pass bias fails when connected nodes tend to differ. Responses include:

- **Separating ego and neighbour embeddings, and using higher-order neighbourhoods** (H2GCN; Zhu et al. 2020).
- **Geometric aggregation** (Geom-GCN; Pei et al. 2020).
- **Signed or high-pass filters** (GPR-GNN, FAGCN).

Then Platonov et al. (ICLR 2023) found that two popular heterophily benchmarks (squirrel, chameleon) contain many duplicate nodes that leak between train and test. On cleaned and new heterophilous datasets, well-tuned classic GNNs with residual connections were competitive with specialized heterophily models. **Whether heterophily needs new architectures, or mostly better baselines and data, is unsettled.** *[Benchmark-level claims; individual numbers vary by tuning.]*

## 6. Graph transformers

Global self-attention over nodes, with structural encodings so that the graph isn't ignored:

- **Graphormer** (Ying et al., NeurIPS 2021): shortest-path and degree encodings; strong on molecular property prediction (OGB-LSC PCQM4M).
- **SAN, GraphGPS** (Kreuzer et al. 2021; Rampášek et al., NeurIPS 2022): combine local message passing with global attention plus positional and structural encodings.

The trade-offs are quadratic cost and the need for good encodings. Meanwhile, careful tuning of classic MPNNs has repeatedly narrowed the reported gaps on standard node-classification benchmarks.

## 7. Theory of learning on graphs

- **Generalization bounds** for MPNNs via Rademacher complexity (Garg, Jegelka & Jaakkola 2020) and PAC-Bayes (Liao, Urtasun & Zemel 2021). These scale with depth, the maximum degree and weight norms. *[Exact dependence on degree differs between papers.]*
- **Transferability:** GNNs with fixed weights converge on sequences of graphs sampled from a common graphon, so models trained on small graphs transfer to larger ones from the same family (Ruiz, Chamon & Ribeiro 2020; Keriven, Bietti & Vaiter 2020). Size generalization can still fail when local degree patterns change (Yehudai et al. 2021).
- **Optimization:** linearized and NTK-style analyses exist (Graph NTK; Du et al. 2019), but there is no general account of when GCN training finds good minima.
- **Semi-supervised theory:** under contextual stochastic block models, one graph convolution provably improves linear separability of the classes, by a factor depending on intra- versus inter-class edge density (Baranwal, Fountoulakis & Jagannath 2021). *[Recalled; conditions are model-specific.]*

## 8. Scale and systems

- **PinSage** (Ying et al., KDD 2018) ran GraphSAGE-style convolutions with random-walk neighbourhoods on Pinterest's billions-of-nodes pin–board graph. It was an early demonstration of web-scale GNN recommendations. *[Graph size as recalled: about 3 billion nodes and 18 billion edges.]*
- **Sampling and partitioning:** FastGCN, VR-GCN, Cluster-GCN, GraphSAINT (Level 5); GNNAutoScale (Fey et al. 2021) uses historical embeddings for constant-memory training.
- **Precomputation:** SGC and SIGN turn propagation into feature engineering, so training becomes an embarrassingly parallel MLP.
- **Benchmarks:** the Open Graph Benchmark (Hu et al. 2020) and OGB-LSC (Hu et al. 2021) replaced Cora-scale evaluation with million- to billion-edge graphs and realistic splits.
- **Libraries:** PyTorch Geometric (Fey & Lenssen 2019; on PyPI since May 2018) and DGL (Wang et al. 2019).

## 9. Applications (selected)

- **Molecules and materials.** Message passing on atoms and bonds (Duvenaud et al. 2015; Gilmer et al. 2017 on QM9). E(3)-equivariant networks (SchNet 2017; EGNN, Satorras, Hoogeboom & Welling 2021; NequIP and MACE 2022) power machine-learned interatomic potentials. A directed MPNN (Chemprop) guided the antibiotic discovery reported by Stokes et al. (Cell 2020). GNoME (Merchant et al., Nature 2023) used GNNs to screen crystal stability at scale.
- **Fraud and finance.** Transaction graphs, e.g. the Elliptic Bitcoin dataset (Weber et al. 2019), where GCNs were compared against feature-only models. *[In that study, random forests on node features were reported to be competitive; graph signal helped mainly in combination.]*
- **Traffic and logistics.** Diffusion-convolutional recurrent networks (DCRNN; Li et al. 2018), and GNN-based travel-time estimation deployed in Google Maps (Derrow-Pinion et al., CIKM 2021).
- **Science at scale.** Mesh-based GNN simulators (Sanchez-Gonzalez et al. 2020; Pfaff et al. 2021). GraphCast (Lam et al., Science 2023) uses a multi-mesh message-passing network for medium-range weather forecasting.

## 10. Open problems

1. **Expressivity vs efficiency.** Is there a natural architecture strictly above 1-WL, with near-linear cost in |E|, that is also useful on real benchmarks? Which substructure counts actually matter for which tasks?
2. **Reconciling over-smoothing and over-squashing.** Is there a principled depth/rewiring/width design that provably avoids both for a given graph family?
3. **When do graphs help?** We lack predictive criteria, beyond homophily ratios, for when message passing beats a feature-only model, and for how to choose the propagation operator from data.
4. **Generalization across graph sizes and distributions,** with bounds that are non-vacuous in practice.
5. **Evaluation.** Leakage-free, statistically sound benchmarks for node classification, link prediction and heterophily. Cora-sized datasets can't separate modern methods reliably.
6. **Explanations and robustness.** GNN explanations (GNNExplainer, Ying et al. 2019) are post hoc and unstable. Adversarial edge perturbations (Zügner, Akbarnejad & Günnemann 2018) can flip predictions, and certified robustness for graph structure is still limited.
7. **Scaling laws and foundation models for graphs.** Can pretraining on many graphs transfer the way it does for text? Results so far are domain-specific (molecules, materials) rather than general.

## 11. References (seminal → modern)

- Gori, M., Monfardini, G. & Scarselli, F. (2005). *A new model for learning in graph domains.* IJCNN.
- Scarselli, F. et al. (2009). *The graph neural network model.* IEEE TNN.
- Hammond, D., Vandergheynst, P. & Gribonval, R. (2011). *Wavelets on graphs via spectral graph theory.* ACHA.
- Bruna, J., Zaremba, W., Szlam, A. & LeCun, Y. (2014). *Spectral networks and locally connected networks on graphs.* ICLR.
- Defferrard, M., Bresson, X. & Vandergheynst, P. (2016). *Convolutional neural networks on graphs with fast localized spectral filtering.* NeurIPS.
- Yang, Z., Cohen, W. & Salakhutdinov, R. (2016). *Revisiting semi-supervised learning with graph embeddings.* ICML. (The Planetoid splits.)
- **Kipf, T. & Welling, M. (2017).** *Semi-supervised classification with graph convolutional networks.* ICLR.
- Gilmer, J. et al. (2017). *Neural message passing for quantum chemistry.* ICML.
- Hamilton, W., Ying, R. & Leskovec, J. (2017). *Inductive representation learning on large graphs.* NeurIPS.
- Veličković, P. et al. (2018). *Graph attention networks.* ICLR.
- Li, Q., Han, Z. & Wu, X.-M. (2018). *Deeper insights into graph convolutional networks for semi-supervised learning.* AAAI.
- Shchur, O. et al. (2018). *Pitfalls of graph neural network evaluation.* NeurIPS R2L workshop.
- Ying, R. et al. (2018). *Graph convolutional neural networks for web-scale recommender systems.* KDD.
- Schlichtkrull, M. et al. (2018). *Modeling relational data with graph convolutional networks.* ESWC.
- Xu, K., Hu, W., Leskovec, J. & Jegelka, S. (2019). *How powerful are graph neural networks?* ICLR.
- Morris, C. et al. (2019). *Weisfeiler and Leman go neural: higher-order graph neural networks.* AAAI.
- Wu, F. et al. (2019). *Simplifying graph convolutional networks.* ICML.
- Gasteiger (Klicpera), J., Bojchevski, A. & Günnemann, S. (2019). *Predict then propagate: graph neural networks meet personalized PageRank.* ICLR.
- Chiang, W.-L. et al. (2019). *Cluster-GCN.* KDD.
- Fey, M. & Lenssen, J. E. (2019). *Fast graph representation learning with PyTorch Geometric.* ICLR RLGM workshop.
- Oono, K. & Suzuki, T. (2020). *Graph neural networks exponentially lose expressive power for node classification.* ICLR.
- Zeng, H. et al. (2020). *GraphSAINT: graph sampling based inductive learning method.* ICLR.
- Zhu, J. et al. (2020). *Beyond homophily in graph neural networks: current limitations and effective designs.* NeurIPS.
- Chen, M. et al. (2020). *Simple and deep graph convolutional networks.* ICML.
- Hu, W. et al. (2020). *Open Graph Benchmark: datasets for machine learning on graphs.* NeurIPS.
- Loukas, A. (2020). *What graph neural networks cannot learn: depth vs width.* ICLR.
- Alon, U. & Yahav, E. (2021). *On the bottleneck of graph neural networks and its practical implications.* ICLR.
- Chien, E., Peng, J., Li, P. & Milenkovic, O. (2021). *Adaptive universal generalized PageRank graph neural network.* ICLR.
- Ying, C. et al. (2021). *Do transformers really perform bad for graph representation?* NeurIPS. (Graphormer.)
- Topping, J. et al. (2022). *Understanding over-squashing and bottlenecks on graphs via curvature.* ICLR.
- Rampášek, L. et al. (2022). *Recipe for a general, powerful, scalable graph transformer.* NeurIPS. (GraphGPS.)
- Platonov, O. et al. (2023). *A critical look at the evaluation of GNNs under heterophily: are we really making progress?* ICLR.
- Rusch, T. K., Bronstein, M. & Mishra, S. (2023). *A survey on oversmoothing in graph neural networks.* arXiv.
- Lam, R. et al. (2023). *Learning skillful medium-range global weather forecasting.* Science. (GraphCast.)

## 12. Links to related problems

- **In this registry (machine learning):**
  - *Multilayer perceptron:* a GCN with Â = I.
  - *Logistic regression:* SGC is logistic regression on ÂᴷX.
  - *PCA:* Laplacian eigenmaps and spectral embeddings are the graph-side cousins; eigenvector positional encodings feed graph transformers.
  - *k-nearest neighbors / HNSW:* build kNN graphs for non-graph data; label propagation is graph-diffused nearest-neighbour voting.
  - *Transformer:* attention is message passing on a complete graph; graph transformers merge the two.
  - *t-SNE / UMAP:* both start from a kNN graph; UMAP's fuzzy graph is a weighted adjacency.
  - *SHAP:* explaining GNN predictions (GNNExplainer, Shapley-based node and edge attributions).
- **Graph theory and algorithms:** Weisfeiler–Leman colour refinement and graph isomorphism, spectral graph theory and Cheeger inequalities (bottlenecks), PageRank and random walks (APPNP), stochastic block models (theory of when convolution helps).
- **Classical semi-supervised learning:** label propagation, manifold regularization, graph-cut methods.

*Uncertainty flags:* the PinSage graph size, the contextual-SBM separability factor, the Elliptic findings and the homomorphism-expressivity hierarchy are recalled, not re-verified. Benchmark rankings in §§5–6 move with tuning effort and splits. Cora statistics and homophily (0.810), the PyG version history and its example accuracy (0.8150) were checked against the original data release, PyPI and the PyG docs in December 2026.
