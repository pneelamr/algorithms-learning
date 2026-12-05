# Hierarchical navigable small world graphs (HNSW) — Level 4: Undergraduate CS

> **Example problems:** Semantic search over text embeddings, Image similarity search, Retrieval for retrieval-augmented generation (RAG)  ·  **Type:** Unsupervised — approximate nearest-neighbor search (graph index)  ·  **Guarantee:** No formal recall guarantee (approximate); search cost grows roughly logarithmically with n in practice (Malkov & Yashunin); O(n·M) memory for M links per node
> **Used for:** Fast approximate nearest-neighbor search over millions of embedding vectors
> **Level 4 of 6** — undergrad: precise statement, the four routines, pseudocode, Big-O, parameters, correctness intuition, Python, mermaid. See sibling files for other levels.

---

## Problem statement

**Input (offline):** a set S = {x₁, …, xₙ} ⊂ ℝᵈ and a distance δ: Euclidean ‖x − y‖₂, or for embeddings usually cosine distance 1 − ⟨x, y⟩/(‖x‖‖y‖), or the inner product.

**Query (online):** a point q ∈ ℝᵈ and an integer k. Return k points of S with small δ(q, ·).

The **exact** k-nearest-neighbor answer N_k(q) costs Θ(nd) per query by brute force. In high dimensions, space-partitioning trees (k-d trees) degrade to nearly that, the "curse of dimensionality". HNSW answers **approximately**, and quality is measured empirically by

**recall@k** = |returned ∩ N_k(q)| / k, averaged over a set of test queries.

There is no worst-case bound on recall or on query time (Level 5). What HNSW offers is a tunable, empirically excellent trade-off between recall and speed.

## The data structure

A stack of proximity graphs G₀ ⊇ G₁ ⊇ … ⊇ G_L over nested subsets of S:

- **Level assignment.** Each inserted element draws its top layer ℓ = ⌊−ln(U) · m_L⌋ with U ~ Uniform(0, 1]. Then P(ℓ ≥ j) = e^{−j/m_L}. With the standard m_L = 1/ln M this is **M^{−j}**, so each layer holds about 1/M of the elements of the layer below, exactly like a skip list with promotion probability 1/M.
- **Links.** On each layer an element keeps at most M_max neighbors (M_max = M on upper layers, M_max0 = 2M on layer 0).
- **Entry point.** A single element on the top layer L.

## The four routines (Malkov & Yashunin, Algorithms 1–5)

```
SEARCH-LAYER(q, entry_points, ef, layer):          # best-first beam search on one layer
    visited ← set(entry_points)
    C ← min-heap of entry_points by δ(q, ·)        # candidates still to expand
    W ← max-heap of entry_points by δ(q, ·)        # best ef found so far
    while C not empty:
        c ← pop nearest from C
        f ← furthest element of W
        if δ(q, c) > δ(q, f): break                # nothing left can improve W
        for e in neighbors(c, layer):
            if e ∉ visited:
                visited.add(e)
                if |W| < ef or δ(q, e) < δ(q, furthest(W)):
                    push e into C and W
                    if |W| > ef: remove furthest from W
    return W

SELECT-NEIGHBORS-HEURISTIC(base, candidates, M):    # keep diverse links, not a clump
    R ← []
    for e in candidates in order of increasing δ(base, e):
        if |R| = M: break
        if δ(base, e) < δ(e, r) for every r ∈ R:    # e is closer to base than to any kept link
            R.append(e)
    return R                                        # (variants refill R with pruned candidates)

INSERT(x):
    ℓ ← ⌊−ln(U) · m_L⌋
    ep ← entry point;  L ← top layer
    for lc ← L down to ℓ+1:                         # greedy descent, beam of 1
        ep ← nearest of SEARCH-LAYER(x, ep, 1, lc)
    for lc ← min(L, ℓ) down to 0:
        W ← SEARCH-LAYER(x, ep, efConstruction, lc)
        N ← SELECT-NEIGHBORS-HEURISTIC(x, W, M)
        add bidirectional edges x ↔ e for all e ∈ N on layer lc
        for e in N:
            if degree(e, lc) > M_max(lc):           # M_max0 = 2M on layer 0
                neighbors(e, lc) ← SELECT-NEIGHBORS-HEURISTIC(e, neighbors(e, lc), M_max(lc))
        ep ← W                                      # whole beam seeds the next layer
    if ℓ > L: entry point ← x

K-NN-SEARCH(q, k, ef):                              # ef ≥ k
    ep ← entry point
    for lc ← L down to 1:
        ep ← nearest of SEARCH-LAYER(q, ep, 1, lc)
    W ← SEARCH-LAYER(q, ep, ef, 0)
    return k nearest elements of W
```

**Why the heuristic, not "the M nearest".** In a dense cluster, the M nearest candidates are all in the same clump, so the new element gets no link pointing out of it and the graph fragments. The heuristic keeps candidate e only if e is closer to the base than to every link already kept. That keeps links pointing in different directions and preserves bridges between clusters. It is the edge rule of the **relative neighborhood graph** (Toussaint 1980), applied to the candidate set. The Level 3 example used the plain "2 nearest" rule to keep the arithmetic simple.

## Correctness and termination intuition

- **Termination.** Each element enters `visited` at most once per SEARCH-LAYER call, so each call does at most n expansions, and the descent visits L + 1 = O(log_M n) layers in expectation.
- **Why greedy routing works at all.** On the **Delaunay graph** (the dual of the Voronoi diagram), greedy search is exact: if the current vertex v isn't q's nearest neighbor, some Delaunay neighbor of v is strictly closer to q (proof at Level 5). In high dimensions the Delaunay graph is far too dense to store, so HNSW approximates a sparse subgraph that keeps the useful directions; greedy then works *most* of the time.
- **Why the beam helps.** With ef > 1, SEARCH-LAYER keeps exploring past local minima of δ(q, ·) on the graph, as Level 3 showed (ef = 1 failed, ef = 3 recovered).
- **Why the hierarchy helps.** Upper layers are sparse random samples, so their links are long. Greedy descent through them reaches the right region in O(1) expected hops per layer under favorable data assumptions, as in a skip list. Layer 0 then refines locally.

## Complexity

| Quantity | Cost | Notes |
|---|---|---|
| Expected number of layers | log_M n + O(1) | skip-list argument |
| Query, empirical | ≈ O(log n) distance computations, × d each | Malkov & Yashunin's measurements on low-dimensional and real data; not a theorem |
| Query, worst case | O(n·d) | adversarial instances exist (Level 6) |
| Build | n × (one search with ef = efConstruction) ≈ O(n log n · d) empirically | parallelizable with per-node locks |
| Memory | O(n·d) for vectors + O(n·M) for links | about 2M links per element on layer 0, plus M/(M−1) expected upper-layer links |
| Delete | mark-as-deleted, O(1) | true removal requires repairing neighbors' links |

**Concrete sizes.** For n = 10⁶ and M = 16, the expected layer sizes are 10⁶, 62,500, 3,906, 244, 15 and 1 (log₁₆ 10⁶ ≈ 4.98, so about 6 layers). A 768-dimensional float32 embedding takes 3,072 bytes, so a million of them take about 3.1 GB, while layer-0 links (32 × 4 bytes) add about 128 MB. The links are cheap next to the vectors; the hnswlib docs estimate the per-element link overhead at roughly M·8–10 bytes.

## Parameters

| Parameter | Role | Typical values |
|---|---|---|
| M | links per element per layer (2M on layer 0) | 8–64; higher for high-dimensional / high-recall data |
| efConstruction | beam width while building | 100–500; build time grows ~linearly |
| ef (efSearch) | beam width at query time; must be ≥ k | tuned per application to hit a recall target |
| m_L | level multiplier | 1/ln M (keep the default) |

**Defaults in two common libraries** (read from their source and docs, Dec 2026): hnswlib uses M = 16, ef_construction = 200 and query ef = 10, with layer-0 degree 2M and m_L = 1/ln M. FAISS's `HNSW` struct defaults to M = 32, efConstruction = 40 and efSearch = 16.

**Recall vs ef on the Level 3 synthetic run** (20,000 points, d = 32, M = 8, efConstruction = 64, 200 queries, pure-Python implementation of the routines above):

| ef | 1 | 10 | 20 | 50 | 100 |
|---|---|---|---|---|---|
| recall@1 | 0.355 | 0.900 | 0.985 | 1.000 | 1.000 |
| distances per query | 80 | 173 | 222 | 296 | 356 |

Brute force would compute 20,000. Raising ef buys recall with a sublinear increase in work.

## In Python

```python
import numpy as np
import hnswlib

emb = np.load("article_embeddings.npy").astype(np.float32)   # n × d, e.g. from a sentence encoder
n, d = emb.shape

index = hnswlib.Index(space="cosine", dim=d)   # spaces: "l2", "ip", "cosine"
index.init_index(max_elements=n, M=16, ef_construction=200)
index.add_items(emb, np.arange(n))             # build (multi-threaded)

index.set_ef(64)                               # query-time beam; must be ≥ k
q = embed("my laptop won't turn on")           # same encoder as the articles (placeholder function)
labels, distances = index.knn_query(q, k=5)    # ids of the 5 most similar articles
```

The FAISS equivalent is `faiss.IndexHNSWFlat(d, 32)`, with `index.hnsw.efSearch` set before querying. HNSW is also built into databases: pgvector added an HNSW index type in version 0.5.0 (2023-08-28), and many vector databases use it as their default in-memory index.

**Measure recall yourself.** Hold out a few hundred real queries, compute their exact neighbors once by brute force, and sweep ef until recall@k meets your target. Library defaults are not tuned for your data.

## Control flow

```mermaid
flowchart TD
    A["Query q, k, ef"] --> B["ep = entry point, lc = top layer L"]
    B --> C{"lc ≥ 1?"}
    C -- yes --> D["Greedy search on layer lc with beam 1: move to any closer neighbor until none"]
    D --> E["ep = nearest found; lc = lc − 1"]
    E --> C
    C -- no --> F["Beam search on layer 0 with beam ef"]
    F --> G{"Nearest unexpanded candidate farther than worst of best-ef list?"}
    G -- no --> H["Expand it: measure unvisited neighbors, keep the best ef"]
    H --> G
    G -- yes --> I["Return the k nearest of the best-ef list"]
```

## Where it sits

- **k-nearest neighbors** (earlier in this registry) is the classic consumer: kNN classification and regression need exactly this query, and HNSW makes it feasible at millions of training points (at the cost of exactness).
- **PCA** is a common preprocessing step: projecting embeddings to fewer dimensions shrinks memory and speeds up every distance computation, at some cost in recall.
- **t-SNE and UMAP** (later in the list) both start from a k-nearest-neighbor graph. Large-scale implementations build it with approximate methods (UMAP's reference implementation uses NN-descent rather than HNSW).
- **DBSCAN** issues range queries for every point; graph indexes can approximate them.

## One-line summary

HNSW is a skip list of proximity graphs: random geometric levels give long-range links on top and short-range links below. A greedy descent plus a beam search of width ef on the bottom layer returns approximate nearest neighbors after roughly logarithmically many distance computations in practice, with ef as the recall-vs-speed dial and no worst-case guarantee.
