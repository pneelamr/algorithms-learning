# Hierarchical navigable small world graphs (HNSW) — Level 5: Graduate

> **Example problems:** Semantic search over text embeddings, Image similarity search, Retrieval for retrieval-augmented generation (RAG)  ·  **Type:** Unsupervised — approximate nearest-neighbor search (graph index)  ·  **Guarantee:** No formal recall guarantee (approximate); search cost grows roughly logarithmically with n in practice (Malkov & Yashunin); O(n·M) memory for M links per node
> **Used for:** Fast approximate nearest-neighbor search over millions of embedding vectors
> **Level 5 of 6** — graduate: greedy routing on Delaunay graphs, the RNG pruning rule and its degree bound, skip-list analysis of the hierarchy, what is and isn't proved, edge cases, systems optimizations. See sibling files for other levels.

---

## 1. Setup and notation

(X, δ) is a metric space (usually ℝᵈ with ℓ₂ or angular distance), S ⊂ X with |S| = n, and q ∈ X a query. N_k(q) is the set of k nearest points of S.

- **c-approximate NN:** return p with δ(q, p) ≤ c · δ(q, N₁(q)).
- **recall@k:** |output ∩ N_k(q)| / k. This is what practitioners measure; HNSW has no guarantee on either quantity.
- **Doubling dimension** dim(X): the smallest D such that every ball can be covered by 2^D balls of half its radius. Most positive ANN results for graph methods assume bounded D, because ℝᵈ itself has D = Θ(d).

A **proximity graph** G = (S, E). **Greedy routing** from v: repeatedly move to argmin over u ∈ N(v) ∪ {v} of δ(q, u), stopping at a local minimum. **Beam search** with width ef is SEARCH-LAYER from Level 4. With ef = 1 it reduces to greedy routing.

## 2. When greedy routing is exact

**Theorem (Delaunay graphs).** Let S ⊂ ℝᵈ be in general position and G = DT(S) its Delaunay graph. For every q ∈ ℝᵈ, greedy routing on G from any start vertex terminates at N₁(q).

*Proof.* Suppose the current vertex v isn't q's nearest neighbor. Then q ∉ Vor(v), the Voronoi cell of v. Walk along the segment from v to q and let p be the point where it leaves Vor(v). Generically p lies on a facet shared with Vor(u) for some u, and a shared facet means (u, v) ∈ DT(S). Points on that facet are equidistant from u and v, so δ(u, p) = δ(v, p), and

δ(u, q) ≤ δ(u, p) + δ(p, q) = δ(v, p) + δ(p, q) = δ(v, q).

Equality would force u to lie on the ray from q through p beyond p at distance δ(v, p) from p, which is v itself; so the inequality is strict. Each step strictly decreases δ(q, ·) over a finite set, so greedy terminates, and it can only stop at the nearest neighbor. ∎

**Why this doesn't settle the problem.**

- Delaunay graphs of n points in ℝᵈ can have Θ(n²) edges once d ≥ 3, and computing them costs n^{Θ(d)}.
- In a general metric space with no coordinates, no proper subgraph of the complete graph guarantees exact greedy search for *all* queries (Navarro 2002). *[Recalled from the spatial-approximation literature; the precise statement assumes an arbitrary metric.]*
- For queries that are **themselves dataset points**, sparser *monotonic search networks* suffice (Dearholt, Gonzales & Kurup 1988). NSG's MRNG (Fu et al. 2019) is one: it contains a monotone path between every pair of points.

Practical graph indexes are therefore **sparse approximations** of the Delaunay graph, chosen so that greedy plus a beam rarely fails on real data.

## 3. The pruning rule: relative neighborhood graphs and a degree bound

The **relative neighborhood graph** (Toussaint 1980) keeps edge (u, v) iff no w satisfies max(δ(u, w), δ(v, w)) < δ(u, v). HNSW's SELECT-NEIGHBORS-HEURISTIC applies this test restricted to the candidate list: scanning candidates by increasing distance from the base b, it keeps e iff δ(b, e) < δ(e, r) for every already-kept r.

**Lemma (angular separation).** In ℝᵈ with Euclidean distance, any two neighbors r, e kept by the heuristic subtend an angle > 60° at b.

*Proof.* Suppose r was kept before e, so δ(b, r) ≤ δ(b, e). Keeping e requires δ(b, e) < δ(e, r). In the triangle (b, r, e), the side e–r is therefore strictly the longest, so the angle opposite it, at b, is strictly the largest, which means it is > 60°. ∎

**Corollary.** The out-degree is at most the maximum number of unit vectors in ℝᵈ with pairwise angles > 60°. That count is at most the kissing number τ(d) and is 2^{Θ(d)}, independent of n. In low intrinsic dimension this is a small constant, so the cap M_max rarely bites. In high dimension the rule alone could keep exponentially many links, which is why M_max exists.

**The α-generalization.** Vamana (DiskANN; Subramanya et al. 2019) prunes e if α · δ(r, e) ≤ δ(b, e) for some kept r, with α ≥ 1. α = 1 is the RNG test. α > 1 keeps more long edges, so greedy makes geometric progress per hop toward the query. Indyk & Xu (2023) prove that the α > 1 version built with full ("slow") preprocessing answers (α+1)/(α−1)+ε approximate queries in roughly O(log Δ) steps for data of bounded doubling dimension, where Δ is the aspect ratio. *[Bound as recalled from the paper; the degree also grows like α^{O(D)} log Δ.]* No comparable theorem is known for HNSW's construction.

## 4. The hierarchy: a skip list of graphs

**Level distribution.** ℓ = ⌊−ln U · m_L⌋ gives P(ℓ ≥ j) = e^{−j/m_L}. With m_L = 1/ln M this is M^{−j}: geometric with ratio 1/M.

- **Expected layer sizes:** n·M^{−j}.
- **Expected top layer:** E[L] ≤ Σ_{j≥1} min(1, n M^{−j}) = log_M n + O(1).
- **Expected links per element:** at most 2M on layer 0, plus Σ_{j≥1} M^{−j} · M = M/(M−1) on upper layers. Memory is therefore (2M + O(1)) · n link slots.

**Why m_L = 1/ln M.** Malkov & Yashunin describe it as the skip-list choice p = 1/M, which keeps the overlap between an element's neighborhoods on adjacent layers to about one element on average. Their experiments found search time roughly flat near this value: larger m_L adds layers whose neighborhoods overlap and wastes hops, and m_L → 0 collapses to a single layer, i.e. the flat NSW graph of Malkov et al. (2014).

**Small-world view.** Kleinberg (2000) showed that on a d-dimensional lattice with one long-range link per node, drawn with probability ∝ r^{−α}, greedy routing takes polylog(n) hops **iff α = d**: long links must be spread evenly across distance scales. HNSW's layers realize this scale separation explicitly. Layer j is a random 1/M^j sample, so its typical link length is about M^{j/D} times that of layer 0 in a space of doubling dimension D.

**The O(log n) argument, and its status.** If (i) every layer's graph were Delaunay-like, so that greedy routing is exact on it, and (ii) the data had low doubling dimension, then the greedy path on layer j would leave the region already resolved by layer j+1 after O(1) expected hops. This is the skip-list argument (Pugh 1990). Summing over O(log_M n) layers gives O(log n) hops, each costing O(M·d). Neither assumption holds for HNSW's pruned graphs, so **O(log n) is an empirical scaling observed by the authors on low-dimensional and real data, not a theorem.**

## 5. Complexity derivation

- **Query:** Σ over layers of (hops) × (M_max) × d for the descent, plus the layer-0 beam: O(E · M_max0 · d), where E is the number of expanded nodes, typically a small multiple of ef. Empirically that is O((log n + ef) · M · d) on benign data. The worst case is Θ(n·d): see §6.
- **Insert:** one search with beam efConstruction on each of the element's layers (O(1) layers in expectation), plus re-pruning up to M neighbors at O(M_max² · d) each. The total build is ≈ n × that, i.e. O(n log n) empirically, and embarrassingly parallel with fine-grained per-node locks.
- **Space:** O(n·d) for the vectors plus O(n·M) for the links.

## 6. What is not guaranteed

- **No recall bound.** Beam search can terminate at a set W whose members are all local minima away from N_k(q).
- **Adversarial instances.** Indyk & Xu (2023) construct point sets on which HNSW, NSG and the fast-preprocessing variant of DiskANN must examine a constant fraction of the dataset to return even a crude approximate neighbor. *[Exact constants and instance families as recalled from the paper.]*
- **Connectivity.** Pruning removes in-links, so a node can become unreachable from the entry point. This is rare on static builds and more common after many deletions and updates.
- **Sensitivity to insertion order and random levels:** two builds of the same data differ.

## 7. Edge cases

- **Duplicates and near-duplicates.** When δ(e, r) ≈ 0, the heuristic keeps only one of a group of identical points. Large duplicate groups end up poorly linked; deduplicate first or store multiplicities.
- **Deletions.** Most libraries mark nodes deleted and filter them from results, while keeping them as routing waypoints. hnswlib can reuse deleted slots (`allow_replace_deleted`). Many deletions silently degrade recall; rebuild periodically.
- **Inner product (MIPS).** −⟨q, x⟩ is not a metric (x need not be its own nearest neighbor), so the Delaunay intuition fails. Either append √(Φ² − ‖x‖²) to each x (and 0 to q) to reduce MIPS to ℓ₂ search (Bachrach et al. 2014), or normalize to unit length so that inner product, cosine and ℓ₂ rankings coincide.
- **Filtered queries** ("nearest articles *in English* from 2025"). Post-filtering the top ef can return fewer than k results when filters are selective. Pre-filtering breaks graph connectivity. Filter-aware graphs exist (Level 6).
- **Out-of-distribution queries.** Text queries searched against image embeddings, or questions against passages, may sit far from the data manifold, where the graph's local structure is a poor guide.
- **ef < k** is an error; ef should usually be several times k.
- **Concurrency.** In hnswlib, `add_items` and `knn_query` are each thread-safe with themselves but not with each other.

## 8. Practical optimizations

- **Memory layout.** Store each element's vector and its layer-0 links contiguously, and prefetch neighbors' vectors before computing distances. Most query time is spent on cache misses, not arithmetic.
- **SIMD distance kernels** and float16/int8 vectors.
- **Quantized traversal plus exact re-ranking.** Traverse with compressed vectors (scalar or product quantization; FAISS's `IndexHNSWSQ`/`IndexHNSWPQ`), then re-rank the final candidates with full-precision vectors. This trades a little recall for a large memory saving.
- **Graph reordering.** Relabel nodes, for example in BFS order, so that neighbors sit close in memory.
- **Adaptive early termination.** Stop the layer-0 beam per query when a learned or heuristic criterion predicts the answer has converged.
- **Tune ef per query budget,** not M: M is fixed at build time, ef is free at query time.

## 9. Insertion as a state machine

```mermaid
stateDiagram-v2
    [*] --> DrawLevel: new element x
    DrawLevel --> GreedyDescent: ℓ = floor(−ln U · mL)
    GreedyDescent --> GreedyDescent: layer above ℓ, beam 1, move to nearest
    GreedyDescent --> BeamSearch: reached layer min(L, ℓ)
    BeamSearch --> SelectNeighbors: W = best efConstruction candidates
    SelectNeighbors --> Link: R = heuristic(x, W, M)
    Link --> Shrink: add x ↔ r for r in R
    Shrink --> NextLayer: re-prune any r with degree above Mmax
    NextLayer --> BeamSearch: layer − 1, seeded by W
    NextLayer --> UpdateEntry: done with layer 0
    UpdateEntry --> [*]: if ℓ above L, x becomes entry point
```

## 10. Annotated pseudocode: the full heuristic

```
SELECT-NEIGHBORS-HEURISTIC(b, C, M, layer, extend = false, keep_pruned = false):
    W ← copy of C
    if extend:                                  # add candidates' neighbors (helps very clustered data)
        for e in C: for a in neighbors(e, layer): W.add(a)
    R ← [];  P ← []                             # kept, pruned
    for e in W in order of increasing δ(b, e):
        if |R| = M: break
        if all(δ(b, e) < δ(e, r) for r in R):   # RNG test, restricted to W
            R.append(e)                         # e points into a new "direction" (angle > 60°)
        else:
            P.append(e)                         # e is shadowed by a kept r
    if keep_pruned:                             # top up to M with the nearest pruned ones
        R.extend(P[: M − |R|])                  # keeps degree up → more paths, better recall
    return R

# Vamana's α-pruning replaces the test by: all(α · δ(r, e) > δ(b, e) for r in R), α ≥ 1
```

*Design notes.* The original paper describes `extendCandidates` and `keepPrunedConnections` as optional flags; both are shown off here. Implementations differ in which of them they expose and enable, so check your library before assuming either is on.

## 11. Synthesis

HNSW combines three ideas. Greedy routing is exact on Delaunay graphs. RNG-style pruning approximates such graphs sparsely: its 60° rule caps the degree independently of n. Skip-list layering supplies long-range links at every scale. Each ingredient has a clean justification in isolation, but the combination has **no worst-case guarantee**. Its O(log n) behaviour and 95–99% recall are empirical facts about real data with low intrinsic dimension. The theory that does exist, for α-pruned graphs in doubling metrics, covers a cousin (DiskANN), not HNSW itself.
