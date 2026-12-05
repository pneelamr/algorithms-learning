# Graph convolutional networks (GCN) — Level 4: Undergraduate CS

> **Example problems:** Topic classification of papers in a citation network (Cora), Fraud detection in transaction graphs, Molecular property prediction  ·  **Type:** Semi-supervised — node classification on graphs (neural network)  ·  **Guarantee:** No global-optimum guarantee (non-convex); O(|E|·F) per layer with sparse operations; message passing can distinguish at most what the 1-WL graph-isomorphism test can (Xu et al. 2019; Morris et al. 2019)
> **Used for:** Learning from graph-structured data by repeatedly mixing each node's features with its neighbors'
> **Level 4 of 6** — undergrad: precise statement, the propagation rule, pseudocode, Big-O, inductive bias, training recipe, Python, mermaid. See sibling files for other levels.

---

## Problem statement

**Given:**

- an undirected graph G = (V, E) with N = |V| nodes and adjacency matrix A ∈ {0, 1}ᴺˣᴺ (symmetric, no self-loops);
- a node-feature matrix X ∈ ℝᴺˣᶠ;
- labels yᵢ ∈ {1, …, C} for a small subset V_L ⊂ V of nodes.

**Task (transductive semi-supervised node classification):** predict yᵢ for every i ∈ V \ V_L. Both the whole graph and all the features are visible during training; only the labels are scarce.

**Cora:** N = 2,708 papers, 5,278 undirected citation edges (5,429 citation records in the original release; 10,556 directed entries in PyTorch Geometric's copy), F = 1,433 binary word features (18.2 per paper on average), C = 7 topics. The standard "Planetoid" split (Yang, Cohen & Salakhutdinov 2016) gives 20 labels per class (|V_L| = 140), 500 validation nodes and 1,000 test nodes.

## The model (Kipf & Welling 2017)

**Renormalized adjacency:** Ã = A + I, D̃ᵢᵢ = Σⱼ Ãᵢⱼ (degree including the self-loop), and

Â = D̃^{−1/2} Ã D̃^{−1/2}, so Âᵢⱼ = 1/√(d̃ᵢ d̃ⱼ) if j = i or (i, j) ∈ E, and 0 otherwise.

**Layer rule:** H⁽ˡ⁺¹⁾ = σ(Â H⁽ˡ⁾ W⁽ˡ⁾), with H⁽⁰⁾ = X, W⁽ˡ⁾ ∈ ℝᶠˡˣᶠˡ⁺¹ learned, and σ = ReLU.

**The standard two-layer classifier:**

Z = softmax( Â · ReLU( Â X W⁽⁰⁾ ) · W⁽¹⁾ ) ∈ ℝᴺˣᶜ

**Loss:** cross-entropy on the labelled nodes only, plus weight decay:

ℒ = − Σ_{i ∈ V_L} ln Z_{i, yᵢ} + λ ‖W⁽⁰⁾‖²_F

(Kipf & Welling apply the penalty to the first layer only.)

**Node-wise (message-passing) form of one layer:**

hᵢ′ = σ( Σ_{j ∈ N(i) ∪ {i}} (1/√(d̃ᵢ d̃ⱼ)) · W h_j )

Every node uses the **same** W: it is the graph analogue of a CNN filter shared across pixel positions, hence "convolutional".

## Pseudocode (full-batch training)

```
PREPROCESS(A):
    Ã ← A + I                                   # self-loops: keep each node's own features
    d̃ ← row sums of Ã
    Â ← diag(d̃^{-1/2}) Ã diag(d̃^{-1/2})          # sparse, |E|·2 + N nonzeros
    return Â

FORWARD(Â, X, W0, W1, train):
    H ← Â (X W0)                                # multiply X·W0 first: N×F·F×H, then sparse Â
    H ← ReLU(H)
    if train: H ← dropout(H, p = 0.5)           # (Kipf also applies dropout to X)
    Z ← Â (H W1)
    return softmax(Z, row-wise)

TRAIN(A, X, y, V_L, V_val):
    Â ← PREPROCESS(A)
    W0 ← Glorot(F, 16);  W1 ← Glorot(16, C)
    for epoch in 1..200:
        P ← FORWARD(Â, X, W0, W1, train = true)
        loss ← −mean_{i ∈ V_L} log P[i, y_i] + λ‖W0‖²     # only labelled rows contribute
        Adam step on (W0, W1) with learning rate 0.01
        if validation loss hasn't improved for 10 epochs: stop      # early stopping
    return argmax over classes of FORWARD(Â, X, W0, W1, train = false)   # labels for every node
```

The labelled rows are the only ones in the loss, but gradients flow through Â into the weights from **every** node within two hops of a labelled node. That's how unlabelled nodes' features shape the classifier.

## Complexity

| Step | Time | Space |
|---|---|---|
| Build Â | O(N + \|E\|) | O(N + \|E\|) |
| X W⁽ˡ⁾ (dense) | O(N · Fₗ · Fₗ₊₁) | O(N · Fₗ₊₁) |
| Â · (XW) (sparse × dense) | O(\|E\| · Fₗ₊₁) | O(N · Fₗ₊₁) |
| One layer total | **O(\|E\| · F′ + N · F · F′)** | activations O(N · F′) |
| Parameters per layer | F · F′ (+ F′ bias) | independent of N |
| Full-batch epoch, L layers | Σₗ of the above | all activations kept for backprop: O(L · N · H) |

**Multiplication order matters.** In Â(XW) the sparse product costs |E|·F′; in (ÂX)W it costs |E|·F. The dense product costs N·F·F′ either way. With F = 1,433 and F′ = 16 on Cora, the sparse step is about 90 times cheaper in the first order.

**Cora's size:** 1,433 × 16 + 16 × 7 = 23,040 weights (23,063 with biases). Training is full-batch and takes seconds on a CPU.

**Mini-batching is the hard part.** An L-layer GCN's output at node i depends on its entire L-hop neighborhood, which grows like (average degree)ᴸ: "neighbor explosion". Sampling methods (Level 5) exist for exactly this reason.

## Why it works: inductive bias

- **Low-pass filtering.** Multiplying by Â replaces each node's features with a degree-weighted average over its closed neighborhood, which smooths the signal over the graph (Level 5 makes this spectral). If labels are smooth over the graph (**homophily**: connected nodes tend to share a class), smoothing raises the signal-to-noise ratio of each node's features.
- **Homophily on Cora** is high: 81.0% of the 5,278 edges join same-class papers (computed from the original release; Zhu et al. 2020 report the same 0.81). On low-homophily graphs vanilla GCN can underperform an MLP that ignores the edges.
- **Permutation equivariance.** Relabelling the nodes permutes the rows of Z the same way. The model can't depend on arbitrary node IDs, and that's what lets one W serve every node.
- **Expressivity ceiling.** Message passing can't distinguish nodes or graphs that the 1-dimensional Weisfeiler–Leman colour-refinement test can't (Xu et al. 2019; Morris et al. 2019). With identical input features, all nodes of a 6-cycle and all nodes of two disjoint triangles receive identical embeddings.
- **No optimality guarantee.** The loss is non-convex in (W⁽⁰⁾, W⁽¹⁾). In practice the 2-layer model trains reliably; run-to-run variation across random seeds on Cora is typically under a point of accuracy.

## Results and baselines (as reported)

| Method (Cora, Planetoid split) | Test accuracy |
|---|---|
| MLP on features only (reported by Veličković et al. 2018) | 55.1% |
| Label propagation (reported by Kipf & Welling 2017) | 68.0% |
| Planetoid (Yang et al. 2016) | 75.7% |
| **GCN** (Kipf & Welling 2017) | **81.5%** |
| GAT (Veličković et al. 2018) | 83.0% |

Kipf & Welling also report 70.3% on Citeseer and 79.0% on Pubmed. The PyTorch Geometric example below prints 0.8150 on Cora in its documentation (checked December 2026). Shchur et al. (2018) showed that these rankings shift under different random splits, so treat differences of a point or two with caution.

**Training recipe from the paper:** 16 hidden units, dropout 0.5, L2 weight 5·10⁻⁴, Adam with learning rate 0.01, at most 200 epochs, early stopping with a window of 10 epochs on validation loss, Glorot initialization, and row-normalized input features. **Depth:** 2 layers is the sweet spot; Kipf & Welling's appendix shows accuracy falling for deeper plain GCNs. The Level 3 over-smoothing table shows why.

## In Python (PyTorch Geometric)

```python
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv

data = Planetoid(root="/tmp/Cora", name="Cora")[0]   # x: 2708×1433, edge_index: 2×10556, masks for the split

class GCN(torch.nn.Module):
    def __init__(self, f_in, hidden, n_classes):
        super().__init__()
        self.conv1 = GCNConv(f_in, hidden)            # adds self-loops and applies D^-1/2 (A+I) D^-1/2 by default
        self.conv2 = GCNConv(hidden, n_classes)
    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.5, training=self.training)
        return self.conv2(x, edge_index)

model = GCN(1433, 16, 7)
opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
for epoch in range(200):
    model.train(); opt.zero_grad()
    out = model(data.x, data.edge_index)
    F.cross_entropy(out[data.train_mask], data.y[data.train_mask]).backward()   # 140 labelled nodes
    opt.step()
model.eval()
pred = model(data.x, data.edge_index).argmax(dim=1)
print((pred[data.test_mask] == data.y[data.test_mask]).float().mean())   # ≈ 0.81
```

PyTorch Geometric (Fey & Lenssen 2019) has been on PyPI since May 2018 (version 0.1.1); 2.8.1 was current as of October 2026. DGL and Spektral provide equivalent layers.

## Control flow

```mermaid
flowchart TD
    A["Graph A, features X, labels on a few nodes"] --> B["Add self-loops: Ã = A + I"]
    B --> C["Normalize: Â = D̃^-1/2 Ã D̃^-1/2 (once)"]
    C --> D["Layer 1: H = ReLU(Â X W0), then dropout"]
    D --> E["Layer 2: Z = softmax(Â H W1)"]
    E --> F["Cross-entropy on labelled rows only"]
    F --> G["Backpropagate, Adam step on W0, W1"]
    G --> H{"Validation loss stalled for 10 epochs, or 200 epochs reached?"}
    H -- no --> D
    H -- yes --> I["Predict argmax of Z for every unlabelled node"]
```

## Where it sits

- **Multilayer perceptron** (earlier in this registry): set Â = I and a GCN *is* an MLP applied to each node separately. GCN = MLP + one round of neighborhood averaging per layer.
- **Logistic regression:** the simplified GCN (SGC; Wu et al. 2019) is logistic regression on the pre-smoothed features Âᴷ X. That's the model of the Level 3 worked example.
- **PCA and spectral methods:** the eigenvectors of the graph Laplacian define the "frequencies" a GCN filters (Level 5), just as PCA's eigenvectors define directions of variance.
- **k-nearest neighbors / HNSW:** for data without a natural graph, build a kNN graph and run a GCN on it. Label propagation, a GCN baseline, is kNN-style voting spread over the graph.
- **Transformer** (later in the list): self-attention is message passing on the *complete* graph with learned, input-dependent edge weights. Graph attention networks (GAT) sit in between.

## One-line summary

A GCN layer multiplies node features by the symmetrically normalized adjacency-with-self-loops and a shared weight matrix, then applies ReLU. Two such layers, trained by cross-entropy on a few labelled nodes, classify every node by smoothing evidence over 2-hop neighborhoods in O(|E|·F′ + N·F·F′) time per layer: strong under homophily, limited by over-smoothing with depth and by the 1-WL expressivity ceiling.
