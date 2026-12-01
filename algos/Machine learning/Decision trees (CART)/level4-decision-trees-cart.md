# Decision trees (CART) — Level 4: Undergraduate CS

> **Example problems:** Loan approval / credit risk, Titanic survival prediction, House-price regression  ·  **Type:** Supervised — classification & regression (rule-based)  ·  **Guarantee:** Greedy top-down splits, no global optimality (optimal tree learning is NP-complete, Hyafil–Rivest 1976); O(d·n log n) per level with presorting
> **Used for:** Learning interpretable if-then rules; the base learner for random forests and boosting
> **Level 4 of 6** — undergrad: problem statement, impurity measures, grow/prune pseudocode, Big-O, pruning worked on the Level 3 tree, Python, mermaid. See sibling files for other levels.

---

## Problem statement

Input: n labelled examples (xᵢ, yᵢ), xᵢ ∈ ℝᵈ (categorical features handled below) and yᵢ ∈ {1, …, C} (classification) or yᵢ ∈ ℝ (regression).

Model: a binary tree T. Each internal node t holds a test "x_j ≤ s" on one feature j with threshold s. Each leaf ℓ holds a constant prediction: the majority class (or the class proportions) for classification, the mean of y for regression. The leaves partition ℝᵈ into axis-aligned boxes.

Ideal goal: the tree minimizing expected loss at a given size. Finding the smallest tree consistent with the data is **NP-complete** (Hyafil & Rivest 1976), so CART (Breiman, Friedman, Olshen & Stone 1984) uses two phases:

1. **Grow** greedily top-down. At each node pick the split that maximizes the **impurity decrease**
 Δ(s, t) = i(t) − (n_L/n_t) i(t_L) − (n_R/n_t) i(t_R),
 then recurse until a stopping rule fires.
2. **Prune** bottom-up by **cost-complexity**: among the subtrees of the grown tree, minimize R_α(T) = R(T) + α · |leaves(T)|, choosing α by cross-validation.

## Impurity measures

With class proportions p_k in node t:

| Criterion | i(t) | Notes |
|---|---|---|
| **Gini** (CART default) | Σₖ pₖ(1 − pₖ) = 1 − Σₖ pₖ² | equals the variance of one-hot labels; cheap |
| **Entropy** (ID3/C4.5) | −Σₖ pₖ log₂ pₖ | Δ = information gain = mutual information between split and label |
| Misclassification | 1 − maxₖ pₖ | used for *pruning*, poor for *growing* (below) |
| **Squared error** (regression) | (1/n_t) Σ_{i∈t} (yᵢ − ȳ_t)² | leaf prediction ȳ_t; Δ = reduction in variance |

**Why not grow with misclassification?** Take a node with 400 of each class. Split A gives children (300, 100) and (100, 300); split B gives (200, 400) and (200, 0). Both make 200 errors, so misclassification can't tell them apart. Gini scores A at 0.375 and B at 0.333, preferring B, which has a pure child that needs no further work. Strictly concave criteria reward progress that hasn't yet changed any majority vote.

**Level 3 check.** At the root (5 repaid / 6 default), "missed ≤ 1.5" has weighted Gini 20/77 = 0.260 versus 0.341 for "income ≤ 31.5". With entropy, its information gain is 0.445 bits versus 0.300. Both criteria pick the same split.

## Pseudocode

```
GROW(S, depth):                                   # S = indices of examples at this node
    if stop(S, depth): return LEAF(predict(S))     # pure, |S| < min_samples_split, depth = max_depth, …
    best ← none
    for each feature j:
        sort S by x_j                              # or reuse a presorted order
        initialize left counts to 0, right counts to counts(S)
        for consecutive examples a, b in sorted order:
            move a from right to left counts       # O(C) update (O(1) for regression sums)
            if x_aj = x_bj: continue               # thresholds only between distinct values
            s ← (x_aj + x_bj) / 2
            Δ ← i(S) − (|L|/|S|)·i(L) − (|R|/|S|)·i(R)
            if Δ > best.Δ and |L|, |R| ≥ min_samples_leaf: best ← (j, s, Δ)
    if best is none or best.Δ ≤ min_impurity_decrease: return LEAF(predict(S))
    L ← {i ∈ S : x_ij ≤ s};  R ← S \ L
    return NODE(j, s, GROW(L, depth+1), GROW(R, depth+1))

PRUNE-PATH(T):                                    # weakest-link (Breiman et al. 1984)
    α₀ ← 0;  T₀ ← T with useless splits removed (R(t) = R(T_t))
    while T_k has more than one leaf:
        for each internal node t: g(t) ← (R(t) − R(T_t)) / (|leaves(T_t)| − 1)
        α_{k+1} ← min_t g(t);  T_{k+1} ← T_k with every argmin node collapsed to a leaf
    return (α₀ < α₁ < …, T₀ ⊃ T₁ ⊃ …)

SELECT(T-sequence): choose α by V-fold cross-validation (often the "1-SE rule":
    the simplest tree within one standard error of the best CV error)

PREDICT(T, x): walk from the root, going left iff x_j ≤ s, and return the leaf's value
```

## Complexity

| Step | Time | Space |
|---|---|---|
| Best split at a node with n_t examples (sort + sweep) | O(d · n_t log n_t) | O(n_t) |
| Same with presorted feature orders | O(d · n_t · C) | O(dn) for the orders |
| Growing a tree of depth D (each level touches ≤ n examples) | O(d · n log n · D) | O(n) nodes (≤ 2n − 1) |
| Balanced tree (D ≈ log n) | ≈ O(d · n log² n), or O(d · n log n) with presorting | |
| Degenerate tree (D ≈ n) | O(d · n² log n) worst case | |
| Histogram splits (B bins per feature) | O(d · n) per level + O(d · B · C) search | O(d · B · C) per node |
| Pruning path | O(m²) naive, m = number of nodes | O(m) |
| Prediction | O(D) comparisons | — |

**Categorical features.** A feature with L categories has 2^{L−1} − 1 binary splits. For two classes (or squared-error regression), sorting the categories by their proportion of class 1 (or by mean y) and checking only the L − 1 "prefix" splits is guaranteed optimal (Fisher 1958; Breiman et al. 1984). For three or more classes there's no such shortcut in general, so heuristics are used.

## Pruning on the Level 3 tree

The grown tree has three leaves and makes 0 training errors. Measure R by the training error rate:

- Collapse the "income ≤ 30" node: its leaf would predict repaid (5 vs 2), making 2 errors. So g = (2/11 − 0) / (2 − 1) = **2/11 ≈ 0.182**.
- Collapse the root: its leaf would predict default (6 vs 5), making 5 errors. So g = (5/11 − 0) / (3 − 1) = **5/22 ≈ 0.227**.

The weakest link is the income node, so α₁ = 0.182. In the remaining stump, the root's g = (5/11 − 2/11) / (2 − 1) = **3/11 ≈ 0.273** = α₂. The pruning path is:

| α range | Tree | Leaves | Training error |
|---|---|---|---|
| [0, 0.182) | full tree | 3 | 0/11 |
| [0.182, 0.273) | stump "missed ≥ 2?" | 2 | 2/11 |
| ≥ 0.273 | single leaf "default" | 1 | 5/11 |

Cross-validation over this short list decides how much tree the data supports. scikit-learn's `ccp_alpha` measures R by **weighted impurity** rather than error rate. On the same tree, the root's g = (60/121) / 2 ≈ 0.248 is below the income node's 20/77 ≈ 0.260, so that path jumps straight from 3 leaves to 1 at α ≈ 0.248.

## Correctness and termination intuition

- **Each split is non-harmful on training data.** For concave impurity, the weighted child impurity never exceeds the parent's (Jensen; Level 5). Training impurity is non-increasing as the tree grows, and strictly decreasing for every accepted split.
- **Termination.** Every split creates two non-empty children (thresholds lie strictly between distinct values), so sample counts strictly shrink. Recursion ends after at most n − 1 splits.
- **Pruning is exact within its family.** For each α, the weakest-link sequence contains the smallest subtree minimizing R_α (Breiman et al. 1984). The only greed is in the growing phase.
- **No global optimum.** The greedy grower can miss trees that are both smaller and more accurate. XOR-like interactions, where no single split has positive gain, are the classic failure.

## In Python

Pure Python, reproducing Level 3 (Gini, midpoint thresholds, full growth):

```python
from collections import Counter

def gini(labels):
    n = len(labels)
    return 1.0 - sum((c / n) ** 2 for c in Counter(labels).values())

def best_split(rows, labels):
    """Return (weighted child impurity, feature, threshold) of the best binary split."""
    n, best = len(rows), None
    for f in range(len(rows[0])):
        order = sorted(range(n), key=lambda i: rows[i][f])
        for a, b in zip(order, order[1:]):
            lo, hi = rows[a][f], rows[b][f]
            if lo == hi:
                continue                                  # no threshold between equal values
            t = (lo + hi) / 2
            left = [labels[i] for i in range(n) if rows[i][f] <= t]
            right = [labels[i] for i in range(n) if rows[i][f] > t]
            score = (len(left) * gini(left) + len(right) * gini(right)) / n
            if best is None or score < best[0]:
                best = (score, f, t)
    return best

def grow(rows, labels, depth=0, max_depth=3, min_leaf=1):
    majority = Counter(labels).most_common(1)[0][0]
    if gini(labels) == 0 or depth == max_depth or len(rows) < 2 * min_leaf:
        return majority                                   # leaf
    split = best_split(rows, labels)
    if split is None or split[0] >= gini(labels):
        return majority                                   # no split reduces impurity
    _, f, t = split
    L = [i for i in range(len(rows)) if rows[i][f] <= t]
    R = [i for i in range(len(rows)) if rows[i][f] > t]
    return (f, t,
            grow([rows[i] for i in L], [labels[i] for i in L], depth + 1, max_depth, min_leaf),
            grow([rows[i] for i in R], [labels[i] for i in R], depth + 1, max_depth, min_leaf))

def predict(tree, x):
    while isinstance(tree, tuple):
        f, t, left, right = tree
        tree = left if x[f] <= t else right
    return tree

# (income in $1000s, missed payments) -> outcome
X = [(22, 1), (26, 0), (29, 2), (34, 0), (41, 1), (47, 3),
     (53, 0), (60, 2), (68, 1), (75, 2), (80, 0)]
y = ["default", "default", "default", "repaid", "repaid", "default",
     "repaid", "default", "repaid", "default", "repaid"]
tree = grow(X, y)
print(tree)
# (1, 1.5, (0, 30.0, 'default', 'repaid'), 'default')
print(predict(tree, (45, 0)), predict(tree, (90, 3)))   # repaid default
```

(This version rescans the labels for every threshold, O(n²) per feature, to stay readable. Real implementations keep running class counts during the sweep, as in the pseudocode.)

With scikit-learn:

```python
from sklearn.tree import DecisionTreeClassifier, export_text

clf = DecisionTreeClassifier(criterion="gini", random_state=0).fit(X, y)
print(export_text(clf, feature_names=["income", "missed"]))
# |--- missed <= 1.50
# |   |--- income <= 30.00
# |   |   |--- class: default
# |   |--- income >  30.00
# |   |   |--- class: repaid
# |--- missed >  1.50
# |   |--- class: default
path = clf.cost_complexity_pruning_path(X, y)   # effective alphas for ccp_alpha
```

scikit-learn documents its trees as an optimized version of CART. The `ccp_alpha` parameter for minimal cost-complexity pruning, with the `cost_complexity_pruning_path` helper, was added in 0.22. Native support for missing values (`np.nan`) in `DecisionTreeClassifier` and `DecisionTreeRegressor` arrived in 1.3: for each candidate threshold, the splitter tries sending all missing values left and right. Categorical features have to be encoded as numbers first; check the current docs for changes.

## Control flow

```mermaid
flowchart TD
    A["Training data (n × d), labels y"] --> B["Root node holds all examples"]
    B --> C{"Stop? pure / too few samples / max depth"}
    C -- yes --> L["Make leaf: majority class or mean"]
    C -- no --> D["For each feature: sort, sweep thresholds, compute impurity decrease"]
    D --> E{"Best decrease > threshold?"}
    E -- no --> L
    E -- yes --> F["Split on best (feature, threshold) into left and right children"]
    F --> C
    L --> G{"All branches finished?"}
    G -- no --> C
    G -- yes --> H["Weakest-link pruning: sequence of α and nested subtrees"]
    H --> I["Choose α by cross-validation (1-SE rule)"]
    I --> J["Final tree: predict by walking root to leaf, O(depth)"]
```

## Guarantees

- **Greedy, no global optimality.** Optimal tree learning is NP-complete (Hyafil & Rivest 1976) and hard to approximate (Level 6).
- **Monotone training fit.** Impurity never increases with a split; a fully grown tree reaches zero training error unless identical inputs carry different labels.
- **Invariances.** The tree is unchanged by any strictly increasing transformation of a feature (only order matters). It is **not** rotation-invariant.
- **Consistency.** With leaves that shrink while holding ever more points, tree-based estimators are consistent (Level 5); CART's data-dependent splits need extra care.

## Where it sits

- **k-nearest neighbors** (earlier in this list) and trees are both nonparametric local averagers. kNN uses metric balls and needs feature scaling; trees use adaptive boxes and ignore scale.
- **Logistic regression** gives one linear boundary; a tree gives a union of axis-aligned boxes. Trees capture interactions automatically but approximate slanted boundaries with staircases.
- **Random forest** and **Gradient boosting** (later in this list) use CART trees as base learners: bagging plus random feature subsets for variance reduction, or stagewise additive fitting of small regression trees.
- **AdaBoost** (later) classically boosts depth-1 trees (stumps).
- **Isolation Forest** (later) grows *random* trees, splitting without a criterion, and reads anomalies off short paths.

## One-line summary

CART grows a binary tree by greedily choosing the axis-aligned split with the largest impurity decrease (Gini, entropy or squared error), at about O(d · n log n) per tree level. It then prunes by weakest-link cost-complexity with α chosen by cross-validation, giving an interpretable, scale-invariant, high-variance model with no global optimality guarantee.
