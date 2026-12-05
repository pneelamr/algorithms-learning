# Graph convolutional networks (GCN) — Level 3: High-school student

> **Example problems:** Topic classification of papers in a citation network (Cora), Fraud detection in transaction graphs, Molecular property prediction  ·  **Type:** Semi-supervised — node classification on graphs (neural network)  ·  **Guarantee:** No global-optimum guarantee (non-convex); O(|E|·F) per layer with sparse operations; message passing can distinguish at most what the 1-WL graph-isomorphism test can (Xu et al. 2019; Morris et al. 2019)
> **Used for:** Learning from graph-structured data by repeatedly mixing each node's features with its neighbors'
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

A mini version of Cora: **7 papers**, two of Cora's real topics, **Neural Networks (NN)** and **Genetic Algorithms (GA)**, and just **2 word-features** per paper instead of 1,433. Each feature is 1 if the paper uses that word and 0 if not, exactly as in Cora.

| Paper | Title | Uses "neuron"? | Uses "mutation"? | Topic known? |
|---|---|---|---|---|
| A | Backpropagation speed-ups | 1 | 0 | **NN** (labelled) |
| B | Hopfield networks revisited | 1 | 0 | ? |
| C | Neural nets learn to steer | 1 | 0 | ? |
| D | Evolving neural network weights | 1 | 1 | ? |
| E | Crossover operators compared | 0 | 1 | **GA** (labelled) |
| F | The schema theorem | 0 | 1 | ? |
| G | A survey of learning methods | 0 | 0 | ? |

**Citations** (treated as two-way links): A–B, A–C, B–C, A–G, B–G, C–D, D–E, D–F, E–F.

```
   G           E
  / \         / \
 A---B       D---F
  \ /       /
   C-------'      (C–D is the only link between the two groups)
```

The hidden truth (used only for checking at the end): A, B, C, G are NN; D, E, F are GA.

Two papers are hard on their words alone. **G** uses neither word. **D** uses both. A method that looks at each paper by itself can only shrug at them.

## Step 1 — Add self-loops and count neighbors

Give every paper a link to itself, so its own words stay in the mix. Then count each paper's links, **including the self-loop**. This count is called its **degree**, d:

| Paper | A | B | C | D | E | F | G |
|---|---|---|---|---|---|---|---|
| Degree d (with self-loop) | 4 | 4 | 4 | 4 | 3 | 3 | 3 |

## Step 2 — Work out the mixing weights

When paper i listens to paper j (a neighbor, or itself), j's features get the weight

**weight(i, j) = 1 / √(dᵢ × dⱼ)**

There are only three cases here:

- both degrees 4: 1/√16 = **0.250**
- one 4 and one 3: 1/√12 = **0.289**
- both degrees 3: 1/√9 = **0.333**

Why the square roots? A paper with many links spreads itself thinner (its own d is large), and a paper listening to many links turns each one down (the listener's d is large). Splitting the correction evenly between the two sides keeps the weights symmetric.

## Step 3 — Layer 1: mix

Each paper's new features = the weighted sum of its own and its neighbors' old features (neuron, mutation).

**G** (neighbors A, B; itself has degree 3):
h_G = 0.333 × (0, 0) + 0.289 × (1, 0) + 0.289 × (1, 0) = **(0.577, 0)**

G had no words, but now it carries a clear "neuron" signal borrowed from A and B.

**D** (neighbors C, E, F; itself has degree 4):
h_D = 0.250 × (1, 1) + 0.250 × (1, 0) + 0.289 × (0, 1) + 0.289 × (0, 1) = **(0.500, 0.827)**

D used both words equally, but two of its three neighbors are about mutation, so the mix leans towards GA.

All seven after one layer:

| Paper | A | B | C | D | E | F | G |
|---|---|---|---|---|---|---|---|
| neuron-mix | 0.750 | 0.750 | 1.000 | 0.500 | 0.289 | 0.289 | 0.577 |
| mutation-mix | 0.000 | 0.000 | 0.250 | 0.827 | 0.955 | 0.955 | 0.000 |

## Step 4 — Layer 2: mix again

Apply exactly the same weights to the layer-1 numbers. Now each paper hears from its neighbors' neighbors too. For example, G = 0.333 × (0.577, 0) + 0.289 × (0.750, 0) + 0.289 × (0.750, 0) = (0.625, 0).

| Paper | A | B | C | D | E | F | G |
|---|---|---|---|---|---|---|---|
| neuron-mix | 0.792 | 0.792 | 0.750 | 0.542 | 0.337 | 0.337 | 0.625 |
| mutation-mix | 0.063 | 0.063 | 0.269 | 0.821 | 0.876 | 0.876 | 0.000 |

A picked up a little "mutation" (0.063) because it is two steps from D, through C.

## Step 5 — Learn how to read the mixed features

So far nothing has been learned: the mixing is fixed by the graph. Now the computer learns a scoring rule from the only two labelled papers, A (NN) and E (GA):

**p(NN) = σ(w₁ × neuron-mix + w₂ × mutation-mix + b)**, where σ(z) = 1 / (1 + e^(−z)) squashes any score into a probability between 0 and 1.

Training starts with w₁ = w₂ = b = 0 and takes 500 downhill steps (gradient descent with step size 1) that push p(NN) up for A and down for E, with a small penalty (0.01 × the sum of squared weights) so the weights can't grow forever. It ends at

**w₁ = 2.305, w₂ = −4.092, b = 0.618**

so "neuron" pushes towards NN and "mutation" pushes towards GA, as you'd hope. Applying the rule to every paper:

| Paper | A | B | C | D | E | F | G |
|---|---|---|---|---|---|---|---|
| p(NN) | 0.899 | 0.899 | 0.776 | 0.184 | 0.101 | 0.101 | 0.887 |
| Guess | NN | NN | NN | **GA** | GA | GA | **NN** |
| Truth | NN | NN | NN | GA | GA | GA | NN |

**All 5 unlabelled papers are correct**, including the two hard ones: D (both words) and G (no words).

**Without the graph:** train the same rule on the raw words. It ends at w₁ = 2.818, w₂ = −2.818, b = 0. Then D scores 2.818 − 2.818 = 0 and G scores 0, so both get p(NN) = **exactly 0.5**: a coin flip. B and C get 0.944 and F gets 0.056, which are fine. The graph is what resolves D and G.

## Step 6 — What happens with too many layers

Keep mixing, with no learning in between, and track each paper's **NN share** = neuron-mix / (neuron-mix + mutation-mix):

| Layers | A | C | D | E | G |
|---|---|---|---|---|---|
| 1 | 1.000 | 0.800 | 0.377 | 0.232 | 1.000 |
| 2 | 0.927 | 0.736 | 0.398 | 0.278 | 1.000 |
| 5 | 0.815 | 0.671 | 0.430 | 0.366 | 0.866 |
| 20 | 0.629 | 0.607 | 0.560 | **0.545** | 0.636 |
| 100 | 0.594 | 0.594 | 0.594 | 0.594 | 0.594 |

By 20 layers, E, a labelled GA paper, leans NN. By 100 layers, every paper has exactly the same mix, and the only thing left that differs is the overall size (it depends on how many links a paper has, not its topic). This is **over-smoothing**: repeated averaging washes out every difference. It's why real GCNs use **2 layers**.

## How this compares with a real GCN

A real GCN (Kipf & Welling 2017) does the same mixing, but puts **learned weights and a ReLU** (negative numbers become 0) inside every layer:

layer output = ReLU( mix(input) × weights )

On Cora, layer 1 maps 1,433 word-features to 16 hidden numbers and layer 2 maps those 16 to 7 topic scores, about 23,000 weights in total. Our toy version, "mix twice, then learn one scoring rule", is a known simplification called SGC (Wu et al. 2019), which its authors report scores about as well as the full GCN on Cora.

## Why it works

- **Neighbors usually share a topic.** Here 8 of the 9 citations connect papers on the same topic. On real Cora, 81% of the 5,278 citation links do. Mixing with neighbors therefore adds evidence far more often than noise.
- **Mixing is averaging, and averaging cancels noise.** D's own words were ambiguous, and G's were missing. Their neighborhoods weren't.
- **Labels spread without being copied.** Only A and E were labelled, yet the learned rule works for all seven, because every paper's features were mixed the same way before the rule was applied.
- **The weights are shared.** One small rule serves every paper, so a few labels are enough to fit it.

## Where it can go wrong

- **Cross-topic links.** The C–D citation pulls each of them a little towards the other topic: C's NN share is 0.800 after layer 1, lower than A's 1.000.
- **Opposites attract.** If most links joined *different* topics, mixing would push every paper towards the wrong answer.
- **Too many layers** blur everything (Step 6).
- **Tiny label sets.** With one label per topic, the learned rule leans on whatever those two papers happen to look like. Cora uses 20 per topic.
- **Look-alike positions.** Papers with identical words and identically wired neighborhoods, like A and B here, always get identical outputs. That's fine for A and B, but more generally a GCN can't separate nodes whose surroundings look the same to repeated mixing even when the graph's overall shape differs (Level 5 gives an example).
