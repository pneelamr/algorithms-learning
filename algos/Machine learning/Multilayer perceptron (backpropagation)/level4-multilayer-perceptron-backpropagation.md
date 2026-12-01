# Multilayer perceptron (backpropagation) — Level 4: Undergraduate CS

> **Example problems:** XOR (non-linearly separable classification), Handwritten digit recognition (MNIST), Tabular regression  ·  **Type:** Supervised — neural network  ·  **Guarantee:** Universal approximator with one hidden layer (Cybenko 1989, Hornik 1991); training is non-convex, so gradient descent finds local minima / saddle points only
> **Used for:** Learning nonlinear functions from data with stacked layers trained by gradient descent
> **Level 4 of 6** — undergrad: precise model and loss, the backprop equations, pseudocode, Big-O, correctness and gradient checking, Python, mermaid. See sibling files for other levels.

---

## Problem statement

**Data.** n labelled examples (xᵢ, yᵢ) with xᵢ ∈ ℝ^{d₀}. For binary classification yᵢ ∈ {0, 1}; for K-class, yᵢ is one-hot in {0, 1}^K; for regression, yᵢ ∈ ℝ.

**Model.** An L-layer MLP with widths d₀ → d₁ → … → d_L, weights W⁽ˡ⁾ ∈ ℝ^{d_l × d_{l−1}}, biases b⁽ˡ⁾ ∈ ℝ^{d_l} and an elementwise activation φ (sigmoid, tanh or ReLU(z) = max(0, z)):

a⁽⁰⁾ = x,  z⁽ˡ⁾ = W⁽ˡ⁾a⁽ˡ⁻¹⁾ + b⁽ˡ⁾,  a⁽ˡ⁾ = φ(z⁽ˡ⁾) for l < L,  ŷ = g(z⁽ᴸ⁾)

with output map g = sigmoid (binary), softmax (K-class) or identity (regression). θ collects all W⁽ˡ⁾, b⁽ˡ⁾; the number of parameters is P = Σₗ d_l(d_{l−1} + 1).

**Objective.** Minimize the empirical risk J(θ) = (1/n) Σᵢ ℓ(ŷ(xᵢ; θ), yᵢ), optionally plus λ‖W‖², where ℓ is cross-entropy for classification or squared error for regression. J is **non-convex** in θ for any hidden layer, so the goal is a good stationary point, not a certified global minimum.

**Backpropagation** is the algorithm that computes ∇_θ ℓ for one example in time proportional to one forward pass. **Gradient descent** (usually minibatch SGD or Adam) uses those gradients to update θ.

## The backprop equations

Define the error signal δ⁽ˡ⁾ = ∂ℓ/∂z⁽ˡ⁾ ∈ ℝ^{d_l}. Then:

1. **Output layer.** For sigmoid + binary cross-entropy, softmax + categorical cross-entropy, or identity + ½ squared error, the "canonical link" cancellation gives **δ⁽ᴸ⁾ = ŷ − y**.
2. **Recursion (backwards).** δ⁽ˡ⁾ = (W⁽ˡ⁺¹⁾ᵀ δ⁽ˡ⁺¹⁾) ⊙ φ′(z⁽ˡ⁾) for l = L−1, …, 1.
3. **Parameter gradients.** ∂ℓ/∂W⁽ˡ⁾ = δ⁽ˡ⁾ a⁽ˡ⁻¹⁾ᵀ (an outer product), ∂ℓ/∂b⁽ˡ⁾ = δ⁽ˡ⁾.

For a minibatch, stack examples as columns and average: the outer products become matrix products Δ⁽ˡ⁾A⁽ˡ⁻¹⁾ᵀ / B.

**Check against Level 3.** With the 2-2-1 net, x = (1, 0) and t = 1: δ⁽²⁾ = 0.5962 − 1 = −0.4038; W⁽²⁾ᵀδ⁽²⁾ = (0.7, −0.5)·(−0.4038) = (−0.2827, 0.2019); ⊙ φ′ = (0.2288, 0.2494) gives δ⁽¹⁾ = (−0.0647, 0.0504). Those are exactly the hand-computed helper blames.

## Pseudocode (minibatch SGD with backprop)

```
TRAIN-MLP(data {(xᵢ, yᵢ)}, widths d₀..d_L, activation φ, learning rate η, batch size B, epochs E):
    for l = 1..L:                                   # random init breaks symmetry (zeros never learn)
        W⁽ˡ⁾ ← random d_l × d_{l−1}, scale ≈ 1/√d_{l−1}   (Glorot / He, Level 5)
        b⁽ˡ⁾ ← 0
    repeat E times:
        shuffle the data
        for each minibatch M of size B:
            G⁽ˡ⁾ ← 0, g⁽ˡ⁾ ← 0 for all l
            for (x, y) in M:
                # forward pass: store every z⁽ˡ⁾ and a⁽ˡ⁾
                a⁽⁰⁾ ← x
                for l = 1..L:
                    z⁽ˡ⁾ ← W⁽ˡ⁾ a⁽ˡ⁻¹⁾ + b⁽ˡ⁾
                    a⁽ˡ⁾ ← φ(z⁽ˡ⁾)  if l < L  else g(z⁽ᴸ⁾)
                # backward pass
                δ ← a⁽ᴸ⁾ − y                            # canonical output + matching loss
                for l = L..1:
                    G⁽ˡ⁾ += δ a⁽ˡ⁻¹⁾ᵀ ;  g⁽ˡ⁾ += δ
                    if l > 1:  δ ← (W⁽ˡ⁾ᵀ δ) ⊙ φ′(z⁽ˡ⁻¹⁾)   # use W⁽ˡ⁾ BEFORE updating it
            for l = 1..L:                                # update after the whole batch
                W⁽ˡ⁾ ← W⁽ˡ⁾ − η (G⁽ˡ⁾/B + 2λW⁽ˡ⁾)
                b⁽ˡ⁾ ← b⁽ˡ⁾ − η g⁽ˡ⁾/B
        (optional) stop early if validation loss hasn't improved for p epochs
    return θ

PREDICT(x): run the forward pass; output a⁽ᴸ⁾ (threshold 0.5, argmax, or the raw value)
```

In practice the inner per-example loop is vectorized: a batch X ∈ ℝ^{B × d₀} goes through each layer as one matrix multiply.

## Complexity

Let P ≈ Σₗ d_l d_{l−1} (the weight count) and A = Σₗ d_l (the number of units).

| Quantity | Cost |
|---|---|
| Forward pass, one example | Θ(P) multiply-adds |
| Backward pass, one example | Θ(P): two products per layer (Wᵀδ and δaᵀ), so ≈ 2× forward |
| One epoch (n examples) | Θ(nP), about 3× the cost of forward inference over the data |
| Training | Θ(E·n·P) for E epochs; E is problem-dependent, with no a-priori bound |
| Memory | Θ(P) weights + Θ(P) gradients (+ optimizer state, 2P for Adam) + Θ(B·A) stored activations |
| Prediction | Θ(P) per example |

The naive alternative, finite differences, needs one extra forward pass **per parameter**, which is Θ(P²) per example. Backprop is reverse-mode automatic differentiation: it reuses each δ⁽ˡ⁺¹⁾ for every weight in layer l, which brings the cost down to Θ(P).

**MNIST scale.** A 784-100-10 net has 784·100 + 100 + 100·10 + 10 = **79,510** parameters. That is ≈ 80k multiply-adds forward per 28×28 image, ≈ 240k for forward + backward, and so ≈ 1.4 × 10¹⁰ per epoch over the 60,000 training images.

## Correctness and termination

- **The gradient is exact.** Backprop is the chain rule applied in reverse topological order. Induction from the output layer down: if δ⁽ˡ⁺¹⁾ = ∂ℓ/∂z⁽ˡ⁺¹⁾, then since z⁽ˡ⁺¹⁾ depends on z⁽ˡ⁾ only through a⁽ˡ⁾ = φ(z⁽ˡ⁾), the chain rule gives δ⁽ˡ⁾ = φ′(z⁽ˡ⁾) ⊙ W⁽ˡ⁺¹⁾ᵀδ⁽ˡ⁺¹⁾. Weight gradients follow because z⁽ˡ⁾ is linear in W⁽ˡ⁾. (ReLU has no derivative at 0; implementations use 0 there, a valid subgradient choice.)
- **Gradient checking.** Verify the implementation against central differences (J(θ + εeₖ) − J(θ − εeₖ)) / 2ε. On the Level 3 start, backprop gives ∂J/∂w₁₁ = 0.00819048377 and the ε = 10⁻⁴ difference gives 0.00819048376. Relative errors around 10⁻⁷ or smaller mean the gradient is right; 10⁻² means a bug.
- **Descent, not optimality.** For a small enough step (η < 2/β when J is β-smooth), full-batch gradient descent decreases J every step and the gradient norm tends to 0, so it converges to a **stationary point**. That point may be a saddle, a plateau or a poor local minimum. Level 3's "two right, two at 0.5" shelf is an example: J stalls at ln 2 / 2 with ‖∇J‖ ≈ 10⁻⁴.
- **Termination** is a stopping rule: a fixed epoch count, a loss threshold, or early stopping on validation loss.

## Known guarantees

- **Expressiveness.** One hidden layer with enough sigmoid units approximates any continuous function on a compact set to any accuracy (Cybenko 1989; Hornik, Stinchcombe & White 1989; Hornik 1991). The theorem says nothing about how many units are needed or whether gradient descent will find them.
- **XOR needs a hidden layer.** No single linear threshold unit computes XOR (Minsky & Papert 1969); one hidden layer of 2 units suffices.
- **No global-optimum guarantee.** The loss surface is non-convex: permuting hidden units gives d_l! equivalent minima per layer, and there are saddles and plateaus. In Level 3, 778 of 1000 random 2-2-1 starts solved XOR in 5000 steps; with wider hidden layers, failures became rare (8 units: 200 of 200).
- **Generalization** is controlled by regularization (weight decay, early stopping, dropout) and validation, not by the training algorithm itself.

## In Python

Pure Python, reproducing Level 3 (full-batch gradient descent, learning rate 1, 5000 steps):

```python
import math

def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))

X = [(0, 0), (0, 1), (1, 0), (1, 1)]
T = [0, 1, 1, 0]                                      # XOR

# 2-2-1 network, Level 3's starting weights
W = [[0.5, -0.4], [0.3, 0.6]]; b = [0.1, -0.2]        # hidden layer
v = [0.7, -0.5];               c = 0.2                # output unit
lr, H = 1.0, 2

for step in range(5000):
    gW = [[0.0, 0.0] for _ in range(H)]; gb = [0.0] * H; gv = [0.0] * H; gc = 0.0
    for x, t in zip(X, T):
        h = [sigmoid(W[j][0] * x[0] + W[j][1] * x[1] + b[j]) for j in range(H)]   # forward
        o = sigmoid(sum(v[j] * h[j] for j in range(H)) + c)
        d_o = o - t                                    # backward: sigmoid + log-loss
        gc += d_o
        for j in range(H):
            gv[j] += d_o * h[j]
            d_h = d_o * v[j] * h[j] * (1 - h[j])       # blame for hidden unit j
            gb[j] += d_h
            gW[j][0] += d_h * x[0]; gW[j][1] += d_h * x[1]
    n = len(X)                                         # full-batch gradient step
    for j in range(H):
        W[j][0] -= lr * gW[j][0] / n; W[j][1] -= lr * gW[j][1] / n
        b[j] -= lr * gb[j] / n;       v[j] -= lr * gv[j] / n
    c -= lr * gc / n

for x in X:
    h = [sigmoid(W[j][0] * x[0] + W[j][1] * x[1] + b[j]) for j in range(H)]
    print(x, round(sigmoid(sum(v[j] * h[j] for j in range(H)) + c), 3))
# (0, 0) 0.002   (0, 1) 0.997   (1, 0) 0.998   (1, 1) 0.002
```

With scikit-learn:

```python
from sklearn.neural_network import MLPClassifier

X = [[0, 0], [0, 1], [1, 0], [1, 1]]
y = [0, 1, 1, 0]
clf = MLPClassifier(hidden_layer_sizes=(8,), activation="tanh", solver="lbfgs",
                    max_iter=1000, random_state=0).fit(X, y)
print(clf.predict(X))           # expect [0 1 1 0]; with hidden_layer_sizes=(2,) some seeds stall
```

`MLPClassifier` and `MLPRegressor` arrived in scikit-learn 0.18 (Sep 2016). The defaults are `hidden_layer_sizes=(100,)`, ReLU, Adam and an L2 penalty `alpha=1e-4`. They run on CPU only and the documentation says they are not meant for large-scale use; for MNIST-sized work and beyond, PyTorch, JAX or TensorFlow provide the same backprop as automatic differentiation on GPUs. *The printed prediction above is the expected outcome, not a recorded run: L-BFGS on 4 points with 8 tanh units almost always fits XOR, but the result depends on `random_state`.*

## Control flow

```mermaid
flowchart TD
    A["Init: random small weights, zero biases"] --> B["Shuffle data, take next minibatch"]
    B --> C["Forward: z = W a + b, a = φ(z), layer by layer; cache z and a"]
    C --> D["Loss ℓ(ŷ, y)"]
    D --> E["Output error δ_L = ŷ − y"]
    E --> F["For l = L down to 1: grad W_l = δ_l a_(l−1)ᵀ, grad b_l = δ_l"]
    F --> G["δ_(l−1) = (W_lᵀ δ_l) ⊙ φ′(z_(l−1))"]
    G --> H{"More layers below?"}
    H -- yes --> F
    H -- no --> I["Update: θ ← θ − η · average gradient"]
    I --> J{"Epoch done?"}
    J -- no --> B
    J -- yes --> K{"Validation loss still improving and epochs left?"}
    K -- yes --> B
    K -- no --> L["Return weights with best validation loss"]
```

## Where it sits

- **Perceptron** (earlier in this registry) is a single threshold unit trained by error-driven updates. It cannot learn XOR, which motivates hidden layers.
- **Logistic regression** is an MLP with **zero** hidden layers, a sigmoid output and log-loss. Its gradient (ŷ − y)x is the δ⁽ᴸ⁾a⁽ᴸ⁻¹⁾ᵀ term above, and it is convex. Adding one hidden layer gives up convexity in exchange for learned features.
- **PCA** is what a linear autoencoder (an MLP trained to reproduce its input through a narrow linear layer) learns.
- **Support vector machines** get nonlinearity from a *fixed* kernel and a convex problem. MLPs *learn* their features and pay with non-convexity.
- **Decision trees and gradient boosting** remain the usual strongest baselines on tabular regression; MLPs need careful tuning to match them there (Level 6).

## One-line summary

An MLP stacks affine maps and nonlinearities. Backpropagation computes the exact gradient of the loss with one backward sweep of error signals, δ⁽ˡ⁾ = (W⁽ˡ⁺¹⁾ᵀδ⁽ˡ⁺¹⁾) ⊙ φ′(z⁽ˡ⁾), in Θ(P) per example, and gradient descent follows it to a good, but not provably optimal, set of weights.
