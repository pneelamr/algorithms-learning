# Multilayer perceptron (backpropagation) — Level 6: Researcher / frontier

> **Example problems:** XOR (non-linearly separable classification), Handwritten digit recognition (MNIST), Tabular regression  ·  **Type:** Supervised — neural network  ·  **Guarantee:** Universal approximator with one hidden layer (Cybenko 1989, Hornik 1991); training is non-convex, so gradient descent finds local minima / saddle points only
> **Used for:** Learning nonlinear functions from data with stacked layers trained by gradient descent
> **Level 6 of 6** — researcher: history and priority, training-dynamics theory (NTK, mean field, feature learning), generalization puzzles, parity and hardness, modern MLP variants, tabular data, alternatives to backprop, open problems, references. See sibling files for other levels.

---

## 1. Position: the engine of deep learning, theory still catching up

Backprop-trained MLPs are the oldest architecture in deep learning and still a component of almost every newer one. Some examples:

- the feed-forward block of a Transformer is a two-layer MLP applied per token;
- graph networks use MLPs as message and update functions;
- implicit neural representations (NeRF) are coordinate MLPs;
- diffusion and RL models use MLP heads.

The algorithmic core, reverse-mode AD plus stochastic first-order optimization, has barely changed since 1986. What changed is scale, hardware, initialization, normalization, residual connections and optimizers. Theory explains pieces of the empirical success (expressiveness, linearized dynamics, some feature-learning regimes) but not the whole.

**Priority, briefly.**

- **Reverse-mode AD:** Linnainmaa 1970.
- **First application to neural networks:** Werbos (1974 thesis; 1982 explicitly for networks).
- **Popularized:** Rumelhart, Hinton & Williams (1986) and Parker (1985); LeCun (1985) proposed a related procedure.
- **Earlier ingredients:** Amari (1967) trained a multilayer classifier by stochastic gradient descent; Ivakhnenko's GMDH (1965–71) built deep networks layer by layer without backprop.

*Priority attributions are contested in the secondary literature; the dates above are the commonly cited ones.*

## 2. Training dynamics theory

**Lazy / kernel regime (NTK).**

- **The kernel.** Jacot, Gabriel & Hongler (2018) showed that with NTK parameterization and width → ∞, gradient flow on an MLP is equivalent to kernel regression. The kernel is fixed: Θ(x, x′) = ⟨∇_θ f(x), ∇_θ f(x′)⟩ at initialization.
- **Convergence.** Global convergence of overparameterized two-layer and deep nets to zero training loss followed (Du, Zhai, Póczos & Singh 2019; Allen-Zhu, Li & Song 2019; Zou, Cao, Zhou & Gu 2020), with polynomial width requirements.
- **The catch.** In this regime features barely move, so the network is a kernel machine. Chizat, Oyallon & Bach (2019) showed laziness is an artifact of scaling, and finite-width nets in practice usually outperform their NTK (Arora et al. 2019 measured gaps on CIFAR-10).

**Mean-field / feature-learning regime.**

- **Two-layer nets.** With 1/m output scaling, two-layer nets become a gradient flow on the distribution of neurons (Mei, Montanari & Nguyen 2018; Chizat & Bach 2018; Rotskoff & Vanden-Eijnden 2018; Sirignano & Spiliopoulos 2020). Global convergence holds under conditions; features move.
- **Tensor programs.** Yang & Hu (2021) classify parameterizations into kernel versus feature-learning limits. **μP** is the maximal-update one, which enables hyperparameter transfer from small to large width (Yang et al. 2022, "μTransfer").

**Learning low-dimensional structure.**

- **Single- and multi-index targets** f*(x) = g(Ux) with U ∈ ℝ^{k×d} and k ≪ d. Gradient-trained two-layer nets can beat any kernel method in sample complexity (Ba et al. 2022; Damian, Lee & Soltanolkotabi 2022; Bietti et al. 2022).
- **The information exponent** (Ben Arous, Gheissari & Jagannath 2021) governs SGD's sample complexity for single-index models.
- **Leap complexity and the "staircase" property** (Abbe, Boix-Adserà & Misiakiewicz 2022, 2023) govern multi-index models.

## 3. XOR's grown-up form: parity and the limits of gradient learning

XOR is 2-bit parity. **k-sparse parity** over d bits, χ_S(x) = Π_{i∈S} xᵢ with |S| = k, is the standard hard case for gradient-based learning:

- **Statistical-query lower bounds.** Any SQ algorithm needs d^{Ω(k)} queries or tolerance d^{−Ω(k)}, and noisy-gradient training is SQ-like. Shalev-Shwartz, Shamir & Shammah (2017) document gradient-based failures; Abbe & Sandon (2020) connect gradient descent to SQ learning.
- **Hidden progress.** Barak, Edelman, Goel, Kakade, Malach & Zhang (2022) show SGD on MLPs learns sparse parities in about d^{O(k)} steps. The loss sits on a plateau while hidden progress accumulates, then drops suddenly. This is the large-scale version of Level 3's 500-step plateau.
- **Grokking** (Power, Burda, Edwards, Babuschkin & Misra 2022) is the delayed jump from memorization to generalization on algorithmic tasks such as modular arithmetic. It is studied as a related plateau phenomenon tied to weight norm and feature learning (*mechanisms remain debated*).

**Worst-case hardness.** Training even 3-node threshold networks is NP-complete (Blum & Rivest 1992). Learning depth-2 networks is hard under cryptographic assumptions (Klivans & Sherstov 2006). SQ lower bounds also hold for one-hidden-layer ReLU networks under Gaussian inputs (Goel, Gollakota, Jin, Karmalkar & Klivans 2020; Diakonikolas, Kane, Kontonis & Zarifis 2020). Positive results need distributional assumptions.

## 4. Generalization: interpolation without overfitting

- **Random labels.** Zhang et al. (2017) showed standard nets fit random labels, so capacity bounds based on parameter count are vacuous.
- **Double descent.** Test error falls again past the interpolation threshold, as a function of width or of training time (Belkin, Hsu, Ma & Mandal 2019; Nakkiran et al. 2020). Benign overfitting is characterized precisely for linear and kernel models (Bartlett, Long, Lugosi & Tsigler 2020); for nonlinear MLPs it is partial.
- **Implicit bias.**
  - On separable data, gradient descent on logistic loss converges in direction to the max-margin linear separator (Soudry, Hoffer, Nacson, Gunasekar & Srebro 2018).
  - For homogeneous nets, it converges to a KKT point of a margin-maximization problem (Lyu & Li 2020; Ji & Telgarsky 2020). This links MLPs to SVMs.
- **Flatness and its discontents.** Flat minima are conjectured to generalize (Hochreiter & Schmidhuber 1997; Keskar et al. 2017), and sharpness-aware minimization exploits this (Foret, Kleiner, Mobahi & Neyshabur 2021). But reparameterization can make sharpness arbitrary (Dinh, Pascanu, Bengio & Bengio 2017), so it is not a complete explanation.
- **Non-vacuous bounds.** PAC-Bayes compression bounds are non-vacuous for MNIST-scale MLPs (Dziugaite & Roy 2017) and for some larger models since.
- **Sparse subnetworks.** The lottery-ticket hypothesis (Frankle & Carbin 2019) says dense nets contain sparse subnetworks that train to similar accuracy from the original init.

## 5. Scale and the MLP as a component

**Scaling laws.** Loss falls as a power law in parameters, data and compute (Kaplan et al. 2020). Compute-optimal training balances parameters and tokens roughly equally (Hoffmann et al. 2022, "Chinchilla"). These are Transformer results, but the MLP blocks hold most of the parameters.

**Variants of the MLP layer.**

- *Activations.* ReLU (Nair & Hinton 2010; Glorot, Bordes & Bengio 2011) gave way to GELU (Hendrycks & Gimpel 2016) and gated GLU-family blocks such as SwiGLU (Shazeer 2020), which are standard in large language models.
- *Sparse mixture-of-experts* replaces one MLP with many and routes each token to a few (Shazeer et al. 2017; Fedus, Zoph & Shazeer 2022, "Switch").
- *All-MLP vision.* MLP-Mixer (Tolstikhin et al. 2021) and gMLP (Liu, Dai, So & Le 2021) are competitive at scale.
- *Kolmogorov–Arnold Networks* put learnable univariate functions on edges instead of fixed activations on nodes (Liu et al. 2024). *Claims of better accuracy per parameter and interpretability are contested in follow-up work.*

**MNIST as a benchmark.** LeCun et al. (1998) report ≈ 4.7% test error for a 300-hidden-unit 2-layer net. Simard, Steinkraus & Platt (2003) report 1.6% with 800 units and cross-entropy, and 0.7% with elastic distortions. Cireşan, Meier, Gambardella & Schmidhuber (2010) report 0.35% for a deep plain MLP trained on GPUs with heavy deformations. *Figures as I recall them from those papers and LeCun's MNIST page; check before quoting.* MNIST is now saturated and used mainly for sanity checks.

## 6. Tabular regression: where MLPs still lose

On medium-sized tabular benchmarks, gradient-boosted trees (XGBoost, LightGBM, CatBoost) usually beat MLPs (Grinsztajn, Oyallon & Varoquaux 2022; Shwartz-Ziv & Armon 2022). Their analysis attributes this to three things:

- MLPs' rotation invariance;
- their bias toward smooth functions;
- their sensitivity to uninformative features.

Ways to close the gap:

- well-regularized MLP "cocktails" (Kadra, Lindauer, Hutter & Grabocka 2021);
- ResNet-style MLPs and FT-Transformer (Gorishniy, Rubachev, Khrulkov & Babenko 2021);
- numerical-feature embeddings (Gorishniy, Rubachev & Babenko 2022);
- **prior-data fitted networks**: TabPFN (Hollmann, Müller, Eggensperger & Hutter 2023; a v2 in *Nature* 2025) is a Transformer meta-trained on synthetic tables that does in-context prediction on small datasets.

*Whether deep models now match boosted trees across tabular benchmarks is an active, benchmark-dependent debate.*

## 7. Alternatives to backpropagation

The motivations are biological plausibility (no symmetric weight transport, no separate backward phase), memory, and parallelism across layers.

- **Feedback alignment:** random fixed feedback weights still train (Lillicrap, Cownden, Tweed & Akerman 2016). Direct feedback alignment sends output errors straight to each layer (Nøkland 2016).
- **Target propagation** (Bengio 2014; Lee, Zhang, Fischer & Bengio 2015) and **equilibrium propagation** (Scellier & Bengio 2017).
- **Forward-only learning:** forward gradients via random directional derivatives (Baydin, Pearlmutter, Syme, Wood & Torr 2022), and Hinton's (2022) forward-forward algorithm.
- **Local / greedy layerwise losses** and synthetic gradients (Jaderberg et al. 2017).

None matches backprop at scale on hard benchmarks yet. Forward-gradient methods have variance that grows with dimension. *This is an empirical state of the art, not a theorem.*

## 8. Optimizers

Adam/AdamW remain the defaults. Research directions:

- **Structured preconditioners:** K-FAC (Martens & Grosse 2015) and Shampoo (Gupta, Koren & Singer 2018). A distributed Shampoo variant won the external-tuning track of the AlgoPerf benchmark (Dahl et al. 2023 describe the benchmark; *the competition result is as I recall it*).
- **Sign- and orthogonalization-based updates:** Lion (Chen et al. 2023), and Muon (Jordan et al. 2024), which orthogonalizes the momentum of 2-D weight matrices via Newton–Schulz iterations. *Muon was introduced in a blog post and code release, and its at-scale evidence is still accumulating.*
- **Schedule-free optimization** (Defazio et al. 2024) removes the need to fix the training horizon in advance.

The **edge of stability** (Cohen, Kaur, Li, Kolter & Talwalkar 2021) shows that full-batch GD typically runs with sharpness hovering at 2/η, outside the classical smooth-optimization regime. Its theory is incomplete.

## 9. Open problems

1. **A predictive theory of feature learning** for finite-width, finite-depth MLPs trained by SGD. Which target functions are learnable, with how many samples and steps, beyond single- and multi-index models?
2. **Generalization bounds** that are non-vacuous *and* explanatory (predicting the effect of width, depth, optimizer and data) for standard training.
3. **Landscape characterization.** When do spurious minima matter in practice? What determines the basin SGD selects (implicit bias beyond homogeneous nets and linear models)?
4. **Parity-like hardness in practice.** Characterize which natural tasks have the "hidden progress" plateaus and what curricula or architectures remove them.
5. **Biologically plausible or forward-only training** that scales to backprop-level performance, or a proof that some form of weight transport is necessary.
6. **Tabular deep learning.** Can inductive biases (axis alignment, robustness to irrelevant features) be built into MLPs without losing differentiability and transfer?
7. **Edge-of-stability and adaptive-optimizer dynamics:** a rigorous account of why training at sharpness ≈ 2/η is stable and beneficial.
8. **Interpretability.** Mechanistic understanding of MLP blocks (superposition, polysemantic neurons; Elhage et al. 2022) at scale. *An active, rapidly moving area.*

## 10. Map of the territory

```mermaid
flowchart TD
    P["Perceptron (Rosenblatt 1958): single unit, fails on XOR"] --> M["MLP + backprop (Rumelhart, Hinton, Williams 1986)"]
    AD["Reverse-mode AD (Linnainmaa 1970, Werbos 1974)"] --> M
    M --> UA["Expressiveness: universal approximation (1989–93), depth separation (2016)"]
    M --> OPT["Optimization: SGD, momentum, Adam; init, normalization, residuals"]
    M --> TH["Training-dynamics theory: NTK (2018), mean field (2018), μP (2021)"]
    M --> GEN["Generalization puzzles: random labels, double descent, implicit bias"]
    M --> ARCH["MLP as component: Transformer FFN, MoE, MLP-Mixer, KAN"]
    M --> TAB["Tabular: boosted trees still strong; FT-Transformer, TabPFN"]
    M --> ALT["Alternatives: feedback alignment, forward-forward, forward gradients"]
    TH --> PAR["Parity / SQ hardness: XOR generalized"]
```

## 11. References (seminal → modern)

- Rosenblatt, F. (1958). *The perceptron: a probabilistic model for information storage and organization in the brain.*
- Minsky, M. & Papert, S. (1969). *Perceptrons.*
- Linnainmaa, S. (1970). *The representation of the cumulative rounding error of an algorithm as a Taylor expansion of the local rounding errors* (MSc thesis).
- Werbos, P. (1974). *Beyond regression: new tools for prediction and analysis in the behavioral sciences* (PhD thesis).
- Baur, W. & Strassen, V. (1983). *The complexity of partial derivatives.*
- Rumelhart, D., Hinton, G. & Williams, R. (1986). *Learning representations by back-propagating errors.* Nature.
- Cybenko, G. (1989). *Approximation by superpositions of a sigmoidal function.*
- Hornik, K., Stinchcombe, M. & White, H. (1989). *Multilayer feedforward networks are universal approximators.*
- Hornik, K. (1991). *Approximation capabilities of multilayer feedforward networks.*
- Blum, A. & Rivest, R. (1992). *Training a 3-node neural network is NP-complete.*
- Barron, A. (1993). *Universal approximation bounds for superpositions of a sigmoidal function.*
- Leshno, M., Lin, V., Pinkus, A. & Schocken, S. (1993). *Multilayer feedforward networks with a nonpolynomial activation function can approximate any function.*
- LeCun, Y., Bottou, L., Bengio, Y. & Haffner, P. (1998). *Gradient-based learning applied to document recognition.*
- Glorot, X. & Bengio, Y. (2010). *Understanding the difficulty of training deep feedforward neural networks.*
- Kingma, D. & Ba, J. (2015). *Adam: a method for stochastic optimization.*
- He, K., Zhang, X., Ren, S. & Sun, J. (2015). *Delving deep into rectifiers.*
- Telgarsky, M. (2016). *Benefits of depth in neural networks.*
- Zhang, C., Bengio, S., Hardt, M., Recht, B. & Vinyals, O. (2017). *Understanding deep learning requires rethinking generalization.*
- Jacot, A., Gabriel, F. & Hongler, C. (2018). *Neural tangent kernel: convergence and generalization in neural networks.*
- Mei, S., Montanari, A. & Nguyen, P.-M. (2018). *A mean field view of the landscape of two-layer neural networks.*
- Soudry, D. et al. (2018). *The implicit bias of gradient descent on separable data.*
- Belkin, M., Hsu, D., Ma, S. & Mandal, S. (2019). *Reconciling modern machine-learning practice and the classical bias–variance trade-off.*
- Bartlett, P., Harvey, N., Liaw, C. & Mehrabian, A. (2019). *Nearly-tight VC-dimension and pseudodimension bounds for piecewise linear neural networks.*
- Yang, G. & Hu, E. (2021). *Tensor programs IV: feature learning in infinite-width neural networks.*
- Barak, B. et al. (2022). *Hidden progress in deep learning: SGD learns parities near the computational limit.*
- Grinsztajn, L., Oyallon, E. & Varoquaux, G. (2022). *Why do tree-based models still outperform deep learning on typical tabular data?*
- Hoffmann, J. et al. (2022). *Training compute-optimal large language models.*
- Goodfellow, I., Bengio, Y. & Courville, A. (2016). *Deep Learning.* (Standard textbook.)

## 12. Links to related problems

- **In this registry (machine learning):**
  - *Perceptron:* the single-unit ancestor; its failure on XOR is the reason hidden layers exist.
  - *Logistic regression:* an MLP with no hidden layer, with the same output gradient ŷ − y.
  - *PCA:* a linear autoencoder learns the principal subspace (Baldi & Hornik 1989).
  - *Support vector machines:* the NTK limit is a kernel machine, and implicit bias drives homogeneous nets toward max-margin solutions.
  - *AdaBoost and gradient boosting:* additive models built stagewise. Two-layer MLPs are additive in their hidden units too, and boosted trees are the main tabular competitor.
  - *Decision trees:* axis-aligned and non-smooth, the opposite inductive bias.
  - *t-SNE:* often run on MLP hidden representations to visualize what was learned.
- **Beyond:** automatic differentiation and adjoint methods (optimal control, PDE-constrained optimization share the same reverse sweep), kernel methods and Gaussian processes (infinite-width limits: Neal 1996), circuit complexity (threshold circuits, parity), and statistical-query learning.

*Uncertainty flags:* the priority dates in §1 and the MNIST error figures in §5 are as commonly cited, not re-verified against the primary sources. Hamey's XOR landscape claim (Level 5) is for squared error. The AlgoPerf and Muon statements in §8 describe recent, fast-moving work. "Deep learning matches boosted trees on tabular data" is benchmark-dependent and unresolved. The mechanisms behind grokking and flat-minima generalization are debated.
