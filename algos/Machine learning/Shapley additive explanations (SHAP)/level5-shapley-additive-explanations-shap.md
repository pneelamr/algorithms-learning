# Shapley additive explanations (SHAP) — Level 5: Graduate

> **Example problems:** Explaining a credit-approval decision, Debugging a medical risk model, Global feature importance for any model  ·  **Type:** Model explanation — feature attribution (post hoc)  ·  **Guarantee:** The unique additive attribution satisfying local accuracy, missingness and consistency (Shapley axioms); exact cost exponential in the number of features, polynomial for trees (TreeSHAP)
> **Used for:** Explaining an individual prediction by splitting it fairly among the input features
> **Level 5 of 6** — graduate: axioms and uniqueness via Harsanyi dividends, the value-function problem, KernelSHAP as weighted regression, sampling bounds, TreeSHAP, interaction values, hardness, edge cases. See sibling files for other levels.

---

## 1. Cooperative games and the Shapley value

A transferable-utility game is (N, v) with N = {1, …, M} and v: 2ᴺ → ℝ. In SHAP the players are features and v = v_{f,x} is a value function induced by the model and the instance (§3). The Shapley value is

φᵢ(v) = Σ_{S ⊆ N∖{i}} w(|S|) Δᵢv(S),  with w(s) = s!(M − s − 1)!/M! and Δᵢv(S) = v(S ∪ {i}) − v(S).

**Axioms** (for an operator φ on all games over N):

- **Efficiency:** Σᵢ φᵢ(v) = v(N) − v(∅).
- **Symmetry:** if Δᵢv(S) = Δⱼv(S) for all S ∌ i, j, then φᵢ = φⱼ.
- **Null player:** if Δᵢv(S) = 0 for all S, then φᵢ = 0.
- **Additivity:** φ(v + w) = φ(v) + φ(w).

**Theorem (Shapley 1953).** Exactly one operator satisfies all four, and it is the formula above.

*Proof via unanimity games.* For ∅ ≠ T ⊆ N let u_T(S) = 1 if T ⊆ S and 0 otherwise. The 2ᴹ − 1 games u_T are a basis of games with v(∅) = 0, and Möbius inversion gives

v − v(∅) = Σ_T d_T u_T,  with **Harsanyi dividends** d_T = Σ_{S⊆T} (−1)^{|T|−|S|} v(S).

On c · u_T, players outside T are null, so they get 0. Players inside T are symmetric, so by efficiency they get c/|T| each. Additivity then forces

**φᵢ(v) = Σ_{T ∋ i} d_T / |T|**

and the explicit formula satisfies the axioms. ∎

**Level 3 check.** The dividends of the credit game are d_{income} = 15, d_{debt} = 7.5, d_{years} = −12 and d_{income,debt} = 15, with every other dividend 0. So φ_income = 15 + 15/2 = 22.5, φ_debt = 7.5 + 15/2 = 15 and φ_years = −12. The pairwise dividend is precisely the 15-point bonus, and the formula splits it in half.

**Young (1985)** replaces additivity and null player with **strong monotonicity**: if Δᵢv(S) ≥ Δᵢw(S) for all S, then φᵢ(v) ≥ φᵢ(w). Together with efficiency and symmetry this again characterizes Shapley. Lundberg & Lee's **consistency** is this axiom applied to the games induced by two models, and their **missingness** is a null-player condition for features absent in the simplified binary input.

## 2. SHAP as an additive explanation model

Lundberg & Lee (2017) define an explanation model g(z′) = φ₀ + Σᵢ φᵢ z′ᵢ on simplified inputs z′ ∈ {0, 1}ᴹ. A mapping h_x(z′) puts the features with z′ᵢ = 1 at their values in x and "removes" the others. Requiring local accuracy, missingness and consistency forces φ to be the Shapley value of the game v(S) = "f with the features outside S removed". **Everything therefore hinges on what "removed" means.** Covert, Lundberg & Lee (2021) show that about 25 attribution methods (LIME, occlusion, permutation importance, SAGE, …) differ mainly in this removal choice and in how they summarize the resulting game.

## 3. The value-function problem

| Game | v(S) | Behaviour |
|---|---|---|
| Baseline (BShap) | f(x_S, b_S̄) | depends on one arbitrary point |
| Interventional (marginal) | E_{X∼𝒟}[ f(x_S, X_S̄) ] | breaks dependence: evaluates f off the data manifold |
| Observational (conditional) | E[ f(X) \| X_S = x_S ] | stays on-manifold, but credits features f doesn't use |

**Two-feature example.** X₁ = X₂ ∈ {0, 1}, each value with probability ½, and the model is f(x) = x₁: it ignores x₂. Explain x = (1, 1), with E[f] = 0.5.

- **Interventional:** v({2}) = E[f(X₁, 1)] = 0.5, so φ = (0.5, **0**). The unused feature gets nothing.
- **Conditional:** v({2}) = E[f | X₂ = 1] = 1, so φ = (0.25, **0.25**). Half the credit goes to a feature the model never reads.

Sundararajan & Najmi (2020) catalogue such violations. Under conditional SHAP, the null-player axiom holds with respect to the data distribution, not the function. Janzing, Minorics & Blöbaum (2020) argue that interventional SHAP is the correct *causal* notion, because it measures the effect of intervening on the model's inputs. Chen, Janizek, Lundberg & Lee (2020) summarize the choice as **"true to the model" (interventional) versus "true to the data" (observational)**: debugging a model calls for the first, and reasoning about the world through a model calls for the second. Estimating conditional expectations requires a density or conditional model (Aas, Jullum & Løland 2021) or surrogate approaches (Frye et al. 2021).

Further variants inject causal knowledge: asymmetric Shapley values restrict orderings to respect a causal order (Frye, Rowat & Feige 2020), and causal Shapley values use do-interventions on a causal graph (Heskes et al. 2020).

## 4. KernelSHAP: Shapley values as weighted least squares

**Theorem** (Charnes et al. 1988; Lundberg & Lee 2017). The Shapley value is the solution of

min over φ of Σ_{∅ ≠ S ≠ N} π(S) ( v(S) − v(∅) − Σ_{i∈S} φᵢ )²  subject to  Σᵢ φᵢ = v(N) − v(∅),

with **π(S) = (M − 1) / [ C(M, |S|) · |S| · (M − |S|) ]**.

*Proof sketch.* The constrained weighted-least-squares solution is linear in v, so it suffices to check unanimity games u_T. By symmetry of π (it depends only on |S|), the solution gives a common value α to the members of T and a common value β to the non-members. The constraint gives |T|α + (M − |T|)β = 1, and the normal equation for β with this particular π forces β = 0. Hence α = 1/|T|, which matches the dividend formula. ∎ The weighting matters: with uniform weights instead of π, the game u_{1,2,3} on M = 5 players gives the two non-members 1/20 each instead of 0 (checked by exact rational arithmetic).

**Estimation.** Sample coalitions with probability ∝ π, solve the regression, and repeat. The estimator is consistent but slightly biased at finite samples. Covert & Lee (2021) give an unbiased variant, variance estimates and a convergence test, and show that **paired sampling** (each S together with its complement N∖S) reduces variance substantially. *On Level 3 every proper coalition has weight 1/3, and the constrained solve returns (22.5, 15, −12) exactly.*

## 5. Sampling bounds for the permutation estimator

φ̂ᵢ = (1/T) Σₜ Δᵢv(Pre_{πₜ}(i)) is unbiased. If the marginal contributions of feature i lie in [aᵢ, bᵢ], Hoeffding's inequality gives

P(|φ̂ᵢ − φᵢ| ≥ ε) ≤ 2 exp(−2Tε² / (bᵢ − aᵢ)²).

The bound is **independent of M**: the cost of accuracy depends on the spread of contributions, not on the number of players. On Level 3, income's contributions take only the values 15 and 30 (range 15). Guaranteeing ±1 point with 95% confidence needs T = ⌈15² · ln 40 / 2⌉ = **415** sampled orderings, far more than the 6 that exist. For small M, exact enumeration wins. Each ordering costs M + 1 evaluations of v, and each evaluation of an interventional v costs R model calls; better variance reduction comes from antithetic (reversed) orderings and stratification by position (Mitchell, Cooper, Frank & Holmes 2022).

## 6. TreeSHAP

For a tree, the path-dependent value function is computed by a recursion, which costs O(L) per subset S:

```
EXPVALUE(x, S, node):
    if node is a leaf: return value(node)
    j ← split feature of node
    if j ∈ S:                                   # feature known: follow x
        return EXPVALUE(x, S, child of node that x goes to)
    else:                                       # feature removed: average both branches
        return (cover(left)·EXPVALUE(x, S, left) + cover(right)·EXPVALUE(x, S, right)) / cover(node)
        # cover = number of training rows that reached the node
```

Evaluating this for all 2ᴹ subsets is exponential. **TreeSHAP** (Lundberg, Erion et al. 2020) walks each root-to-leaf path once, maintaining for each possible subset *size* the fraction of orderings that would reach the current node with that many features already "known". Splits on a feature already on the path are "unwound", so repeated features are handled correctly. The total cost is **O(T · L · D²)** time and O(D² + M) memory.

Two caveats apply:

1. This "path-dependent" game is neither exactly interventional nor exactly conditional. It conditions using the tree's own split structure, so it can attribute to features the model doesn't use when they are correlated with ones it does. *[Characterization as discussed in the TreeSHAP paper and follow-ups; details depend on the tree.]*
2. Interventional TreeSHAP (with a background) costs O(T · L · R) and satisfies the null-player property with respect to f.

Later algorithms: GPUTreeShap (Mitchell, Frank & Holmes 2022) and Linear TreeSHAP, O(T · L · D) (Yu et al. 2022).

## 7. Interaction values

The **Shapley interaction index** (Grabisch & Roubens 1999) for a pair i ≠ j is

Iᵢⱼ = Σ_{S ⊆ N∖{i,j}} [ |S|!(M − |S| − 2)! / (M − 1)! ] · Δᵢⱼv(S),  with Δᵢⱼv(S) = v(S∪{i,j}) − v(S∪{i}) − v(S∪{j}) + v(S).

SHAP interaction values (Lundberg et al. 2020) set Φᵢⱼ = Iᵢⱼ / 2 for i ≠ j, and put main effects on the diagonal, Φᵢᵢ = φᵢ − Σ_{j≠i} Φᵢⱼ, so the M × M matrix sums to f(x) − E[f].

*Level 3:* Δ_{income,debt}(∅) = 86 − 63.5 − 56 + 48.5 = 15 and Δ_{income,debt}({years}) = 74 − 51.5 − 44 + 36.5 = 15, so I = 15 (the bonus) and Φ_{income,debt} = Φ_{debt,income} = 7.5. The main effects are income 15, debt 7.5 and years −12, which are exactly the linear terms. Higher-order alternatives (Shapley–Taylor, Faith-Shap) distribute interactions differently (Level 6).

## 8. Computational hardness

For general black boxes, the 2ᴹ subsets can't be avoided: exact Shapley values of an arbitrary game require exponentially many evaluations in the worst case. For *given* model classes, the question is whether v can be evaluated cleverly:

- Van den Broeck, Lykov, Schleich & Suciu (AAAI 2021; JAIR 2022) show that, under fully factorized (product) distributions, computing SHAP explanations is polynomial-time equivalent to computing the model's expectation. That makes it tractable for trees and linear models, and #P-hard for some simple classes. *[They list logistic regression among the hard cases; recalled.]*
- Arenas, Barceló, Bertossi & Monet (AAAI 2021) give polynomial algorithms for deterministic and decomposable Boolean circuits under product distributions.
- Under general (non-product) distributions, conditional SHAP is hard even for very simple models.

## 9. Edge cases

- **Correlated features:** §3. Report which game you computed.
- **Categorical one-hot features:** summing the φ of the dummy columns is *not* the Shapley value of the grouped feature. Explain the group as one player (group-Shapley), or use Owen values for a feature hierarchy.
- **Link functions:** additivity holds in the space explained. Log-odds attributions don't map additively onto probabilities, because σ is nonlinear. Choose the output space deliberately.
- **Background choice:** φ₀ = E_𝒟[f] and every φᵢ depend on 𝒟. A background of only declined applicants answers a different question from the full population (Level 3, Step 7).
- **Off-manifold evaluation and adversarial models.** Interventional SHAP queries f on hybrid inputs. Slack et al. (2020) built classifiers that detect such inputs and behave innocuously on them, hiding a discriminatory rule from SHAP and LIME.
- **Global summaries:** mean |φᵢ| hides sign and interactions, and two features with large opposing contributions can look unimportant on average if you average the signed φ instead.
- **Pipelines:** explain the raw features (feature engineering included in f) or the engineered ones, but say which.
- **Multiclass:** one game per class (or per logit); the attributions for different classes needn't agree.

## 10. The equivalent views

```mermaid
flowchart LR
    V["Value function v(S): baseline / interventional / conditional / path-dependent"] --> G["Game (N, v)"]
    G --> F["Subset formula: Σ s!(M−s−1)!/M! · Δi v(S)"]
    G --> P["Random-order expectation: E over π of marginal contribution"]
    G --> H["Harsanyi dividends: Σ over T containing i of dT / |T|"]
    G --> K["Constrained weighted least squares with the Shapley kernel"]
    F --- P
    P --- H
    H --- K
    K --> E1["KernelSHAP estimator"]
    P --> E2["Permutation sampling estimator"]
    V --> E3["TreeSHAP: exact polynomial recursion on trees"]
```

## 11. Annotated pseudocode: antithetic permutation SHAP with a stopping rule

```
PERMUTATION-SHAP(f, x, background B, M, ε, δ, T_max):
    sums ← 0⃗; sq ← 0⃗; t ← 0
    while t < T_max:
        π ← random ordering;  b ← random row of B
        for order in (π, reverse(π)):             # antithetic pair: negatively correlated estimates
            z ← b;  prev ← f(z)
            for i in order:
                z_i ← x_i;  cur ← f(z)            # one feature "arrives"
                d ← cur − prev;  prev ← cur
                sums_i ← sums_i + d;  sq_i ← sq_i + d²
            t ← t + 1                             # each pass: Σ_i d = f(x) − f(b) exactly
        if t ≥ 20:                                # CLT-based stopping (treats pairs as approx. independent)
            se_i ← sqrt((sq_i/t − (sums_i/t)²) / t)
            if max_i se_i · z_{1−δ/2} < ε: break
    φ ← sums / t
    return φ_0 = mean_{b∈B} f(b), φ          # local accuracy holds in expectation over b
```

*Cost:* (M + 1) model calls per pass. With a single fixed baseline b, every pass is exactly efficient, so the average is too. With a sampled b, efficiency holds relative to the average f(b) of the backgrounds actually drawn.

## 12. Synthesis

SHAP rests on a clean theorem: given a cooperative game, the Shapley value is the unique fair, efficient split. Its computational story is equally clean: exponential in general, polynomial for trees and linear models, and well-behaved sampling with M-independent Hoeffding bounds and a weighted-regression formulation. The hard part is upstream of the theorem. The **game** is not given by the model, and different value functions (baseline, interventional, conditional, path-dependent) yield different, sometimes contradictory, explanations of the same prediction. Every SHAP result should state its value function and background, and should be read as a statement about the model under that intervention, not about the world.
