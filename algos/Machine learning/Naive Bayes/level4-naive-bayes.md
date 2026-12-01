# Naive Bayes — Level 4: Undergraduate CS

> **Example problems:** Spam filtering, Document / sentiment classification, Medical diagnosis from symptoms  ·  **Type:** Supervised — probabilistic classification (generative)  ·  **Guarantee:** Closed-form fit in one pass, O(nd); Bayes-optimal only if features are conditionally independent given the class
> **Used for:** Fast probabilistic classification with many features, especially text
> **Level 4 of 6** — undergrad: precise model, event models (multinomial, Bernoulli, Gaussian), smoothed estimates, pseudocode, Big-O, the linear-classifier view, guarantees, Python, mermaid. See sibling files for other levels.

---

## Problem statement

Input: n labelled examples (xᵢ, yᵢ), with features x = (x₁, …, x_d) and classes y ∈ {1, …, K}. Optionally a smoothing strength α > 0.

**Model.** A *generative* classifier: it models how each class produces its features, then inverts with Bayes' rule.

- Class prior: P(y = c) = π_c.
- **Naive Bayes assumption:** features are **conditionally independent given the class**,
  P(x | y = c) = Πⱼ P(xⱼ | y = c).

**Prediction** (maximum a posteriori class):

  ŷ(x) = argmax_c P(y = c | x) = argmax_c [ log π_c + Σⱼ log P(xⱼ | y = c) ],

and the posterior itself is P(y = c | x) = exp(s_c) / Σ_k exp(s_k), where s_c is the bracketed score. The evidence P(x) is the same for all classes, so it only matters for normalizing.

## Event models: what P(xⱼ | c) looks like

| Variant | Features | P(x \| c) | Typical use |
|---|---|---|---|
| **Multinomial** | word counts xⱼ ∈ {0, 1, 2, …} | ∝ Πⱼ θ_cj^{xⱼ}, Σⱼ θ_cj = 1 | text classification |
| **Bernoulli** | presence bits xⱼ ∈ {0, 1} | Πⱼ θ_cj^{xⱼ} (1 − θ_cj)^{1−xⱼ} | short texts, binary features |
| **Gaussian** | real values | Πⱼ N(xⱼ; μ_cj, σ²_cj) | continuous measurements |
| **Categorical** | each xⱼ takes one of several values | Πⱼ θ_cj[xⱼ] | survey answers, symptoms |

The multinomial model treats a document as a bag of word draws from a class-specific distribution θ_c over the vocabulary; it ignores words that are absent. The Bernoulli model has one coin per vocabulary word, so *absence* of a word is also evidence. McCallum & Nigam (1998) found multinomial generally better on text, especially with large vocabularies.

## Estimation: counting plus smoothing

Maximum-likelihood estimates are frequencies:

- π_c = n_c / n (the fraction of examples in class c).
- **Multinomial:** θ_cj = N_cj / N_c, where N_cj = total count of word j in class-c documents and N_c = Σⱼ N_cj.
- **Gaussian:** μ_cj and σ²_cj are the per-class mean and variance of feature j.

A word never seen in class c gets θ_cj = 0, and one zero factor vetoes the class (Level 3, Step 3). **Lidstone smoothing** (Laplace when α = 1) fixes this:

  θ_cj = (N_cj + α) / (N_c + αV),  V = vocabulary size.

This is the posterior mean under a symmetric Dirichlet(α) prior (or the MAP under Dirichlet(α + 1)). For Gaussian NB, a small variance floor plays the same role.

## Pseudocode (multinomial NB)

```
TRAIN-MNB(docs, labels, V, α):
    for each class c:
        n_c  ← number of docs with label c
        N_c· ← zero vector of length V
    for each doc d with label c:                  # one pass over the data
        for each word j in d:  N_cj ← N_cj + 1    # O(total tokens)
    for each class c:
        log_prior[c] ← log(n_c / n)
        for j in 1..V:                             # O(KV)
            log_θ[c][j] ← log(N_cj + α) − log(N_c + αV)
    return log_prior, log_θ

PREDICT-MNB(x (word counts), log_prior, log_θ):
    for each class c:
        s[c] ← log_prior[c] + Σ_{j : xⱼ > 0} xⱼ · log_θ[c][j]   # only words present: O(nnz(x))
    m ← max_c s[c]
    post[c] ← exp(s[c] − m) / Σ_k exp(s[k] − m)    # log-sum-exp: no underflow
    return argmax_c s[c], post
```

Out-of-vocabulary words at prediction time are skipped (they have no θ).

## Complexity

| Step | Time | Space |
|---|---|---|
| Training (counting) | O(total tokens) = O(nnz(X)); O(nd) for dense features | O(KV) counts |
| Normalizing to log-probabilities | O(KV) | O(KV) |
| Predicting one document | O(K · nnz(x)) (multinomial); O(Kd) (Gaussian) | O(K) |
| Online update with a new labelled doc | O(nnz(x)) | none extra |

A single pass, no iterations, no learning rate, no convergence check. This is the cheapest classifier in this registry to train, and incremental training is just adding counts.

## The linear-classifier view

For two classes, the log-odds of multinomial NB is

  log [P(spam | x) / P(ham | x)] = log(π_spam / π_ham) + Σⱼ xⱼ · log(θ_spam,j / θ_ham,j),

which is **linear in the counts x**: bias b = log prior ratio, weight wⱼ = log of word j's spamminess ratio. So NB draws a linear decision boundary, the same *shape* as logistic regression, but with weights fixed by counting instead of fitted to minimize classification loss.

**Check against Level 3** ("free lunch tomorrow"): b = ln(3/4) = −0.288, w_free = ln 4.60 = +1.526, w_lunch = ln 0.383 = −0.959, w_tomorrow = ln 0.288 = −1.246. Log-odds = −0.288 + 1.526 − 0.959 − 1.246 = **−0.967**, so P(spam) = 1/(1 + e^0.967) = **0.276**, matching.

The Bernoulli model is also linear in the bits. Gaussian NB has a **quadratic** boundary when σ²_cj differs between classes, and a linear one, of exactly logistic-regression form, when variances are shared across classes.

## Correctness and guarantees

- **Bayes-optimal if the model is right.** If features really are conditionally independent given the class and the estimates are exact, the MAP rule minimizes the probability of error. With finite data, the count estimates are consistent, so the classifier approaches that optimum.
- **Often right even when the model is wrong.** Classification only needs argmax_c to be correct, not the probabilities. Domingos & Pazzani (1997) showed NB's 0–1 loss can be optimal under substantial dependence, and Zhang (2004) characterized dependence patterns that cancel out.
- **Probabilities are poorly calibrated.** Correlated features are counted repeatedly, pushing posteriors toward 0 and 1 (Level 3's repeated-word example). Recalibrate (Platt / isotonic) if the numbers themselves matter.
- **Closed form, deterministic.** There are no local optima and no randomness: the same data always give the same model.
- **Fast learning curve.** NB approaches its asymptotic error with O(log d) examples, versus O(d) for logistic regression, but its asymptotic error is usually higher (Ng & Jordan 2001; Level 5).

## In Python

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

docs = ["free money now", "win free cash", "free prize money",
        "lunch meeting tomorrow", "project meeting now",
        "lunch money tomorrow", "project update tomorrow"]
labels = ["spam"] * 3 + ["ham"] * 4

vec = CountVectorizer()
X = vec.fit_transform(docs)                      # 7 × 11 sparse word-count matrix
clf = MultinomialNB(alpha=1.0).fit(X, labels)    # alpha=1.0 is the default (Laplace)
print(clf.classes_)                              # ['ham' 'spam']
print(clf.predict_proba(vec.transform(["free lunch tomorrow", "win money now"])))
# ≈ [[0.724 0.276]
#    [0.226 0.774]]
```

scikit-learn ships `GaussianNB`, `MultinomialNB`, `ComplementNB`, `BernoulliNB` and `CategoricalNB`. `ComplementNB` (added in 0.20, Sep 2018) implements Rennie et al.'s (2003) fix for imbalanced text classes. Since 1.4, `force_alpha=True` is the default, so a very small `alpha` is used as given instead of being clipped up. `GaussianNB` adds `var_smoothing` (default 1e-9) times the largest feature variance to every variance to avoid division by zero.

## Control flow

```mermaid
flowchart TD
    A["Labelled training data"] --> B["Count class frequencies n_c"]
    B --> C{"Feature type?"}
    C -- "word counts" --> D["Multinomial: count N_cj per class and word"]
    C -- "binary" --> E["Bernoulli: count docs containing word j per class"]
    C -- "continuous" --> F["Gaussian: per-class mean and variance per feature"]
    D --> G["Smooth: θ_cj = (N_cj + α) / (N_c + αV)"]
    E --> G
    F --> H["Variance floor (var_smoothing)"]
    G --> I["Store log π_c and log θ_cj"]
    H --> I
    I --> J["New x: s_c = log π_c + Σⱼ log P(xⱼ | c)"]
    J --> K["Normalize with log-sum-exp"]
    K --> L["Predict argmax_c s_c; report posteriors"]
```

## Where it sits

- **Logistic regression** (previous in this list): its discriminative partner. Both produce linear log-odds; NB sets the weights by counting, logistic regression fits them. Ng & Jordan (2001) compare the two head-to-head.
- **k-nearest neighbors**: another model-light baseline, but it stores all the data and pays at prediction time; NB compresses everything into K × V counts.
- **EM for Gaussian mixture models**: Gaussian NB with *unknown* labels is a diagonal-covariance Gaussian mixture. EM fits it, and the same trick gives semi-supervised NB for text (Nigam, McCallum, Thrun & Mitchell 2000).
- **Hidden Markov models**: also generative and count-based, but they model dependence between consecutive hidden states, which NB deliberately ignores.
- **Decision trees / random forests**: handle feature interactions that NB cannot, at higher cost.

## One-line summary

Naive Bayes assumes features are independent given the class, estimates every class prior and per-feature likelihood by smoothed counting in one O(nnz) pass, and classifies by the largest log-posterior, which for count features is a linear rule; it is Bayes-optimal only when the independence assumption holds, yet often classifies well even when it doesn't.
