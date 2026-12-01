# k-nearest neighbors — Level 1: ELI5

> **Example problems:** Iris flower classification, Handwritten digit recognition, Item / user similarity for recommendations  ·  **Type:** Supervised — classification & regression (instance-based)  ·  **Guarantee:** No training step; asymptotic 1-NN error ≤ 2 × Bayes error (Cover–Hart 1967); consistent if k→∞ and k/n→0
> **Used for:** Predicting from the majority vote or average of the closest labeled examples; a simple, assumption-light baseline
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Imagine you find a flower in the park and you don't know its name. You walk over to the garden where every flower has a name tag, find the few flowers that look **most like yours**, and read their tags. If most of them say "daisy", you decide yours is a daisy too.

That's all k-nearest neighbors does: **to name something new, find the things it looks most like and go with what most of them are called.** It doesn't learn any rules first; it just keeps all the labeled examples and asks the closest ones whenever a new question comes along.
