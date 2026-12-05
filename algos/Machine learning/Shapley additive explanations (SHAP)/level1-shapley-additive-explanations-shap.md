# Shapley additive explanations (SHAP) — Level 1: ELI5

> **Example problems:** Explaining a credit-approval decision, Debugging a medical risk model, Global feature importance for any model  ·  **Type:** Model explanation — feature attribution (post hoc)  ·  **Guarantee:** The unique additive attribution satisfying local accuracy, missingness and consistency (Shapley axioms); exact cost exponential in the number of features, polynomial for trees (TreeSHAP)
> **Used for:** Explaining an individual prediction by splitting it fairly among the input features
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Imagine three friends build a sandcastle together and win a prize of candies. How many candies should each friend get? To be fair, you could imagine them joining one at a time, in every possible order, and see how much bigger the castle got each time a friend joined. Then you give each friend their **average** help.

SHAP does this for a computer's decision. When a computer says "yes, this person can borrow money", SHAP splits the "yes" fairly among the reasons, like how much they earn and how much they already owe, so a person can see **which reasons helped and which ones hurt**.
